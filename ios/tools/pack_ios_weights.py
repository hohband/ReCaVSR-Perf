#!/usr/bin/env python3
"""Pack ReCaVSR checkpoints into a 16 KB page-aligned W8A16-G128 iOS weight package.

Outputs:
  - recavsr_ios_v1.bin  (binary package matching ios/engine/src/weight_streamer.hpp)
  - manifest.json       (per-layer & per-tensor index with shapes, dtypes, offsets, SHA-256)

Key mobile optimizations applied offline:
  1. Drops condition_embedder completely (fixed timestep=1000.0 & fixed prompt).
  2. Precomputes per-layer modulation (FP32), cross_k, cross_v (FP16) and drops attn2.to_k / to_v.
  3. Quantizes DiT 2D linear weights (attn1 q/k/v/o, attn2 q/o, ffn net.0/net.2) to symmetric
     INT8 group-128 with FP16 per-group scales (validated B1 PSNR-Y 46.93 dB / SSIM-Y 0.9971).
  4. Keeps FlashDecoder-S, lq_proj, sr_proj, patch_embedding, norms/biases in FP16 (safe & compact).
  5. Aligns every DiT layer slice and major section to 16 KB (Apple Silicon page size) for mmap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recavsr_infer.runtime.constants import INFERENCE_TIMESTEP
from recavsr_infer.runtime.flashdecoder import load_flashdecoder
from recavsr_infer.weights import load_model

MAGIC = 0x52435652  # 'RCVR'
VERSION = 1
PAGE_SIZE = 16384
TENSOR_ALIGN = 256
QUANT_W8A16_G128 = 1
GROUP_SIZE = 128

# Struct layout matches ios/engine/src/weight_streamer.hpp
HEADER_FMT = "<IIIIQQQQQQQ40s"
LAYER_DESC_FMT = "<IIQQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
LAYER_DESC_SIZE = struct.calcsize(LAYER_DESC_FMT)


def align_up(v: int, a: int) -> int:
    return (v + (a - 1)) & ~(a - 1)


def pad_file(f: BinaryIO, alignment: int) -> int:
    pos = f.tell()
    target = align_up(pos, alignment)
    if target > pos:
        f.write(b"\x00" * (target - pos))
    return target


def write_array(
    f: BinaryIO,
    arr: np.ndarray,
    name: str,
    dtype_tag: str,
    base_offset: int,
    records: list[dict],
    alignment: int = TENSOR_ALIGN,
) -> None:
    pos = pad_file(f, alignment)
    raw = np.ascontiguousarray(arr).tobytes()
    f.write(raw)
    records.append(
        {
            "name": name,
            "dtype": dtype_tag,
            "shape": list(arr.shape),
            "offset": pos - base_offset,
            "abs_offset": pos,
            "bytes": len(raw),
        }
    )


def quantize_w8a16_g128(tensor: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Per-row, per-128-K symmetric INT8 quantization with FP16 scales."""
    w = tensor.detach().float().cpu()
    out_features, in_features = w.shape
    pad = (-in_features) % GROUP_SIZE
    if pad:
        w = torch.nn.functional.pad(w, (0, pad))
    k_pad = w.shape[1]
    ng = k_pad // GROUP_SIZE
    w_g = w.view(out_features, ng, GROUP_SIZE)
    max_abs = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = max_abs / 127.0
    q = torch.round(w_g / scale).clamp(-127, 127).to(torch.int8)
    q_np = q.view(out_features, k_pad)[:, :in_features].contiguous().numpy()
    s_np = scale.squeeze(-1).to(torch.float16).contiguous().numpy()
    return q_np, s_np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "ios/work/pkg_v1")
    ap.add_argument("--device", default="cpu", help="cpu or cuda:0 for precomputing conditioning")
    ap.add_argument("--skip-sha256", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = args.out_dir / "recavsr_ios_v1.bin"
    manifest_path = args.out_dir / "manifest.json"

    model_cfg = json.loads((args.model_dir / "model_config.json").read_text())
    vae_cfg = json.loads((args.model_dir / "vae_config.json").read_text())
    fdec_cfg = json.loads((args.model_dir / "flashdecoder_config.json").read_text())

    print(f"[pack] Loading DiT on {args.device}...", flush=True)
    device = torch.device(args.device)
    model = load_model(args.model_dir, device=device)
    prompt = load_file(args.model_dir / "prompt.safetensors")["positive"].to(
        device=device, dtype=torch.bfloat16
    )

    with torch.inference_mode():
        conditioning = model._cache_streaming_conditioning(
            torch.tensor([INFERENCE_TIMESTEP], device=device),
            prompt,
        )
        # Precompute output modulation (scale_shift_table + temb)
        temb = getattr(conditioning, "temb", None)
        out_mod = None
        if temb is not None and hasattr(model, "scale_shift_table"):
            out_mod = (model.scale_shift_table.unsqueeze(0) + temb.float()).cpu()

    num_layers = len(model.blocks)
    print(f"[pack] Writing {bin_path} ({num_layers} DiT layers)...", flush=True)

    layer_descs: list[tuple[int, int, int, int]] = []
    manifest_layers: list[dict] = []
    manifest_fdec: list[dict] = []
    manifest_static: list[dict] = []

    with open(bin_path, "wb") as f:
        # Reserve header + layer table
        f.write(b"\x00" * HEADER_SIZE)
        layer_table_offset = pad_file(f, 256)
        f.write(b"\x00" * (num_layers * LAYER_DESC_SIZE))

        # 1. DiT layer slices (16 KB aligned each)
        for i, block in enumerate(model.blocks):
            layer_start = pad_file(f, PAGE_SIZE)
            records: list[dict] = []

            with torch.inference_mode():
                mod = (
                    block.scale_shift_table.unsqueeze(0).float()
                    + conditioning.timestep_proj.float()
                ).cpu()
                cross_k, cross_v = block.attn2.precompute_cross_attention_kv(
                    conditioning.encoder_hidden_states
                )
                cross_k = cross_k.cpu()
                cross_v = cross_v.cpu()

            write_array(f, mod.to(torch.float32).numpy(), "pre.modulation", "f32", layer_start, records)
            write_array(f, cross_k.to(torch.float16).numpy(), "pre.cross_k", "f16", layer_start, records)
            write_array(f, cross_v.to(torch.float16).numpy(), "pre.cross_v", "f16", layer_start, records)

            for name, param in block.named_parameters():
                # Replaced by precomputed tensors
                if name == "scale_shift_table":
                    continue
                if name.startswith(("attn2.to_k.", "attn2.to_v.", "attn2.norm_k.")):
                    continue

                if param.ndim == 2 and name.endswith(".weight"):
                    q_np, s_np = quantize_w8a16_g128(param.data)
                    write_array(f, q_np, name, "i8", layer_start, records)
                    write_array(f, s_np, f"{name}.qscale", "f16", layer_start, records)
                else:
                    # Keep norm weights & biases in FP16
                    arr = param.detach().float().cpu().to(torch.float16).numpy()
                    write_array(f, arr, name, "f16", layer_start, records)

            layer_end = pad_file(f, PAGE_SIZE)
            layer_bytes = layer_end - layer_start
            layer_descs.append((i, QUANT_W8A16_G128, layer_start, layer_bytes))
            manifest_layers.append(
                {
                    "layer_index": i,
                    "quant_type": "w8a16_g128",
                    "group_size": GROUP_SIZE,
                    "file_offset": layer_start,
                    "byte_size": layer_bytes,
                    "tensors": records,
                }
            )
            if (i + 1) % 10 == 0 or i == 0:
                print(
                    f"[pack]   layer {i:02d}/{num_layers}: {layer_bytes / (1024**2):.2f} MiB",
                    flush=True,
                )

        # Free DiT before loading FlashDecoder
        del model, conditioning, prompt
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 2. FlashDecoder-S section (16 KB aligned, FP16)
        print("[pack] Packing FlashDecoder-S (FP16)...", flush=True)
        fdec = load_flashdecoder(
            vae_cfg,
            args.model_dir / "flashdecoder.safetensors",
            device="cpu",
        )
        fdec_start = pad_file(f, PAGE_SIZE)
        for name, param in fdec.named_parameters():
            arr = param.detach().float().to(torch.float16).numpy()
            write_array(f, arr, name, "f16", fdec_start, manifest_fdec)
        for name, buf in fdec.named_buffers():
            if buf.is_floating_point():
                arr = buf.detach().float().to(torch.float16).numpy()
                write_array(f, arr, f"buf.{name}", "f16", fdec_start, manifest_fdec)
        fdec_end = pad_file(f, PAGE_SIZE)
        fdec_bytes = fdec_end - fdec_start
        del fdec

        # 3. Static assets section (non-block DiT weights + precomputed out_mod + VAE stats)
        print("[pack] Packing static assets (lq_proj, sr_proj, patch/out, norm stats)...", flush=True)
        static_start = pad_file(f, PAGE_SIZE)
        if out_mod is not None:
            write_array(
                f,
                out_mod.to(torch.float32).numpy(),
                "pre.output_modulation",
                "f32",
                static_start,
                manifest_static,
            )

        latents_mean = np.asarray(vae_cfg["latents_mean"], dtype=np.float32)
        latents_std = np.asarray(vae_cfg["latents_std"], dtype=np.float32)
        write_array(f, latents_mean, "vae.latents_mean", "f32", static_start, manifest_static)
        write_array(f, latents_std, "vae.latents_std", "f32", static_start, manifest_static)

        raw_state = load_file(args.model_dir / "transformer.safetensors")
        for key in sorted(raw_state.keys()):
            if key.startswith(("blocks.", "condition_embedder.", "scale_shift_table")):
                continue
            t = raw_state[key]
            arr = t.detach().float().to(torch.float16).numpy()
            write_array(f, arr, key, "f16", static_start, manifest_static)
        del raw_state

        static_end = pad_file(f, PAGE_SIZE)
        static_bytes = static_end - static_start
        total_bytes = f.tell()

        # Go back and write header + layer table
        f.seek(0)
        header = struct.pack(
            HEADER_FMT,
            MAGIC,
            VERSION,
            num_layers,
            QUANT_W8A16_G128,
            total_bytes,
            layer_table_offset,
            num_layers,
            fdec_start,
            fdec_bytes,
            static_start,
            static_bytes,
            b"\x00" * 40,
        )
        f.write(header)

        f.seek(layer_table_offset)
        for desc in layer_descs:
            f.write(struct.pack(LAYER_DESC_FMT, *desc))

    sha = "" if args.skip_sha256 else sha256_file(bin_path)
    manifest = {
        "format": "recavsr_ios_v1",
        "version": VERSION,
        "quant_mode": "w8a16_g128",
        "group_size": GROUP_SIZE,
        "page_size": PAGE_SIZE,
        "file_name": bin_path.name,
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024**3), 4),
        "sha256": sha,
        "model_config": {
            "num_layers": model_cfg["num_layers"],
            "num_attention_heads": model_cfg["num_attention_heads"],
            "attention_head_dim": model_cfg["attention_head_dim"],
            "ffn_dim": model_cfg["ffn_dim"],
            "in_channels": model_cfg["in_channels"],
            "out_channels": model_cfg["out_channels"],
            "patch_size": model_cfg["patch_size"],
            "eps": model_cfg["eps"],
            "static_kv_router": model_cfg["static_kv_router"],
        },
        "flashdecoder_config": fdec_cfg,
        "layers": manifest_layers,
        "flashdecoder": {
            "file_offset": fdec_start,
            "byte_size": fdec_bytes,
            "tensors": manifest_fdec,
        },
        "static_assets": {
            "file_offset": static_start,
            "byte_size": static_bytes,
            "tensors": manifest_static,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    dt = time.perf_counter() - t0
    print(
        f"[pack] DONE in {dt:.1f}s | {bin_path.name} = {total_bytes / (1024**3):.3f} GiB "
        f"(fdec={fdec_bytes / (1024**2):.1f} MiB, static={static_bytes / (1024**2):.1f} MiB)",
        flush=True,
    )
    if sha:
        print(f"[pack] SHA-256: {sha}", flush=True)


if __name__ == "__main__":
    main()
