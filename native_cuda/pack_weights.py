#!/usr/bin/env python3
"""Offline weight packer for ReCaVSR native CUDA & Vulkan executors.

Reads original safetensors checkpoints read-only (never modifies them),
precomputes fixed-timestep/fixed-prompt conditioning (modulation, cross K/V,
norm_out shift/scale, RoPE tables), and writes a flat 256-byte-aligned binary
weight pack + JSON manifest with SHA-256 hashes.

Modes:
  bf16 : lossless active-weight pack (drops unused condition_embedder & cross K/V weights)
  fp8  : DiT linear + LQ4xProj weights quantized to E4M3FN with per-row FP32 scales
  int8 : DiT linear + LQ4xProj weights quantized to symmetric INT8 with per-row FP32 scales
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ALIGN = 256
DTYPE_CODE = {
    "f32": 0,
    "bf16": 1,
    "f16": 2,
    "e4m3": 3,
    "i8": 4,
    "i32": 5,
    "u8": 6,
}
ACTIONS = {
    "none": (0, False),
    "recent_1": (1, False),
    "recent_2": (2, False),
    "recent_4": (4, False),
    "anchor": (0, True),
    "recent_2_anchor": (2, True),
    "recent_4_anchor": (4, True),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class PackWriter:
    def __init__(self, path: Path):
        self.path = path
        self.f = open(path, "wb")
        self.offset = 0
        self.entries: list[dict] = []

    def _align(self):
        rem = self.offset % ALIGN
        if rem:
            pad = ALIGN - rem
            self.f.write(b"\x00" * pad)
            self.offset += pad

    def add_bytes(self, name: str, data: bytes, dtype: str, shape: list[int]):
        self._align()
        self.f.write(data)
        self.entries.append(
            {
                "name": name,
                "offset": self.offset,
                "bytes": len(data),
                "dtype": dtype,
                "dtype_code": DTYPE_CODE[dtype],
                "shape": [int(s) for s in shape],
            }
        )
        self.offset += len(data)

    def add_tensor(self, name: str, t: torch.Tensor, dtype: str | None = None):
        t = t.detach().cpu().contiguous()
        if dtype is None:
            if t.dtype == torch.float32:
                dtype = "f32"
            elif t.dtype == torch.bfloat16:
                dtype = "bf16"
            elif t.dtype == torch.float16:
                dtype = "f16"
            elif t.dtype == torch.int32:
                dtype = "i32"
            else:
                raise ValueError(f"Unsupported tensor dtype {t.dtype} for {name}")
        if dtype == "f32":
            data = t.to(torch.float32).view(torch.uint8).numpy().tobytes()
        elif dtype == "bf16":
            data = t.to(torch.bfloat16).view(torch.uint8).numpy().tobytes()
        elif dtype == "f16":
            data = t.to(torch.float16).view(torch.uint8).numpy().tobytes()
        elif dtype == "i32":
            data = t.to(torch.int32).view(torch.uint8).numpy().tobytes()
        else:
            raise ValueError(f"Unknown dtype {dtype}")
        self.add_bytes(name, data, dtype, list(t.shape))

    def add_quant_linear(self, name: str, w: torch.Tensor, mode: str):
        """w: [N, K] tensor. Quantize per output row N."""
        w_f32 = w.detach().cpu().float().contiguous()
        if mode == "bf16":
            self.add_tensor(name, w_f32.to(torch.bfloat16), "bf16")
            return
        if mode == "fp16":
            self.add_tensor(name, w_f32.to(torch.float16), "f16")
            return
        amax = w_f32.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        if mode == "fp8":
            # E4M3FN max representable finite value is 448.0
            scale = (amax / 448.0).squeeze(1)  # [N] f32
            q = (w_f32 / scale.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            data = q.view(torch.uint8).numpy().tobytes()
            self.add_bytes(name, data, "e4m3", list(w_f32.shape))
            self.add_tensor(f"{name}.scale", scale, "f32")
        elif mode == "int8":
            scale = (amax / 127.0).squeeze(1)  # [N] f32
            q = torch.round(w_f32 / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
            data = q.view(torch.uint8).numpy().tobytes()
            self.add_bytes(name, data, "i8", list(w_f32.shape))
            self.add_tensor(f"{name}.scale", scale, "f32")
        else:
            raise ValueError(f"Unsupported mode {mode}")

    def close(self) -> int:
        self._align()
        total = self.offset
        self.f.close()
        return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, required=True, help="ReCaVSR repo containing checkpoints/")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["bf16", "fp16", "fp8", "int8", "int8_ffn_fp8", "bf16_ffn_fp8"], default="bf16")
    ap.add_argument("--act-dtype", choices=["auto", "bf16", "f16"], default="auto")
    ap.add_argument("--token-h", type=int, default=30, help="B1=30 (H=960)")
    ap.add_argument("--token-w", type=int, default=40, help="B1=40 (W=1280)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ckpt_dir = args.repo_root / "checkpoints"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = args.out_dir / f"weights_{args.mode}.bin"
    manifest_path = args.out_dir / f"weights_{args.mode}.manifest.json"

    sys.path.insert(0, str(args.repo_root))
    from recavsr_infer.runtime.constants import INFERENCE_TIMESTEP, ROPE_WINDOW_LATENTS
    from recavsr_infer.runtime.rope import RollingRoPE
    from recavsr_infer.weights import load_model

    model_cfg = json.loads((ckpt_dir / "model_config.json").read_text())
    vae_cfg = json.loads((ckpt_dir / "vae_config.json").read_text())
    flash_cfg = json.loads((ckpt_dir / "flashdecoder_config.json").read_text())

    # Load prompt and compute exact conditioning on CPU (or CUDA if available for speed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[pack] loading transformer on {device} ...")
    model = load_model(ckpt_dir, device=device)
    with safe_open(str(ckpt_dir / "prompt.safetensors"), framework="pt", device=device) as f:
        prompt_key = list(f.keys())[0]
        prompt = f.get_tensor(prompt_key).to(device=device, dtype=torch.bfloat16)

    with torch.inference_mode():
        conditioning = model._cache_streaming_conditioning(
            torch.tensor([INFERENCE_TIMESTEP], device=device),
            prompt,
        )
        rope = RollingRoPE(
            model.config.attention_head_dim,
            args.token_h,
            args.token_w,
            device=device,
        )

    writer = PackWriter(bin_path)

    # Global constants & RoPE tables
    writer.add_tensor("rope.spatial_cos", rope.spatial_cos.squeeze(0).squeeze(0).squeeze(1), "f32")  # [HW, 128]
    writer.add_tensor("rope.spatial_sin", rope.spatial_sin.squeeze(0).squeeze(0).squeeze(1), "f32")
    writer.add_tensor("rope.temporal_cos", rope.temporal_cos, "f32")  # [22, 22]
    writer.add_tensor("rope.temporal_sin", rope.temporal_sin, "f32")

    # FlashDecoder latents_mean / latents_std
    writer.add_tensor("vae.latents_mean", torch.tensor(vae_cfg["latents_mean"], dtype=torch.float32), "f32")
    writer.add_tensor("vae.latents_std", torch.tensor(vae_cfg["latents_std"], dtype=torch.float32), "f32")

    # Final norm_out shift, scale
    shift_out, scale_out = (
        model.scale_shift_table.unsqueeze(0) + conditioning.temb.unsqueeze(2)
    ).chunk(2, dim=2)
    writer.add_tensor("dit.out_shift", shift_out.squeeze(), "f32")  # [3072]
    writer.add_tensor("dit.out_scale", scale_out.squeeze(), "f32")  # [3072]
    writer.add_tensor("dit.proj_out.weight", model.proj_out.weight.float(), "f32")
    writer.add_tensor("dit.proj_out.bias", model.proj_out.bias.float(), "f32")

    base_mode = "int8" if args.mode == "int8_ffn_fp8" else ("bf16" if args.mode == "bf16_ffn_fp8" else args.mode)
    ffn_mode = "fp8" if args.mode in ("int8_ffn_fp8", "bf16_ffn_fp8") else args.mode
    act_dtype = ("bf16" if base_mode in ("bf16", "fp8", "int8") else "f16") if args.act_dtype == "auto" else args.act_dtype
    # patch_embedding [3072, 48, 1, 2, 2] -> flatten as [3072, 192]
    pe_w = model.patch_embedding.weight.reshape(3072, -1)
    writer.add_tensor("dit.patch_embedding.weight", pe_w, act_dtype)
    writer.add_tensor("dit.patch_embedding.bias", model.patch_embedding.bias, "f32")

    # sr_proj [3072, 3072]
    writer.add_tensor("dit.sr_proj.weight", model.sr_proj.weight, act_dtype)
    writer.add_tensor("dit.sr_proj.bias", model.sr_proj.bias, "f32")

    # lq_proj
    # conv1.weight: [2048, 768, 4, 3, 3] -> permute to [2048, 4, 3, 3, 768] so im2col is coalesced!
    c1w = model.lq_proj.conv1.weight.permute(0, 2, 3, 4, 1).contiguous().reshape(2048, -1)
    writer.add_quant_linear("lq.conv1.weight", c1w, base_mode)
    writer.add_tensor("lq.conv1.bias", model.lq_proj.conv1.bias, "f32")
    writer.add_tensor("lq.norm1.weight", model.lq_proj.norm1.weight.reshape(-1), "f32")
    # conv2.weight: [3072, 2048, 4, 3, 3] -> permute to [3072, 4, 3, 3, 2048]
    c2w = model.lq_proj.conv2.weight.permute(0, 2, 3, 4, 1).contiguous().reshape(3072, -1)
    writer.add_quant_linear("lq.conv2.weight", c2w, base_mode)
    writer.add_tensor("lq.conv2.bias", model.lq_proj.conv2.bias, "f32")
    writer.add_tensor("lq.norm2.weight", model.lq_proj.norm2.weight.reshape(-1), "f32")
    writer.add_quant_linear("lq.out_proj.weight", model.lq_proj.out_proj.weight, base_mode)
    writer.add_tensor("lq.out_proj.bias", model.lq_proj.out_proj.bias, "f32")

    # 30 DiT blocks
    for i, block in enumerate(model.blocks):
        pfx = f"b{i}"
        mod = (block.scale_shift_table.unsqueeze(0) + conditioning.timestep_proj.float()).squeeze()
        writer.add_tensor(f"{pfx}.mod", mod, "f32")  # [6, 3072]

        with torch.inference_mode():
            ck, cv = block.attn2.precompute_cross_attention_kv(conditioning.encoder_hidden_states)
        writer.add_tensor(f"{pfx}.cross_k", ck.squeeze(0), act_dtype)  # [512, 24, 128]
        writer.add_tensor(f"{pfx}.cross_v", cv.squeeze(0), act_dtype)  # [512, 24, 128]

        # attn1: fuse QKV weight into [9216, 3072] and bias into [9216]
        a1 = block.attn1
        qkv_w = torch.cat([a1.to_q.weight, a1.to_k.weight, a1.to_v.weight], dim=0)
        qkv_b = torch.cat([a1.to_q.bias, a1.to_k.bias, a1.to_v.bias], dim=0)
        writer.add_quant_linear(f"{pfx}.a1.qkv_w", qkv_w, base_mode)
        writer.add_tensor(f"{pfx}.a1.qkv_b", qkv_b, "f32")
        writer.add_tensor(f"{pfx}.a1.norm_q", a1.norm_q.weight, "f32")
        writer.add_tensor(f"{pfx}.a1.norm_k", a1.norm_k.weight, "f32")
        writer.add_quant_linear(f"{pfx}.a1.o_w", a1.to_out[0].weight, base_mode)
        writer.add_tensor(f"{pfx}.a1.o_b", a1.to_out[0].bias, "f32")

        # norm2
        writer.add_tensor(f"{pfx}.norm2.w", block.norm2.weight, "f32")
        writer.add_tensor(f"{pfx}.norm2.b", block.norm2.bias, "f32")

        # attn2 (only q and out needed!)
        a2 = block.attn2
        writer.add_quant_linear(f"{pfx}.a2.q_w", a2.to_q.weight, base_mode)
        writer.add_tensor(f"{pfx}.a2.q_b", a2.to_q.bias, "f32")
        writer.add_tensor(f"{pfx}.a2.norm_q", a2.norm_q.weight, "f32")
        writer.add_quant_linear(f"{pfx}.a2.o_w", a2.to_out[0].weight, base_mode)
        writer.add_tensor(f"{pfx}.a2.o_b", a2.to_out[0].bias, "f32")

        # ffn
        writer.add_quant_linear(f"{pfx}.ffn.w1", block.ffn.net[0].proj.weight, ffn_mode)
        writer.add_tensor(f"{pfx}.ffn.b1", block.ffn.net[0].proj.bias, "f32")
        writer.add_quant_linear(f"{pfx}.ffn.w2", block.ffn.net[2].weight, ffn_mode)
        writer.add_tensor(f"{pfx}.ffn.b2", block.ffn.net[2].bias, "f32")
        if (i + 1) % 10 == 0:
            print(f"[pack] packed DiT block {i+1}/30 ({writer.offset / 1e9:.2f} GB)")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # FlashDecoder weights (keep BF16 or FP16; RMSNorm weights FP32)
    print("[pack] packing FlashDecoder ...")
    fd_dtype = act_dtype
    with safe_open(str(ckpt_dir / "flashdecoder.safetensors"), framework="pt", device="cpu") as f:
        for k in sorted(f.keys()):
            t = f.get_tensor(k)
            is_norm = ("norm" in k) or ("bias" in k)
            dt = "f32" if is_norm else fd_dtype
            writer.add_tensor(f"fd.{k}", t, dt)

    total_bytes = writer.close()
    print(f"[pack] wrote {bin_path} ({total_bytes / 1e9:.3f} GB) in {time.perf_counter() - t0:.1f} s")

    # Compute exact KV capacities per layer
    router = model_cfg["static_kv_router"]
    caps = []
    for a in router["layer_actions"]:
        recent, use_anchor = ACTIONS[a]
        caps.append(recent + (router["anchor"]["capacity_latents"] if use_anchor else 0))

    manifest = {
        "mode": args.mode,
        "bin_file": bin_path.name,
        "total_bytes": total_bytes,
        "bin_sha256": sha256_file(bin_path),
        "token_h": args.token_h,
        "token_w": args.token_w,
        "num_layers": model_cfg["num_layers"],
        "kv_router": router,
        "kv_caps": caps,
        "flash_cfg": flash_cfg,
        "entries": writer.entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[pack] wrote {manifest_path} ({len(writer.entries)} tensors)")


if __name__ == "__main__":
    main()
