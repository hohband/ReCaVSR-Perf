"""Offline, deterministic weight/preconditioning packer for the native executors.

This script is a build tool only. The native executables never import Python, PyTorch,
ONNX Runtime, TensorRT, cuBLAS, or cuDNN. Original checkpoint files are read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "benchmarks" / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))

from recavsr_infer.runtime.decoder import load_decoder
from recavsr_infer.runtime.transformer import TransformerSession
from recavsr_infer.video import block_schedule, prepare_block, read_video, scaled_size
from recavsr_infer.weights import load_model
from common import CASES, sha256_file


def align(x: int, n: int = 256) -> int:
    return (x + n - 1) // n * n


class PackWriter:
    def __init__(self, path: Path):
        self.f = open(path, "wb", buffering=16 * 1024 * 1024)
        self.offset = 0
        self.entries: list[dict] = []

    def close(self):
        self.f.flush()
        self.f.close()

    def add(self, name: str, tensor: torch.Tensor, dtype: str | None = None) -> None:
        t = tensor.detach()
        if dtype == "f32" or dtype is None and t.dtype == torch.float32:
            arr_t = t.to(device="cpu", dtype=torch.float32).contiguous()
            raw = arr_t.numpy().tobytes(order="C")
            kind = "f32"
            byte_dtype = "float32"
        elif dtype == "bf16" or dtype is None and t.dtype == torch.bfloat16:
            arr_t = t.to(device="cpu", dtype=torch.bfloat16).contiguous()
            raw = arr_t.view(torch.uint16).numpy().tobytes(order="C")
            kind = "bf16"
            byte_dtype = "bfloat16"
        else:
            raise ValueError(f"unsupported dtype {dtype} for {name} {t.dtype}")
        aligned = align(self.offset)
        if aligned != self.offset:
            self.f.write(b"\0" * (aligned - self.offset))
            self.offset = aligned
        assert len(raw) == t.numel() * (4 if kind == "f32" else 2)
        self.f.write(raw)
        self.entries.append({
            "name": name,
            "offset": self.offset,
            "bytes": len(raw),
            "dtype": byte_dtype,
            "shape": list(t.shape),
        })
        self.offset += len(raw)
        if len(self.entries) % 100 == 0:
            print(f"[pack] {len(self.entries)} tensors, {self.offset / 2**30:.2f} GiB", flush=True)


def linear_bf16_bias_f32(b: torch.Tensor | None) -> torch.Tensor | None:
    return None if b is None else b.to(torch.bfloat16).float()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=["B0", "B1", "B2"], default="B1")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "native_cuda/pack")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--reference-dir", type=Path, default=ROOT / "benchmarks/reference/B1")
    ap.add_argument("--skip-input", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    device = torch.device("cuda:0")
    torch.set_num_threads(min(8, os.cpu_count() or 1))

    spec = CASES[args.case]
    frames, rate = read_video(spec["input"], limit=spec["frames"])
    height, width = scaled_size(*frames.shape[1:3], 4.0)
    assert height == 960 and width == 1280, "Initial native pack targets B1 960x1280"
    padded_h, padded_w = height + (-height) % 32, width + (-width) % 32

    # Prepare exact LQ video and frozen noise outside timed native model loop.
    if not args.skip_input:
        lq_full = np.empty((3, len(frames), padded_h, padded_w), dtype=np.float32)
        lq_blocks = []
        for bi, (start, valid, block) in enumerate(block_schedule(len(frames))):
            lq = prepare_block(frames, start, valid, block, device="cpu", scale=4.0)
            lq_full[:, start:start + valid] = lq[0, :, :valid].numpy()
            lq_blocks.append({
                "index": bi, "start": start, "valid": valid, "padded": block,
                "latent_frames": 6 if bi == 0 else 2,
                "lq_fp32_sha256": hashlib.sha256(lq.numpy().tobytes()).hexdigest(),
            })
        lq_bf16 = torch.from_numpy(lq_full).to(torch.bfloat16)
        lq_raw = lq_bf16.contiguous().view(torch.uint16).numpy().tobytes()
        (args.out_dir / "lq_video_bf16.bin").write_bytes(lq_raw)

        noises = []
        noise_meta = []
        for bi in range(len(lq_blocks)):
            p = args.reference_dir / "noise" / f"noise_{bi:02d}.npy"
            arr = np.load(p) if p.exists() else None
            if arr is None:
                raise FileNotFoundError(p)
            noises.append(arr)
            noise_meta.append({"shape": list(arr.shape), "sha256": hashlib.sha256(arr.tobytes()).hexdigest()})
        noise_bytes = b"".join(np.ascontiguousarray(n, dtype=np.float32).tobytes() for n in noises)
        (args.out_dir / "noise_fp32.bin").write_bytes(noise_bytes)
        input_manifest = {
            "case": args.case,
            "input": str(spec["input"].relative_to(ROOT)),
            "input_sha256": sha256_file(spec["input"]),
            "seed": 42,
            "window": [22, 40],
            "scale": 4.0,
            "height": height, "width": width,
            "token_h": height // 32, "token_w": width // 32,
            "latent_h": height // 16, "latent_w": width // 16,
            "frames": len(frames),
            "lq_video_bf16": {
                "file": "lq_video_bf16.bin",
                "shape": list(lq_bf16.shape),
                "bytes": len(lq_raw),
                "sha256": hashlib.sha256(lq_raw).hexdigest(),
            },
            "noise_fp32": {
                "file": "noise_fp32.bin", "bytes": len(noise_bytes),
                "sha256": hashlib.sha256(noise_bytes).hexdigest(),
                "steps": noise_meta,
            },
            "blocks": lq_blocks,
        }
        (args.out_dir / "input_manifest.json").write_text(json.dumps(input_manifest, indent=2), encoding="utf-8")
        del lq_bf16

    print("[pack] loading BF16 DiT on GPU for exact streaming constants...", flush=True)
    t0 = time.perf_counter()
    model = load_model(args.model_dir, device=device)
    prompt = __import__("safetensors.torch", fromlist=["load_file"]).load_file(
        args.model_dir / "prompt.safetensors"
    )["positive"]
    session = TransformerSession(
        model, prompt, padded_h, padded_w, seed=42, window=(22, 40), compile_blocks=False
    )
    torch.cuda.synchronize(device)
    print(f"[pack] DiT + conditioning ready in {time.perf_counter() - t0:.2f}s", flush=True)
    print("[pack] norm dtypes:", model.blocks[0].norm2.weight.dtype, model.blocks[0].attn1.norm_q.weight.dtype)

    pack_path = args.out_dir / "dit_bf16.pack"
    pack_tmp = args.out_dir / "dit_bf16.pack.tmp"
    pw = PackWriter(pack_tmp)
    st = model.state_dict()

    def b(p: str) -> torch.Tensor:
        return st[p]

    # Patch/LQ/SR/output front and back end.
    pw.add("patch.w", b("patch_embedding.weight").permute(0, 2, 3, 4, 1).reshape(3072, 192).contiguous())
    pw.add("patch.b", b("patch_embedding.bias"), "f32")
    pw.add("sr.w", b("sr_proj.weight"), "bf16")
    pw.add("sr.b", b("sr_proj.bias"), "f32")
    pw.add("lq1.w", b("lq_proj.conv1.weight").permute(0, 2, 3, 4, 1).reshape(2048, 4 * 3 * 3 * 768).contiguous())
    pw.add("lq1.b", b("lq_proj.conv1.bias"), "f32")
    pw.add("lq1.norm", b("lq_proj.norm1.weight"), "f32")
    pw.add("lq2.w", b("lq_proj.conv2.weight").permute(0, 2, 3, 4, 1).reshape(3072, 4 * 3 * 3 * 2048).contiguous())
    pw.add("lq2.b", b("lq_proj.conv2.bias"), "f32")
    pw.add("lq2.norm", b("lq_proj.norm2.weight"), "f32")
    pw.add("lqout.w", b("lq_proj.out_proj.weight"), "bf16")
    pw.add("lqout.b", b("lq_proj.out_proj.bias"), "f32")
    pw.add("projout.w", b("proj_out.weight"), "bf16")
    pw.add("projout.b", b("proj_out.bias"), "f32")
    pw.add("spatial.cos", session.rope.spatial_cos[0, 0, :, 0, 0::2].contiguous(), "f32")
    pw.add("spatial.sin", session.rope.spatial_sin[0, 0, :, 0, 0::2].contiguous(), "f32")
    pw.add("temporal.cos", session.rope.temporal_cos.contiguous(), "f32")
    pw.add("temporal.sin", session.rope.temporal_sin.contiguous(), "f32")
    fs = (model.scale_shift_table.unsqueeze(0) + session.conditioning.temb.unsqueeze(2))
    sh, sc = fs.chunk(2, dim=2)
    assert sh.numel() == 3072 and sc.numel() == 3072, (sh.shape, sc.shape)
    pw.add("out.shift", sh.reshape(3072), "f32")
    pw.add("out.scale", sc.reshape(3072), "f32")

    caps = []
    for i, core in enumerate(session.cores):
        block = model.blocks[i]
        p = f"blocks.{i}."
        qkv_w = torch.cat([b(p + "attn1.to_q.weight"), b(p + "attn1.to_k.weight"), b(p + "attn1.to_v.weight")], dim=0)
        qkv_b = torch.cat([b(p + "attn1.to_q.bias"), b(p + "attn1.to_k.bias"), b(p + "attn1.to_v.bias")], dim=0)
        pw.add(f"b{i}.qkv.w", qkv_w)
        pw.add(f"b{i}.qkv.b", linear_bf16_bias_f32(qkv_b))
        pw.add(f"b{i}.nq", b(p + "attn1.norm_q.weight"), "f32")
        pw.add(f"b{i}.nk", b(p + "attn1.norm_k.weight"), "f32")
        pw.add(f"b{i}.cnq", b(p + "attn2.norm_q.weight"), "f32")
        pw.add(f"b{i}.selfout.w", b(p + "attn1.to_out.0.weight"))
        pw.add(f"b{i}.selfout.b", linear_bf16_bias_f32(b(p + "attn1.to_out.0.bias")))
        pw.add(f"b{i}.cq.w", b(p + "attn2.to_q.weight"))
        pw.add(f"b{i}.cq.b", linear_bf16_bias_f32(b(p + "attn2.to_q.bias")))
        pw.add(f"b{i}.crossout.w", b(p + "attn2.to_out.0.weight"))
        pw.add(f"b{i}.crossout.b", linear_bf16_bias_f32(b(p + "attn2.to_out.0.bias")))
        pw.add(f"b{i}.ln2w", b(p + "norm2.weight"), "f32")
        pw.add(f"b{i}.ln2b", b(p + "norm2.bias"), "f32")
        pw.add(f"b{i}.ff1.w", b(p + "ffn.net.0.proj.weight"))
        pw.add(f"b{i}.ff1.b", linear_bf16_bias_f32(b(p + "ffn.net.0.proj.bias")))
        pw.add(f"b{i}.ff2.w", b(p + "ffn.net.2.weight"))
        pw.add(f"b{i}.ff2.b", linear_bf16_bias_f32(b(p + "ffn.net.2.bias")))
        pw.add(f"b{i}.crossk", core.cross_k.reshape(512, 3072).contiguous(), "bf16")
        pw.add(f"b{i}.crossv", core.cross_v.reshape(512, 3072).contiguous(), "bf16")
        mod_rows = []
        for part in core.modulation.chunk(6, dim=2):
            r = part.reshape(-1)
            assert r.numel() == 3072, part.shape
            mod_rows.append(r)
        pw.add(f"b{i}.mod", torch.stack(mod_rows, dim=0).contiguous(), "f32")
        caps.append({
            "action": session.caches[i].action,
            "capacity": session.caches[i].capacity,
        })

    # FlashDecoder weights: Linear masters are autocast to BF16; norm weights stay FP32.
    vae = load_decoder(
        args.model_dir, device=device, channels_last=False, decoder="flashdecoder",
        checkpoint_path=args.model_dir / "flashdecoder.safetensors",
    )
    fst = vae.state_dict()

    def fl(name: str, k: str, bias: bool = True) -> None:
        w = fst[name + ".weight"].to(torch.bfloat16)
        pw.add(k + ".w", w)
        if bias and (name + ".bias") in fst:
            pw.add(k + ".b", fst[name + ".bias"].to(torch.bfloat16).float(), "f32")

    fl("latent_projection", "fd.latent_proj")
    for prefix, count, out_prefix in (("backbone", 12, "fdb"), ("temporal_refinement", 2, "fdr")):
        for i in range(count):
            src = f"{prefix}.blocks.{i}"
            dst = f"{out_prefix}.{i}"
            pw.add(dst + ".anorm", fst[src + ".attention_norm.weight"], "f32")
            qw = fst[src + ".attention.query.weight"].to(torch.bfloat16)
            kw = fst[src + ".attention.key.weight"].to(torch.bfloat16)
            vw = fst[src + ".attention.value.weight"].to(torch.bfloat16)
            qb = fst[src + ".attention.query.bias"].to(torch.bfloat16)
            kb = fst[src + ".attention.key.bias"].to(torch.bfloat16)
            vb = fst[src + ".attention.value.bias"].to(torch.bfloat16)
            pw.add(dst + ".qkv.w", torch.cat([qw, kw, vw], dim=0))
            pw.add(dst + ".qkv.b", torch.cat([qb, kb, vb], dim=0).float(), "f32")
            pw.add(dst + ".kn", fst[src + ".attention.key_norm.weight"], "f32")
            pw.add(dst + ".vn", fst[src + ".attention.value_norm.weight"], "f32")
            fl(src + ".attention.output", dst + ".ao")
            pw.add(dst + ".fnorm", fst[src + ".feed_forward_norm.weight"], "f32")
            gw = fst[src + ".feed_forward.gate.weight"].to(torch.bfloat16)
            uw = fst[src + ".feed_forward.up.weight"].to(torch.bfloat16)
            gb = fst[src + ".feed_forward.gate.bias"].to(torch.bfloat16)
            ub = fst[src + ".feed_forward.up.bias"].to(torch.bfloat16)
            pw.add(dst + ".gu.w", torch.cat([gw, uw], dim=0))
            pw.add(dst + ".gu.b", torch.cat([gb, ub], dim=0).float(), "f32")
            fl(src + ".feed_forward.down", dst + ".down")
    fl("temporal_projection", "fd.tp")
    fl("spatial_projection.0", "fd.sp0")
    fl("spatial_projection.2", "fd.sp2")
    fl("lr_stem", "fd.lr_stem")
    fl("lr_early_projection", "fd.lr_early", bias=False)
    fl("lr_late_projection", "fd.lr_late", bias=False)
    mean_t = torch.tensor(vae.vae_config["latents_mean"], dtype=torch.bfloat16)
    std_t = torch.tensor(vae.vae_config["latents_std"], dtype=torch.bfloat16)
    pw.add("fd.mean", mean_t, "f32")
    pw.add("fd.std", std_t, "f32")

    # Exact 3D RoPE tables from the model's own nonpersistent _RotaryEmbedding3D.
    rope_mod = vae.backbone.rope
    tt, hh, ww = vae.backbone._token_positions(start_frame=0, num_frames=8, height=60, width=80, device=device)
    rc, rs = rope_mod.frequencies(tt, hh, ww, dtype=torch.float32)
    pw.add("fd.rope.cos", rc.reshape(8, 60 * 80, 64).contiguous(), "f32")
    pw.add("fd.rope.sin", rs.reshape(8, 60 * 80, 64).contiguous(), "f32")

    pw.close()
    os.replace(pack_tmp, pack_path)
    entries_sorted = sorted(pw.entries, key=lambda e: e["offset"])
    total_bytes = align(pw.offset)
    manifest_txt = args.out_dir / "pack_manifest.txt"
    with open(manifest_txt, "w", encoding="utf-8") as f:
        f.write(f"RCVPACK1 {len(entries_sorted)} {total_bytes}\n")
        for e in entries_sorted:
            f.write(f"{e['name']} {e['offset']} {e['bytes']} {e['dtype']}\n")
    info = {
        "format": "RCVPACK1",
        "case": args.case,
        "geometry": {"height": height, "width": width, "th": 30, "tw": 40, "lh": 60, "lw": 80},
        "pack_file": pack_path.name,
        "pack_bytes": total_bytes,
        "pack_entries": len(entries_sorted),
        "layer_cache": caps,
        "entries": entries_sorted,
        "export_seconds": time.perf_counter() - t_start,
        "source_weights_sha256": {
            name: sha256_file(args.model_dir / name)
            for name in ("transformer.safetensors", "flashdecoder.safetensors", "prompt.safetensors")
        },
    }
    (args.out_dir / "pack_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[pack] done: {total_bytes / 2**30:.3f} GiB in {info['export_seconds']:.1f}s -> {pack_path}", flush=True)


if __name__ == "__main__":
    main()
