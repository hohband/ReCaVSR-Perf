"""Pack the ReCaVSR B1 inference constants into a flat binary for the native executors.

Everything the native CUDA / Vulkan executors need at runtime is produced here:
* DiT weights (BF16, original checkpoint values, re-laid out for the GEMM K order),
* pre-computed conditioning (per-layer modulation, cross-attention K/V, norm_out shift/scale)
  that the PyTorch `TransformerSession` pre-computes once per video,
* RoPE tables (PyTorch float32 tables, stored verbatim),
* FlashDecoder-S weights cast to BF16 exactly like `torch.autocast` does at run time
  (norm weights stay FP32),
* the seed=42 noise tensors taken from the frozen reference dump (hash verified).

Original checkpoint files are only read, never written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from safetensors.torch import load_file

from recavsr_infer.models.flashdecoder.flashdecoder_wan22 import FlashDecoder
from recavsr_infer.runtime.decoder import load_decoder
from recavsr_infer.runtime.rope import RollingRoPE
from recavsr_infer.weights import load_model

BF16 = torch.bfloat16


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(64 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Packer:
    def __init__(self, blob_path: Path):
        self.blob = open(blob_path, "wb")
        self.offset = 0
        self.entries = []

    def add(self, name: str, tensor: torch.Tensor) -> None:
        t = tensor.detach().to("cpu").contiguous()
        dtype_map = {
            torch.bfloat16: "bf16",
            torch.float16: "f16",
            torch.float32: "f32",
            torch.float64: "f64",
            torch.int32: "i32",
            torch.uint8: "u8",
        }
        dtype = dtype_map[t.dtype]
        raw = t.view(torch.uint8) if t.dtype == torch.bfloat16 else t
        data = raw.numpy().tobytes()
        pad = (-self.offset) % 256
        if pad:
            self.blob.write(b"\0" * pad)
            self.offset += pad
        self.entries.append((name, dtype, tuple(t.shape), self.offset, len(data)))
        self.blob.write(data)
        self.offset += len(data)

    def close(self, manifest_path: Path, meta: dict) -> None:
        self.blob.close()
        with open(manifest_path, "w", encoding="utf-8") as f:
            f.write("RECAVSR_PKG 1\n")
            for key, value in meta.items():
                f.write(f"meta {key} {value}\n")
            for name, dtype, shape, offset, size in self.entries:
                f.write(
                    f"T {name} {dtype} {' '.join(str(int(s)) for s in shape)} {offset} {size}\n"
                )
            f.write("END\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "benchmarks/reference/B1")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--width", type=int, default=1280)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    blob_path = args.out_dir / "recavsr_b1.blob"
    manifest_path = args.out_dir / "recavsr_b1.manifest"
    if blob_path.exists() or manifest_path.exists():
        raise SystemExit(f"Refusing to overwrite existing package in {args.out_dir}")
    device = torch.device("cuda:0")
    report = {"inputs": {}, "entries": 0}
    for name in ("transformer.safetensors", "flashdecoder.safetensors", "prompt.safetensors"):
        p = args.model_dir / name
        report["inputs"][name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    t0 = time.perf_counter()
    packer = Packer(blob_path)
    with torch.inference_mode():
        model = load_model(args.model_dir, device=device)
        packer.add("patch_embedding.weight", model.patch_embedding.weight.reshape(3072, 192))
        packer.add("patch_embedding.bias", model.patch_embedding.bias)
        packer.add("sr_proj.weight", model.sr_proj.weight)
        packer.add("sr_proj.bias", model.sr_proj.bias)
        # LQ projection: conv weights re-ordered to K = (tap, in_channel), in_channel innermost.
        for conv_name in ("conv1", "conv2"):
            conv = getattr(model.lq_proj, conv_name)
            w = conv.weight  # [out, in, kt, kh, kw]
            out_c, in_c = w.shape[0], w.shape[1]
            w = w.permute(0, 2, 3, 4, 1).reshape(out_c, -1, in_c).reshape(out_c, -1)
            packer.add(f"lq_proj.{conv_name}.weight", w)
            packer.add(f"lq_proj.{conv_name}.bias", conv.bias)
        packer.add("lq_proj.norm1.weight", model.lq_proj.norm1.weight.reshape(-1))
        packer.add("lq_proj.norm2.weight", model.lq_proj.norm2.weight.reshape(-1))
        packer.add("lq_proj.out_proj.weight", model.lq_proj.out_proj.weight)
        packer.add("lq_proj.out_proj.bias", model.lq_proj.out_proj.bias)

        prompt = load_file(args.model_dir / "prompt.safetensors")["positive"]
        rope = RollingRoPE(128, args.height // 32, args.width // 32, device=device)
        conditioning = model._cache_streaming_conditioning(
            torch.tensor([1000.0], device=device), prompt.to(device=device, dtype=BF16)
        )
        shift, scale = (
            model.scale_shift_table.unsqueeze(0) + conditioning.temb.unsqueeze(2)
        ).chunk(2, 2)
        shift, scale = shift.reshape(-1), scale.reshape(-1)
        packer.add("norm_out.shift", shift)
        packer.add("norm_out.one_plus_scale", 1 + scale)
        del shift, scale
        # Per-block modulation and pre-computed cross-attention K/V (as PreparedBlock does).
        for i, block in enumerate(model.blocks):
            modulation = block.scale_shift_table.unsqueeze(0) + conditioning.timestep_proj.float()
            packer.add(f"blocks.{i}.modulation", modulation.reshape(6, 3072))
            cross_k, cross_v = block.attn2.precompute_cross_attention_kv(
                conditioning.encoder_hidden_states
            )
            packer.add(f"blocks.{i}.cross_k", cross_k.reshape(512, 24, 128))
            packer.add(f"blocks.{i}.cross_v", cross_v.reshape(512, 24, 128))
            a1, a2 = block.attn1, block.attn2
            if getattr(a1, "fused_projections", False):
                wqkv, bqkv = a1.to_qkv.weight, a1.to_qkv.bias
            else:  # baseline uses separate q/k/v projections; concatenation is numerically identical per column
                wqkv = torch.cat([a1.to_q.weight, a1.to_k.weight, a1.to_v.weight], 0)
                bqkv = torch.cat([a1.to_q.bias, a1.to_k.bias, a1.to_v.bias], 0)
            packer.add(f"blocks.{i}.attn1.to_qkv.weight", wqkv)
            packer.add(f"blocks.{i}.attn1.to_qkv.bias", bqkv)
            packer.add(f"blocks.{i}.attn1.norm_q.weight", a1.norm_q.weight)
            packer.add(f"blocks.{i}.attn1.norm_k.weight", a1.norm_k.weight)
            packer.add(f"blocks.{i}.attn1.to_out.weight", a1.to_out[0].weight)
            packer.add(f"blocks.{i}.attn1.to_out.bias", a1.to_out[0].bias)
            packer.add(f"blocks.{i}.norm2.weight", block.norm2.weight)
            packer.add(f"blocks.{i}.norm2.bias", block.norm2.bias)
            packer.add(f"blocks.{i}.attn2.to_q.weight", a2.to_q.weight)
            packer.add(f"blocks.{i}.attn2.to_q.bias", a2.to_q.bias)
            packer.add(f"blocks.{i}.attn2.norm_q.weight", a2.norm_q.weight)
            packer.add(f"blocks.{i}.attn2.to_out.weight", a2.to_out[0].weight)
            packer.add(f"blocks.{i}.attn2.to_out.bias", a2.to_out[0].bias)
            packer.add(f"blocks.{i}.ffn.net0.weight", block.ffn.net[0].proj.weight)
            packer.add(f"blocks.{i}.ffn.net0.bias", block.ffn.net[0].proj.bias)
            packer.add(f"blocks.{i}.ffn.net2.weight", block.ffn.net[2].weight)
            packer.add(f"blocks.{i}.ffn.net2.bias", block.ffn.net[2].bias)
            print(f"[pack] block {i}", flush=True)
        packer.add("norm_out.eps", torch.tensor([1e-6], dtype=torch.float32))
        packer.add("proj_out.weight", model.proj_out.weight)
        packer.add("proj_out.bias", model.proj_out.bias)
        # RoPE tables as used by PreparedBlock (float32 pair tables).
        pair_cos = rope.spatial_cos.reshape(1200, 128)[:, 0::2].contiguous()
        pair_sin = rope.spatial_sin.reshape(1200, 128)[:, 0::2].contiguous()
        packer.add("rope.spatial_pair_cos", pair_cos)
        packer.add("rope.spatial_pair_sin", pair_sin)
        packer.add("rope.temporal_cos", rope.temporal_cos)
        packer.add("rope.temporal_sin", rope.temporal_sin)
        actions = model._static_kv_router.layer_actions
        meta_router = {
            "actions": list(actions),
            "initial": model._static_kv_router.anchor_initial_index,
            "stride": model._static_kv_router.anchor_stride_latents,
            "anchors": model._static_kv_router.anchor_capacity_latents,
        }
        del model, conditioning
        torch.cuda.empty_cache()

        # FlashDecoder: FP32 master -> BF16 for autocast linears; norms stay FP32.
        vae = load_decoder(
            args.model_dir,
            device=device,
            channels_last=False,
            decoder="flashdecoder",
            checkpoint_path=args.model_dir / "flashdecoder.safetensors",
        )
        assert isinstance(vae, FlashDecoder)

        def lin(prefix: str, module) -> None:
            packer.add(f"fd.{prefix}.weight", module.weight.to(BF16))
            if module.bias is not None:
                packer.add(f"fd.{prefix}.bias", module.bias.to(BF16))

        lin("latent_projection", vae.latent_projection)
        lin("lr_stem", vae.lr_stem)
        lin("lr_early_projection", vae.lr_early_projection)
        lin("lr_late_projection", vae.lr_late_projection)
        lin("temporal_projection", vae.temporal_projection)
        lin("spatial_projection.0", vae.spatial_projection[0])
        lin("spatial_projection.2", vae.spatial_projection[2])
        for stack_name, stack in (("backbone", vae.backbone), ("refinement", vae.temporal_refinement)):
            for i, blk in enumerate(stack.blocks):
                p = f"{stack_name}.{i}"
                att = blk.attention
                # fused QKV (query, key, value) as the executor runs one GEMM
                wq, bq = att.query.weight, att.query.bias
                wk, bk = att.key.weight, att.key.bias
                wv, bv = att.value.weight, att.value.bias
                packer.add(f"fd.{p}.qkv.weight", torch.cat([wq, wk, wv], 0).to(BF16))
                packer.add(f"fd.{p}.qkv.bias", torch.cat([bq, bk, bv], 0).to(BF16))
                packer.add(f"fd.{p}.key_norm.weight", att.key_norm.weight)
                packer.add(f"fd.{p}.value_norm.weight", att.value_norm.weight)
                lin(f"{p}.output", att.output)
                packer.add(f"fd.{p}.attention_norm.weight", blk.attention_norm.weight)
                packer.add(f"fd.{p}.feed_forward_norm.weight", blk.feed_forward_norm.weight)
                ff = blk.feed_forward
                packer.add(f"fd.{p}.gate_up.weight", torch.cat([ff.gate.weight, ff.up.weight], 0).to(BF16))
                packer.add(f"fd.{p}.gate_up.bias", torch.cat([ff.gate.bias, ff.up.bias], 0).to(BF16))
                lin(f"{p}.down", ff.down)
            # RoPE tables (temporal positions 0..7, height, width)
            r = stack.rope
            tpos = torch.arange(8, device=device)
            hpos = torch.arange(args.height // 16, device=device)
            wpos = torch.arange(args.width // 16, device=device)
            def axis_table(positions, inv_freq):
                angles = positions.float().unsqueeze(-1) * inv_freq
                return angles.cos().repeat_interleave(2, dim=-1), angles.sin().repeat_interleave(2, dim=-1)
            ct, st = axis_table(tpos, r.temporal_inv_freq)
            ch, sh = axis_table(hpos, r.height_inv_freq)
            cw, sw = axis_table(wpos, r.width_inv_freq)
            packer.add(f"fd.{stack_name}.rope.cos_t", ct)
            packer.add(f"fd.{stack_name}.rope.sin_t", st)
            packer.add(f"fd.{stack_name}.rope.cos_h", ch)
            packer.add(f"fd.{stack_name}.rope.sin_h", sh)
            packer.add(f"fd.{stack_name}.rope.cos_w", cw)
            packer.add(f"fd.{stack_name}.rope.sin_w", sw)
        cfg = vae.vae_config
        packer.add("fd.latents_mean", torch.tensor(cfg["latents_mean"], dtype=BF16))
        packer.add("fd.latents_std", torch.tensor(cfg["latents_std"], dtype=BF16))
        packer.add("fd.eps", torch.tensor([1e-5], dtype=torch.float32))
        del vae
        torch.cuda.empty_cache()

        # Noise from the frozen reference (bit-identical to torch.randn(seed=42) on CUDA).
        ref_report = json.loads((args.reference_dir / "report.json").read_text())
        noise_meta = {n["step"]: n for n in ref_report["noise"]}
        for step in range(6):
            arr = np.load(args.reference_dir / "noise" / f"noise_{step:02d}.npy")
            digest = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
            if digest != noise_meta[step]["sha256"]:
                raise SystemExit(f"noise dump {step} hash mismatch: {digest}")
            packer.add(f"noise.{step}", torch.from_numpy(arr))
        meta = {
            "height": args.height,
            "width": args.width,
            "token_h": args.height // 32,
            "token_w": args.width // 32,
            "layers": 30,
            "heads": 24,
            "head_dim": 128,
            "kv_router_actions": ",".join(meta_router["actions"]),
            "kv_anchor_initial": meta_router["initial"],
            "kv_anchor_stride": meta_router["stride"],
            "kv_anchor_capacity": meta_router["anchors"],
        }
        packer.close(manifest_path, meta)
    report["entries"] = len(packer.entries)
    report["blob_bytes"] = blob_path.stat().st_size
    report["blob_sha256"] = sha256_file(blob_path)
    report["manifest_sha256"] = sha256_file(manifest_path)
    report["pack_seconds"] = time.perf_counter() - t0
    report["entry_bytes"] = {
        name: size for name, _, _, _, size in packer.entries
    }
    (args.out_dir / "pack_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "entry_bytes"}, indent=1))


if __name__ == "__main__":
    main()
