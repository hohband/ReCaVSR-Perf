"""Create ReCaVSR native-runtime weights and input-independent fixed conditions.

The source checkpoints are opened read-only.  Linear/convolution tensors are
stored in their original [N,K] order (BF16), normalization parameters in FP32.
QKV and decoder gate/up projections are fused without arithmetic.  Fixed prompt
and timestep conditioning is computed by the unmodified baseline model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class Writer:
    def __init__(self, directory: Path, stem: str):
        directory.mkdir(parents=True, exist_ok=True)
        self.data_path = directory / f"{stem}.bin"
        self.manifest_path = directory / f"{stem}.txt"
        for p in (self.data_path, self.manifest_path):
            if p.exists() or p.is_symlink():
                raise FileExistsError(p)
        self.f = self.data_path.open("xb")
        self.rows = []
        self.offset = 0

    def add(self, name: str, value: torch.Tensor | np.ndarray, dtype: str):
        if isinstance(value, np.ndarray):
            a = np.ascontiguousarray(value)
            if dtype == "bf16":
                a = torch.from_numpy(a).bfloat16()
            else:
                a = torch.from_numpy(a.astype(np.float32, copy=False))
            value = a
        value = value.detach().cpu().contiguous()
        shape = list(value.shape)
        if dtype == "bf16":
            value = value.bfloat16()
            b = value.view(torch.uint16).numpy().tobytes()
        elif dtype == "f32":
            value = value.float()
            b = value.numpy().tobytes()
        else:
            raise ValueError(dtype)
        align = (-self.offset) % 256
        if align:
            self.f.write(b"\0" * align)
            self.offset += align
        self.f.write(b)
        self.rows.append((name, self.offset, len(b), dtype, shape))
        self.offset += len(b)

    def close(self):
        self.f.close()
        with self.manifest_path.open("x", encoding="utf-8", newline="\n") as f:
            f.write("RCVK1\n")
            for name, off, size, dtype, shape in self.rows:
                f.write(f"{name} {off} {size} {dtype} {' '.join(map(str, shape))}\n")
        h = hashlib.sha256()
        with self.data_path.open("rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                h.update(chunk)
        result = {
            "data": self.data_path.name,
            "manifest": self.manifest_path.name,
            "bytes": self.offset,
            "sha256": h.hexdigest(),
            "tensors": len(self.rows),
        }
        (self.data_path.parent / f"{self.data_path.stem}.sha256.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        print(json.dumps(result, indent=2), flush=True)


def add_tensor(w: Writer, f, key: str, name: str | None = None, dtype: str = "bf16"):
    w.add(name or key, f.get_tensor(key), dtype)


def pack_weights(model_dir: Path, out_dir: Path):
    w = Writer(out_dir, "weights")
    with safe_open(str(model_dir / "transformer.safetensors"), framework="pt", device="cpu") as f:
        front = [
            "patch_embedding.weight", "patch_embedding.bias",
            "lq_proj.conv1.weight", "lq_proj.conv1.bias", "lq_proj.norm1.weight",
            "lq_proj.conv2.weight", "lq_proj.conv2.bias", "lq_proj.norm2.weight",
            "lq_proj.out_proj.weight", "lq_proj.out_proj.bias",
            "sr_proj.weight", "sr_proj.bias", "proj_out.weight", "proj_out.bias",
            "scale_shift_table",
        ]
        for key in front:
            dt = "f32" if "norm" in key or key == "scale_shift_table" else "bf16"
            add_tensor(w, f, key, dtype=dt)
        for i in range(30):
            p = f"blocks.{i}."
            qkv_w = torch.cat([f.get_tensor(p + f"attn1.to_{x}.weight") for x in "qkv"])
            qkv_b = torch.cat([f.get_tensor(p + f"attn1.to_{x}.bias") for x in "qkv"])
            w.add(p + "attn1.qkv.weight", qkv_w, "bf16")
            w.add(p + "attn1.qkv.bias", qkv_b, "bf16")
            for key in [
                "attn1.norm_q.weight", "attn1.norm_k.weight",
                "attn1.to_out.0.weight", "attn1.to_out.0.bias",
                "attn2.to_q.weight", "attn2.to_q.bias", "attn2.norm_q.weight",
                "attn2.to_out.0.weight", "attn2.to_out.0.bias",
                "norm2.weight", "norm2.bias", "scale_shift_table",
                "ffn.net.0.proj.weight", "ffn.net.0.proj.bias",
                "ffn.net.2.weight", "ffn.net.2.bias",
            ]:
                dt = "f32" if "norm" in key or key == "scale_shift_table" else "bf16"
                add_tensor(w, f, p + key, dtype=dt)
    with safe_open(str(model_dir / "flashdecoder.safetensors"), framework="pt", device="cpu") as f:
        for key in [
            "latent_projection.weight", "latent_projection.bias", "lr_stem.weight", "lr_stem.bias",
            "lr_early_projection.weight", "lr_late_projection.weight",
            "temporal_projection.weight", "temporal_projection.bias",
            "spatial_projection.0.weight", "spatial_projection.0.bias",
            "spatial_projection.2.weight", "spatial_projection.2.bias",
        ]:
            add_tensor(w, f, key)
        for stack, depth in [("backbone", 12), ("temporal_refinement", 2)]:
            for i in range(depth):
                p = f"{stack}.blocks.{i}."
                qkv_w = torch.cat([f.get_tensor(p + f"attention.{x}.weight") for x in ("query", "key", "value")])
                qkv_b = torch.cat([f.get_tensor(p + f"attention.{x}.bias") for x in ("query", "key", "value")])
                gu_w = torch.cat([f.get_tensor(p + f"feed_forward.{x}.weight") for x in ("gate", "up")])
                gu_b = torch.cat([f.get_tensor(p + f"feed_forward.{x}.bias") for x in ("gate", "up")])
                w.add(p + "attention.qkv.weight", qkv_w, "bf16")
                w.add(p + "attention.qkv.bias", qkv_b, "bf16")
                w.add(p + "feed_forward.gate_up.weight", gu_w, "bf16")
                w.add(p + "feed_forward.gate_up.bias", gu_b, "bf16")
                for key in [
                    "attention_norm.weight", "attention.key_norm.weight", "attention.value_norm.weight",
                    "attention.output.weight", "attention.output.bias", "feed_forward_norm.weight",
                    "feed_forward.down.weight", "feed_forward.down.bias",
                ]:
                    add_tensor(w, f, p + key, dtype="f32" if "norm" in key else "bf16")
    w.close()


def pack_fixed(model_dir: Path, out_dir: Path, device_name: str = "cuda:0", noise_dir: Path | None = None):
    from recavsr_infer.runtime.transformer import TransformerSession
    from recavsr_infer.weights import load_model

    w = Writer(out_dir, "fixed")
    device = torch.device(device_name)
    model = load_model(model_dir, device=device)
    prompt = load_file(model_dir / "prompt.safetensors")["positive"]
    session = TransformerSession(model, prompt, 960, 1280, seed=42, window=(22, 40), compile_blocks=False)
    w.add("rope.spatial_cos", session.rope.spatial_cos, "f32")
    w.add("rope.spatial_sin", session.rope.spatial_sin, "f32")
    w.add("rope.temporal_cos", session.rope.temporal_cos, "f32")
    w.add("rope.temporal_sin", session.rope.temporal_sin, "f32")
    for i, core in enumerate(session.cores):
        w.add(f"blocks.{i}.modulation", core.modulation, "f32")
        w.add(f"blocks.{i}.cross_k", core.cross_k, "bf16")
        w.add(f"blocks.{i}.cross_v", core.cross_v, "bf16")
    shift, scale = (model.scale_shift_table.unsqueeze(0) + session.conditioning.temb.unsqueeze(2)).chunk(2, 2)
    w.add("out_shift", shift, "f32")
    w.add("out_scale", scale, "f32")
    vae = json.loads((model_dir / "vae_config.json").read_text())
    w.add("latent_mean", torch.tensor(vae["latents_mean"]), "f32")
    w.add("latent_std", torch.tensor(vae["latents_std"]), "f32")
    # Input-independent seed=42 noise, identical to TransformerSession.step().
    for step, frames in enumerate([6, 2, 2, 2, 2, 2]):
        if noise_dir is not None:
            # Reuse the seed=42 noise tensors frozen by benchmarks/scripts/freeze_reference.py.
            # They are bit-identical to the CUDA generator stream used by TransformerSession.step().
            arr = np.load(Path(noise_dir) / f"noise_{step:02d}.npy")
            if tuple(arr.shape) != (1, 48, frames, 60, 80):
                raise ValueError(f"noise_{step:02d} shape {arr.shape}")
            noise = torch.from_numpy(np.ascontiguousarray(arr))
        else:
            noise = torch.randn((1, 48, frames, 60, 80), generator=session.generator, device=device, dtype=torch.float32)
        w.add(f"noise.{step}", noise, "f32")
    # Decoder RoPE tables for its bounded relative two-block window.
    inv = []
    for dim in (16, 24, 24):
        inv.append(1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)))
    def decoder_rope(frames: int, name: str):
        pos = torch.arange(frames, dtype=torch.float32)
        ys = torch.arange(60, dtype=torch.float32)
        xs = torch.arange(80, dtype=torch.float32)
        vals = []
        for p, freq in zip((pos, ys, xs), inv):
            vals.append(torch.outer(p, freq))
        # Build token order [frame,y,x], interleave each real frequency twice.
        angles = [v[:, None, None, :].expand(-1, 60, 80, -1) if j == 0 else
                  v[None, :, None, :].expand(frames, -1, 80, -1) if j == 1 else
                  v[None, None, :, :].expand(frames, 60, -1, -1)
                  for j, v in enumerate(vals)]
        a = torch.cat(angles, dim=-1).reshape(-1, 32)
        w.add(name + ".cos", a.cos().repeat_interleave(2, dim=-1), "f32")
        w.add(name + ".sin", a.sin().repeat_interleave(2, dim=-1), "f32")
    decoder_rope(2, "decoder.backbone_rope")
    decoder_rope(8, "decoder.refinement_rope")
    w.close()
    del session, model
    torch.cuda.empty_cache()


def pack_input(out_dir: Path):
    from recavsr_infer.video import read_video
    frames, rate = read_video(ROOT / "assets/bench/demo_2.mp4", limit=61)
    assert frames.shape == (61, 240, 320, 3) and str(rate) == "25"
    path = out_dir / "b1_input.rgb"
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    with path.open("xb") as f:
        f.write(frames.tobytes())
    digest = hashlib.sha256(frames.tobytes()).hexdigest()
    (out_dir / "b1_input.json").write_text(json.dumps({
        "shape": list(frames.shape), "fps": str(rate), "sha256": digest,
        "source_sha256": "18ec399da9018ef5072975660ba888fd723b67ffd0d87b607a8c4ed8edf00319"
    }, indent=2), encoding="utf-8")
    print(f"input RGB SHA256={digest}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--weights-only", action="store_true")
    p.add_argument("--fixed-only", action="store_true")
    p.add_argument("--input-only", action="store_true")
    p.add_argument("--device", default="cuda:0", help="device used for the fixed-condition pass and noise generator")
    p.add_argument("--noise-dir", type=Path, default=None, help="directory with frozen seed-42 noise_XX.npy tensors")
    args = p.parse_args()
    if sum((args.weights_only, args.fixed_only, args.input_only)) > 1:
        p.error("select at most one mode")
    if not args.fixed_only and not args.input_only:
        pack_weights(args.model_dir, args.output_dir)
    if not args.weights_only and not args.input_only:
        pack_fixed(args.model_dir, args.output_dir, args.device, args.noise_dir)
    if not args.weights_only and not args.fixed_only:
        pack_input(args.output_dir)


if __name__ == "__main__":
    main()
