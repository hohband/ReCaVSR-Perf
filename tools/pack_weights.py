"""Offline weight packer for the ReCaVSR native executors.

Reads the released safetensors checkpoints plus the repository's own model code and
emits a single self-describing binary package ("RCVSPK01") that the native CUDA and
Vulkan executors load directly.  Everything in the package is derived from the model
weights and the fixed conditioning (prompt + timestep 1000 + seed 42); nothing depends
on the benchmark video.

Offline transformations performed here (all disclosed in the final report):

  * fused self-attention QKV projection (three [3072,3072] matrices -> one [9216,3072])
  * cross-attention KV pre-computed from the fixed prompt embedding
  * per-layer modulation (scale_shift_table + timestep projection) in FP32
  * the output normalisation modulation (scale_shift_table + temb) in BF16
  * rolling RoPE tables (spatial + temporal) for the DiT
  * 3D-RoPE tables (temporal / height / width) for the FlashDecoder
  * FlashDecoder master FP32 weights converted to BF16 (matches the PyTorch
    ``torch.autocast(bfloat16)`` runtime cast used by the reference path)
  * the six DiT noise tensors drawn from the reference ``torch.Generator`` (seed 42)

The pack is regenerable: ``python tools/pack_weights.py --out <file>``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from safetensors.torch import load_file

from recavsr_infer.models.flashdecoder.flashdecoder_wan22 import (
    FlashDecoder,
    _RotaryEmbedding3D,
)
from recavsr_infer.runtime.constants import (
    BODY_LATENT_FRAMES,
    BODY_RGB_FRAMES,
    PREFIX_LATENT_FRAMES,
    PREFIX_RGB_FRAMES,
    ROPE_WINDOW_LATENTS,
    SPATIAL_TOKEN_STRIDE,
    VAE_SPATIAL_STRIDE,
)
from recavsr_infer.runtime.rope import RollingRoPE
from recavsr_infer.runtime.transformer import TransformerSession
from recavsr_infer.weights import load_model

MAGIC = b"RCVSPK01"
HEADER_BYTES = 4096
INDEX_ENTRY_BYTES = 160
ALIGN = 256

DTYPE_FP32 = 0
DTYPE_BF16 = 1
DTYPE_FP16 = 2
DTYPE_INT8 = 3
DTYPE_INT32 = 4
DTYPE_UINT8 = 5

DTYPE_MAP = {
    DTYPE_FP32: (np.float32, 4),
    DTYPE_BF16: (None, 2),  # handled specially (raw little-endian bf16)
    DTYPE_FP16: (np.float16, 2),
    DTYPE_INT8: (np.int8, 1),
    DTYPE_INT32: (np.int32, 4),
    DTYPE_UINT8: (np.uint8, 1),
}


def bf16_bytes(t: torch.Tensor) -> bytes:
    """Raw little-endian bfloat16 payload of a torch tensor."""
    return t.to(torch.bfloat16).contiguous().view(torch.uint8).numpy().tobytes()


class PackWriter:
    def __init__(self, path: Path):
        self.path = path
        self.entries: list[tuple[str, int, tuple[int, ...], int]] = []
        self.blobs: list[bytes] = []
        self.offset = 0

    def add(self, name: str, dtype: int, dims: tuple[int, ...], payload: bytes) -> None:
        pad = (-self.offset) % ALIGN
        if pad:
            self.blobs.append(b"\x00" * pad)
            self.offset += pad
        self.entries.append((name, dtype, dims, self.offset))
        self.blobs.append(payload)
        self.offset += len(payload)

    def add_tensor(self, name: str, t: torch.Tensor, dtype: int | None = None) -> None:
        t = t.detach().cpu()
        if dtype is None:
            if t.dtype == torch.float32:
                dtype = DTYPE_FP32
            elif t.dtype == torch.bfloat16:
                dtype = DTYPE_BF16
            elif t.dtype == torch.float16:
                dtype = DTYPE_FP16
            elif t.dtype == torch.int32:
                dtype = DTYPE_INT32
            elif t.dtype == torch.int8:
                dtype = DTYPE_INT8
            elif t.dtype == torch.uint8:
                dtype = DTYPE_UINT8
            else:
                raise ValueError(f"unsupported dtype {t.dtype}")
        payload = bf16_bytes(t) if dtype == DTYPE_BF16 else t.contiguous().numpy().tobytes()
        self.add(name, dtype, tuple(int(d) for d in t.shape), payload)

    def write(self, geometry: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        index_offset = HEADER_BYTES
        data_offset = index_offset + len(self.entries) * INDEX_ENTRY_BYTES
        data_offset += (-data_offset) % ALIGN
        index = bytearray()
        for name, dtype, dims, off in self.entries:
            raw = name.encode("utf-8")
            if len(raw) >= 96:
                raise ValueError(f"name too long: {name}")
            index += raw.ljust(96, b"\x00")
            index += struct.pack("<II", dtype, len(dims))
            padded = list(dims) + [0] * (5 - len(dims))
            index += struct.pack("<5q", *padded[:5])
            index += struct.pack("<q", off)
            index += struct.pack("<q", int(np.prod(dims)) if dims else 1)
        header = bytearray(HEADER_BYTES)
        header[0:8] = MAGIC
        geom_keys = sorted(geometry)
        header[8:12] = struct.pack("<I", 1)  # version
        header[12:16] = struct.pack("<I", len(self.entries))
        header[16:24] = struct.pack("<q", index_offset)
        header[24:32] = struct.pack("<q", data_offset)
        header[32:40] = struct.pack("<q", len(geom_keys))
        for i, key in enumerate(geom_keys):
            raw = key.encode("utf-8")
            if len(raw) >= 32:
                raise ValueError(f"geometry key too long: {key}")
            off = 40 + i * 40
            header[off : off + 32] = raw.ljust(32, b"\x00")
            header[off + 32 : off + 40] = struct.pack("<q", int(geometry[key]))
        with open(self.path, "wb") as f:
            f.write(bytes(header))
            f.write(bytes(index))
            pad = data_offset - (index_offset + len(index))
            if pad:
                f.write(b"\x00" * pad)
            for blob in self.blobs:
                f.write(blob)

        manifest = {
            "format": "RCVSPK01",
            "geometry": geometry,
            "tensors": [
                {"name": n, "dtype": d, "shape": list(s), "offset": o}
                for (n, d, s, o) in self.entries
            ],
        }
        self.path.with_suffix(".manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        return manifest


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--frames", type=int, default=61)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window", nargs=2, type=int, default=(22, 40))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    start = time.perf_counter()

    height, width = args.height, args.width
    token_h = height // SPATIAL_TOKEN_STRIDE
    token_w = width // SPATIAL_TOKEN_STRIDE
    latent_h = height // VAE_SPATIAL_STRIDE
    latent_w = width // VAE_SPATIAL_STRIDE

    print("[pack] loading DiT checkpoint ...", flush=True)
    model = load_model(args.checkpoint_dir, device=device)
    print(f"[pack] model loaded in {time.perf_counter() - start:.1f}s", flush=True)

    prompt = load_file(args.checkpoint_dir / "prompt.safetensors")["positive"]

    print("[pack] building transformer session ...", flush=True)
    session = TransformerSession(
        model,
        prompt,
        height,
        width,
        seed=args.seed,
        window=tuple(args.window),
        compile_blocks=False,
    )

    geometry = {
        "out_h": height,
        "out_w": width,
        "latent_h": latent_h,
        "latent_w": latent_w,
        "token_h": token_h,
        "token_w": token_w,
        "tokens_per_latent": token_h * token_w,
        "frames": args.frames,
        "prefix_latent_frames": PREFIX_LATENT_FRAMES,
        "body_latent_frames": BODY_LATENT_FRAMES,
        "prefix_rgb_frames": PREFIX_RGB_FRAMES,
        "body_rgb_frames": BODY_RGB_FRAMES,
        "num_layers": len(model.blocks),
        "heads": model.config.num_attention_heads,
        "head_dim": model.config.attention_head_dim,
        "ffn_dim": model.config.ffn_dim,
        "latent_channels": model.config.in_channels,
        "text_dim": model.config.text_dim,
        "prompt_tokens": prompt.shape[1],
        "window_h": args.window[0],
        "window_w": args.window[1],
        "rope_window_latents": ROPE_WINDOW_LATENTS,
        "seed": args.seed,
        "timestep": 1000,
        "lq_hidden1": model.config.lq_proj_hidden_dim1,
        "lq_hidden2": model.config.lq_proj_hidden_dim2,
        "fd_depth": 12,
        "fd_refine_depth": 2,
        "fd_dim": 512,
        "fd_heads": 8,
        "fd_kv_groups": 2,
        "fd_head_dim": 64,
        "fd_hidden": 2048,
        "fd_temporal_factor": 4,
        "fd_spatial_factor": 16,
        "fd_window_size": 2,
        "fd_spatial_window": 24,
    }

    writer = PackWriter(args.out)

    # ---------------------------------------------------------------- DiT core
    print("[pack] writing DiT tensors ...", flush=True)
    # The geometry block stores integers, so the layer-norm epsilon travels as
    # a scalar tensor instead of a truncated integer.
    writer.add_tensor("dit.eps", torch.tensor([model.config.eps], dtype=torch.float32))
    writer.add_tensor("dit.patch_emb.weight", model.patch_embedding.weight)
    # Flattened for the implicit GEMM: k index = c*4 + r*2 + s.
    writer.add_tensor(
        "dit.patch_emb.weight_gemm",
        model.patch_embedding.weight.reshape(3072, 48 * 4),
    )
    writer.add_tensor("dit.patch_emb.bias", model.patch_embedding.bias)
    writer.add_tensor("dit.proj_out.weight", model.proj_out.weight)
    writer.add_tensor("dit.proj_out.bias", model.proj_out.bias)
    # The output normalisation is driven by (scale_shift_table + temb).  The
    # timestep embedding is constant for the whole video, so it is folded in
    # offline and stored as [shift; scale].
    out_scale_shift = model.scale_shift_table.squeeze(0) + session.conditioning.temb[0]
    writer.add_tensor("dit.out_scale_shift", out_scale_shift)
    writer.add_tensor("dit.lq.conv1.weight", model.lq_proj.conv1.weight)
    writer.add_tensor("dit.lq.conv1.bias", model.lq_proj.conv1.bias)
    writer.add_tensor("dit.lq.conv2.weight", model.lq_proj.conv2.weight)
    writer.add_tensor("dit.lq.conv2.bias", model.lq_proj.conv2.bias)
    # Repacked for the implicit GEMM: K order (tap, kh, kw, channel).
    # K order = (tap, kh, kw, channel); channel is already (c, ph, pw) ordered.
    # weight shape: [out, channel, tap, kh, kw] -> K order (tap, kh, kw, channel)
    conv1_gemm = model.lq_proj.conv1.weight.permute(0, 2, 3, 4, 1).reshape(2048, -1).contiguous()
    conv2_gemm = model.lq_proj.conv2.weight.permute(0, 2, 3, 4, 1).reshape(3072, -1).contiguous()
    writer.add_tensor("dit.lq.conv1.weight_gemm", conv1_gemm)
    writer.add_tensor("dit.lq.conv2.weight_gemm", conv2_gemm)
    writer.add_tensor("dit.lq.norm1.weight", model.lq_proj.norm1.weight.flatten())
    writer.add_tensor("dit.lq.norm2.weight", model.lq_proj.norm2.weight.flatten())
    writer.add_tensor("dit.lq.out_proj.weight", model.lq_proj.out_proj.weight)
    writer.add_tensor("dit.lq.out_proj.bias", model.lq_proj.out_proj.bias)
    writer.add_tensor("dit.sr_proj.weight", model.sr_proj.weight)
    writer.add_tensor("dit.sr_proj.bias", model.sr_proj.bias)

    sr_weight_norm = float(model.sr_proj.weight.float().abs().max())
    print(f"[pack] sr_proj max |w| = {sr_weight_norm:.3e}", flush=True)

    for index, (core, block) in enumerate(zip(session.cores, model.blocks)):
        a1 = block.attn1
        a2 = block.attn2
        fused = getattr(a1, "fused_projections", False)
        if fused:
            qkv_w = a1.to_qkv.weight
            qkv_b = a1.to_qkv.bias
        else:
            qkv_w = torch.cat([a1.to_q.weight, a1.to_k.weight, a1.to_v.weight], dim=0)
            qkv_b = torch.cat([a1.to_q.bias, a1.to_k.bias, a1.to_v.bias], dim=0)
        writer.add_tensor(f"L{index}.qkv.weight", qkv_w)
        writer.add_tensor(f"L{index}.qkv.bias", qkv_b)
        writer.add_tensor(f"L{index}.attn1_out.weight", a1.to_out[0].weight)
        writer.add_tensor(f"L{index}.attn1_out.bias", a1.to_out[0].bias)
        writer.add_tensor(f"L{index}.norm_q.weight", a1.norm_q.weight)
        writer.add_tensor(f"L{index}.norm_k.weight", a1.norm_k.weight)
        writer.add_tensor(f"L{index}.cross_q.weight", a2.to_q.weight)
        writer.add_tensor(f"L{index}.cross_q.bias", a2.to_q.bias)
        writer.add_tensor(f"L{index}.cross_out.weight", a2.to_out[0].weight)
        writer.add_tensor(f"L{index}.cross_out.bias", a2.to_out[0].bias)
        writer.add_tensor(f"L{index}.cross_k", core.cross_k.reshape(-1, 24, 128))
        writer.add_tensor(f"L{index}.cross_v", core.cross_v.reshape(-1, 24, 128))
        writer.add_tensor(f"L{index}.ffn_in.weight", block.ffn.net[0].proj.weight)
        writer.add_tensor(f"L{index}.ffn_in.bias", block.ffn.net[0].proj.bias)
        writer.add_tensor(f"L{index}.ffn_out.weight", block.ffn.net[2].weight)
        writer.add_tensor(f"L{index}.ffn_out.bias", block.ffn.net[2].bias)
        writer.add_tensor(f"L{index}.norm2.weight", block.norm2.weight)
        writer.add_tensor(f"L{index}.norm2.bias", block.norm2.bias)
        writer.add_tensor(f"L{index}.modulation", core.modulation.reshape(6, -1))
        writer.add_tensor(f"L{index}.cross_norm_q.weight", a2.norm_q.weight)
        if index == 0:
            print(f"[pack] fused_projections = {fused}", flush=True)

    # Static KV router metadata: physical slot capacity and the action index.
    from recavsr_infer.runtime.cache import ACTIONS

    action_names = [
        "none",
        "recent_1",
        "recent_2",
        "recent_4",
        "anchor",
        "recent_2_anchor",
        "recent_4_anchor",
    ]
    action_index = {name: i for i, name in enumerate(action_names)}
    caps, acts = [], []
    for action in model._static_kv_router.layer_actions:
        recent, use_anchor = ACTIONS[action]
        caps.append(recent + (2 if use_anchor else 0))
        acts.append(action_index[action])
    writer.add_tensor("kv_capacity", torch.tensor(caps, dtype=torch.int32))
    writer.add_tensor("kv_action", torch.tensor(acts, dtype=torch.int32))

    # ------------------------------------------------------- rolling RoPE tables
    rope = session.rope
    writer.add_tensor("rope.spatial_cos", rope.spatial_cos.reshape(-1, 128))
    writer.add_tensor("rope.spatial_sin", rope.spatial_sin.reshape(-1, 128))
    writer.add_tensor("rope.temporal_cos", rope.temporal_cos)
    writer.add_tensor("rope.temporal_sin", rope.temporal_sin)

    # ------------------------------------------------------------------- noise
    print("[pack] drawing reference noise ...", flush=True)
    shapes = [(PREFIX_LATENT_FRAMES,)] + [(BODY_LATENT_FRAMES,)] * 5
    noises = []
    for step, (frames,) in enumerate(shapes):
        shape = (1, model.config.in_channels, frames, latent_h, latent_w)
        noise = torch.randn(
            shape,
            generator=session.generator,
            device=device,
            dtype=torch.float32,
        )
        noises.append(noise)
        writer.add_tensor(f"noise{step}", noise.squeeze(0))

    # ------------------------------------------------------- FlashDecoder model
    print("[pack] loading FlashDecoder ...", flush=True)
    fd_state = load_file(args.checkpoint_dir / "flashdecoder.safetensors")
    fd = FlashDecoder.from_variant(
        variant="S",
        window_size=2,
        spatial_window_size=(24, 24),
    )
    fd.load_state_dict(fd_state, strict=True, assign=True)
    fd = fd.to(device=device).eval().requires_grad_(False)

    def fd_add(name: str, t: torch.Tensor) -> None:
        writer.add_tensor("fd." + name, t.to(torch.bfloat16))

    fd_add("latent_projection.weight", fd.latent_projection.weight)
    fd_add("latent_projection.bias", fd.latent_projection.bias)
    fd_add("temporal_projection.weight", fd.temporal_projection.weight)
    fd_add("temporal_projection.bias", fd.temporal_projection.bias)
    fd_add("spatial_projection.0.weight", fd.spatial_projection[0].weight)
    fd_add("spatial_projection.0.bias", fd.spatial_projection[0].bias)
    fd_add("spatial_projection.2.weight", fd.spatial_projection[2].weight)
    fd_add("spatial_projection.2.bias", fd.spatial_projection[2].bias)
    fd_add("lr_stem.weight", fd.lr_stem.weight)
    fd_add("lr_stem.bias", fd.lr_stem.bias)
    fd_add("lr_early_projection.weight", fd.lr_early_projection.weight)
    fd_add("lr_late_projection.weight", fd.lr_late_projection.weight)

    for prefix, stack in (("backbone", fd.backbone), ("refine", fd.temporal_refinement)):
        for index, blk in enumerate(stack.blocks):
            tag = f"{prefix}.{index}"
            fd_add(f"{tag}.attention_norm.weight", blk.attention_norm.weight)
            fd_add(f"{tag}.query.weight", blk.attention.query.weight)
            fd_add(f"{tag}.query.bias", blk.attention.query.bias)
            fd_add(f"{tag}.key.weight", blk.attention.key.weight)
            fd_add(f"{tag}.key.bias", blk.attention.key.bias)
            fd_add(f"{tag}.value.weight", blk.attention.value.weight)
            fd_add(f"{tag}.value.bias", blk.attention.value.bias)
            fd_add(f"{tag}.key_norm.weight", blk.attention.key_norm.weight)
            fd_add(f"{tag}.value_norm.weight", blk.attention.value_norm.weight)
            fd_add(f"{tag}.output.weight", blk.attention.output.weight)
            fd_add(f"{tag}.output.bias", blk.attention.output.bias)
            fd_add(f"{tag}.ffn_norm.weight", blk.feed_forward_norm.weight)
            fd_add(f"{tag}.gate.weight", blk.feed_forward.gate.weight)
            fd_add(f"{tag}.gate.bias", blk.feed_forward.gate.bias)
            fd_add(f"{tag}.up.weight", blk.feed_forward.up.weight)
            fd_add(f"{tag}.up.bias", blk.feed_forward.up.bias)
            fd_add(f"{tag}.down.weight", blk.feed_forward.down.weight)
            fd_add(f"{tag}.down.bias", blk.feed_forward.down.bias)

    # 3D RoPE tables for the FlashDecoder (temporal / height / width).
    fd_rope = fd.backbone.rope
    t_positions = torch.arange(8, device=device, dtype=torch.float32)
    h_positions = torch.arange(latent_h, device=device, dtype=torch.float32)
    w_positions = torch.arange(latent_w, device=device, dtype=torch.float32)
    cos_t = torch.cos(t_positions.unsqueeze(-1) * fd_rope.temporal_inv_freq)
    sin_t = torch.sin(t_positions.unsqueeze(-1) * fd_rope.temporal_inv_freq)
    cos_h = torch.cos(h_positions.unsqueeze(-1) * fd_rope.height_inv_freq)
    sin_h = torch.sin(h_positions.unsqueeze(-1) * fd_rope.height_inv_freq)
    cos_w = torch.cos(w_positions.unsqueeze(-1) * fd_rope.width_inv_freq)
    sin_w = torch.sin(w_positions.unsqueeze(-1) * fd_rope.width_inv_freq)
    writer.add_tensor(
        "fd.rope.cos_t", cos_t.repeat_interleave(2, dim=-1)
    )
    writer.add_tensor("fd.rope.sin_t", sin_t.repeat_interleave(2, dim=-1))
    writer.add_tensor(
        "fd.rope.cos_h", cos_h.repeat_interleave(2, dim=-1)
    )
    writer.add_tensor("fd.rope.sin_h", sin_h.repeat_interleave(2, dim=-1))
    writer.add_tensor(
        "fd.rope.cos_w", cos_w.repeat_interleave(2, dim=-1)
    )
    writer.add_tensor("fd.rope.sin_w", sin_w.repeat_interleave(2, dim=-1))

    # ------------------------------------------------------ Wan latent norm
    vae_config = json.loads((args.checkpoint_dir / "vae_config.json").read_text())
    writer.add_tensor(
        "fd.latent_mean",
        torch.tensor(vae_config["latents_mean"], dtype=torch.float32),
    )
    writer.add_tensor(
        "fd.latent_std",
        torch.tensor(vae_config["latents_std"], dtype=torch.float32),
    )

    manifest = writer.write(geometry)

    print(f"[pack] wrote {args.out} ({args.out.stat().st_size / 2**20:.1f} MiB)")
    print(f"[pack] sha256 = {sha256_file(args.out)}")
    print(f"[pack] manifest = {args.out.with_suffix('.manifest.json')}")
    print(f"[pack] total {time.perf_counter() - start:.1f}s")
    print(f"[pack] tensors = {len(manifest['tensors'])}")

    # Persist the reference noise so the native executor can be checked against
    # the frozen reference without re-running PyTorch.
    noise_dir = args.out.parent / "noise_dump"
    noise_dir.mkdir(parents=True, exist_ok=True)
    for step, noise in enumerate(noises):
        np.save(noise_dir / f"noise_{step:02d}.npy", noise.detach().cpu().numpy())


if __name__ == "__main__":
    main()
