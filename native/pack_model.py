"""Pack ReCaVSR runtime weights and input-independent fixed conditioning.

The source checkpoints are read-only. Linear weights are transposed to [K,N]
for the native GEMM kernels; no input-video tensors or predictions are stored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recavsr_infer.models.transformer_wan import WanTimeTextImageEmbedding
from recavsr_infer.runtime.constants import INFERENCE_TIMESTEP

MAGIC = b"RCVSR001"
HEADER_BYTES = 4 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PackWriter:
    def __init__(self, path: Path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.stream = path.open("xb")
        self.stream.write(MAGIC + struct.pack("<Q", HEADER_BYTES))
        self.stream.write(b"\0" * HEADER_BYTES)
        self.tensors = []
        self.offset = 16 + HEADER_BYTES

    def add(self, name: str, tensor: torch.Tensor, dtype: str) -> None:
        if dtype == "bf16":
            value = tensor.detach().cpu().to(torch.bfloat16).contiguous()
            raw = value.view(torch.uint16).numpy().tobytes()
        elif dtype == "fp32":
            value = tensor.detach().cpu().to(torch.float32).contiguous()
            raw = value.numpy().tobytes()
        else:
            raise ValueError(dtype)
        padding = (-self.offset) % 256
        if padding:
            self.stream.write(b"\0" * padding)
            self.offset += padding
        self.stream.write(raw)
        self.tensors.append(
            {
                "name": name,
                "dtype": dtype,
                "shape": list(value.shape),
                "offset": self.offset,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
        self.offset += len(raw)

    def close(self, metadata: dict) -> None:
        payload = dict(metadata)
        payload["tensors"] = self.tensors
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        if len(encoded) > HEADER_BYTES:
            raise ValueError("Pack header is too large")
        self.stream.seek(16)
        self.stream.write(encoded + b" " * (HEADER_BYTES - len(encoded)))
        self.stream.close()


def transposed(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(tensor.shape[0], -1).t().contiguous()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    started = time.perf_counter()
    model_dir = args.model_dir
    cfg = json.loads((model_dir / "model_config.json").read_text())
    fd_cfg = json.loads((model_dir / "flashdecoder_config.json").read_text())
    vae_cfg = json.loads((model_dir / "vae_config.json").read_text())
    actions = cfg["static_kv_router"]["layer_actions"]
    writer = PackWriter(args.out)

    with safe_open(model_dir / "transformer.safetensors", framework="pt", device="cpu") as sf:
        def put_linear(name: str, key: str, bias_key: str | None = None) -> None:
            weight = sf.get_tensor(key)
            writer.add(name + "_w", transposed(weight), "bf16")
            if bias_key is not None:
                writer.add(name + "_b", sf.get_tensor(bias_key), "bf16")

        put_linear("front.patch", "patch_embedding.weight", "patch_embedding.bias")
        put_linear("front.sr", "sr_proj.weight", "sr_proj.bias")
        put_linear("front.lq_out", "lq_proj.out_proj.weight", "lq_proj.out_proj.bias")
        put_linear("front.lq_conv1", "lq_proj.conv1.weight", "lq_proj.conv1.bias")
        put_linear("front.lq_conv2", "lq_proj.conv2.weight", "lq_proj.conv2.bias")
        writer.add("front.lq_norm1_w", sf.get_tensor("lq_proj.norm1.weight").reshape(-1), "bf16")
        writer.add("front.lq_norm2_w", sf.get_tensor("lq_proj.norm2.weight").reshape(-1), "bf16")
        put_linear("back.proj", "proj_out.weight", "proj_out.bias")

        for layer in range(len(actions)):
            prefix = f"blocks.{layer}."
            q = sf.get_tensor(prefix + "attn1.to_q.weight")
            k = sf.get_tensor(prefix + "attn1.to_k.weight")
            v = sf.get_tensor(prefix + "attn1.to_v.weight")
            writer.add(f"layer{layer:02d}.a1_qkv_w", transposed(torch.cat((q, k, v), dim=0)), "bf16")
            writer.add(
                f"layer{layer:02d}.a1_qkv_b",
                torch.cat(
                    (
                        sf.get_tensor(prefix + "attn1.to_q.bias"),
                        sf.get_tensor(prefix + "attn1.to_k.bias"),
                        sf.get_tensor(prefix + "attn1.to_v.bias"),
                    )
                ),
                "bf16",
            )
            put_linear(f"layer{layer:02d}.a1_out", prefix + "attn1.to_out.0.weight", prefix + "attn1.to_out.0.bias")
            put_linear(f"layer{layer:02d}.a2_q", prefix + "attn2.to_q.weight", prefix + "attn2.to_q.bias")
            put_linear(f"layer{layer:02d}.a2_out", prefix + "attn2.to_out.0.weight", prefix + "attn2.to_out.0.bias")
            put_linear(f"layer{layer:02d}.ffn1", prefix + "ffn.net.0.proj.weight", prefix + "ffn.net.0.proj.bias")
            put_linear(f"layer{layer:02d}.ffn2", prefix + "ffn.net.2.weight", prefix + "ffn.net.2.bias")
            for name, key in (
                ("norm2_w", "norm2.weight"),
                ("norm2_b", "norm2.bias"),
                ("a1_norm_q_w", "attn1.norm_q.weight"),
                ("a1_norm_k_w", "attn1.norm_k.weight"),
                ("a2_norm_q_w", "attn2.norm_q.weight"),
            ):
                writer.add(f"layer{layer:02d}.{name}", sf.get_tensor(prefix + key), "bf16")
            if layer % 5 == 0 or layer == len(actions) - 1:
                print(f"[pack] DiT layer {layer + 1}/{len(actions)}", flush=True)

        device = torch.device(args.device)
        cond = WanTimeTextImageEmbedding(
            dim=3072,
            time_freq_dim=int(cfg["freq_dim"]),
            time_proj_dim=3072 * 6,
            text_embed_dim=int(cfg["text_dim"]),
        )
        state = {
            key[len("condition_embedder.") :]: sf.get_tensor(key)
            for key in sf.keys()
            if key.startswith("condition_embedder.")
        }
        cond.load_state_dict(state, strict=True, assign=True)
        del state
        cond = cond.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        prompt = load_file(model_dir / "prompt.safetensors")["positive"].to(device=device)
        timestep = torch.tensor([INFERENCE_TIMESTEP], device=device, dtype=torch.float32)
        with torch.inference_mode():
            temb, timestep_proj, encoded = cond(timestep, prompt, timestep_seq_len=1)
            timestep_proj = timestep_proj.unflatten(2, (6, -1))
            out_table = sf.get_tensor("scale_shift_table").to(device)
            out_mod = (out_table.unsqueeze(0) + temb.unsqueeze(2)).float().chunk(2, dim=2)
            writer.add("back.shift", out_mod[0].squeeze(2), "fp32")
            writer.add("back.scale", out_mod[1].squeeze(2), "fp32")
            for layer in range(len(actions)):
                prefix = f"blocks.{layer}."
                table = sf.get_tensor(prefix + "scale_shift_table").to(device)
                mod = table.unsqueeze(0).float() + timestep_proj.float()
                writer.add(f"layer{layer:02d}.mods", mod.squeeze(0), "fp32")
                key = F.linear(
                    encoded,
                    sf.get_tensor(prefix + "attn2.to_k.weight").to(device),
                    sf.get_tensor(prefix + "attn2.to_k.bias").to(device),
                )
                key = F.rms_norm(
                    key,
                    (3072,),
                    sf.get_tensor(prefix + "attn2.norm_k.weight").to(device),
                    float(cfg["eps"]),
                )
                value = F.linear(
                    encoded,
                    sf.get_tensor(prefix + "attn2.to_v.weight").to(device),
                    sf.get_tensor(prefix + "attn2.to_v.bias").to(device),
                )
                writer.add(f"layer{layer:02d}.cross_k", key.unflatten(2, (24, 128)).squeeze(0), "bf16")
                writer.add(f"layer{layer:02d}.cross_v", value.unflatten(2, (24, 128)).squeeze(0), "bf16")
        del cond, prompt, encoded, temb, timestep_proj

    with safe_open(model_dir / "flashdecoder.safetensors", framework="pt", device="cpu") as sf:
        def fd_linear(name: str, key: str, bias: bool = True) -> None:
            writer.add(name + "_w", transposed(sf.get_tensor(key)), "bf16")
            if bias:
                writer.add(name + "_b", sf.get_tensor(key[:-7] + ".bias"), "bf16")

        fd_linear("dec.latent", "latent_projection.weight")
        fd_linear("dec.temporal", "temporal_projection.weight")
        fd_linear("dec.spatial0", "spatial_projection.0.weight")
        fd_linear("dec.spatial1", "spatial_projection.2.weight")
        fd_linear("dec.lr_stem", "lr_stem.weight")
        fd_linear("dec.lr_early", "lr_early_projection.weight", bias=False)
        fd_linear("dec.lr_late", "lr_late_projection.weight", bias=False)
        for group, depth in (("backbone", 12), ("temporal_refinement", 2)):
            for index in range(depth):
                source = f"{group}.blocks.{index}."
                target = f"dec.{group}{index:02d}."
                fd_linear(target + "q", source + "attention.query.weight")
                fd_linear(target + "k", source + "attention.key.weight")
                fd_linear(target + "v", source + "attention.value.weight")
                fd_linear(target + "out", source + "attention.output.weight")
                fd_linear(target + "gate", source + "feed_forward.gate.weight")
                fd_linear(target + "up", source + "feed_forward.up.weight")
                fd_linear(target + "down", source + "feed_forward.down.weight")
                for name, key, dtype in (
                    ("attn_norm", "attention_norm.weight", "fp32"),
                    ("ffn_norm", "feed_forward_norm.weight", "fp32"),
                    ("key_norm", "attention.key_norm.weight", "fp32"),
                    ("value_norm", "attention.value_norm.weight", "fp32"),
                ):
                    writer.add(target + name, sf.get_tensor(source + key), dtype)

    writer.add("dec.latent_mean", torch.tensor(vae_cfg["latents_mean"]), "bf16")
    writer.add("dec.latent_std", torch.tensor(vae_cfg["latents_std"]), "bf16")
    metadata = {
        "format": "RCVSR001",
        "alignment": 256,
        "model": {
            "dim": 3072,
            "heads": 24,
            "head_dim": 128,
            "ffn": int(cfg["ffn_dim"]),
            "layers": len(actions),
            "actions": actions,
            "router": cfg["static_kv_router"],
            "eps": float(cfg["eps"]),
            "timestep": INFERENCE_TIMESTEP,
            "decoder": fd_cfg,
        },
        "source": {
            "model_dir": str(model_dir.resolve()),
            "files": {
                name: {"bytes": (model_dir / name).stat().st_size, "sha256": sha256_file(model_dir / name)}
                for name in (
                    "transformer.safetensors",
                    "flashdecoder.safetensors",
                    "prompt.safetensors",
                    "model_config.json",
                    "flashdecoder_config.json",
                    "vae_config.json",
                )
            },
        },
        "layout": "linear weights [K,N], BF16; normalization masters as recorded per tensor",
        "conditioning": "fixed timestep/prompt modulation, cross-K/V and output modulation computed on CUDA BF16 path",
        "pack_seconds_before_manifest": time.perf_counter() - started,
    }
    writer.close(metadata)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "bytes": args.out.stat().st_size,
                "tensors": len(writer.tensors),
                "seconds": time.perf_counter() - started,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
