"""Recompute the first DiT block's intermediates from the packed weights.

The native executor dumps the modulated norm and the fused QKV projection of
block 0.  This script rebuilds both from the reference hidden state and the
packed tensors, so the first divergence inside a transformer block can be
localised without running PyTorch.

    python tools/probe_block0.py --pack <pack> --native <hidden dir> --reference <hidden dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from read_pack import read_pack  # noqa: E402


def bf16(path: Path) -> np.ndarray:
    bits = np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16
    return bits.view(np.float32)


def to_bf16(x: np.ndarray) -> np.ndarray:
    bits = x.astype(np.float32).view(np.uint32)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return (bits << 16).view(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()

    raw = args.pack.read_bytes()
    _, entries = read_pack(args.pack)

    def tensor(name: str) -> np.ndarray:
        dtype, dims, offset, n = entries[name]
        if dtype == 1:
            bits = np.frombuffer(raw, dtype=np.uint16, count=n, offset=offset)
            return (bits.astype(np.uint32) << 16).view(np.float32).reshape(dims)
        return np.frombuffer(raw, dtype=np.float32, count=n, offset=offset).reshape(dims)

    eps = float(tensor("dit.eps").reshape(-1)[0])
    hidden_in = bf16(args.reference / "hidden_in_step0.bin").reshape(-1, 3072).astype(np.float32)
    mod = tensor("L0.modulation").reshape(6, -1).astype(np.float32)
    shift, scale = mod[0], mod[1]

    mean = hidden_in.mean(axis=1, keepdims=True)
    var = (hidden_in * hidden_in).mean(axis=1, keepdims=True) - mean * mean
    norm = (hidden_in - mean) / np.sqrt(var + eps)
    norm = to_bf16(norm * (1.0 + scale) + shift)

    native_norm = bf16(args.native / "dit_norm0.bin").reshape(-1, 3072)
    d = np.abs(native_norm - norm)
    print(f"norm0 : max_abs={d.max():.6e} mean_abs={d.mean():.6e} "
          f"ref_absmax={np.abs(norm).max():.4f} exact={100 * (1 - np.count_nonzero(d) / d.size):.3f}%")

    qkv_w = tensor("L0.qkv.weight").astype(np.float32)
    qkv_b = tensor("L0.qkv.bias").astype(np.float32)
    qkv = to_bf16(norm @ qkv_w.T + qkv_b)
    native_qkv = bf16(args.native / "dit_qkv0.bin").reshape(-1, 3 * 3072)
    d = np.abs(native_qkv - qkv)
    print(f"qkv0  : max_abs={d.max():.6e} mean_abs={d.mean():.6e} "
          f"ref_absmax={np.abs(qkv).max():.4f} exact={100 * (1 - np.count_nonzero(d) / d.size):.3f}%")

    # QK RMS norm over the full hidden width, then the spatial rotary.
    cos_tab = tensor("rope.spatial_cos").astype(np.float32)
    sin_tab = tensor("rope.spatial_sin").astype(np.float32)
    nq = tensor("L0.norm_q.weight").astype(np.float32)
    nk = tensor("L0.norm_k.weight").astype(np.float32)
    tokens_per_latent = cos_tab.shape[0]

    def rope(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
        ssq = (x * x).mean(axis=1, keepdims=True)
        inv = 1.0 / np.sqrt(ssq + eps)
        y = to_bf16(x * inv * weight).reshape(-1, 24, 128)
        pos = np.arange(len(y)) % tokens_per_latent
        c = cos_tab[pos][:, 0::2][:, None, :]
        s = sin_tab[pos][:, 0::2][:, None, :]
        even = y[:, :, 0::2]
        odd = y[:, :, 1::2]
        out = np.empty_like(y)
        out[:, :, 0::2] = to_bf16(even * c - odd * s)
        out[:, :, 1::2] = to_bf16(even * s + odd * c)
        return out.reshape(-1, 3072)

    q = rope(qkv[:, 0:3072], nq)
    k = rope(qkv[:, 3072:6144], nk)
    native_q = bf16(args.native / "dit_q0.bin").reshape(-1, 3072)
    native_k = bf16(args.native / "dit_k0.bin").reshape(-1, 3072)
    d = np.abs(native_q - q)
    print(f"q0    : max_abs={d.max():.6e} mean_abs={d.mean():.6e} "
          f"ref_absmax={np.abs(q).max():.4f} exact={100 * (1 - np.count_nonzero(d) / d.size):.3f}%")
    d = np.abs(native_k - k)
    print(f"k0    : max_abs={d.max():.6e} mean_abs={d.mean():.6e} "
          f"ref_absmax={np.abs(k).max():.4f} exact={100 * (1 - np.count_nonzero(d) / d.size):.3f}%")


if __name__ == "__main__":
    main()
