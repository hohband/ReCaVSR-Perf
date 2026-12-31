"""Recompute the reference QKV projection and compare it with the native dump.

    python tools/probe_qkv_gemm.py --pack <pack> --native <hidden dir> --step 0

The reference block input (``hidden_in``) and the packed QKV weights are used
to reproduce ``to_qkv`` with a PyTorch BF16 matmul, which is then compared
against the native executor's ``dit_qkv0`` dump.  A systematic one-ulp
difference shows that the native GEMM accumulates in a different order than
cuBLAS.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from read_pack import read_pack  # noqa: E402


def bf16_to_float(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--layer", type=int, default=0)
    args = parser.parse_args()

    raw = args.pack.read_bytes()
    _, entries = read_pack(args.pack)

    def tensor(name: str) -> np.ndarray:
        dtype, dims, offset, n = entries[name]
        if dtype == 1:
            bits = np.frombuffer(raw, dtype=np.uint16, count=n, offset=offset)
            return (bits.astype(np.uint32) << 16).view(np.float32).reshape(dims)
        return np.frombuffer(raw, dtype=np.float32, count=n, offset=offset).reshape(dims)

    hidden = bf16_to_float(
        np.fromfile(args.reference / f"hidden_in_step{args.step}.bin", dtype=np.uint16)
    ).reshape(-1, 3072)
    weight = tensor(f"L{args.layer}.qkv.weight")
    bias = tensor(f"L{args.layer}.qkv.bias")
    modulation = tensor(f"L{args.layer}.modulation").reshape(-1)
    shift = modulation[:3072]
    scale = modulation[3072:6144]
    if scale.size == 0:
        print(f"unexpected modulation shape {tensor(f'L{args.layer}.modulation').shape}")
        return

    x = torch.from_numpy(hidden).to(torch.bfloat16)
    mean = x.float().mean(dim=-1, keepdim=True)
    var = x.float().square().mean(dim=-1, keepdim=True) - mean.square()
    normed = ((x.float() - mean) * torch.rsqrt(var + 1e-6)).to(torch.bfloat16)
    modulated = (normed.float() * (1.0 + torch.from_numpy(scale)) +
                 torch.from_numpy(shift)).to(torch.bfloat16)

    native_norm = bf16_to_float(
        np.fromfile(args.native / "dit_norm0.bin", dtype=np.uint16)
    ).reshape(-1)
    ref_flat = modulated.float().numpy().reshape(-1)
    n_norm = min(len(native_norm), len(ref_flat))
    d_norm = np.abs(native_norm[:n_norm] - ref_flat[:n_norm])
    print(f"modulated input: rows={n_norm} max={d_norm.max():.6e} "
          f"mean={d_norm.mean():.6e} ref_max={np.abs(ref_flat[:n_norm]).max():.4f} "
          f"exact={100 * (1 - np.count_nonzero(d_norm) / d_norm.size):.2f}%")

    want = torch.nn.functional.linear(
        modulated, torch.from_numpy(weight).to(torch.bfloat16),
        torch.from_numpy(bias).to(torch.bfloat16),
    ).float().numpy().reshape(-1)

    got = bf16_to_float(
        np.fromfile(args.native / "dit_qkv0.bin", dtype=np.uint16)
    ).reshape(-1)
    n = min(len(got), len(want))
    diff = np.abs(got[:n] - want[:n])
    scale_ref = float(np.abs(want[:n]).max())
    exact = 1.0 - np.count_nonzero(diff) / diff.size
    print(f"qkv layer {args.layer}: rows={n} max={diff.max():.6e} mean={diff.mean():.6e} "
          f"ref_max={scale_ref:.4f} rel={diff.max() / max(scale_ref, 1e-9):.3e} "
          f"exact={exact * 100:.2f}%")


if __name__ == "__main__":
    main()
