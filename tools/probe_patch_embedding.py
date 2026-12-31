"""Check whether the reference patch embedding can be reproduced by a GEMM.

    python tools/probe_patch_embedding.py --pack <pack> --native <hidden dir>

The reference patches the latents with ``nn.Conv3d(kernel=patch_size)`` while
the native executor uses an explicit im2col + GEMM.  This script compares the
convolution against a plain unfold + cuBLAS GEMM to show how much of the
difference is inherent to the two implementations.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from read_pack import read_pack  # noqa: E402


def bf16_to_float(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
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

    noise = tensor("noise0")  # [C][T][H][W]
    weight = tensor("dit.patch_emb.weight_gemm")  # [hidden, C*4]
    bias = tensor("dit.patch_emb.bias")
    c, t, h, w = noise.shape

    x = torch.from_numpy(noise).unsqueeze(0).to(torch.bfloat16)  # [1, C, T, H, W]
    # Conv3d with kernel (1, 2, 2) and stride (1, 2, 2).
    conv_weight = torch.from_numpy(weight).to(torch.bfloat16).reshape(3072, c, 1, 2, 2)
    conv_bias = torch.from_numpy(bias).to(torch.bfloat16)
    conv_out = F.conv3d(x, conv_weight, conv_bias, stride=(1, 2, 2))
    conv_flat = conv_out.flatten(2).transpose(1, 2).reshape(-1, 3072).float().numpy()

    # The same convolution in FP32, rounded to BF16 afterwards.
    conv32 = F.conv3d(x.float(), conv_weight.float(), conv_bias.float(), stride=(1, 2, 2))
    conv32_flat = conv32.flatten(2).transpose(1, 2).reshape(-1, 3072).numpy()

    # The same thing as an unfold + GEMM (K order: c * 4 + kh * 2 + kw).
    xp = x.permute(0, 2, 3, 4, 1)  # B, T, H, W, C
    patches = xp.unfold(2, 2, 2).unfold(3, 2, 2)  # B, T, H/2, W/2, 2, 2, C
    patches = patches.permute(0, 1, 2, 3, 6, 4, 5).reshape(-1, c * 4)
    gemm_out = F.linear(patches, torch.from_numpy(weight).to(torch.bfloat16),
                        torch.from_numpy(bias).to(torch.bfloat16)).float().numpy()

    native = bf16_to_float(
        np.fromfile(args.native / "patch_hidden_step0.bin", dtype=np.uint16)
    ).reshape(-1, 3072)
    reference = bf16_to_float(
        np.fromfile(args.native.parent / "ref" / "patch_hidden_step0.bin", dtype=np.uint16)
    ).reshape(-1, 3072) if (args.native.parent / "ref" / "patch_hidden_step0.bin").exists() else None

    def report(label: str, a: np.ndarray, b: np.ndarray) -> None:
        n = min(len(a), len(b))
        diff = np.abs(a[:n] - b[:n])
        print(f"{label:26s} max={diff.max():.6e} mean={diff.mean():.6e} "
              f"ref_max={np.abs(b[:n]).max():9.4f} "
              f"exact={100 * (1 - np.count_nonzero(diff) / diff.size):.2f}%")

    report("conv3d vs unfold+gemm", conv_flat, gemm_out)
    report("conv3d vs native", conv_flat, native)
    report("unfold+gemm vs native", gemm_out, native)
    if reference is not None:
        report("conv3d vs reference dump", conv_flat, reference)
        report("conv3d fp32 vs reference", conv32_flat, reference)
        report("native vs reference dump", native, reference)


if __name__ == "__main__":
    main()
