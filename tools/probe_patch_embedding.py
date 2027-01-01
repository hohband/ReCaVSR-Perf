"""Compare the native patch embedding with the reference convolution.

    python tools/probe_patch_embedding.py --pack <pack> --native <hidden dir> \
        --reference <reference dir>

The reference patches the latents with ``nn.Conv3d(kernel=patch_size)`` on the
device, the native executor uses an explicit im2col plus a tensor-core GEMM.
Both see the same noise and the same weights, so any difference is a pure
accumulation-order effect.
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

    noise = tensor("noise0")  # [C][T][H][W]
    weight = tensor("dit.patch_emb.weight_gemm")  # [hidden, C*4]
    bias = tensor("dit.patch_emb.bias")
    c = noise.shape[0]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # The reference rounds the noise on the device; a host-side conversion
    # rounds differently and would poison the comparison.
    x = torch.from_numpy(noise).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
    conv_weight = torch.from_numpy(weight).to(device=device, dtype=torch.bfloat16)
    conv_weight = conv_weight.reshape(3072, c, 1, 2, 2)
    conv_bias = torch.from_numpy(bias).to(device=device, dtype=torch.bfloat16)

    with torch.inference_mode():
        conv_out = F.conv3d(x, conv_weight, conv_bias, stride=(1, 2, 2))
        # FP64 reference of the same BF16 inputs, rounded back to BF16.
        truth = F.conv3d(x.double(), conv_weight.double(), conv_bias.double(), stride=(1, 2, 2))
    conv_flat = conv_out.flatten(2).transpose(1, 2).reshape(-1, 3072).float().cpu().numpy()
    truth_flat = truth.to(torch.bfloat16).flatten(2).transpose(1, 2)
    truth_flat = truth_flat.reshape(-1, 3072).float().cpu().numpy()

    native = bf16_to_float(
        np.fromfile(args.native / "patch_hidden_step0.bin", dtype=np.uint16)
    ).reshape(-1, 3072)
    reference = bf16_to_float(
        np.fromfile(args.reference / "patch_hidden_step0.bin", dtype=np.uint16)
    ).reshape(-1, 3072)

    def report(label: str, a: np.ndarray, b: np.ndarray) -> None:
        n = min(len(a), len(b))
        diff = np.abs(a[:n] - b[:n])
        print(f"{label:32s} max={diff.max():.6e} mean={diff.mean():.6e} "
              f"ref_max={np.abs(b[:n]).max():9.4f} "
              f"exact={100 * (1 - np.count_nonzero(diff) / diff.size):.2f}%")

    report("conv3d vs native", conv_flat, native)
    report("conv3d vs reference dump", conv_flat, reference)
    report("native vs reference dump", native, reference)
    report("native vs fp64 truth", native, truth_flat)
    report("reference vs fp64 truth", reference, truth_flat)
    report("conv3d vs fp64 truth", conv_flat, truth_flat)


if __name__ == "__main__":
    main()
