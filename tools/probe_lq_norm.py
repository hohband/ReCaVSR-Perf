"""Check the native channel RMS norm against the reference formula.

    python tools/probe_lq_norm.py --pack <pack> --native <lq dir>

Rebuilds ``silu(bf16(x * rsqrt(mean(x^2) + eps) * weight))`` from the dumped
raw convolution output and compares it with the native normalised output.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from read_pack import read_pack  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    args = parser.parse_args()

    raw = args.pack.read_bytes()
    _, entries = read_pack(args.pack)

    def tensor(name: str) -> np.ndarray:
        dtype, dims, offset, n = entries[name]
        if dtype == 1:
            bits = np.frombuffer(raw, dtype=np.uint16, count=n, offset=offset)
            return (bits.astype(np.uint32) << 16).view(np.float32).reshape(dims)
        return np.frombuffer(raw, dtype=np.float32, count=n, offset=offset).reshape(dims)

    def bf16(path: Path) -> np.ndarray:
        bits = np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16
        return bits.view(np.float32)

    weight = tensor("dit.lq.norm1.weight").astype(np.float64).reshape(-1)
    raw_conv = bf16(args.native / "lq_conv1_raw_f0_step6.bin").reshape(-1, 2048).astype(np.float64)
    got = bf16(args.native / "lq_conv1_f0_step6.bin").reshape(-1, 2048).astype(np.float64)
    rows = min(len(raw_conv), len(got))
    raw_conv, got = raw_conv[:rows], got[:rows]

    inv = 1.0 / np.sqrt((raw_conv * raw_conv).mean(axis=1, keepdims=True) + 1e-6)
    normed = (raw_conv * inv * weight).astype(np.float32)
    bits = normed.view(np.uint32)
    bits = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint32) << 16
    normed = bits.view(np.float32)
    want = normed / (1.0 + np.exp(-normed))

    diff = np.abs(want - got)
    print(f"norm formula vs native: max={diff.max():.4e} mean={diff.mean():.4e} "
          f"exact={100 * (1 - np.count_nonzero(diff) / diff.size):.3f}%")
    print("row0 want[:6]", want[0, :6])
    print("row0 got [:6]", got[0, :6])
    print("row1 want[:6]", want[1, :6])
    print("row1 got [:6]", got[1, :6])


if __name__ == "__main__":
    main()
