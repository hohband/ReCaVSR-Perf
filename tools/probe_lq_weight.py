"""Verify the packed LQ convolution weights against the native conv1 output.

The native executor dumps the im2col row 0 of convolution 1 and the raw
convolution output.  This script recomputes the convolution with the packed
``dit.lq.conv1.weight_gemm`` matrix and reports whether the packed K order
matches the reference convolution.

    python tools/probe_lq_weight.py --pack <pack> --native <lq dir>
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

    weight = tensor("dit.lq.conv1.weight_gemm").astype(np.float32)   # [2048, 27648]
    bias = tensor("dit.lq.conv1.bias").astype(np.float32)             # [2048]
    a = np.fromfile(args.native / "lq_im2col_row0.bin", dtype=np.uint16)
    a = (a.astype(np.uint32) << 16).view(np.float32)

    conv1 = np.fromfile(args.native / "lq_conv1_raw_f0.bin", dtype=np.uint16)
    conv1 = (conv1.astype(np.uint32) << 16).view(np.float32).reshape(-1, 2048)

    want = weight @ a + bias
    got = conv1[0]
    diff = np.abs(want - got)
    print(f"conv1 row0: max_abs={diff.max():.6e} mean_abs={diff.mean():.6e} "
          f"want_absmax={np.abs(want).max():.4f} got_absmax={np.abs(got).max():.4f} "
          f"exact={100 * (1 - np.count_nonzero(diff) / diff.size):.3f}%")
    print(f"  want[:6] = {want[:6]}")
    print(f"  got [:6] = {got[:6]}")

    # Alternative K orders, to identify the packed layout if it differs.
    w5 = tensor("dit.lq.conv1.weight")  # [2048, 768, 4, 3, 3]
    variants = {
        "tap,kh,kw,in (packed)": weight,
        "kh,kw,in,tap": w5.transpose(0, 2, 3, 4, 1).reshape(2048, -1),
        "tap,kh,kw,in but in=(ph,pw,c)": w5.permute(0, 2, 3, 1, 4).reshape(2048, -1),
    }
    for name, matrix in variants.items():
        cand = matrix.astype(np.float32) @ a + bias
        d = np.abs(cand - got)
        print(f"  variant {name:32s} max_abs={d.max():.4e} mean_abs={d.mean():.4e}")


if __name__ == "__main__":
    main()
