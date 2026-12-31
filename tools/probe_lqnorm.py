"""Infer the effective RMS scale the native channel norm actually used.

The native executor dumps the raw convolution output and the normalised one;
this script solves silu(n) = observed for n and compares the implied 1/rms
with the value the reference definition requires.

    python tools/probe_lqnorm.py --dir <lq dump dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def bf16(path: Path) -> np.ndarray:
    bits = np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16
    return bits.view(np.float32)


def solve_silu(y: float) -> float:
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        s = mid / (1.0 + np.exp(-mid))
        if s < y:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True)
    args = parser.parse_args()

    raw = bf16(args.dir / "lq_conv1_raw_f0.bin").reshape(-1, 2048).astype(np.float64)
    nrm = bf16(args.dir / "lq_conv1_f0.bin").reshape(-1, 2048).astype(np.float64)
    rows = min(raw.shape[0], 4)
    for row in range(rows):
        r = raw[row]
        n = nrm[row]
        sumsq = float((r * r).sum())
        inv_true = 1.0 / np.sqrt(sumsq / 2048.0 + 1e-6)
        print(f"row {row}: sumsq={sumsq:.4f} inv_true={inv_true:.6f} raw_absmax={np.abs(r).max():.4f}")
        for c in (0, 1, 2, 3, 100, 500, 1500):
            v = r[c]
            if v == 0.0:
                continue
            implied = solve_silu(float(n[c])) / v
            print(f"   c={c:5d} raw={v:+.5f} implied_inv={implied:+.6f} "
                  f"ratio={implied / inv_true:.4f} implied_sum={1.0 / (implied ** 2) * 2048:.1f}")


if __name__ == "__main__":
    main()
