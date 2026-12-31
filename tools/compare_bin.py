"""Compare two BF16 dumps element by element.

    python tools/compare_bin.py --native <file> --reference <file> [--hidden 3072]

Reports the maximum/mean absolute deviation, the relative deviation and the
worst tokens so a sparse divergence can be localised.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def bf16_to_float(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--hidden", type=int, default=3072)
    parser.add_argument("--tokens-per-latent", type=int, default=1200)
    parser.add_argument("--token-w", type=int, default=40)
    args = parser.parse_args()

    got = bf16_to_float(np.fromfile(args.native, dtype=np.uint16)).reshape(-1, args.hidden)
    want = bf16_to_float(np.fromfile(args.reference, dtype=np.uint16)).reshape(-1, args.hidden)
    n = min(len(got), len(want))
    diff = np.abs(got[:n] - want[:n])
    scale = float(np.abs(want[:n]).max())
    per_token = diff.max(axis=1)
    print(f"tokens={n} max={diff.max():.4e} mean={diff.mean():.4e} ref_max={scale:.4f} "
          f"rel={diff.max() / max(scale, 1e-9):.3e} "
          f"exact={100 * (1 - np.count_nonzero(diff) / diff.size):.2f}%")
    print(f"tokens with error > 1.0: {(per_token > 1.0).sum()} / {n}")
    bad = np.argsort(per_token)[-10:][::-1]
    for t in bad:
        frame = t // args.tokens_per_latent
        spatial = t % args.tokens_per_latent
        print(f"  t={t:6d} frame={frame} y={spatial // args.token_w:2d} "
              f"x={spatial % args.token_w:2d} err={per_token[t]:.4e}")


if __name__ == "__main__":
    main()
