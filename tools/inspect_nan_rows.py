"""List the rows that contain NaN in a native dump.

    python tools/inspect_nan_rows.py --file <bin> [--hidden 3072]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--hidden", type=int, default=3072)
    parser.add_argument("--tokens-per-latent", type=int, default=1200)
    parser.add_argument("--token-w", type=int, default=40)
    args = parser.parse_args()

    bits = np.fromfile(args.file, dtype=np.uint16)
    values = (bits.astype(np.uint32) << 16).view(np.float32).reshape(-1, args.hidden)
    bad = np.isnan(values).any(axis=1)
    rows = np.flatnonzero(bad)
    print(f"rows with nan: {rows.size} / {values.shape[0]}")
    for t in rows[:20]:
        frame = t // args.tokens_per_latent
        spatial = t % args.tokens_per_latent
        print(f"  t={t:6d} frame={frame} y={spatial // args.token_w:2d} x={spatial % args.token_w:2d}")
    if rows.size:
        frames = rows // args.tokens_per_latent
        ys = (rows % args.tokens_per_latent) // args.token_w
        xs = rows % args.tokens_per_latent % args.token_w
        print(f"frames: {sorted(set(frames.tolist()))}")
        print(f"y range: {ys.min()}..{ys.max()}   x range: {xs.min()}..{xs.max()}")


if __name__ == "__main__":
    main()
