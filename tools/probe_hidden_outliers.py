"""Locate the tokens where the native and reference hidden states diverge.

    python tools/probe_hidden_outliers.py --native <dir> --reference <dir> \
        --step 0 --layer 15

Prints the error distribution over the latent frames and the token grid so a
sparse divergence (a few tokens or channels) can be separated from a global
drift.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

TOKENS_PER_LATENT = 1200
TOKEN_W = 40
TOKEN_H = 30


def bf16_to_float(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--layer", type=int, default=15)
    parser.add_argument("--hidden", type=int, default=3072)
    args = parser.parse_args()

    tag = f"hidden_out_{args.layer:02d}_step{args.step}.bin"
    got = bf16_to_float(np.fromfile(args.native / tag, dtype=np.uint16))
    want = bf16_to_float(np.fromfile(args.reference / tag, dtype=np.uint16))
    hidden = args.hidden
    got = got.reshape(-1, hidden)
    want = want.reshape(-1, hidden)
    diff = np.abs(got - want)
    per_token = diff.max(axis=1)
    per_channel = diff.max(axis=0)

    frames = got.shape[0] // TOKENS_PER_LATENT
    print(f"{tag}: tokens={got.shape[0]} hidden={hidden} frames={frames}")
    print(f"token error: max={per_token.max():.4e} mean={per_token.mean():.4e}")
    print(f"channel error: max={per_channel.max():.4e} mean={per_channel.mean():.4e}")

    bad = np.argsort(per_token)[-12:][::-1]
    print("worst tokens (frame, y, x, max_err, channel):")
    for t in bad:
        frame = t // TOKENS_PER_LATENT
        spatial = t % TOKENS_PER_LATENT
        y, x = spatial // TOKEN_W, spatial % TOKEN_W
        c = int(np.argmax(diff[t]))
        print(f"  t={t:6d} frame={frame} y={y:2d} x={x:2d} err={per_token[t]:.4e} ch={c}")

    grid = per_token.reshape(frames, TOKEN_H, TOKEN_W)
    print("per-frame max error:", " ".join(f"{v:.3e}" for v in grid.max(axis=(1, 2))))
    print("per-row(y) max error of frame 0:")
    print("  ", " ".join(f"{v:.2e}" for v in grid[0].max(axis=1)))
    print("per-col(x) max error of frame 0:")
    print("  ", " ".join(f"{v:.2e}" for v in grid[0].max(axis=0)))
    chan = per_channel.reshape(-1)
    print("worst channels:", np.argsort(chan)[-12:][::-1].tolist())
    worst = bad[0]
    c = int(np.argmax(diff[worst]))
    print(f"worst token {worst} channel {c}: native={got[worst, c]:.6f} ref={want[worst, c]:.6f}")
    print(f"  native row: {got[worst, max(0, c - 3):c + 4]}")
    print(f"  ref    row: {want[worst, max(0, c - 3):c + 4]}")
    big = np.argsort(per_token)[-200:]
    print(f"tokens with error > 1.0: {(per_token > 1.0).sum()} / {len(per_token)}")
    print(f"tokens with error > 0.01: {(per_token > 0.01).sum()} / {len(per_token)}")


if __name__ == "__main__":
    main()
