"""Recompute the native patch embedding of any step from the packed noise.

    python tools/probe_patch_step.py --pack <pack> --native <hidden dir> --step 1

Rebuilds ``A @ patch_w^T + patch_b`` with A built from the channel-major
``[C][T][H][W]`` noise and compares it with the native dump.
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
    parser.add_argument("--step", type=int, default=1)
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

    noise = tensor(f"noise{args.step}")           # [C][T][H][W]
    weight = tensor("dit.patch_emb.weight_gemm")  # [hidden, C*4]
    bias = tensor("dit.patch_emb.bias")
    ch, frames, lh, lw = noise.shape
    token_h, token_w = lh // 2, lw // 2

    a = np.zeros((frames * token_h * token_w, ch * 4), dtype=np.float32)
    for t in range(frames):
        for ty in range(token_h):
            for tx in range(token_w):
                tok = t * token_h * token_w + ty * token_w + tx
                for c in range(ch):
                    for kh in range(2):
                        for kw in range(2):
                            y, x = 2 * ty + kh, 2 * tx + kw
                            k = (c * 2 + kh) * 2 + kw
                            if y < lh and x < lw:
                                a[tok, c * 4 + kh * 2 + kw] = noise[c, t, y, x]
    want = (a @ weight.T + bias).astype(np.float32)

    got = bf16(args.native / f"patch_hidden_step{args.step}.bin").reshape(-1, weight.shape[0])
    rows = min(len(want), len(got))
    diff = np.abs(want[:rows] - got[:rows])
    print(f"patch_hidden step{args.step}: rows {len(got)}/{len(want)} "
          f"max={diff.max():.4e} mean={diff.mean():.4e} "
          f"exact={100 * (1 - np.count_nonzero(diff) / diff.size):.3f}%")


if __name__ == "__main__":
    main()
