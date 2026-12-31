"""Verify the native im2col row of the body LQ chunk against the reference.

    python tools/probe_lq_body_im2col.py --native <lq dir>

The expected row is rebuilt from the reference pixel-unshuffled frames: the
history frames come from the prefix dump, the new frames from the body dump.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def bf16(path: Path) -> np.ndarray:
    bits = np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16
    return bits.view(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, required=True)
    args = parser.parse_args()

    prefix = bf16(args.native / "lq_unsh_f0_step0.bin").reshape(21, 60, 80, 768)
    body = bf16(args.native / "lq_unsh_f0_step6.bin").reshape(8, 60, 80, 768)
    got = bf16(args.native / "lq_im2col_row0_step6.bin")

    # The global unshuffled frames 18..28: the prefix tail plus the body chunk.
    frames = np.concatenate([prefix[18:21], body], axis=0)      # 11 frames, global 18..28
    base = 18

    expected = np.zeros(27648, dtype=np.float32)
    for tap in range(4):
        gf = base + 1 + tap                              # out_base = next1 - 3 = 19
        for kh in range(3):
            for kw in range(3):
                y = kh - 1
                x = kw - 1
                for c in range(3):
                    for ph in range(16):
                        for pw in range(16):
                            k = (((tap * 3 + kh) * 3 + kw) * 3 + c) * 256 + ph * 16 + pw
                            v = 0.0
                            if 0 <= y < 60 and 0 <= x < 80:
                                v = frames[gf - base, y, x, c * 256 + ph * 16 + pw]
                            expected[k] = v

    diff = np.abs(got - expected)
    print(f"body im2col row0: max_abs={diff.max():.6e} mean_abs={diff.mean():.6e} "
          f"exact={100 * (1 - np.count_nonzero(diff) / diff.size):.3f}%")
    worst = np.argsort(-diff)[:6]
    for k in worst:
        tap = k // 6912
        rest = k % 6912
        kh = rest // 2304
        rest %= 2304
        kw = rest // 768
        rest %= 768
        c = rest // 256
        rest %= 256
        ph = rest // 16
        pw = rest % 16
        print(f"   k={k} tap={tap} kh={kh} kw={kw} c={c} ph={ph} pw={pw} "
              f"got={got[k]:+.5f} want={expected[k]:+.5f}")


if __name__ == "__main__":
    main()
