"""Check the native LQ convolution im2col row against the reference input.

The native executor dumps the im2col row 0 of convolution 1; this script
rebuilds it from the reference pixel-unshuffled tensor so the ordering of the
K axis (tap, kh, kw, channel) can be verified element by element.

    python tools/probe_lq_im2col.py --native <lq dir> --reference <lq ref dir>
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
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()

    unsh = bf16(args.reference / "lq_unsh_f0.bin").reshape(60, 80, 768)
    a = bf16(args.native / "lq_im2col_row0.bin")

    # Rebuild row 0 of the im2col matrix: output position (frame 0, y 0, x 0).
    taps, khs, kws = 4, 3, 3
    expected = np.zeros(taps * khs * kws * 768, dtype=np.float32)
    for tap in range(taps):
        for kh in range(khs):
            for kw in range(kws):
                for c in range(3):
                    for ph in range(16):
                        for pw in range(16):
                            k = (((tap * khs + kh) * kws + kw) * 3 + c) * 256 + ph * 16 + pw
                            y = kh - 1
                            x = kw - 1
                            v = 0.0
                            if 0 <= y < 60 and 0 <= x < 80:
                                v = unsh[y, x, c * 256 + ph * 16 + pw]
                            expected[k] = v
    diff = np.abs(a - expected)
    print(f"im2col row0: n={a.size} max_abs={diff.max():.6e} mean_abs={diff.mean():.6e} "
          f"exact={100 * (1 - np.count_nonzero(diff) / diff.size):.3f}%")
    bad = np.argsort(-diff)[:8]
    for k in bad:
        tap = k // (khs * kws * 3 * 256)
        rem = k % (khs * kws * 3 * 256)
        kh = rem // (kws * 3 * 256)
        rem %= kws * 3 * 256
        kw = rem // (3 * 256)
        rem %= 3 * 256
        c = rem // 256
        rem %= 256
        ph = rem // 16
        pw = rem % 16
        print(f"   k={k} tap={tap} kh={kh} kw={kw} c={c} ph={ph} pw={pw} "
              f"got={a[k]:+.5f} want={expected[k]:+.5f}")


if __name__ == "__main__":
    main()
