"""Compare the native RGB output with the frozen reference frames.

    python tools/compare_rgb.py --native <rgb> --reference <dir> --frame 0

Prints the value ranges of both sides plus a per-frame PSNR-Y so a structural
decoder bug can be separated from a small numerical drift.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def read_rgb(path: Path, frames: int, height: int, width: int) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint8)
    return raw.reshape(frames, height, width, 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=61)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--width", type=int, default=1280)
    args = parser.parse_args()

    native = read_rgb(args.native, args.frames, args.height, args.width)
    print(f"native: shape={native.shape} min={native.min()} max={native.max()} mean={native.mean():.2f}")

    ref_path = args.reference / "frames.npy"
    if ref_path.exists():
        reference = np.load(ref_path)
    else:
        candidates = sorted(args.reference.glob("*.npy"))
        if not candidates:
            print("no reference frames found")
            return
        reference = np.load(candidates[0])
    print(f"reference: shape={reference.shape} min={reference.min()} max={reference.max()} "
          f"mean={reference.mean():.2f}")

    n = min(native.shape[0], reference.shape[0])
    for f in (0, 1, 10, 20, 21, 22, 30, 44, 60):
        if f >= n:
            continue
        a = native[f].astype(np.float64)
        b = reference[f].astype(np.float64)
        if b.ndim == 3 and b.shape[-1] == 3:
            y = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
            yr = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
            mse = float(np.mean((y - yr) ** 2))
            psnr = 10 * np.log10(255.0 * 255.0 / max(mse, 1e-9))
            print(f"frame {f:2d}: PSNR-Y={psnr:6.2f} native[0,0]={a[0,0]} ref[0,0]={b[0,0]} "
                  f"native_mean={a.mean():6.2f} ref_mean={b.mean():6.2f}")


if __name__ == "__main__":
    main()
