"""Check which bilinear variant reproduces OpenCV's INTER_LINEAR upscale.

The reference builds the LQ conditioning with ``cv2.resize(..., INTER_LINEAR)``
on uint8 frames.  The native executor resizes in one FP32 pass.  This script
compares the candidate variants against OpenCV so the native kernel can match
the reference as closely as possible.

    python tools/probe_resize.py --input <raw rgb> --height 240 --width 320
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def _axis(n_in: int, n_out: int):
    """Half-pixel source coordinates, clamped like OpenCV's BORDER_REPLICATE."""
    pos = (np.arange(n_out, dtype=np.float64) + 0.5) * (n_in / n_out) - 0.5
    base = np.floor(pos).astype(np.int64)
    frac = pos - base
    base = np.clip(base, 0, n_in - 2)
    frac = np.where(pos < 0, 0.0, np.where(pos > n_in - 2, 1.0, frac))
    return base, frac


def bilinear_single_pass(src: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """One FP32 pass, rounded once at the end."""
    h, w = src.shape[:2]
    y0, fy = _axis(h, out_h)
    x0, fx = _axis(w, out_w)
    out = np.empty((out_h, out_w, src.shape[2]), dtype=np.float64)
    for c in range(src.shape[2]):
        plane = src[:, :, c].astype(np.float64)
        p00 = plane[np.ix_(y0, x0)]
        p01 = plane[np.ix_(y0, x0 + 1)]
        p10 = plane[np.ix_(y0 + 1, x0)]
        p11 = plane[np.ix_(y0 + 1, x0 + 1)]
        top = p00 * (1 - fx)[None, :] + p01 * fx[None, :]
        bot = p10 * (1 - fx)[None, :] + p11 * fx[None, :]
        out[:, :, c] = top * (1 - fy)[:, None] + bot * fy[:, None]
    return np.clip(np.floor(out + 0.5), 0, 255).astype(np.uint8)


def bilinear_two_pass(src: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Horizontal pass rounded to uint8, then vertical pass rounded to uint8."""
    h, w = src.shape[:2]
    x0, fx = _axis(w, out_w)
    tmp = np.empty((h, out_w, src.shape[2]), dtype=np.uint8)
    for c in range(src.shape[2]):
        plane = src[:, :, c].astype(np.float64)
        row = plane[:, x0] * (1 - fx)[None, :] + plane[:, x0 + 1] * fx[None, :]
        tmp[:, :, c] = np.clip(np.floor(row + 0.5), 0, 255)
    y0, fy = _axis(h, out_h)
    out = np.empty((out_h, out_w, src.shape[2]), dtype=np.uint8)
    for c in range(src.shape[2]):
        plane = tmp[:, :, c].astype(np.float64)
        col = plane[y0] * (1 - fy)[:, None] + plane[y0 + 1] * fy[:, None]
        out[:, :, c] = np.clip(np.floor(col + 0.5), 0, 255)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--out-height", type=int, default=960)
    parser.add_argument("--out-width", type=int, default=1280)
    args = parser.parse_args()

    raw = np.fromfile(args.input, dtype=np.uint8)
    frame = raw[: args.height * args.width * 3].reshape(args.height, args.width, 3)
    ref = cv2.resize(frame, (args.out_width, args.out_height), interpolation=cv2.INTER_LINEAR)
    for name, variant in (
        ("single pass", bilinear_single_pass(frame, args.out_height, args.out_width)),
        ("two pass   ", bilinear_two_pass(frame, args.out_height, args.out_width)),
    ):
        diff = np.abs(variant.astype(np.int16) - ref.astype(np.int16))
        print(
            f"{name}: max={diff.max()} mean={diff.mean():.6f} "
            f"mismatch={int((diff != 0).sum())}/{diff.size} "
            f"over1={int((diff > 1).sum())}"
        )


if __name__ == "__main__":
    main()
