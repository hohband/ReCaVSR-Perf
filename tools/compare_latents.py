"""Compare the native executor's dumped latents with the frozen reference dumps.

    python tools/compare_latents.py --native <dir> --reference <dir>

The reference latents come from benchmarks/scripts/freeze_reference.py (the
PyTorch path); the native dumps are the raw FP32 tensors written by
`recavsr_cuda --dump-latents`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()

    for index in range(6):
        native = args.native / f"latent_{index:02d}.raw"
        reference = args.reference / f"latent_{index:02d}.npy"
        if not native.exists() or not reference.exists():
            print(f"step {index}: missing ({native.exists=}, {reference.exists=})")
            continue
        got = np.fromfile(native, dtype=np.float32)
        want = np.load(reference)
        if got.size != want.size:
            print(f"step {index}: size mismatch {got.size} vs {want.size}")
            continue
        got = got.reshape(want.shape)
        diff = np.abs(got - want)
        scale = np.abs(want).max()
        print(
            f"step {index}: shape={want.shape} max_abs_diff={diff.max():.6e} "
            f"mean_abs_diff={diff.mean():.6e} ref_max={scale:.4f} "
            f"rel={diff.max() / max(scale, 1e-9):.3e}"
        )


if __name__ == "__main__":
    main()
