"""Compare the native and reference DiT tensors for one step.

    python tools/compare_hidden_step.py --native <dir> --reference <dir> --step 1

The reference dump of ``patch_hidden`` uses a four-way index
(``step0-main``, ``step0-recycle``, ``step1-main``, ``step1-recycle``), so the
file name differs from the native one; every other tensor uses the plain
``<tag>_step<N>.bin`` name.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

PATCH_HIDDEN_INDEX = {0: "patch_hidden_step0.bin", 1: "patch_hidden_step2.bin"}


def bf16_to_float(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--layers", type=int, default=30)
    args = parser.parse_args()

    names = ["lqcond", "hidden_in"]
    names += [f"hidden_out_{i:02d}" for i in range(args.layers)]

    def report(label: str, native: Path, reference: Path) -> None:
        if not native.exists() or not reference.exists():
            print(f"{label:22s} MISSING {native.exists()} {reference.exists()}")
            return
        got = bf16_to_float(np.fromfile(native, dtype=np.uint16))
        want = bf16_to_float(np.fromfile(reference, dtype=np.uint16))
        if got.shape != want.shape:
            print(f"{label:22s} shape mismatch {got.shape} vs {want.shape}")
            return
        diff = np.abs(got - want)
        scale = float(np.abs(want).max())
        rel = diff.max() / max(scale, 1e-9)
        exact = 1.0 - np.count_nonzero(diff) / diff.size
        print(
            f"{label:22s} max_abs={diff.max():.6e} mean_abs={diff.mean():.6e} "
            f"ref_max={scale:9.4f} rel={rel:.3e} exact={exact * 100:6.2f}%"
        )

    patch_ref = PATCH_HIDDEN_INDEX.get(args.step)
    if patch_ref is not None:
        report(
            "patch_hidden",
            args.native / f"patch_hidden_step{args.step}.bin",
            args.reference / patch_ref,
        )
    for name in names:
        report(
            name,
            args.native / f"{name}_step{args.step}.bin",
            args.reference / f"{name}_step{args.step}.bin",
        )


if __name__ == "__main__":
    main()
