"""Compare the native and reference DiT tensors in causal order.

    python tools/compare_hidden.py --native <dir> --reference <dir>

The order matters: patch_hidden -> lqcond -> hidden_in -> hidden_out_00 ... so the
first divergent tensor identifies the stage that breaks.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def bf16_to_float(bits: np.ndarray) -> np.ndarray:
    u = bits.astype(np.uint32) << 16
    return u.view(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()

    order = ["patch_hidden", "lqcond", "hidden_in"]
    order += [f"hidden_out_{i:02d}" for i in range(30)]

    worst_name, worst_rel = None, 0.0
    for name in order:
        ref_path = args.reference / f"{name}_step0.bin"
        nat_path = args.native / f"{name}_step0.bin"
        if not ref_path.exists() or not nat_path.exists():
            continue
        ref = bf16_to_float(np.fromfile(ref_path, dtype=np.uint16))
        got = bf16_to_float(np.fromfile(nat_path, dtype=np.uint16))
        if got.shape != ref.shape:
            print(f"{name:20s} shape mismatch {got.shape} vs {ref.shape}")
            continue
        diff = np.abs(got - ref)
        scale = float(np.abs(ref).max())
        bad = int(np.count_nonzero(diff))
        rel = diff.max() / max(scale, 1e-9)
        exact = 1.0 - bad / diff.size
        print(
            f"{name:20s} {'OK  ' if bad == 0 else 'DIFF'} "
            f"max_abs={diff.max():.6e} mean_abs={diff.mean():.6e} "
            f"ref_max={scale:.4f} mismatch={bad}/{diff.size} "
            f"rel={rel:.3e} exact={exact * 100:.3f}%"
        )
        if rel > worst_rel:
            worst_rel, worst_name = rel, name

    print(f"\nWorst relative deviation: {worst_name} ({worst_rel:.3e})")


if __name__ == "__main__":
    main()
