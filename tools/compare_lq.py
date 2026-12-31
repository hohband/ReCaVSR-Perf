"""Compare the native and reference LQ conditioning stage by stage.

    python tools/compare_lq.py --native <lq dir> --reference <lq ref dir>

Stage pairs (native dump name, reference dump name):
    lq_unsh_f0      <- lq_unsh_f0    pixel unshuffle
    lq_conv1_raw_f0 <- lq_conv1_f0   convolution 1 (before the channel norm)
    lq_conv1_f0     <- lq_act1_f0    channel norm + SiLU of convolution 1
    lq_conv2_raw_f0 <- lq_conv2_f0   convolution 2 (before the channel norm)
    lq_conv2_f0     <- lq_act2_f0    channel norm + SiLU of convolution 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

STAGES = [
    ("lq_unsh_f0", "lq_unsh_f0", 768),
    ("lq_conv1_raw_f0", "lq_conv1_f0", 2048),
    ("lq_conv1_f0", "lq_act1_f0", 2048),
    ("lq_conv2_raw_f0", "lq_conv2_f0", 3072),
    ("lq_conv2_f0", "lq_act2_f0", 3072),
]


def bf16(path: Path) -> np.ndarray:
    bits = np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16
    return bits.view(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()

    for native_name, reference_name, channels in STAGES:
        native_path = args.native / f"{native_name}.bin"
        reference_path = args.reference / f"{reference_name}.bin"
        if not native_path.exists() or not reference_path.exists():
            print(f"{native_name:16s} <- {reference_name:14s} MISSING")
            continue
        a = bf16(native_path).reshape(-1, channels)
        b = bf16(reference_path).reshape(-1, channels)
        rows = min(len(a), len(b))
        a, b = a[:rows], b[:rows]
        diff = np.abs(a - b)
        sample = max(1, rows // 32)
        corr = float(np.mean([np.corrcoef(a[i], b[i])[0, 1] for i in range(0, rows, sample)]))
        print(
            f"{native_name:16s} <- {reference_name:14s} rows={rows:6d} "
            f"max_abs={diff.max():.4e} mean_abs={diff.mean():.4e} "
            f"ref_absmax={np.abs(b).max():.4f} meancorr={corr:+.5f}"
        )


if __name__ == "__main__":
    main()
