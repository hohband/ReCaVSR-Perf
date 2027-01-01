"""Inspect the raw values of a native dump (NaN / Inf census).

    python tools/inspect_dump.py --file <bin> [--hidden 3072]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--hidden", type=int, default=3072)
    args = parser.parse_args()

    bits = np.fromfile(args.file, dtype=np.uint16)
    values = (bits.astype(np.uint32) << 16).view(np.float32)
    nan = int(np.isnan(values).sum())
    inf = int(np.isinf(values).sum())
    finite = values[np.isfinite(values)]
    print(f"{args.file.name}: rows={values.size} nan={nan} inf={inf} "
          f"finite_max={finite.max() if finite.size else 0:.4f} "
          f"finite_min={finite.min() if finite.size else 0:.4f}")
    if nan:
        rows = np.isnan(values.reshape(-1, args.hidden)).any(axis=1)
        print(f"rows with nan: {int(rows.sum())} / {rows.size}")
        first = int(np.argmax(rows))
        print(f"first bad row {first}: " +
              " ".join(f"{v:.3e}" for v in values.reshape(-1, args.hidden)[first][:8]))


if __name__ == "__main__":
    main()
