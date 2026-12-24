"""Compare native-executor validation dumps (.f32 raw) with the PyTorch stage dumps (.npy).

Usage: compare_dumps.py <torch_dump_dir> <native_dump_dir> [--name-map bb0=block0 ...]
Prints per-tensor max|diff|, mean|diff|, RMS(ref) and a relative error; exit code 0.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ALIAS = {  # native name -> torch dump name
    "bb0": "block0", "bb11": "block11", "rf0": "block0_rf", "rf1": "block1_rf",
}


def torch_name(native: str) -> str:
    # dec0_bb0_out -> dec0_block0_out ; dec0_rf0_out -> dec1_block0_out (torch dumps refinement under step key 1)
    if "_bb" in native:
        return native.replace("_bb", "_block")
    return native


def main() -> None:
    tdir, ndir = Path(sys.argv[1]), Path(sys.argv[2])
    rows = []
    for nf in sorted(ndir.glob("*.f32")):
        name = nf.stem
        tf = tdir / (torch_name(name) + ".npy")
        if not tf.exists():
            rows.append((name, "no torch dump", None, None, None))
            continue
        ref = np.load(tf).reshape(-1).astype(np.float64)
        got = np.fromfile(nf, dtype=np.float32).astype(np.float64)
        if ref.size != got.size:
            rows.append((name, f"size mismatch {got.size} vs {ref.size}", None, None, None))
            continue
        d = np.abs(got - ref)
        rms = float(np.sqrt(np.mean(ref ** 2))) + 1e-30
        rows.append((name, "ok", float(d.max()), float(d.mean()), float(np.sqrt(np.mean(d ** 2)) / rms)))
    print(f"{'tensor':48s} {'status':12s} {'max|d|':>10s} {'mean|d|':>10s} {'rel_rms':>10s}")
    for r in rows:
        if r[2] is None:
            print(f"{r[0]:48s} {r[1]:12s}")
        else:
            print(f"{r[0]:48s} {'ok':12s} {r[2]:10.4g} {r[3]:10.4g} {r[4]:10.4g}")
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps([list(r) for r in rows], indent=1))


if __name__ == "__main__":
    main()
