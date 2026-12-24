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


SKIP = {  # native dumps whose semantics differ from the same-named torch dump
    "recycle": "torch dump is the pre-step recycle input; native dump is post-step",
}


def torch_name(native: str) -> str:
    parts = native.split("_")
    if parts[0].startswith("dec") and parts[-1] == "lat":
        return native[: -len("_lat")] + "_latent_in"
    if parts[0].startswith("dec") and parts[-1] == "attnproj":
        return native[: -len("_attnproj")] + "_attn_proj"
    return native  # dump_stage_refs.py uses the same names (dec{step}_{bb|rf}{block}_out ...)


def torch_layout(native: str, ref: np.ndarray, tdir: Path) -> np.ndarray | None:
    """Bring the torch dump into the native dump's flat layout (or None if not comparable)."""
    parts = native.split("_")
    if parts[-1] in SKIP:
        return None
    if parts[0].startswith("dec") and parts[-1] == "attn":  # torch [1, H, rows, 64] -> native [rows, H*64]
        return ref.transpose(0, 2, 1, 3)
    if parts[0].startswith("dec") and parts[-1] == "attnproj":  # native dump is post-residual: in + proj
        step = parts[0]
        inp = np.load(tdir / f"{step}_{parts[1]}_in.npy")
        return inp + ref
    if parts[0].startswith("dit") and parts[-1] == "prediction":  # [1,48,T,60,80] -> [T*1200, (py,px,c)=192]
        T = ref.shape[2]
        return ref.reshape(48, T, 30, 2, 40, 2).transpose(1, 2, 4, 3, 5, 0)
    if parts[0].startswith("dec") and parts[-1] == "lat":  # torch [1,48,30,40] -> native [4800,48]
        return ref.reshape(48, 4800).T
    return ref


def main() -> None:
    tdir, ndir = Path(sys.argv[1]), Path(sys.argv[2])
    rows = []
    for nf in sorted(ndir.glob("*.f32")):
        name = nf.stem
        tf = tdir / (torch_name(name) + ".npy")
        if not tf.exists():
            rows.append((name, "no torch dump", None, None, None))
            continue
        ref = torch_layout(name, np.load(tf).astype(np.float64), tdir)
        if ref is None:
            rows.append((name, "skipped (semantics differ)", None, None, None))
            continue
        ref = ref.reshape(-1)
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
