"""Compares the FlashDecoder stage tensors of the native and the reference decoder.

The native executor writes its stage tensors with ``--dump-fd`` and the
reference probe writes the same tensors with ``--stages``.  This script
compares the two sets element by element and writes the result as JSON, so the
comparison can be cited as evidence instead of being a console transcript.

    python tools/compare_fd_stages.py --native <dir> --reference <dir> \
        --out <json> [--frames 2]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# The stage tensors that the reference probe and the native executor produce.
STAGE_KINDS = {
    "fd_early": "LR early projection",
    "fd_in": "decoder input (latent projection + LR)",
    "fd_latproj": "latent projection",
    "fd_key": "normalised key",
    "fd_val": "normalised value",
    "fd_bb": "backbone residual",
    "fd_tp": "temporally projected frames",
    "fd_rf": "refinement residual",
    "fd_attnout": "attention output",
    "fd_sp": "spatial projection output",
}


def load_native(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16
    return raw.view(np.float32)


def compare(native: Path, reference: Path, frames: int) -> list[dict]:
    stages = []
    for index in range(frames):
        for path in sorted(native.glob(f"fd_*_{index:02d}.bin")):
            ref_path = reference / path.name
            if not ref_path.exists():
                continue
            ref = np.fromfile(ref_path, dtype=np.float32)
            nat = load_native(path)
            if ref.size != nat.size:
                stages.append(
                    {"file": path.name, "error": f"size {nat.size} != {ref.size}"}
                )
                continue
            diff = np.abs(nat - ref)
            kind = path.name.split("_")[1]
            stages.append(
                {
                    "file": path.name,
                    "kind": STAGE_KINDS.get(kind, kind),
                    "count": int(ref.size),
                    "max_abs": float(diff.max()),
                    "mean_abs": float(diff.mean()),
                    "ref_rms": float(np.sqrt((ref**2).mean())),
                }
            )
    return stages


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=2)
    parser.add_argument("--case", default="B1")
    args = parser.parse_args()

    stages = compare(args.native, args.reference, args.frames)
    report = {
        "case": args.case,
        "native_dir": str(args.native),
        "reference_dir": str(args.reference),
        "stages": stages,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for stage in stages:
        if "error" in stage:
            print(f"{stage['file']}: {stage['error']}")
            continue
        print(
            f"{stage['file']}: max_abs={stage['max_abs']:.6g} "
            f"mean_abs={stage['mean_abs']:.6g} ref_rms={stage['ref_rms']:.6g} "
            f"({stage['kind']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
