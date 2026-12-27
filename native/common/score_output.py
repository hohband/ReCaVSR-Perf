"""Score native RGB output with the unmodified baseline metric implementation."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT = ROOT / "benchmarks" / "scripts"
if str(SCRIPT) not in sys.path:
    sys.path.insert(0, str(SCRIPT))
from common import array_sha256, compare_videos


def main():
    p = argparse.ArgumentParser()
    p.add_argument("outputs", type=Path, nargs="+")
    p.add_argument("--reference", type=Path, default=ROOT / "benchmarks/reference/B1/frames.npy")
    p.add_argument("--json-out", type=Path, required=True)
    p.add_argument("--gate", action="store_true")
    args = p.parse_args()
    if args.json_out.exists():
        raise FileExistsError(args.json_out)
    ref = np.load(args.reference)
    rows = []
    hashes = set()
    for path in args.outputs:
        out = np.fromfile(path, dtype=np.uint8)
        if out.size != ref.size:
            raise ValueError(f"{path}: {out.size} != {ref.size}")
        out = out.reshape(ref.shape)
        digest = array_sha256(out)
        hashes.add(digest)
        rows.append({"path": str(path), "bytes": int(out.size), "sha256": digest,
                     "quality": compare_videos(out, ref)})
    result = {"reference": str(args.reference), "reference_sha256": array_sha256(ref),
              "deterministic": len(hashes) == 1, "runs": rows}
    if rows:
        q = rows[0]["quality"]["summary"]
        result["gate"] = {"psnr_y_mean": q["psnr_y"]["mean"], "ssim_y_mean": q["ssim_y"]["mean"],
                          "pass": q["psnr_y"]["mean"] >= 42.99 and q["ssim_y"]["mean"] >= 0.9940}
    args.json_out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"deterministic": result["deterministic"], "hashes": sorted(hashes),
                      "gate": result.get("gate")}, indent=2))
    if args.gate and (not result["deterministic"] or not result["gate"]["pass"]):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
