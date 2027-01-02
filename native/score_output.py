"""Hash, score and summarize native RGB outputs with the baseline metric code."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))

from common import array_sha256, compare_videos, load_png_sequence, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-warmups", action="store_true")
    args = parser.parse_args()
    reference = load_png_sequence(args.reference_dir / "frames")
    files = sorted(args.run_dir.glob("run_*.rgb"), key=lambda p: int(p.stem.split("_")[1]))
    if args.include_warmups:
        files = sorted(args.run_dir.glob("warmup_*.rgb")) + files
    if not files:
        raise FileNotFoundError(f"No RGB runs in {args.run_dir}")
    rows = []
    loops = []
    for path in files:
        frames = np.fromfile(path, dtype=np.uint8)
        if frames.size != reference.size:
            raise ValueError(f"Size mismatch {path}: {frames.size} != {reference.size}")
        frames = frames.reshape(reference.shape)
        report_path = Path(str(path) + ".json")
        timing = json.loads(report_path.read_text()) if report_path.exists() else {}
        quality = compare_videos(frames, reference)
        row = {
            "file": path.name,
            "sha256": array_sha256(frames),
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "timing": timing,
            "quality_vs_reference": quality,
        }
        rows.append(row)
        if "loop_s" in timing:
            loops.append(float(timing["loop_s"]))
        print(
            f"{path.name}: loop={timing.get('loop_s')} s sha256={row['sha256']} "
            f"PSNR-Y={quality['summary']['psnr_y']['mean']:.4f} "
            f"SSIM-Y={quality['summary']['ssim_y']['mean']:.6f}",
            flush=True,
        )
    formal = [row for row in rows if row["file"].startswith("run_")]
    hashes = {row["sha256"] for row in formal}
    result = {
        "run_dir": str(args.run_dir),
        "reference_dir": str(args.reference_dir),
        "runs": rows,
        "summary": {
            "formal_runs": len(formal),
            "deterministic": len(hashes) == 1,
            "formal_sha256": sorted(hashes),
            "loop_s": {
                "values": loops,
                "median": statistics.median(loops) if loops else None,
                "min": min(loops) if loops else None,
                "max": max(loops) if loops else None,
            },
            "quality_gate": {
                "psnr_y_min_required": 42.99,
                "ssim_y_min_required": 0.9940,
                "all_formal_pass": all(
                    row["quality_vs_reference"]["summary"]["psnr_y"]["mean"] >= 42.99
                    and row["quality_vs_reference"]["summary"]["ssim_y"]["mean"] >= 0.9940
                    for row in formal
                ),
            },
        },
    }
    write_json(args.out, result)
    print(json.dumps(result["summary"], indent=2))
    if not result["summary"]["deterministic"] or not result["summary"]["quality_gate"]["all_formal_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
