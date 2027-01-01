"""Scores the raw output of a native executor against the frozen reference.

The executor may run on another machine (the AMD target of the Vulkan backend),
so the frames are fetched first and scored here.  The report has the same
fields as the one tools/run_native.py writes, so the Pareto matrix can read
both.

    python tools/score_output.py --output <raw rgb> --reference <dir> --json <out.json>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "benchmarks" / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))

import numpy as np

from common import array_sha256, compare_videos, load_png_sequence, sha256_file


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True, help="the raw RGB frames")
    parser.add_argument("--reference", type=Path, required=True, help="the reference directory")
    parser.add_argument("--case", default="B1")
    parser.add_argument("--frames", type=int, default=61)
    parser.add_argument("--out-h", type=int, default=960)
    parser.add_argument("--out-w", type=int, default=1280)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--label", default="")
    parser.add_argument("--steady-s", type=float, nargs="*", default=[])
    parser.add_argument("--peak-mib", type=float, default=None)
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    raw = args.output.read_bytes()
    produced = np.frombuffer(raw, dtype=np.uint8).reshape(
        args.frames, args.out_h, args.out_w, 3
    )
    reference = load_png_sequence(args.reference / "frames")
    if reference.shape != produced.shape:
        raise SystemExit(f"shape mismatch: {reference.shape} vs {produced.shape}")

    quality = compare_videos(produced, reference)
    steady = list(args.steady_s)
    loop_s = sum(steady) / len(steady) if steady else None
    report = {
        "case": args.case,
        "label": args.label,
        "note": args.note,
        "output": str(args.output),
        "output_sha256": array_sha256(produced),
        "output_file_sha256": sha256_file(args.output),
        "frames": int(args.frames),
        "output_shape": list(produced.shape),
        "summary": {
            "runs": len(steady),
            "loop_s": loop_s,
            "fps": args.frames / loop_s if loop_s else None,
            "steady_s": steady,
            "external_peak_total_mib": args.peak_mib,
            "quality_vs_reference": {
                "psnr_y_mean": quality["summary"]["psnr_y"]["mean"],
                "psnr_y_min": quality["summary"]["psnr_y"]["min"],
                "ssim_y_mean": quality["summary"]["ssim_y"]["mean"],
                "ssim_y_min": quality["summary"]["ssim_y"]["min"],
            },
        },
        "quality_vs_reference": quality,
    }
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[score] wrote {args.json}")
    s = quality["summary"]
    print(
        "PSNR-Y mean {:.4f} min {:.4f} | SSIM-Y mean {:.6f}".format(
            s["psnr_y"]["mean"], s["psnr_y"]["min"], s["ssim_y"]["mean"]
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
