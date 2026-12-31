"""Driver for the native ReCaVSR executors (video decode -> EXE -> score).

    python tools/run_native.py --exe <exe> --pack <pack> --case B1 --json <out.json>

The timed region of the native executor starts from the decoded low resolution
RGB frames, so the MP4 decode and the encode stay outside the measurement.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "benchmarks" / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))

import numpy as np

from common import CASES, array_sha256, compare_videos, load_png_sequence, sha256_file
from recavsr_infer.video import read_video


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--case", default="B1")
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--reference", type=Path, default=None)
    parser.add_argument("--workdir", type=Path, default=Path(r"E:\ReCaVSR_minimax_01\native"))
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    spec = CASES[args.case]
    frames_limit = args.frames if args.frames is not None else spec["frames"]
    work = args.workdir / args.case
    work.mkdir(parents=True, exist_ok=True)

    print("[native] decoding video ...", flush=True)
    frames, rate = read_video(spec["input"], limit=frames_limit)
    height, width = frames.shape[1], frames.shape[2]
    raw_in = work / "input.rgb"
    raw_in.write_bytes(frames.tobytes())

    raw_out = work / "output.rgb"
    if raw_out.exists():
        raw_out.unlink()

    cmd = [
        str(args.exe),
        "--pack", str(args.pack),
        "--input", str(raw_in),
        "--output", str(raw_out),
        "--frames", str(len(frames)),
        "--width", str(width),
        "--height", str(height),
        "--warmup", str(args.warmup),
        "--runs", str(args.runs),
    ]
    print("[native] " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout, flush=True)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        raise SystemExit(f"native executor failed with {proc.returncode}")

    out_bytes = raw_out.read_bytes()
    out_h = int(proc.stdout.split("out_h")[-1].split(",")[0]) if "out_h" in proc.stdout else 0
    # The executor prints the steady timing; the output size comes from the pack.
    out_h = 960 if out_h == 0 else out_h
    out_w = 1280
    produced = np.frombuffer(out_bytes, dtype=np.uint8).reshape(len(frames), out_h, out_w, 3)

    report = {
        "case": args.case,
        "exe": str(args.exe),
        "exe_sha256": sha256_file(args.exe),
        "pack": str(args.pack),
        "pack_sha256": sha256_file(args.pack),
        "input_sha256": sha256_file(raw_in),
        "output_sha256": array_sha256(produced),
        "frames": int(len(frames)),
        "output_shape": list(produced.shape),
    }
    if args.reference is not None:
        reference = load_png_sequence(args.reference / "frames")
        if reference.shape == produced.shape:
            report["quality_vs_reference"] = compare_videos(produced, reference)
        else:
            report["quality_vs_reference"] = {"error": "shape mismatch"}
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[native] wrote {args.json}")
    print(json.dumps({k: v for k, v in report.items() if k != "quality_vs_reference"}, indent=2))
    if "quality_vs_reference" in report and "summary" in report["quality_vs_reference"]:
        s = report["quality_vs_reference"]["summary"]
        print(
            "PSNR-Y mean {:.4f} min {:.4f} (frame {}) | SSIM-Y mean {:.6f} min {:.6f} (frame {})".format(
                s["psnr_y"]["mean"],
                s["psnr_y"]["min"],
                s["psnr_y"]["worst_frame"],
                s["ssim_y"]["mean"],
                s["ssim_y"]["min"],
                s["ssim_y"]["worst_frame"],
            )
        )


if __name__ == "__main__":
    main()
