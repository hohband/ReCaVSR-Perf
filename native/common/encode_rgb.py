"""Encode a native B1 RGB result with the baseline H.264 policy."""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
from fractions import Fraction
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from recavsr_infer.video import write_video
from benchmarks.scripts.common import array_sha256, sha256_file


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists() or args.report.exists():
        raise FileExistsError("output/report exists")
    frames = np.fromfile(args.input, dtype=np.uint8).reshape(61, 960, 1280, 3)
    t0 = time.perf_counter()
    write_video(args.output, frames, Fraction(25, 1))
    elapsed = time.perf_counter() - t0
    report = {"input": str(args.input), "input_sha256": array_sha256(frames),
              "output": str(args.output), "output_sha256": sha256_file(args.output),
              "frames": 61, "height": 960, "width": 1280, "fps": "25",
              "codec": "libx264", "crf": 18, "preset": "medium", "pixel_format": "yuv420p",
              "audio": "not copied", "encode_s": elapsed}
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
