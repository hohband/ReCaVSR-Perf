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
import threading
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


def _steady_runs(stdout: str) -> list[float]:
    """Returns the steady run times the executor printed, in seconds."""
    times = []
    for line in stdout.splitlines():
        if "steady run" in line:
            times.append(float(line.split(":")[-1].strip().split(" ")[0]))
    return times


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
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="extra argument for the executor, repeatable (for example --int8-weights)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=1,
        help="retry the executor when it fails; the Vulkan backend submits every "
        "dispatch on its own, so the intermittent GPU fault of the batched "
        "submission does not occur any more",
    )
    parser.add_argument(
        "--no-sampler",
        action="store_true",
        help="do not sample the device memory while the executor runs; the "
        "sampler needs a little memory itself, which matters when the "
        "executor already fills the card",
    )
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
    cmd.extend(args.extra_arg)
    print("[native] " + " ".join(cmd), flush=True)
    # The device memory is sampled on its own thread: reading one sample per
    # line of the executor output would sample at the rate the executor
    # prints, which is far too coarse to see the peak.
    peak = {"mib": 0.0}
    sampler = None
    if not args.no_sampler:
        sampler = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-l",
                "1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )

        def sample_memory() -> None:
            for line in sampler.stdout:
                try:
                    peak["mib"] = max(peak["mib"], float(line.strip()))
                except ValueError:
                    pass

        sampler_thread = threading.Thread(target=sample_memory, daemon=True)
        sampler_thread.start()

    # The standard error of the executor is inherited, so that the shell can
    # capture it in the log: a Windows pipe holds only a few kilobytes and the
    # executor would block on a full pipe.
    stdout = ""
    lines = []
    for attempt in range(max(1, args.retries)):
        if raw_out.exists():
            raw_out.unlink()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            lines.append(line)
            print(line, end="", flush=True)
        proc.wait()
        stdout = "".join(lines)
        if proc.returncode == 0:
            break
        print(f"[native] attempt {attempt + 1} failed with {proc.returncode}", flush=True)
    if proc.returncode != 0:
        raise SystemExit(f"native executor failed with {proc.returncode}")
    peak_mib = peak["mib"]
    if sampler is not None:
        sampler.terminate()
        try:
            sampler.wait(timeout=5)
        except subprocess.TimeoutExpired:
            sampler.kill()
    out_bytes = raw_out.read_bytes()
    out_h = int(stdout.split("out_h")[-1].split(",")[0]) if "out_h" in stdout else 0
    # The executor prints the steady timing; the output size comes from the pack.
    out_h = 960 if out_h == 0 else out_h
    out_w = 1280
    produced = np.frombuffer(out_bytes, dtype=np.uint8).reshape(len(frames), out_h, out_w, 3)

    # The steady timing of the executor, so the report carries the same fields
    # as the other backends of the Pareto matrix.
    steady_s = _steady_runs(stdout)
    loop_s = sum(steady_s) / len(steady_s) if steady_s else None
    # The frames per second of the whole clip, the same definition the other
    # backends of the Pareto matrix use.
    fps = len(frames) / loop_s if loop_s else None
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
        "summary": {
            "runs": len(steady_s),
            "loop_s": loop_s,
            "fps": fps,
            "steady_s": steady_s,
            "external_peak_total_mib": peak_mib if peak_mib > 0 else None,
        },
    }
    if args.reference is not None:
        reference = load_png_sequence(args.reference / "frames")
        if reference.shape == produced.shape:
            report["quality_vs_reference"] = compare_videos(produced, reference)
        else:
            report["quality_vs_reference"] = {"error": "shape mismatch"}
        quality = report["quality_vs_reference"].get("summary")
        if quality:
            report["summary"]["quality_vs_reference"] = {
                "psnr_y_mean": quality["psnr_y"]["mean"],
                "psnr_y_min": quality["psnr_y"]["min"],
                "ssim_y_mean": quality["ssim_y"]["mean"],
                "ssim_y_min": quality["ssim_y"]["min"],
            }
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
