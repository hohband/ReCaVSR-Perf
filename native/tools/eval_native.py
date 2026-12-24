"""Run the native executor on B1 and score it against the frozen PyTorch reference.

Usage: eval_native.py --exe <recavsr_native.exe> --pkg <pkg dir> --input-dir <b1 input dir>
                      --out-dir <results dir> --label <name> [--runs 3] [--warmup 1] [--validate <dir>]

Records: per-run loop times, phase times, output SHA-256 (determinism), external GPU memory peak
(nvidia-smi sampled every 100 ms during the process), quality vs benchmarks/reference/B1
(PSNR-Y / SSIM-Y / RGB-PSNR per frame: mean, min, worst frame), and the exe's JSON report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))

import numpy as np

from common import compare_videos, load_png_sequence, sha256_file, write_json


class SmiSampler(threading.Thread):
    def __init__(self, interval=0.1):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples = []
        self.stop_flag = False

    def run(self):
        while not self.stop_flag:
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,clocks.sm,power.draw",
                     "--format=csv,noheader,nounits"],
                    text=True, timeout=2,
                ).strip()
                mem, util, clk, pwr = [x.strip() for x in out.split(",")]
                self.samples.append((time.time(), int(mem), int(util), int(clk), float(pwr)))
            except Exception:
                pass
            time.sleep(self.interval)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--pkg", type=Path, required=True)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--validate", type=Path, default=None)
    ap.add_argument("--reference-dir", type=Path, default=ROOT / "benchmarks/reference/B1")
    ap.add_argument("--extra-args", default="")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_u8 = args.out_dir / f"{args.label}_frames.u8"
    json_path = args.out_dir / f"{args.label}_native.json"
    cmd = [str(args.exe), "--pkg", str(args.pkg), "--input", str(args.input_dir / "b1_lq_blocks.f32"),
           "--output", str(out_u8), "--json", str(json_path), "--runs", str(args.runs),
           "--warmup", str(args.warmup), "--config", args.label]
    if args.validate:
        args.validate.mkdir(parents=True, exist_ok=True)
        cmd += ["--validate", str(args.validate)]
    if args.extra_args:
        cmd += args.extra_args.split()
    smi = SmiSampler()
    smi.start()
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    smi.stop_flag = True
    smi.join(timeout=2)
    (args.out_dir / f"{args.label}_stdout.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    if proc.returncode != 0:
        print(proc.stdout[-4000:])
        print(proc.stderr[-4000:])
        raise SystemExit(f"native executor failed rc={proc.returncode}")
    report = json.loads(json_path.read_text())
    frames = np.fromfile(out_u8, dtype=np.uint8).reshape(61, 960, 1280, 3)
    report["output_sha256"] = hashlib.sha256(frames.tobytes()).hexdigest()
    ref = load_png_sequence(args.reference_dir / "frames")
    quality = compare_videos(frames, ref)
    report["label"] = args.label
    report["quality_vs_reference"] = quality
    report["process_wall_s"] = wall
    report["exe_sha256"] = sha256_file(args.exe)
    report["package"] = {"manifest_sha256": sha256_file(args.pkg / "recavsr_b1.manifest")}
    pk = json.loads((args.pkg / "pack_report.json").read_text()) if (args.pkg / "pack_report.json").exists() else {}
    if pk:
        report["package"].update({"blob_sha256": pk.get("blob_sha256"), "blob_bytes": pk.get("blob_bytes")})
    report["input_sha256"] = json.loads((args.input_dir / "b1_lq_blocks.json").read_text())["sha256"]
    used = [s[1] for s in smi.samples]
    report["external_smi"] = {
        "samples": len(used),
        "peak_used_mib": max(used) if used else None,
        "start_used_mib": used[0] if used else None,
        "end_used_mib": used[-1] if used else None,
        "sm_clock_median_mhz": statistics.median([s[3] for s in smi.samples]) if smi.samples else None,
    }
    sm = quality["summary"]
    gate = sm["psnr_y"]["mean"] >= 42.99 and sm["ssim_y"]["mean"] >= 0.9940
    report["quality_gate"] = {"psnr_y_threshold": 42.99, "ssim_y_threshold": 0.9940, "passed": bool(gate)}
    write_json(args.out_dir / f"{args.label}_eval.json", report)
    print(json.dumps({
        "label": args.label,
        "steady_loop_s": report["steady_loop_s"],
        "median_s": report["steady_loop_median_s"],
        "fps": report["fps"],
        "dit_prefix_s": report["dit_prefix_s"],
        "dit_body5_s": report["dit_body5_s"],
        "decoder_total_s": report["decoder_total_s"],
        "output_sha256": report["output_sha256"],
        "deterministic": report["deterministic_across_runs"],
        "psnr_y_mean": sm["psnr_y"]["mean"], "psnr_y_min": sm["psnr_y"]["min"], "psnr_y_worst": sm["psnr_y"]["worst_frame"],
        "ssim_y_mean": sm["ssim_y"]["mean"], "ssim_y_min": sm["ssim_y"]["min"], "psnr_rgb": sm["psnr_rgb"]["mean"],
        "mean_abs": sm["mean_abs"]["mean"], "gate_passed": gate,
        "device_min_free_mib": report["device_min_free_mib_during_runs"], "smi_peak_mib": report["external_smi"]["peak_used_mib"],
    }, indent=1))


if __name__ == "__main__":
    main()
