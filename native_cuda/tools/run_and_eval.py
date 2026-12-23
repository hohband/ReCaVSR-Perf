"""Run the native CUDA executor under a clean runtime PATH and apply unmodified B1 gates."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))
from common import compare_videos, load_png_sequence, nvidia_smi_info, sha256_file  # noqa: E402


def nvidia_smi_used_mib() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
        return float(out.splitlines()[0])
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--exe", type=Path, default=ROOT / "native_cuda/build/recavsr_native_cuda.exe")
    ap.add_argument("--pack-dir", type=Path, default=ROOT / "native_cuda/pack")
    ap.add_argument("--warmups", type=int, default=2)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--extra", nargs="*", default=[], help="Extra native flags (e.g. --stream-weights --budget-mib 8192)")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--delete-raw", action="store_true", help="Delete large raw output files after hashing")
    ap.add_argument("--smi-interval", type=float, default=0.15, help="external nvidia-smi monitor interval; spawning nvidia-smi stalls GPU, use >=1.0s for clean timing")
    args, unknown = ap.parse_known_args()
    args.extra = list(args.extra or []) + list(unknown)

    out_dir = args.out_dir or (ROOT / "native_cuda/outputs" / args.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / "out"
    exe = args.exe.resolve()
    cmd = [
        str(exe), "--pack-dir", str(args.pack_dir.resolve()),
        "--warmups", str(args.warmups), "--runs", str(args.runs),
        "--output-prefix", str(prefix), "--json", str(out_dir / "native_report.json"),
        *args.extra,
    ]
    clean_env = dict(os.environ)
    clean_env["PATH"] = r"C:\Windows\system32;C:\Windows"
    clean_env.pop("NATIVE_DEBUG_DUMP", None)
    clean_env.pop("NATIVE_DEBUG_FD", None)
    clean_env.pop("NATIVE_SYNC_DEBUG", None)

    smi_start = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,clocks.sm,clocks.mem", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    gpu_procs_before = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    mem_samples = []
    stop = threading.Event()

    def mon():
        while not stop.is_set():
            v = nvidia_smi_used_mib()
            if v is not None:
                mem_samples.append(v)
            stop.wait(args.smi_interval)

    th = threading.Thread(target=mon, daemon=True)
    t0 = time.perf_counter()
    th.start()
    with open(out_dir / "stdout.log", "wb") as so, open(out_dir / "stderr.log", "wb") as se:
        proc = subprocess.run(cmd, cwd=ROOT, env=clean_env, stdout=so, stderr=se)
    stop.set(); th.join(timeout=2)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise SystemExit(f"Native executor failed rc={proc.returncode}; see {out_dir / 'stderr.log'}")

    native = json.loads((out_dir / "native_report.json").read_text(encoding="utf-8"))
    ref = load_png_sequence(ROOT / "benchmarks/reference/B1/frames")
    ref_npy = np.load(ROOT / "benchmarks/reference/B1/frames.npy")
    assert np.array_equal(ref, ref_npy), "Frozen PNG frames and frames.npy disagree"

    runs_q = []
    raw_hashes = []
    file_hashes = []
    all_run_gates_pass = True
    first_arr = None
    first_q_summary = None
    quality_compute_runs = 0
    for i in range(args.runs):
        p = Path(f"{prefix}.steady_{i}.u8")
        arr = np.fromfile(p, dtype=np.uint8).reshape(ref.shape)
        h = hashlib.sha256(arr.tobytes()).hexdigest()
        raw_hashes.append(h)
        file_hashes.append({"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256_file(p), "array_sha256": h})
        # Byte-identical steady outputs have mathematically identical quality; avoid repeating
        # 61 float64 Gaussian filter passes per duplicate while still verifying byte equality.
        if first_arr is not None and h == hashlib.sha256(first_arr.tobytes()).hexdigest() and np.array_equal(arr, first_arr):
            summary = dict(first_q_summary)
            summary["quality_gate_pass"] = bool(summary["quality_gate_pass"])
        else:
            q = compare_videos(arr, ref)
            s = q["summary"]
            summary = {
                "psnr_y_mean": s["psnr_y"]["mean"],
                "psnr_y_min": s["psnr_y"]["min"],
                "psnr_y_worst_frame": s["psnr_y"]["worst_frame"],
                "ssim_y_mean": s["ssim_y"]["mean"],
                "ssim_y_min": s["ssim_y"]["min"],
                "rgb_psnr_mean": s["psnr_rgb"]["mean"],
                "mean_abs": s["mean_abs"]["mean"],
                "max_abs": s["max_abs"]["mean"],
            }
            ok = summary["psnr_y_mean"] >= 42.99 and summary["ssim_y_mean"] >= 0.9940
            summary["quality_gate_pass"] = ok
            quality_compute_runs += 1
            if first_arr is None:
                first_arr = arr
                first_q_summary = dict(summary)
        all_run_gates_pass = all_run_gates_pass and bool(summary["quality_gate_pass"])
        runs_q.append(summary)
        if args.delete_raw:
            p.unlink()
            lat = Path(str(p) + ".latents_bf16")
            if lat.exists():
                lat.unlink()

    gpu_procs_after = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    det_ok = len(set(raw_hashes)) == 1
    report = {
        "name": args.name,
        "command": cmd,
        "external_smi_interval_s": args.smi_interval,
        "clean_runtime_path": clean_env["PATH"],
        "python_evaluator": sys.executable,
        "wall_seconds_including_load_write_and_hash": wall,
        "binary": {"path": str(exe.relative_to(ROOT)), "bytes": exe.stat().st_size, "sha256": sha256_file(exe)},
        "input": native_input_manifest(args.pack_dir),
        "reference": {
            "frames_npy_sha256": sha256_file(ROOT / "benchmarks/reference/B1/frames.npy"),
            "array_sha256": hashlib.sha256(ref.tobytes()).hexdigest(),
            "report_sha256": sha256_file(ROOT / "benchmarks/reference/B1/report.json"),
        },
        "native": native,
        "external_nvidia_smi_memory_mib": {
            "samples": len(mem_samples), "start_sample": mem_samples[0] if mem_samples else None,
            "max": max(mem_samples) if mem_samples else None,
            "peak_delta_from_min_sample": (max(mem_samples) - min(mem_samples)) if mem_samples else None,
        },
        "gpu_snapshot": {"smi_start": smi_start, "compute_apps_before": gpu_procs_before, "compute_apps_after": gpu_procs_after, **nvidia_smi_info()},
        "quality_vs_frozen_pytorch_bf16": runs_q,
        "determinism": {"raw_output_sha256": raw_hashes, "all_sha256_identical": det_ok, "native_fnv_identical": native.get("all_steady_fnv_equal")},
        "output_files": file_hashes,
        "gates": {
            "quality_all_steady_runs": all_run_gates_pass,
            "determinism_3plus_sha256": det_ok and args.runs >= 3,
            "trt_fp16_13_572s_speed_gate": (native.get("steady_loop_wall_s", {}).get("median") or 1e9) < 13.572,
        },
        "raw_files_deleted_after_hashing": bool(args.delete_raw),
        "quality_metric_compute_passes": quality_compute_runs,
    }
    (out_dir / "evaluated_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "name": args.name, "loop_median": native["steady_loop_wall_s"]["median"],
        "loop_values": native["steady_loop_wall_s"]["values"], "fps": native["fps_from_loop_median"],
        "alloc_gib": native["allocated_cuda_gib"], "nvml_peak_mib": native["nvml_peak_used_mib"],
        "nvidia_smi_peak_mib": report["external_nvidia_smi_memory_mib"]["max"],
        "quality_run0": runs_q[0] if runs_q else None, "deterministic": det_ok, "gates": report["gates"],
    }, indent=2))


def native_input_manifest(pack_dir: Path) -> dict:
    p = pack_dir / "input_manifest.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    return {"case": d["case"], "input": d["input"], "input_sha256": d["input_sha256"], "seed": d["seed"], "window": d["window"], "height": d["height"], "width": d["width"], "frames": d["frames"]}


if __name__ == "__main__":
    main()
