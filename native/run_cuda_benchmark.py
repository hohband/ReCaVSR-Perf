"""Run the native CUDA executor with independent driver-memory sampling."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import threading
import time


def used_mib():
    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"
    ], text=True)
    return float(output.strip().splitlines()[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--env", action="append", default=[])
    args = parser.parse_args()
    if args.output_dir.exists() or args.out.exists():
        raise FileExistsError("Benchmark output already exists")
    env = os.environ.copy()
    for item in args.env:
        key, value = item.split("=", 1)
        env[key] = value
    command = [
        str(args.exe), "--pack", str(args.pack), "--input", str(args.input),
        "--output-dir", str(args.output_dir), "--warmups", str(args.warmups),
        "--runs", str(args.runs),
    ]
    result = {
        "command": command,
        "environment": {item.split("=", 1)[0]: item.split("=", 1)[1] for item in args.env},
        "warmups": args.warmups,
        "runs": args.runs,
        "process_start_s": None,
        "memory": {},
    }
    before = used_mib()
    samples = []
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            try:
                samples.append(used_mib())
            except Exception:
                pass
            stop.wait(0.05)

    started = time.perf_counter()
    process = subprocess.Popen(command, env=env)
    result["pid"] = process.pid
    result["process_start_s"] = time.perf_counter() - started
    thread = threading.Thread(target=sample)
    thread.start()
    try:
        code = process.wait()
    finally:
        stop.set()
        thread.join()
    after = used_mib()
    result["return_code"] = code
    result["wall_s"] = time.perf_counter() - started
    result["memory"] = {
        "before_total_used_mib": before,
        "after_total_used_mib": after,
        "samples": len(samples),
        "external_peak_total_used_mib": max(samples, default=after),
        "min_free_mib": 16310.5625 - max(samples, default=after),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
