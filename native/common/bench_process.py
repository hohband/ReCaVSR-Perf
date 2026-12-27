"""Run a native benchmark with independent GPU/RSS sampling and preserve raw output."""
from __future__ import annotations
import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

import psutil


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json-out", type=Path, required=True)
    p.add_argument("--stdout", type=Path, required=True)
    p.add_argument("--stderr", type=Path, required=True)
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    for path in (args.json_out, args.stdout, args.stderr):
        if path.exists():
            raise FileExistsError(path)
    cmd = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if not cmd:
        raise ValueError("empty command")
    start_used = None
    samples = []
    rss_samples = []
    stop = threading.Event()
    proc = subprocess.Popen(cmd, stdout=args.stdout.open("wb"), stderr=args.stderr.open("wb"))
    ps = psutil.Process(proc.pid)
    def sampler():
        nonlocal start_used
        while not stop.wait(0.05):
            try:
                out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True).strip()
                used, util = [float(x.strip()) for x in out.split(",")]
                rss = ps.memory_info().rss / 2**20
                samples.append((time.perf_counter(), used, util))
                rss_samples.append(rss)
                if start_used is None:
                    start_used = used
            except (subprocess.CalledProcessError, psutil.Error):
                pass
    thread = threading.Thread(target=sampler, daemon=True)
    t0 = time.perf_counter()
    thread.start()
    rc = proc.wait()
    elapsed = time.perf_counter() - t0
    stop.set();thread.join(1)
    result = {"command": cmd, "returncode": rc, "wall_s": elapsed,
              "gpu": {"start_used_mib": start_used, "peak_used_mib": max((x[1] for x in samples), default=None),
                      "end_used_mib": samples[-1][1] if samples else None, "samples": len(samples)},
              "host": {"peak_rss_mib": max(rss_samples, default=None), "samples": len(rss_samples)}}
    args.json_out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
