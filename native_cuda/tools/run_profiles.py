"""Named native CUDA profile runner and quality/determinism evaluator."""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROFILES = {
    "fastest": [],  # all BF16 weights resident; fastest and lowest host-RAM footprint
    "balanced": ["--partial-resident-pct", "65", "--budget-mib", "12288"],  # lower VRAM, still faster than TRT FP16
    "lowest-memory": ["--stream-weights", "--budget-mib", "8192"],  # lowest VRAM; slower than TRT FP16
    "sim8g": ["--partial-resident-pct", "33", "--budget-mib", "8192"],  # explicit SIMULATED 8 GiB budget
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", choices=sorted(PROFILES))
    ap.add_argument("--warmups", type=int, default=2)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--delete-raw", action="store_true")
    ap.add_argument("--exe", type=Path, default=ROOT / "native_cuda/prebuilt/recavsr_native_cuda_sm120.exe")
    args = ap.parse_args()
    cmd = [
        sys.executable, str(ROOT / "native_cuda/tools/run_and_eval.py"),
        "--name", f"repro_{args.profile}", "--exe", str(args.exe),
        "--warmups", str(args.warmups), "--runs", str(args.runs),
    ]
    if args.delete_raw:
        cmd.append("--delete-raw")
    cmd.extend(PROFILES[args.profile])
    raise SystemExit(subprocess.run(cmd, cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
