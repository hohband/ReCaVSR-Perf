"""Finishes the evidence chain after the AMD run: fetches the output, scores it,
refreshes the Pareto matrix and section 8.9 of the report, and rebuilds the
delivery archive.

    python tools/finish_evidence.py --pack <pack> --reference <dir> --steady 428.6 428.7 428.8
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "benchmarks" / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))

PYTHON = sys.executable


def run(args: list[str]) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="win-6800xt")
    parser.add_argument("--remote-dir", default="C:/recavsr/vulkan")
    parser.add_argument("--remote-output", default="output_int8_stream2.rgb")
    parser.add_argument("--local-output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--steady", type=float, nargs="+", required=True)
    args = parser.parse_args()

    remote = f"{args.host}:{args.remote_dir}/{args.remote_output}"
    print(f"+ scp {remote}", flush=True)
    subprocess.run(["scp", "-q", remote, str(args.local_output)], check=True)

    json_path = args.evidence / "vulkan_amd_B1.json"
    run([
        PYTHON, str(ROOT / "tools" / "score_output.py"),
        "--output", str(args.local_output),
        "--reference", str(args.reference),
        "--json", str(json_path),
        "--label", "原生 Vulkan 执行器（RX 9060 XT，INT8 权重 + FFN 流式）",
        "--steady-s", *[str(v) for v in args.steady],
        "--note", "AMD 目标机实测；设备显存为执行器自报的 4.86 GiB（目标机无外部采样器）",
    ])

    run([
        PYTHON, str(ROOT / "benchmarks" / "scripts" / "pareto_matrix.py"),
        "--evidence", str(args.evidence),
        "--native", str(args.evidence / "native_B1.json"),
        "--vulkan", str(args.evidence / "vulkan_B1.json"),
        "--vulkan-amd", str(json_path),
        "--json", str(args.evidence / "pareto_B1.json"),
        "--markdown", str(args.evidence / "pareto_B1.md"),
    ])

    run([
        PYTHON, str(ROOT / "tools" / "update_doc_89.py"),
        "--evidence", str(args.evidence),
        "--notes", str(args.evidence / "notes_89.md"),
    ])

    run([
        PYTHON, str(ROOT / "tools" / "build_delivery.py"),
        "--out", str(ROOT / "build" / "minimax-b1-win64.zip"),
    ])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
