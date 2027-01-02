"""Assembles the delivery archive of the native executor.

The archive holds the sources, the build script, the compiled executor, the
tools that drive it and the small evidence files.  The weight pack is not
included: it is 9.7 GB and is rebuilt with tools/pack_weights.py.

    python tools/build_delivery.py --out build/minimax-b1-win64.zip
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The sources and the scripts of the executor.
SOURCE_GLOBS = (
    "native/cuda/build.ps1",
    "native/cuda/include/rcsr/*.hpp",
    "native/cuda/src/*.cu",
    "native/cuda/src/*.cpp",
    "native/cuda/tests/*.cu",
    "native/vulkan/README.md",
    "native/vulkan/build.ps1",
    "native/vulkan/include/rcsrvk/*.hpp",
    "native/vulkan/src/*.cpp",
    "native/vulkan/shaders/*.comp",
    "native/vulkan/shaders/*.glsl",
    "native/vulkan/tests/*.cpp",
    "native/vulkan/tools/*.py",
    "native/vulkan/tools/*.ps1",
)

# The tools that build the pack, drive the executor and score the result.
TOOL_GLOBS = (
    "tools/pack_weights.py",
    "tools/run_native.py",
    "tools/read_pack.py",
    "tools/compare_*.py",
    "tools/fetch_weights.py",
    "tools/diagnose_corrupt_file.py",
    "tools/pack_tensor_shapes.py",
    "tools/pack_weight_budget.py",
    "tools/score_output.py",
    "tools/finish_evidence.py",
    "tools/recheck_all.ps1",
    "tools/update_doc_89.py",
    "tools/probe_fd_reference.py",
    "tools/compare_fd_stages.py",
)

# The evidence of the run: the JSON files and the logs, not the frames.
EVIDENCE_GLOBS = (
    "benchmarks/evidence/20261217_baseline/*.json",
    "benchmarks/evidence/20261217_baseline/README.md",
    "benchmarks/evidence/20261217_baseline/build/*.json",
    "benchmarks/evidence/20270101_recheck/*.json",
    "benchmarks/evidence/20270101_recheck/*.md",
    "benchmarks/evidence/20270101_recheck/*.txt",
    "benchmarks/scripts/pareto_matrix.py",
    "benchmarks/scripts/common.py",
)

DOCS = (
    "docs/原生性能与验收-minimax.md",
    "docs/优化总结报告-20270102.md",
    "README.md",
)

BINARIES = (
    "native/cuda/build/recavsr_cuda.exe",
    "native/cuda/build/test_mma_frag.exe",
    "native/cuda/build/bench_gemm.exe",
    "native/cuda/build/bench_mma.exe",
    "native/vulkan/build/recavsr_vulkan.exe",
    "native/vulkan/build/vk_selftest.exe",
)


def collect(root: Path, patterns) -> list[Path]:
    found = []
    for pattern in patterns:
        found.extend(sorted(root.glob(pattern)))
    return found


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "minimax-b1-win64.zip")
    args = parser.parse_args()

    members = []
    for pattern in SOURCE_GLOBS + TOOL_GLOBS + EVIDENCE_GLOBS + DOCS:
        members.extend(collect(ROOT, (pattern,)))
    for name in BINARIES:
        path = ROOT / name
        if path.is_file():
            members.append(path)

    # The manifest lists every file with its hash so the receiver can verify
    # the archive.
    manifest = {
        "name": "minimax-b1-win64",
        "git_commit": _git_commit(),
        "files": [],
    }
    for path in sorted(set(members)):
        manifest["files"].append(
            {
                "path": path.relative_to(ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(set(members)):
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr(
            "MANIFEST.json",
            json.dumps(manifest, indent=2, ensure_ascii=False),
        )

    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB, {len(members)} files)")
    return 0


def _git_commit() -> str:
    import subprocess

    out = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    )
    return out.stdout.strip()


if __name__ == "__main__":
    raise SystemExit(main())
