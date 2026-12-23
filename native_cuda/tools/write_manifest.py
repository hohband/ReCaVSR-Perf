"""Write the reproducible SHA-256 manifest for evidence, binaries, pack and sources."""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "benchmarks/evidence/20261223_opt"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(c)
    return h.hexdigest()


def entry(p: Path) -> dict:
    return {"bytes": p.stat().st_size, "sha256": sha(p), "path": str(p.relative_to(ROOT)).replace("\\", "/")}


def main() -> None:
    # Copy final memcheck log if present.
    mc_src = ROOT / "native_cuda/evidence/memcheck.log"
    mc_summary = "not_available"
    mc_pass = None
    mc_completed = False
    if mc_src.exists():
        txt = mc_src.read_text(encoding="utf-8", errors="replace")
        (EV / "cuda_memcheck.log").write_text(txt, encoding="utf-8")
        m = re.findall(r"ERROR SUMMARY:\s*(\d+) errors?", txt)
        if not m and "Manual stop" in txt:
            mc_summary = "manual stop at ~6m45s without sanitizer summary; 0 error lines reported prior to stop; NOT a completed pass"
            mc_pass = None
        if m:
            mc_completed = True
            mc_summary = f"ERROR SUMMARY: {m[-1]} errors"
            mc_pass = (int(m[-1]) == 0)

    files = {}
    for p in sorted(EV.iterdir()):
        if p.is_file() and p.name != "manifest.json":
            files[p.name] = entry(p)

    binaries = [ROOT / "native_cuda/prebuilt/recavsr_native_cuda_sm120.exe", ROOT / "vulkan_executor/prebuilt/vk_gemm_bench.exe",
                ROOT / "vulkan_executor/prebuilt/vk_probe.exe", ROOT / "vulkan_executor/spv/gemm_fp16.spv",
                ROOT / "native_cuda/pack/dit_bf16.pack"]
    bins = {str(p.relative_to(ROOT)).replace("\\", "/"): entry(p) for p in binaries}

    src_globs = ["native_cuda/src/*", "native_cuda/tools/*.py", "native_cuda/build.cmd", "native_cuda/README.md",
                 "vulkan_executor/src/*", "vulkan_executor/shaders/*", "vulkan_executor/tools/*", "vulkan_executor/build.cmd", "vulkan_executor/README.md",
                 "docs/性能优化报告-20261223-other-model-opt.md"]
    sources = {}
    for g in src_globs:
        for p in sorted(ROOT.glob(g)):
            if p.is_file() and "__pycache__" not in str(p):
                sources[str(p.relative_to(ROOT)).replace("\\", "/")] = {"sha256": sha(p), "bytes": p.stat().st_size}

    profiles = {}
    for n in ("cuda_fastest_resident", "cuda_balanced_partial65", "cuda_lowmem_full_stream", "cuda_sim8g_partial33"):
        d = json.loads((EV / f"{n}.json").read_text())
        profiles[n] = {
            "binary_sha256": d["binary"]["sha256"],
            "binary_matches_prebuilt": d["binary"]["sha256"] == bins["native_cuda/prebuilt/recavsr_native_cuda_sm120.exe"]["sha256"],
            "median_loop_s": d["native"]["steady_loop_wall_s"]["median"],
            "quality_all_pass": d["gates"]["quality_all_steady_runs"],
            "determinism_pass": d["gates"]["determinism_3plus_sha256"],
            "sha256_values": d["determinism"]["raw_output_sha256"],
            "budget_ok": d["native"]["budget_ok"],
        }

    manifest = {
        "base_commit": "dcafe7c0259bb4f830d01fb688003b3d772b7a53",
        "branch": "other-model-opt",
        "worktree_isolation": str(ROOT),
        "cuda_native_profiles": profiles,
        "native_cuda_acceptance_pass": all(p["quality_all_pass"] and p["determinism_pass"] and p["binary_matches_prebuilt"] for p in profiles.values()),
        "native_cuda_fastest_beats_trt_fp16": profiles["cuda_fastest_resident"]["median_loop_s"] < 13.5717571,
        "native_cuda_8g_budget_is_simulated_not_real_8gb_card": True,
        "vulkan_full_b1_completed": False,
        "vulkan_scope": "Partial native Vulkan GEMM and 8GiB weight-streaming sub-pipeline benchmarks on real RX 9060 XT; full B1 quality/speed/determinism NOT claimed.",
        "memcheck": {"summary": mc_summary, "pass": mc_pass, "completed": mc_completed},
        "artifacts": bins,
        "evidence_files": files,
        "source_files": sources,
    }
    (EV / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ["native_cuda_acceptance_pass", "native_cuda_fastest_beats_trt_fp16", "memcheck", "vulkan_full_b1_completed"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
