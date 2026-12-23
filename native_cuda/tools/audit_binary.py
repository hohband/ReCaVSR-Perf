"""Runtime + static dependency audit for recavsr_native_cuda.exe, including no-PTX-JIT inference."""
from __future__ import annotations
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))
from common import compare_videos, load_png_sequence, sha256_file  # noqa: E402

BANNED = ("cublas", "cudnn", "nvinfer", "onnxruntime", "torch", "triton", "python3", "python11", "msvcp140", "vcruntime140")


def run_dumpbin(args: list[str]) -> str:
    bat = ROOT / "native_cuda/build/_audit_one.cmd"
    bat.write_text(
        '@echo off\r\ncall "C:\\Program Files\\Microsoft Visual Studio\\2022\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat"\r\n'
        + "dumpbin " + " ".join(args) + "\r\n",
        encoding="ascii",
    )
    p = subprocess.run(["cmd", "/c", str(bat)], cwd=ROOT, capture_output=True, text=True)
    bat.unlink(missing_ok=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr + p.stdout)
    return p.stdout


def main() -> None:
    exe = ROOT / "native_cuda/build/recavsr_native_cuda.exe"
    ev_dir = ROOT / "native_cuda/evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    deps = run_dumpbin(["/dependents", str(exe)])
    imps = run_dumpbin(["/imports", str(exe)])
    (ev_dir / "dumpbin_dependents.txt").write_text(deps, encoding="utf-8", errors="replace")
    (ev_dir / "dumpbin_imports.txt").write_text(imps, encoding="utf-8", errors="replace")
    import_lines = [line.strip() for line in imps.splitlines() if ".dll" in line.lower()]
    dll_imports = sorted(set(line.split()[0].lower() for line in import_lines))
    bad_static = [d for d in dll_imports if any(b in d for b in BANNED)]

    cuda_bin = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin")
    for flag, out in (("--list-elf", "cuobjdump_elf.txt"), ("--list-ptx", "cuobjdump_ptx.txt")):
        p = subprocess.run([str(cuda_bin / "cuobjdump.exe"), flag, str(exe)], capture_output=True, text=True)
        (ev_dir / out).write_text(p.stdout + p.stderr, encoding="utf-8")

    out_dir = ROOT / "native_cuda/outputs/audit_nojit"
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / "out"
    cmd = [str(exe), "--pack-dir", str(ROOT / "native_cuda/pack"), "--warmups", "1", "--runs", "3", "--output-prefix", str(prefix), "--json", str(out_dir / "native.json")]
    env = dict(os.environ)
    env["PATH"] = r"C:\Windows\system32;C:\Windows"
    env["CUDA_DISABLE_PTX_JIT"] = "1"
    for k in ("NATIVE_DEBUG_DUMP", "NATIVE_DEBUG_FD", "NATIVE_SYNC_DEBUG"):
        env.pop(k, None)
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(out_dir / "stdout.log", "wb"), stderr=open(out_dir / "stderr.log", "wb"))
    modules: set[str] = set()
    ps = psutil.Process(proc.pid)
    while proc.poll() is None:
        try:
            for m in ps.memory_maps():
                if m.path.lower().endswith(".dll"):
                    modules.add(m.path)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        time.sleep(0.03)
    rc = proc.wait()
    wall = time.perf_counter() - t0
    if rc != 0:
        raise SystemExit(f"no-JIT run failed rc={rc}; see {out_dir}/stderr.log")

    native = json.loads((out_dir / "native.json").read_text())
    ref = load_png_sequence(ROOT / "benchmarks/reference/B1/frames")
    shas, quals = [], []
    for i in range(3):
        p = Path(f"{prefix}.steady_{i}.u8")
        arr = np.fromfile(p, dtype=np.uint8).reshape(ref.shape)
        shas.append(hashlib.sha256(arr.tobytes()).hexdigest())
        s = compare_videos(arr, ref)["summary"]
        quals.append({"psnr_y_mean": s["psnr_y"]["mean"], "psnr_y_min": s["psnr_y"]["min"], "ssim_y_mean": s["ssim_y"]["mean"], "rgb_psnr_mean": s["psnr_rgb"]["mean"]})
        p.unlink()
        Path(str(p) + ".latents_bf16").unlink(missing_ok=True)
    dll_names = sorted(Path(m).name.lower() for m in modules)
    bad_dynamic = [n for n in dll_names if any(b in n for b in BANNED)]
    nvidia_modules = [m for m in sorted(modules) if any(k in Path(m).name.lower() for k in ("nvcuda", "nvml", "nvidia", "cudart", "nvfat"))]

    report = {
        "binary_sha256": sha256_file(exe),
        "dumpbin_dependents": deps,
        "imported_dlls": dll_imports,
        "static_banned_imports": bad_static,
        "cuobjdump_elf": (ev_dir / "cuobjdump_elf.txt").read_text(),
        "cuobjdump_ptx": (ev_dir / "cuobjdump_ptx.txt").read_text(),
        "clean_runtime_path": env["PATH"],
        "CUDA_DISABLE_PTX_JIT": "1",
        "no_jit_run_returncode": rc,
        "no_jit_wall_s": wall,
        "loaded_modules_count": len(dll_names),
        "nvidia_driver_modules_loaded": nvidia_modules,
        "loaded_dll_names": dll_names,
        "dynamic_banned_modules": bad_dynamic,
        "output_sha256_3_runs": shas,
        "all_sha256_identical": len(set(shas)) == 1,
        "quality": quals,
        "pass": (not bad_static and not bad_dynamic and len(set(shas)) == 1 and all(q["psnr_y_mean"] >= 42.99 and q["ssim_y_mean"] >= 0.9940 for q in quals)),
    }
    (ev_dir / "runtime_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["binary_sha256", "imported_dlls", "nvidia_driver_modules_loaded", "output_sha256_3_runs", "all_sha256_identical", "pass"]}, indent=2))


if __name__ == "__main__":
    main()
