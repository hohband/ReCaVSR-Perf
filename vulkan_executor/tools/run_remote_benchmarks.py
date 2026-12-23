"""Deploy and run the partial native Vulkan GEMM/weight-streaming benchmarks on win-6800xt.

Explicit scope: this automates the verified sub-pipeline benchmarks, NOT full B1 inference.
"""
from __future__ import annotations
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REMOTE = "win-6800xt"
RDIR = "C:\\recavsr_vk_opt"


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-weights-transfer", action="store_true")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmups", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "vulkan_executor/evidence/repro_remote")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    run(["ssh", "-o", "BatchMode=yes", REMOTE, "powershell -Command \"New-Item -ItemType Directory -Force C:\\recavsr_vk_opt | Out-Null\""])
    files = [
        ROOT / "vulkan_executor/prebuilt/vk_gemm_bench.exe",
        ROOT / "vulkan_executor/prebuilt/vk_probe.exe",
        ROOT / "vulkan_executor/spv/gemm_fp16.spv",
        ROOT / "vulkan_executor/pack/single_a_fp16.bin",
        ROOT / "vulkan_executor/pack/single_b_fp16.bin",
    ]
    if not args.skip_weights_transfer:
        files += [
            ROOT / "vulkan_executor/pack/dit_linear_fp16_bt_8src.bin",
            ROOT / "vulkan_executor/pack/vk_weights_manifest_8src.txt",
        ]
    for f in files:
        run(["scp", str(f), f"{REMOTE}:C:/recavsr_vk_opt/{f.name}"])

    # Remote runner script.
    script = args.out_dir / "remote_runner.ps1"
    # Generate self-contained remote commands without hardcoded external dependencies.
    text = r'''$ErrorActionPreference = 'Continue'
$env:PATH = 'C:\Windows\system32;C:\Windows'
Set-Location C:\recavsr_vk_opt
& .\vk_probe.exe C:\recavsr_vk_opt\probe_remote.json
& .\vk_gemm_bench.exe --mode single --spv .\gemm_fp16.spv --a .\single_a_fp16.bin --b .\single_b_fp16.bin --M 7200 --N 9216 --K 3072 --reps 20 --warmups 2 --runs 5 --json .\single_qkv.json --out .\single_c.bin
'''
    text += f'''$job = Start-Job -ScriptBlock {{
    $max = 0.0
    while ($true) {{
        try {{
            $c = Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction Stop
            $s = ($c.CounterSamples | Measure-Object -Property CookedValue -Sum).Sum
            if ($s -gt $max) {{ $max = $s; [System.IO.File]::WriteAllText('C:\\recavsr_vk_opt\\max_ded.txt', [string][uint64]$max) }}
        }} catch {{}}
        Start-Sleep -Milliseconds 150
    }}
}}
$sw = [Diagnostics.Stopwatch]::StartNew()
& .\\vk_gemm_bench.exe --mode stream --spv .\\gemm_fp16.spv --weight-file .\\dit_linear_fp16_bt_8src.bin --manifest .\\vk_weights_manifest_8src.txt --active-layers 30 --warmups {args.warmups} --runs {args.runs} --budget-bytes 8589934592 --json .\\stream_result.json
$rc = $LASTEXITCODE
$sw.Stop()
Stop-Job $job -ErrorAction SilentlyContinue; Remove-Job $job -Force -ErrorAction SilentlyContinue
Write-Output "stream rc=$rc wall_s=$($sw.Elapsed.TotalSeconds)"
if ($rc -ne 0) {{ exit $rc }}
'''
    script.write_text(text, encoding="ascii")
    run(["scp", str(script), f"{REMOTE}:C:/recavsr_vk_opt/remote_runner.ps1"])
    run(["ssh", "-o", "BatchMode=yes", REMOTE, f"powershell -ExecutionPolicy Bypass -File {RDIR}\\remote_runner.ps1"])
    for name in ("probe_remote.json", "single_qkv.json", "stream_result.json", "max_ded.txt"):
        run(["scp", f"{REMOTE}:C:/recavsr_vk_opt/{name}", str(args.out_dir / name)])
    print("Downloaded partial Vulkan benchmark evidence to", args.out_dir)


if __name__ == "__main__":
    main()
