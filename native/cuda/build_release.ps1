param([string]$OutDir = "$PSScriptRoot\..\..\build\native-cuda")
$ErrorActionPreference = 'Stop'
$vs = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
$nvcc = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe'
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
$exe = Join-Path $OutDir 'recavsr_cuda.exe'
$sources = @('executor.cu','kernels.cu','gemm128.cu','gemm_wide.cu','gemm_ultra.cu','attention.cu','attention_warp.cu','cross_warp.cu','conv.cu','model_ops.cu') | ForEach-Object { "`"$PSScriptRoot\$_`"" }
$cmd = "`"$vs`" >nul && `"$nvcc`" -O3 -std=c++17 -arch=sm_120 --cudart=static -Xcompiler /MT,/EHsc,/Zc:__cplusplus,/utf-8 -lineinfo $($sources -join ' ') -o `"$exe`""
& cmd.exe /d /s /c $cmd
if ($LASTEXITCODE -ne 0) { throw "nvcc failed: $LASTEXITCODE" }
Get-FileHash -Algorithm SHA256 -LiteralPath $exe | Format-List
