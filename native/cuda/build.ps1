param(
  [string]$OutDir = "$PSScriptRoot\..\..\build\native-cuda",
  [switch]$SelfTestOnly
)
$ErrorActionPreference = 'Stop'
$vs = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
$nvcc = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe'
if (-not (Test-Path -LiteralPath $vs)) { throw "MSVC environment not found: $vs" }
if (-not (Test-Path -LiteralPath $nvcc)) { throw "CUDA 12.8 not found: $nvcc" }
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
$source = Join-Path $PSScriptRoot 'selftest.cu'
$exe = Join-Path $OutDir 'recavsr_cuda_selftest.exe'
$cmd = "`"$vs`" >nul && `"$nvcc`" -O3 -std=c++17 -arch=sm_120 --cudart=static -Xcompiler /MT,/EHsc,/Zc:__cplusplus,/utf-8 -lineinfo `"$source`" `"$PSScriptRoot\kernels.cu`" `"$PSScriptRoot\gemm128.cu`" `"$PSScriptRoot\gemm_wide.cu`" `"$PSScriptRoot\gemm_ultra.cu`" `"$PSScriptRoot\attention.cu`" `"$PSScriptRoot\attention_warp.cu`" `"$PSScriptRoot\cross_warp.cu`" `"$PSScriptRoot\conv.cu`" -o `"$exe`""
& cmd.exe /d /s /c $cmd
if ($LASTEXITCODE -ne 0) { throw "nvcc failed: $LASTEXITCODE" }
Get-FileHash -Algorithm SHA256 -LiteralPath $exe | Format-List
if (-not $SelfTestOnly) { & $exe; if ($LASTEXITCODE -ne 0) { throw "selftest failed: $LASTEXITCODE" } }
