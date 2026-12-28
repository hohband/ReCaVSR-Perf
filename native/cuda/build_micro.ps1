$ErrorActionPreference='Stop'
$vs='C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
$nvcc='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe'
$out="$PSScriptRoot\..\..\build\native-cuda";New-Item -ItemType Directory -Path $out -Force|Out-Null
$exe="$out\recavsr_cuda_micro.exe"
$cmd="`"$vs`" >nul && `"$nvcc`" -O3 -std=c++17 -arch=sm_120 --cudart=static -Xcompiler /MT,/EHsc,/Zc:__cplusplus,/utf-8 `"$PSScriptRoot\microbench.cu`" `"$PSScriptRoot\kernels.cu`" `"$PSScriptRoot\gemm128.cu`" `"$PSScriptRoot\gemm_wide.cu`" `"$PSScriptRoot\gemm_ultra.cu`" `"$PSScriptRoot\attention.cu`" `"$PSScriptRoot\attention_warp.cu`" `"$PSScriptRoot\cross_warp.cu`" -o `"$exe`""
& cmd.exe /d /s /c $cmd
if($LASTEXITCODE-ne 0){throw "nvcc $LASTEXITCODE"}
