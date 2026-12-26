@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;%PATH%"
nvcc -O3 -arch=sm_120 -std=c++17 -cudart static ^
  -Xcompiler="/MT /O2 /EHsc" ^
  --use_fast_math ^
  recavsr_cuda.cu -o recavsr_cuda.exe
if errorlevel 1 exit /b 1
echo === BUILD OK ===
dumpbin /dependents recavsr_cuda.exe
certutil -hashfile recavsr_cuda.exe SHA256
