@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
if "%~2"=="" exit /b 1
if exist "%~2" exit /b 1
mkdir "%~2" || exit /b 1
pushd "%~2"
if "%1"=="cuda" (
  nvcc -std=c++17 -O3 -Xcompiler=/MT,/bigobj,/utf-8 --cudart static -gencode arch=compute_120,code=sm_120 -I..\deps\cutlass_library\source\include ..\native\cuda.cu ..\native\gemm.cu ..\native\audit.cpp -o b1.exe -Xptxas=-v || exit /b 1
) else (
  cl /std:c++17 /EHsc /MT /O2 /utf-8 /I..\Vulkan-Headers\include ..\native\vulkan.cpp ..\native\audit.cpp /Fe:b1.exe || exit /b 1
)
dumpbin /dependents b1.exe
certutil -hashfile b1.exe SHA256
popd
