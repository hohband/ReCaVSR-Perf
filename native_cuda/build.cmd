@echo off
setlocal EnableExtensions
set "ROOT=%~dp0.."
pushd "%ROOT%"
if "%CUDA_HOME%"=="" set "CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
if "%VS_VCVARS%"=="" set "VS_VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if "%CUTLASS_INCLUDE%"=="" set "CUTLASS_INCLUDE=%CD%\third_party\cutlass\include"
call "%VS_VCVARS%" || exit /b 1
set "PATH=%CUDA_HOME%\bin;%PATH%"
if not exist native_cuda\build mkdir native_cuda\build
set "NVCC=%CUDA_HOME%\bin\nvcc.exe"
set "FLAGS=-arch=sm_120 -std=c++17 -O3 --expt-relaxed-constexpr --expt-extended-lambda --cudart static -D_CRT_SECURE_NO_WARNINGS -Xcompiler /MT,/EHsc,/Zc:__cplusplus,/utf-8 -Xptxas=-O3 -I%CUTLASS_INCLUDE% -Inative_cuda\src"
echo [build] compiling kernels.cu
"%NVCC%" %FLAGS% -c native_cuda\src\kernels.cu -o native_cuda\build\kernels.obj || exit /b 1
echo [build] compiling executor.cu
"%NVCC%" %FLAGS% -c native_cuda\src\executor.cu -o native_cuda\build\executor.obj || exit /b 1
echo [build] linking
"%NVCC%" -arch=sm_120 --cudart static -Xcompiler "/MT,/EHsc" native_cuda\build\kernels.obj native_cuda\build\executor.obj -o native_cuda\build\recavsr_native_cuda.exe || exit /b 1
echo [build] output native_cuda\build\recavsr_native_cuda.exe
