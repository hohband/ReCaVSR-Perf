@echo off
setlocal
set "SystemRoot=C:\Windows"
set "windir=C:\Windows"
set "ProgramFiles=C:\Program Files"
set "CUTLASS_PATH=E:\tmp\AVCCutlass_20261104\vendor\cutlass-3.9.2"
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "SDK=C:\Program Files (x86)\Windows Kits\10"
set "SDKV=10.0.22621.0"
set "INCLUDE=%INCLUDE%;%SDK%\Include\%SDKV%\ucrt;%SDK%\Include\%SDKV%\shared;%SDK%\Include\%SDKV%\um;%SDK%\Include\%SDKV%\winrt"
set "LIB=%LIB%;%SDK%\Lib\%SDKV%\ucrt\x64;%SDK%\Lib\%SDKV%\um\x64"
cd /d "%~dp0"
if not exist bin mkdir bin
"%CUDA_PATH%\bin\nvcc.exe" recavsr_native.cu -o bin\recavsr_native.exe -O3 -std=c++17 -arch=sm_120 --cudart=static -I"%CUTLASS_PATH%\include" -Xcompiler /MT,/EHsc,/Zc:__cplusplus,/utf-8
if errorlevel 1 exit /b 1
dumpbin /dependents bin\recavsr_native.exe > bin\dependencies.txt
exit /b %errorlevel%
