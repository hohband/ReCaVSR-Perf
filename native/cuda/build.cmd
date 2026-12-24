@echo off
REM Build the ReCaVSR native CUDA executor: static CUDA runtime + static MSVC runtime, sm_120 cubin.
REM Usage: build.cmd [out_dir]   (default: native\cuda\build)
setlocal
set ROOT=%~dp0..
set OUTDIR=%~1
if "%OUTDIR%"=="" set OUTDIR=%~dp0build
if not exist "%OUTDIR%" mkdir "%OUTDIR%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;%PATH%
cd /d %~dp0
nvcc -O3 -std=c++17 -DNATIVE_DEBUG_LAUNCH -gencode=arch=compute_120,code=sm_120 --cudart=static -Xcompiler /MT,/EHsc,/Zc:__cplusplus,/utf-8,/O2 -Xptxas -v -I. main.cu -o "%OUTDIR%\recavsr_native.exe" -lws2_32
if errorlevel 1 ( echo BUILD FAILED & exit /b 1 )
copy /Y "%OUTDIR%\recavsr_native.exe" "%OUTDIR%\recavsr_native.exe.bak" >nul 2>&1
dumpbin /dependents "%OUTDIR%\recavsr_native.exe" > "%OUTDIR%\recavsr_native.dependents.txt"
cuobjdump --list-elf "%OUTDIR%\recavsr_native.exe" > "%OUTDIR%\recavsr_native.elf_list.txt"
cuobjdump --list-ptx "%OUTDIR%\recavsr_native.exe" > "%OUTDIR%\recavsr_native.ptx_list.txt" 2>&1
echo BUILD OK
endlocal
