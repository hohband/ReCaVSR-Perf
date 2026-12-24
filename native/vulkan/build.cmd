@echo off
REM Build the ReCaVSR Vulkan executor (MSVC 2022, static CRT, dynamic vulkan-1.dll) and compile shaders.
REM Usage: build.cmd [out_dir] [glslang_dir] [vulkan_headers_dir]
setlocal
set ROOT=%~dp0
set OUTDIR=%~1
if "%OUTDIR%"=="" set OUTDIR=%~dp0build
set GLSLANG=%~2
if "%GLSLANG%"=="" set GLSLANG=D:\recavsr_glm_perf\tools
set VHDR=%~3
if "%VHDR%"=="" set VHDR=D:\recavsr_glm_perf\tools\Vulkan-Headers-main
if not exist "%OUTDIR%" mkdir "%OUTDIR%\shaders"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d %ROOT%shaders
for %%f in (*.comp) do (
  "%GLSLANG%\bin\glslang.exe" --target-env vulkan1.3 -V %%f -o "%OUTDIR%\shaders\%%~nf.spv" >nul
  if errorlevel 1 ( echo SHADER FAILED %%f & exit /b 1 )
)
cd /d %ROOT%
cl /nologo /O2 /MT /EHsc /std:c++17 /arch:AVX2 /utf-8 /I"%VHDR%\include" /I. recavsr_vk.cpp /Fe"%OUTDIR%\recavsr_vk.exe" /link /DEBUG:NONE
if errorlevel 1 ( echo BUILD FAILED & exit /b 1 )
dumpbin /dependents "%OUTDIR%\recavsr_vk.exe" > "%OUTDIR%\recavsr_vk.dependents.txt"
echo BUILD OK
endlocal
