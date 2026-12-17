@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set ROOT=%~dp0..
set INC=C:\Users\hohba\avc_vk_work\Vulkan-Headers\include
cl /nologo /O2 /EHsc /std:c++17 /W3 /I"%INC%" "%ROOT%\src\vk_probe.cpp" /Fe:"%ROOT%\vk_probe.exe" /Fo:"%ROOT%\vk_probe.obj"
if errorlevel 1 exit /b 1
if exist "%ROOT%\src\vk_compute_probe.cpp" (
  cl /nologo /O2 /EHsc /std:c++17 /W3 /I"%INC%" "%ROOT%\src\vk_compute_probe.cpp" /Fe:"%ROOT%\vk_compute_probe.exe" /Fo:"%ROOT%\vk_compute_probe.obj"
)
if exist "%ROOT%\src\vk_gemm_probe.cpp" (
  cl /nologo /O2 /EHsc /std:c++17 /W3 /I"%INC%" "%ROOT%\src\vk_gemm_probe.cpp" /Fe:"%ROOT%\vk_gemm_probe.exe" /Fo:"%ROOT%\vk_gemm_probe.obj"
)
