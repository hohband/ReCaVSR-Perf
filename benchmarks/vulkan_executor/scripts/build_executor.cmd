@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set INC=C:\Users\hohba\avc_vk_work\Vulkan-Headers\include
set ROOT=%~dp0..
cl /nologo /O2 /EHsc /std:c++17 /W3 /I"%INC%" /I"%ROOT%\src" "%ROOT%\src\vk_executor.cpp" /Fe:"%ROOT%\recavsr_vulkan.exe" /Fo:"%ROOT%\vk_executor.obj"
