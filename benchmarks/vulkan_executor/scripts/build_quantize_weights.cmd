@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set ROOT=%~dp0..
cl /nologo /O2 /EHsc /std:c++17 /W3 "%ROOT%\src\quantize_weights.cpp" /Fe:"%ROOT%\quantize_weights.exe" /Fo:"%ROOT%\quantize_weights.obj"
