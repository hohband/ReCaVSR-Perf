@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
dumpbin /dependents "%~dp0..\recavsr_vulkan.exe"
dumpbin /imports "%~dp0..\recavsr_vulkan.exe"
