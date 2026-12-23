@echo off
setlocal EnableExtensions
set "ROOT=%~dp0.."
pushd "%ROOT%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
if "%GLSLANG%"=="" set "GLSLANG=C:\Users\hohba\anaconda3\envs\video\Library\bin\glslang.exe"
if not exist vulkan_executor\build mkdir vulkan_executor\build
if not exist vulkan_executor\spv mkdir vulkan_executor\spv
"%GLSLANG%" --target-env vulkan1.3 -V vulkan_executor\shaders\gemm_fp16_w32.comp -o vulkan_executor\spv\gemm_fp16_w32.spv || exit /b 1
"%GLSLANG%" --target-env vulkan1.3 -V vulkan_executor\shaders\gemm_fp16_wide.comp -o vulkan_executor\spv\gemm_fp16_wide.spv || exit /b 1
"%GLSLANG%" --target-env vulkan1.3 -V vulkan_executor\shaders\gemm_fp16.comp -o vulkan_executor\spv\gemm_fp16.spv || exit /b 1
cl /nologo /O2 /EHsc /MT /std:c++17 /D_CRT_SECURE_NO_WARNINGS /Ithird_party\vulkan-headers\include ^
  vulkan_executor\src\vk_gemm_bench.cpp /Fo:vulkan_executor\build\vk_gemm_bench.obj ^
  /Fe:vulkan_executor\build\vk_gemm_bench.exe /link /SUBSYSTEM:CONSOLE || exit /b 1
cl /nologo /O2 /EHsc /MT /std:c++17 /D_CRT_SECURE_NO_WARNINGS /Ithird_party\vulkan-headers\include ^
  vulkan_executor\src\probe.cpp /Fo:vulkan_executor\build\probe.obj ^
  /Fe:vulkan_executor\build\vk_probe.exe /link /SUBSYSTEM:CONSOLE || exit /b 1
