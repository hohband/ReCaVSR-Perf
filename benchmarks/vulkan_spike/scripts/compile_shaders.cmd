@echo off
setlocal
if "%GLSLANG%"=="" set GLSLANG=C:\Users\hohba\avc_vk_work\glslang\bin\glslang.exe
set SH=%~dp0..\shaders
for %%f in (test_f16 test_bf16 test_i8 bench_f16 bench_bf16 bench_i8 gemm_f16 gemm_f16_v2 gemm_f16_v3 gemm_f16_direct) do (
  "%GLSLANG%" --target-env vulkan1.3 -V -DWG_SIZE=256 "%SH%\%%f.comp" -o "%SH%\%%f.spv"
  if errorlevel 1 exit /b 1
)
echo "GL_EXT_shader_explicit_arithmetic_types_float8 is unsupported by glslang 16.7.0; test_fp8.comp intentionally not built."
