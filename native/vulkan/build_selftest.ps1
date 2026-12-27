param([string]$Headers='E:\ReCaVSR_kimi_01\deps\Vulkan-Headers\include',[string]$Glslang='E:\ReCaVSR_kimi_01\deps\glslang-build\StandAlone\Release\glslang.exe',[string]$OutDir="$PSScriptRoot\..\..\build\native-vulkan")
$ErrorActionPreference='Stop'
$vs='C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
& $Glslang --target-env vulkan1.3 -V "$PSScriptRoot\shaders\gemm_selftest.comp" -o "$OutDir\gemm_selftest.spv"
if($LASTEXITCODE -ne 0){throw 'glslang failed'}
$exe=Join-Path $OutDir 'recavsr_vulkan_gemm_selftest.exe'
$cmd="`"$vs`" >nul && cl /nologo /std:c++17 /O2 /MT /EHsc /utf-8 /I`"$Headers`" `"$PSScriptRoot\src\gemm_selftest.cpp`" /Fe:`"$exe`""
& cmd.exe /d /s /c $cmd
if($LASTEXITCODE -ne 0){throw "cl failed $LASTEXITCODE"}
Get-FileHash -Algorithm SHA256 -LiteralPath $exe,"$OutDir\gemm_selftest.spv" | Format-Table -AutoSize
