param(
  [string]$Headers='E:\ReCaVSR_kimi_01\deps\Vulkan-Headers\include',
  [string]$OutDir="$PSScriptRoot\..\..\build\native-vulkan-g16"
)
$ErrorActionPreference='Stop'
$vs='C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
$exe=Join-Path $OutDir 'recavsr_vulkan_micro.exe'
$cmd="`"$vs`" >nul && cl /nologo /std:c++17 /O2 /MT /EHsc /utf-8 /I`"$Headers`" `"$PSScriptRoot\src\runtime.cpp`" `"$PSScriptRoot\src\micro.cpp`" /Fe:`"$exe`""
& cmd.exe /d /s /c $cmd
if($LASTEXITCODE-ne 0){throw "MSVC failed: $LASTEXITCODE"}
Get-FileHash -Algorithm SHA256 -LiteralPath $exe | Format-List
