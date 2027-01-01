param(
  [string]$Target = 'recavsr_vulkan',
  [string]$SdkRoot = 'E:\ReCaVSR_minimax_01\vulkan_sdk',
  [string]$MsvcRoot = 'C:\Program Files\Microsoft Visual Studio\2022\Community',
  [string]$Python = 'E:\PycharmProjects\SR_Deblur_DeNoise\ReCaVSR\.venv\Scripts\python.exe'
)

# Builds the ReCaVSR native Vulkan executor.
#
# The Vulkan SDK is not installed on this machine, so the three pieces it would
# provide are fetched into $SdkRoot by tools/fetch_vulkan_sdk.ps1:
#   glslang  -> the GLSL to SPIR-V compiler
#   headers  -> the Vulkan headers
#   lib      -> the vulkan-1 import library, generated from the loader DLL
#
# The script is pure ASCII on purpose: PowerShell 5.1 reads a UTF-8 file
# without a BOM as ANSI, and a non ASCII byte would break the parse.

# The compiler and glslang write progress information to stderr, so the error
# preference stays on Continue and the exit codes are checked explicitly.
$ErrorActionPreference = 'Continue'
$root = $PSScriptRoot
$build = Join-Path $root 'build'
$spvDir = Join-Path $build 'spv'
$shaderDir = Join-Path $root 'shaders'

$glslang = Join-Path $SdkRoot 'glslang\bin\glslang.exe'
$vkInclude = Join-Path $SdkRoot 'vkheaders\Vulkan-Headers-main\include'
$vkLib = Join-Path $SdkRoot 'lib\vulkan-1.lib'
$vcvars = Join-Path $MsvcRoot 'VC\Auxiliary\Build\vcvarsall.bat'

foreach ($required in @($glslang, $vkInclude, $vkLib, $vcvars)) {
  if (-not (Test-Path $required)) { throw "missing build dependency: $required" }
}

New-Item -ItemType Directory -Force -Path $build, $spvDir | Out-Null

Write-Host "[vk] compiling shaders"
foreach ($shader in Get-ChildItem $shaderDir -Filter '*.comp' -File) {
  $out = Join-Path $spvDir ($shader.BaseName + '.spv')
  & $glslang --target-env vulkan1.3 ('-I' + $shaderDir) -V $shader.FullName -o $out
  if ($LASTEXITCODE -ne 0) { throw "glslang failed on $($shader.Name)" }
}

Write-Host "[vk] embedding SPIR-V"
& $Python (Join-Path $root 'tools\embed_spv.py') --spv-dir $spvDir --out (Join-Path $spvDir 'spirv.h')
if ($LASTEXITCODE -ne 0) { throw "embed_spv failed" }

$all = Get-ChildItem (Join-Path $root 'src') -Filter '*.cpp' -File | ForEach-Object { $_.FullName }
$entry = Join-Path (Join-Path $root 'tests') ($Target + '.cpp')
if (Test-Path $entry) {
  # A test target replaces the command line front end.
  $sources = @($all | Where-Object { [System.IO.Path]::GetFileName($_) -ne 'main.cpp' }) + $entry
} else {
  $sources = $all
}

Write-Host "[vk] compiling $Target"
$objDir = Join-Path $build 'obj'
New-Item -ItemType Directory -Force -Path $objDir | Out-Null

# vcvarsall sets the toolchain environment; import it into this process so the
# compiler can be called directly with an argument array.
$envDump = & cmd.exe /c ('"' + $vcvars + '" x64 >nul && set')
foreach ($line in $envDump) {
  if ($line -match '^([^=]+)=(.*)$') {
    Set-Item -Path ('Env:' + $Matches[1]) -Value $Matches[2] -ErrorAction SilentlyContinue
  }
}

$clArgs = @(
  '/nologo', '/std:c++17', '/O2', '/EHsc', '/W3',
  ('/I' + (Join-Path $root 'include')),
  ('/I' + (Join-Path $root 'include\rcsrvk')),
  ('/I' + $vkInclude),
  ('/I' + $spvDir),
  ('/Fo' + $objDir + '\')
)
$clArgs += $sources
$clArgs += @('/link', ('/LIBPATH:' + (Split-Path $vkLib)), 'vulkan-1.lib',
             ('/OUT:' + (Join-Path $build ($Target + '.exe'))))

& cl.exe @clArgs
if ($LASTEXITCODE -ne 0) { throw "cl failed with $LASTEXITCODE" }
Write-Host "[vk] built $(Join-Path $build ($Target + '.exe'))"
