param(
  [string]$SdkRoot = 'E:\ReCaVSR_minimax_01\vulkan_sdk'
)

# Fetches the three pieces of the Vulkan SDK that the native Vulkan executor
# needs, into $SdkRoot.  The Vulkan SDK itself is not installed on the build
# machine, and installing it would require administrator rights, so the pieces
# are taken straight from their upstream sources:
#
#   glslang        the GLSL to SPIR-V compiler
#   Vulkan-Headers the C headers
#   vulkan-1.lib   the import library, generated from the loader DLL that
#                  every Windows machine already ships in System32
#
# The script is pure ASCII on purpose: PowerShell 5.1 reads a UTF-8 file
# without a BOM as ANSI, and a non ASCII byte would break the parse.

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

New-Item -ItemType Directory -Force -Path $SdkRoot, (Join-Path $SdkRoot 'lib') | Out-Null

$glslangZip = Join-Path $SdkRoot 'glslang.zip'
$headersZip = Join-Path $SdkRoot 'vkheaders.zip'

Write-Host "[vksdk] glslang"
Invoke-WebRequest -UseBasicParsing -TimeoutSec 900 -OutFile $glslangZip `
  -Uri 'https://github.com/KhronosGroup/glslang/releases/download/main-tot/glslang-main-windows-x86_64-release.zip'

Write-Host "[vksdk] Vulkan-Headers"
Invoke-WebRequest -UseBasicParsing -TimeoutSec 900 -OutFile $headersZip `
  -Uri 'https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/heads/main.zip'

Expand-Archive -Path $glslangZip -DestinationPath (Join-Path $SdkRoot 'glslang') -Force
Expand-Archive -Path $headersZip -DestinationPath (Join-Path $SdkRoot 'vkheaders') -Force

Write-Host "[vksdk] vulkan-1 import library"
$loader = Join-Path $env:SystemRoot 'System32\vulkan-1.dll'
if (-not (Test-Path $loader)) { throw "vulkan loader not found: $loader" }
$msvc = Get-ChildItem 'C:\Program Files\Microsoft Visual Studio' -Recurse -Filter 'lib.exe' -ErrorAction SilentlyContinue |
  Where-Object { $_.FullName -match 'Hostx64\\x64\\lib\.exe$' } | Select-Object -First 1
if ($null -eq $msvc) { throw 'MSVC lib.exe not found' }
$dumpbin = Join-Path $msvc.DirectoryName 'dumpbin.exe'

$exports = & $dumpbin /exports $loader
$names = @()
foreach ($line in $exports) {
  if ($line -match '^\s+\d+\s+[0-9A-F]+\s+[0-9A-F]+\s+(vk\w+)\s*$') { $names += $Matches[1] }
}
if ($names.Count -lt 100) { throw "only $($names.Count) exports parsed from $loader" }
$def = @('LIBRARY vulkan-1', 'EXPORTS') + $names
$defPath = Join-Path $SdkRoot 'lib\vulkan-1.def'
Set-Content -Path $defPath -Value $def -Encoding ASCII
& $msvc.FullName /def:$defPath /machine:X64 /out:(Join-Path $SdkRoot 'lib\vulkan-1.lib') /nologo
if ($LASTEXITCODE -ne 0) { throw "lib failed with $LASTEXITCODE" }

Write-Host "[vksdk] ready in $SdkRoot"
Get-ChildItem (Join-Path $SdkRoot 'glslang') -Recurse -Filter '*.exe' | Select-Object -ExpandProperty FullName
Get-ChildItem (Join-Path $SdkRoot 'vkheaders') -Recurse -Filter 'vulkan_core.h' | Select-Object -ExpandProperty FullName
Get-ChildItem (Join-Path $SdkRoot 'lib') -Filter 'vulkan-1.lib' | Select-Object -ExpandProperty FullName
