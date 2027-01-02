param([string]$Target = 'device_probe')
$ErrorActionPreference = 'Stop'
$headers = 'C:\recavsr_kimi31_rerun\tools\Vulkan-Headers\include'
if (-not (Test-Path -LiteralPath $headers)) { throw "Vulkan headers missing: $headers" }
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root 'build\vulkan'
New-Item -ItemType Directory -Force -Path $build | Out-Null
$vsdev = 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat'
$source = Join-Path $PSScriptRoot ($Target + '.cpp')
$output = Join-Path $build ($Target + '.exe')
$command = '"{0}" -arch=x64 && cl /nologo /std:c++17 /O2 /MT /EHsc /utf-8 /I"{1}" "{2}" /Fe:"{3}" /link psapi.lib' -f $vsdev, $headers, $source, $output
cmd.exe /d /s /c $command
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Output $output
