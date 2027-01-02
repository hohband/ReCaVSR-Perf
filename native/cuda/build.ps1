param(
    [string]$Target = 'executor',
    [string]$Configuration = 'Release'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root 'build\cuda'
New-Item -ItemType Directory -Force -Path $build | Out-Null
$vsdev = 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat'
if (-not (Test-Path -LiteralPath $vsdev)) { throw "VsDevCmd not found: $vsdev" }
$source = Join-Path $PSScriptRoot ($Target + '.cu')
if (-not (Test-Path -LiteralPath $source)) { throw "Unknown target source: $source" }
$output = Join-Path $build ($Target + '.exe')
$opt = if ($Configuration -eq 'Debug') { '-O0 -g -G' } else { '-O3 -lineinfo' }
$api = Join-Path $PSScriptRoot 'gemm_api.cu'
$attn = Join-Path $PSScriptRoot 'attention_api.cu'
$command = '"{0}" -arch=x64 && nvcc {1} -std=c++17 -arch=sm_120 --cudart=static -Xcompiler=/MT,/EHsc,/Zc:__cplusplus,/utf-8 -I"{2}" "{3}" "{4}" "{5}" -o "{6}"' -f $vsdev, $opt, $PSScriptRoot, $source, $api, $attn, $output
cmd.exe /d /s /c $command
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Output $output
