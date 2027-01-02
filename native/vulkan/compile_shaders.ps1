$ErrorActionPreference = 'Stop'
$glslang = 'C:\recavsr_kimi31_rerun\tools\glslang-16.7.0\bin\glslang.exe'
if (-not (Test-Path -LiteralPath $glslang)) { throw "glslang not found: $glslang" }
$out = Join-Path (Split-Path -Parent $PSScriptRoot) 'build\vulkan\shaders'
New-Item -ItemType Directory -Force -Path $out | Out-Null
Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'shaders') -Filter '*.comp' | ForEach-Object {
    $target = Join-Path $out ($_.BaseName + '.spv')
    & $glslang -V --target-env vulkan1.3 -o $target $_.FullName
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Output $target
}
