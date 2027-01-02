param(
    [Parameter(Mandatory = $true)][string]$Pack,
    [Parameter(Mandatory = $true)][string]$Input,
    [Parameter(Mandatory = $true)][string]$Shaders,
    [Parameter(Mandatory = $true)][string]$Output
)
$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'recavsr_vulkan.exe') --pack $Pack --input $Input --output-dir $Output --shaders $Shaders --warmups 0 --runs 1
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
