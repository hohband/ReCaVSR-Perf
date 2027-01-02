param(
    [Parameter(Mandatory = $true)][string]$Pack,
    [Parameter(Mandatory = $true)][string]$Input,
    [Parameter(Mandatory = $true)][string]$Output
)
$ErrorActionPreference = 'Stop'
$env:RECAVSR_WARP_ATTENTION = '1'
$env:RECAVSR_FLASH_MMA = '1'
$env:RECAVSR_GEMM_VEC = '1'
$env:RECAVSR_STREAM_WEIGHTS = '1'
$env:RECAVSR_PIN_PACK = '1'
& (Join-Path $PSScriptRoot 'recavsr_cuda.exe') --pack $Pack --input $Input --output-dir $Output --warmups 2 --runs 3
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
