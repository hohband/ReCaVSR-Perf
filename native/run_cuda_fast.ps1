param([Parameter(Mandatory=$true)][string]$Pack,[Parameter(Mandatory=$true)][string]$Output,[string]$Report)
$exe=Join-Path $PSScriptRoot 'bin\recavsr_cuda.exe'
if(-not(Test-Path -LiteralPath $exe)){$exe=Join-Path $PSScriptRoot '..\build\native-cuda\recavsr_cuda.exe'}
if(-not(Test-Path -LiteralPath $exe)){throw 'recavsr_cuda.exe not found'}
$args=@('--pack',$Pack,'--output',$Output,'--warmups','2','--runs','3','--warp-attention')
if($Report){$args+=@('--report',$Report)}
& $exe @args
exit $LASTEXITCODE
