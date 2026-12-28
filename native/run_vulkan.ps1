param([Parameter(Mandatory=$true)][string]$Pack,[Parameter(Mandatory=$true)][string]$Shaders,[Parameter(Mandatory=$true)][string]$Output,[string]$Report)
$exe=Join-Path $PSScriptRoot 'bin\recavsr_vulkan.exe'
if(-not(Test-Path -LiteralPath $exe)){$exe=Join-Path $PSScriptRoot '..\build\native-vulkan\recavsr_vulkan.exe'}
$args=@('--pack',$Pack,'--shaders',$Shaders,'--output',$Output,'--warmups','2','--runs','3')
if($Report){$args+=@('--report',$Report)}
& $exe @args
exit $LASTEXITCODE
