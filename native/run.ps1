param(
    [Parameter(Mandatory=$true)][string]$Exe,
    [Parameter(Mandatory=$true)][string]$Pack,
    [Parameter(Mandatory=$true)][string]$Output,
    [Parameter(Mandatory=$true)][int]$Resident,
    [int]$Warmups=2, [int]$Runs=3, [switch]$Vulkan
)
$ErrorActionPreference='Stop'
$binary=(Resolve-Path $Exe).Path
$inputDir=(Resolve-Path $Pack).Path
$root=(New-Item -ItemType Directory -Path $Output).FullName
$previous=$env:Path
$jit=$env:CUDA_DISABLE_PTX_JIT
try {
    $env:Path="$env:SystemRoot\system32;$env:SystemRoot"
    $env:CUDA_DISABLE_PTX_JIT='1'
    if(!$Vulkan){
        nvidia-smi > "$root\before.txt"
        $monitor=Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,memory.used,utilization.gpu,clocks.sm,power.draw','--format=csv,noheader,nounits','-lms','100' -PassThru -NoNewWindow -RedirectStandardOutput "$root\gpu.csv"
    }
    $start=Get-Date
    $p=Start-Process -FilePath $binary -WorkingDirectory (Split-Path $binary) -ArgumentList ('"{0}" "{1}\raw" {2} {3} {4}' -f $inputDir,$root,$Resident,$Warmups,$Runs) -RedirectStandardOutput "$root\run.txt" -RedirectStandardError "$root\err.txt" -NoNewWindow -PassThru
    $p.WaitForExit()
    $p.Refresh()
    $wall=((Get-Date)-$start).TotalSeconds
    if($p.ExitCode -ne 0 -or !(Test-Path "$root\raw\0.rgb")){
        Get-Content "$root\err.txt"
        throw "B1 failed $($p.ExitCode)"
    }
} finally {
    if($monitor -and !$monitor.HasExited){$monitor.Kill();$monitor.WaitForExit()}
    $env:Path=$previous
    $env:CUDA_DISABLE_PTX_JIT=$jit
}
$report=[ordered]@{
    hostname=$env:COMPUTERNAME
    timestamp=$start.ToString("o")
    pid=$p.Id
    session=(Get-Process -Id $PID).SessionId
    binary=(Get-FileHash $binary).Hash
    warmups=$Warmups
    runs=$Runs
    resident=$Resident
    process_wall_s=$wall
    raw_sha256=@((Get-FileHash "$root\raw\*.rgb").Hash)
}
if(!$Vulkan){
    $data=Get-Content "$root\gpu.csv" | ConvertFrom-Csv -Header time,used,busy,clock,power
    $report.peak_gpu_mib=($data | Measure-Object -Property used -Maximum).Maximum
    $report.samples=$data.Count
}
$report | ConvertTo-Json | Set-Content -Encoding ascii "$root\audit.json"
Get-Content "$root\run.txt" | Where-Object {$_ -notmatch '^module'}
Get-Content "$root\audit.json"
