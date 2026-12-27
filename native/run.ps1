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
    if($Vulkan){
        $monitor=Start-Job -ArgumentList $root -ScriptBlock {
            param($root)
            while(!(Test-Path "$root\stop")){
                $time=[DateTime]::UtcNow.ToString("o")
                Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory | ForEach-Object {
                    "$time,$($_.Name),$($_.DedicatedUsage),$($_.SharedUsage)" | Add-Content -Encoding ascii "$root\adapter.csv"
                }
                Start-Sleep -Milliseconds 500
            }
        }
    }
    $start=Get-Date
    $p=Start-Process -FilePath $binary -WorkingDirectory (Split-Path $binary) -ArgumentList ('"{0}" "{1}\raw" {2} {3} {4}' -f $inputDir,$root,$Resident,$Warmups,$Runs) -RedirectStandardOutput "$root\run.txt" -RedirectStandardError "$root\err.txt" -NoNewWindow -PassThru -Wait
    $handle=$p.Handle
    $p.WaitForExit()
    $exitCode=$p.ExitCode
    $wall=((Get-Date)-$start).TotalSeconds
    if($exitCode -ne 0 -or !(Test-Path "$root\raw\0.rgb")){
        Get-Content "$root\err.txt"
        throw "B1 failed $($p.ExitCode)"
    }
} finally {
    if($Vulkan -and $monitor){
        New-Item -ItemType File "$root\stop" | Out-Null
        $monitor | Wait-Job | Receive-Job
        Remove-Job $monitor
    } elseif($monitor -and !$monitor.HasExited){$monitor.Kill();$monitor.WaitForExit()}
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
    prefetch=[bool]$env:ASTRA_PREFETCH
    gemm=$env:ASTRA_GEMM
    host_kv=[bool]$env:ASTRA_HOST_KV
    kv_from=$env:ASTRA_KV_FROM
    hot=$env:ASTRA_HOT
    compact=[bool]$env:ASTRA_COMPACT
    profile=[bool]$env:ASTRA_PROFILE
    process_wall_s=$wall
    raw_sha256=@((Get-FileHash "$root\raw\*.rgb").Hash)
}
if($Vulkan -and (Test-Path "$root\adapter.csv")){
    $records=Get-Content "$root\adapter.csv" | ConvertFrom-Csv -Header time,adapter,dedicated,shared
    $report.adapters=@($records | Group-Object adapter | ForEach-Object {
        @{name=$_.Name; samples=$_.Count; dedicated_peak_bytes=($_.Group|Measure-Object dedicated -Maximum).Maximum;
          shared_peak_bytes=($_.Group|Measure-Object shared -Maximum).Maximum}
    })
} elseif(!$Vulkan){
    $data=Get-Content "$root\gpu.csv" | ConvertFrom-Csv -Header time,used,busy,clock,power
    $report.peak_gpu_mib=($data | Measure-Object -Property used -Maximum).Maximum
    $report.samples=$data.Count
}
$report | ConvertTo-Json | Set-Content -Encoding ascii "$root\audit.json"
Get-Content "$root\run.txt" | Where-Object {$_ -notmatch '^module'}
Get-Content "$root\audit.json"
