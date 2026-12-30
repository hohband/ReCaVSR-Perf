param(
  [string]$Exe = 'C:\recavsr_kimi_01\run\recavsr_vulkan.exe',
  [string]$Pack = 'C:\recavsr_kimi_01\pack',
  [string]$Shaders = 'C:\recavsr_kimi_01\run\shaders_full',
  [string]$Output = 'C:\recavsr_kimi_01\run\out_mem.rgb',
  [string]$Json = 'C:\recavsr_kimi_01\run\mem.json',
  [int]$Warmups = 2,
  [int]$Runs = 3
)
$ErrorActionPreference = 'Stop'
if (Test-Path $Output) { Remove-Item $Output -Force }
Get-ChildItem 'C:\recavsr_kimi_01\run\out_mem.run*.rgb' -ErrorAction SilentlyContinue | Remove-Item -Force
$proc = Start-Process -FilePath $Exe -ArgumentList @('--pack',$Pack,'--shaders',$Shaders,'--output',$Output,'--warmups',"$Warmups",'--runs',"$Runs",'--report','C:\recavsr_kimi_01\run\rep_mem.json') -PassThru -RedirectStandardOutput 'C:\recavsr_kimi_01\run\out_mem.stdout' -RedirectStandardError 'C:\recavsr_kimi_01\run\out_mem.stderr'
$peakDedicated = 0L
$peakShared = 0L
$peakWorking = 0L
$samples = 0
while (-not $proc.HasExited) {
  try {
    $c = Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction Stop
    foreach ($s in $c.CounterSamples) { if ($s.CookedValue -gt $peakDedicated) { $peakDedicated = [int64]$s.CookedValue } }
  } catch {}
  try {
    $p = Get-Process -Id $proc.Id -ErrorAction Stop
    if ($p.WorkingSet64 -gt $peakWorking) { $peakWorking = $p.WorkingSet64 }
  } catch {}
  $samples++
  Start-Sleep -Milliseconds 50
}
$proc.WaitForExit()
$result = [ordered]@{
  pid = $proc.Id
  exit_code = $proc.ExitCode
  samples = $samples
  external_dedicated_peak_bytes = $peakDedicated
  host_working_set_peak_bytes = $peakWorking
}
$result | ConvertTo-Json | Set-Content -Encoding ascii $Json
Get-Content $Json
