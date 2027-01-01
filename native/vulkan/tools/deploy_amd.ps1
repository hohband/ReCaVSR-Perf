param(
  [string]$Host = 'win-6800xt',
  [string]$RemoteDir = 'C:/recavsr/vulkan',
  [string]$Exe = 'E:\ReCaVSR-minimax-perf\native\vulkan\build\recavsr_vulkan.exe',
  [string]$Pack = 'E:\ReCaVSR_minimax_01\pack\recavsr_b1.rcvspk',
  [string]$Input = 'E:\ReCaVSR_minimax_01\native\B1\input.rgb',
  [string]$Frames = '61',
  [string]$Width = '320',
  [string]$Height = '240',
  [string]$Runs = '3',
  [switch]$SkipPack
)

# Deploys the native Vulkan executor to the AMD target and runs the B1 case.
#
# The target machine (RX 9060 XT 8 GB, RDNA4) has no internet access, so the
# executable and the weight package are copied over ssh.  The weight package
# is 9.7 GB, so the copy takes a while; --SkipPack reuses a package that is
# already there.

# The script is pure ASCII on purpose: PowerShell 5.1 reads a UTF-8 file
# without a BOM as ANSI.

$ErrorActionPreference = 'Stop'
$remote = $RemoteDir -replace '/', '\'

Write-Host "[deploy] building the executor"
& powershell -NoProfile -File 'E:\ReCaVSR-minimax-perf\native\vulkan\build.ps1' -Target recavsr_vulkan
if ($LASTEXITCODE -ne 0) { throw "the build failed" }

Write-Host "[deploy] creating $remote on $Host"
ssh -o BatchMode=yes $Host "powershell -NoProfile -Command \"New-Item -ItemType Directory -Force -Path '$remote' | Out-Null\""

Write-Host "[deploy] copying the executable"
scp -q $Exe "${Host}:$remote/recavsr_vulkan.exe"
if ($LASTEXITCODE -ne 0) { throw "scp of the executable failed" }

if (-not $SkipPack) {
  Write-Host "[deploy] copying the weight package (this takes a while)"
  scp -q $Pack "${Host}:$remote/recavsr_b1.rcvspk"
  if ($LASTEXITCODE -ne 0) { throw "scp of the pack failed" }
}

Write-Host "[deploy] copying the input video frames"
scp -q $Input "${Host}:$remote/input.rgb"
if ($LASTEXITCODE -ne 0) { throw "scp of the input failed" }

$remoteExe = "$remote\recavsr_vulkan.exe"
$remotePack = "$remote\recavsr_b1.rcvspk"
$remoteInput = "$remote\input.rgb"
$remoteOutput = "$remote\output.rgb"

$run = "$remoteExe --pack $remotePack --input $remoteInput --output $remoteOutput " +
       "--frames $Frames --width $Width --height $Height --warmup 1 --runs $Runs"

Write-Host "[deploy] running: $run"
ssh -o BatchMode=yes $Host "powershell -NoProfile -Command \"& '$remoteExe' --pack '$remotePack' --input '$remoteInput' --output '$remoteOutput' --frames $Frames --width $Width --height $Height --warmup 1 --runs $Runs\""

Write-Host "[deploy] fetching the output"
scp -q "${Host}:$remoteOutput" 'E:\ReCaVSR_minimax_01\native\B1\output_vulkan_amd.rgb'
Write-Host "[deploy] done"
