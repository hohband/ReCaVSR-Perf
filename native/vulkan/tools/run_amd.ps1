param(
  [string]$Host = 'win-6800xt',
  [string]$RemoteDir = 'C:\recavsr\vulkan',
  [string]$LocalOut = 'E:\ReCaVSR_minimax_01\native\B1',
  [string]$Frames = '61',
  [string]$Width = '320',
  [string]$Height = '240',
  [string]$Runs = '3',
  [switch]$Int8,
  [switch]$Bf16
)

# Runs the native Vulkan executor on the AMD target and fetches the output.
#
# The executor prints the device local memory it uses, which is the number the
# 8 GB budget is about.  The run is done with one warmup and Runs steady
# runs, the same protocol as the NVIDIA measurements.

# The script is pure ASCII on purpose: PowerShell 5.1 reads a UTF-8 file
# without a BOM as ANSI.

$ErrorActionPreference = 'Stop'
$exe = "$RemoteDir\recavsr_vulkan.exe"
$pack = "$RemoteDir\recavsr_b1.rcvspk"
$input = "$RemoteDir\input.rgb"

$modes = @()
if ($Int8) { $modes += '--int8-weights' }
if ($Bf16) { $modes += '' }
if ($modes.Count -eq 0) { $modes = @('--int8-weights') }

foreach ($mode in $modes) {
  $tag = if ($mode) { 'int8' } else { 'bf16' }
  $output = "$RemoteDir\output_$tag.rgb"
  Write-Host ""
  Write-Host "=== running the executor on $Host ($tag) ==="
  $arguments = "--pack `"$pack`" --input `"$input`" --output `"$output`" --frames $Frames " +
               "--width $Width --height $Height --warmup 1 --runs $Runs $mode"
  & ssh -o BatchMode=yes $Host "$exe $arguments"
  if ($LASTEXITCODE -ne 0) { throw "the executor failed with $LASTEXITCODE" }
  Write-Host "=== fetching the output ==="
  & scp -q "${Host}:$(($output -replace '\\','/'))" "$LocalOut\output_vulkan_amd_$tag.rgb"
  if ($LASTEXITCODE -ne 0) { throw "scp of the output failed" }
}
