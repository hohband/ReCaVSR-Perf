param(
  [string]$Host = 'win-6800xt',
  [string]$RemoteDir = 'C:\recavsr\vulkan',
  [string]$LocalOut = 'E:\ReCaVSR_minimax_01\native\B1',
  [string]$Frames = '61',
  [string]$Width = '320',
  [string]$Height = '240',
  [string]$Runs = '3',
  [switch]$Int8,
  [switch]$Bf16,
  [switch]$Stream
)

# Runs the native Vulkan executor on the AMD target and fetches the output.
#
# The executor prints the device local memory it uses, which is the number the
# 8 GB budget is about.  The run is done with one warmup and Runs steady
# runs, the same protocol as the NVIDIA measurements.
#
# -Stream keeps the feed forward weights of the DiT in the host memory and
# uploads them on demand; that is what makes the INT8 mode fit into 8 GB.

# The script is pure ASCII on purpose: PowerShell 5.1 reads a UTF-8 file
# without a BOM as ANSI.

$ErrorActionPreference = 'Stop'
$exe = "$RemoteDir\recavsr_vulkan.exe"
$pack = "$RemoteDir\recavsr_b1.rcvspk"
$input = "$RemoteDir\input.rgb"

$modes = @()
if ($Bf16) { $modes += 'bf16' }
if ($Int8) { $modes += 'int8' }
if ($modes.Count -eq 0) { $modes = @('int8') }

foreach ($mode in $modes) {
  $flags = ''
  if ($mode -eq 'int8') { $flags = '--int8-weights' }
  if ($Stream) {
    if ($flags) { $flags = "$flags --stream-weights" } else { $flags = '--stream-weights' }
  }
  $tag = if ($Stream) { "$mode-stream" } else { $mode }
  $output = "$RemoteDir\output_$tag.rgb"
  Write-Host ""
  Write-Host "=== running the executor on $Host ($tag) ==="
  $arguments = "--pack `"$pack`" --input `"$input`" --output `"$output`" --frames $Frames " +
               "--width $Width --height $Height --warmup 1 --runs $Runs $flags"
  & ssh -o BatchMode=yes $Host "$exe $arguments"
  if ($LASTEXITCODE -ne 0) { throw "the executor failed with $LASTEXITCODE" }
  Write-Host "=== fetching the output ==="
  & scp -q "${Host}:$(($output -replace '\\','/'))" "$LocalOut\output_vulkan_amd_$tag.rgb"
  if ($LASTEXITCODE -ne 0) { throw "scp of the output failed" }
}
