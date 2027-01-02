$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$stage = Join-Path $root 'build\package'
New-Item -ItemType Directory -Force -Path (Join-Path $stage 'shaders') | Out-Null
Copy-Item -LiteralPath (Join-Path $root 'native\build\cuda\executor.exe') -Destination (Join-Path $stage 'recavsr_cuda.exe')
Copy-Item -LiteralPath (Join-Path $root 'native\build\vulkan\executor.exe') -Destination (Join-Path $stage 'recavsr_vulkan.exe')
$shaderNames = @(
    'attention_cross_scalar', 'attention_dit_scalar', 'attention_flash_scalar',
    'elementwise_bf16', 'gemm_bf16', 'gemm_epilogue', 'gemm_tiled_bf16',
    'kv_commit', 'layout_ops', 'norm_bf16'
)
foreach ($name in $shaderNames) {
    Copy-Item -LiteralPath (Join-Path $root "native\build\vulkan\shaders\$name.spv") -Destination (Join-Path $stage "shaders\$name.spv")
}
Copy-Item -LiteralPath (Join-Path $root 'native\README-WINDOWS.md') -Destination (Join-Path $stage 'README.md')
Copy-Item -LiteralPath (Join-Path $root 'native\run_cuda_fast.ps1') -Destination $stage
Copy-Item -LiteralPath (Join-Path $root 'native\run_cuda_stream.ps1') -Destination $stage
Copy-Item -LiteralPath (Join-Path $root 'native\run_vulkan.ps1') -Destination $stage
Copy-Item -LiteralPath (Join-Path $root 'LICENSE') -Destination $stage
$manifest = Join-Path $stage 'SHA256SUMS.txt'
$hashes = Get-ChildItem -LiteralPath $stage -Recurse -File | Where-Object { $_.FullName -ne $manifest } | Sort-Object FullName | ForEach-Object {
    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash.ToLower()
    "$hash  $($_.FullName.Substring($stage.Length + 1).Replace('\', '/'))"
}
Set-Content -LiteralPath $manifest -Value $hashes -Encoding ascii
$zip = Join-Path $root 'build\kimi31-rerun-b1-win64.zip'
if (Test-Path -LiteralPath $zip) { throw "Refusing to overwrite $zip" }
Compress-Archive -LiteralPath (Join-Path $stage '*') -DestinationPath $zip
Write-Output $zip
