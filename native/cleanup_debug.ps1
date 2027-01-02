$root = 'E:\ReCaVSR_kimi31_rerun'
$names = @(
    'native_step2_debug', 'native_step2_fixed', 'native_finish_debug2',
    'reference_debug_prefix', 'reference_stream2', 'reference_stream3',
    'reference_stream4', 'reference_stream5', 'reference_front2',
    'reference_front_raw', 'reference_decoder2', 'reference_decoder3',
    'reference_decoder4', 'reference_decoder5', 'reference_decoder6',
    'reference_decoder7', 'reference_decoder8', 'reference_decoder9'
)
$names += 1..44 | ForEach-Object { 'vk_debug' + $_ }
$names += 0..7 | ForEach-Object { 'native_v' + $_ }
foreach ($name in $names) {
    $path = Join-Path $root $name
    if (Test-Path -LiteralPath $path) {
        Remove-Item -LiteralPath $path -Recurse -Force
    }
}
Get-PSDrive E | Select-Object @{N = 'FreeGiB'; E = { [math]::Round($_.Free / 1GB, 2) } } | ConvertTo-Json -Compress
