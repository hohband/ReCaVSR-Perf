$ErrorActionPreference = 'Stop'
$target = 'C:\recavsr_kimi31_rerun'
if (Test-Path -LiteralPath $target) {
    Write-Output 'TARGET_ALREADY_EXISTS'
} else {
    New-Item -ItemType Directory -Path $target | Out-Null
    Write-Output 'TARGET_CREATED'
}
vulkaninfo -o "$target\vulkaninfo.txt"
Get-ChildItem "$target\vulkaninfo.txt" | Select-Object FullName,Length
