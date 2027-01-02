$ErrorActionPreference = 'Stop'
$vsdev = 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat'
$cuda = Join-Path $PSScriptRoot 'build\cuda\executor.exe'
$vulkan = Join-Path $PSScriptRoot 'build\vulkan\executor.exe'
$command = '"{0}" -arch=x64 && dumpbin /dependents "{1}" && dumpbin /dependents "{2}"' -f $vsdev, $cuda, $vulkan
cmd.exe /d /s /c $command
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Get-FileHash -Algorithm SHA256 -LiteralPath $cuda, $vulkan | ForEach-Object { Write-Output "$($_.Hash.ToLower()) $($_.Path)" }
