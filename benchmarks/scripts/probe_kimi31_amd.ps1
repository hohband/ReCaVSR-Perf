$ErrorActionPreference = 'Continue'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Write-Output '===HOST==='
hostname
whoami
Write-Output '===OS_CPU_RAM==='
Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber,@{N='RAM_GiB';E={[math]::Round($_.TotalVisibleMemorySize*1KB/1GB,2)}} | ConvertTo-Json -Compress
Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress
Write-Output '===GPU==='
Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,AdapterRAM,PNPDeviceID | ConvertTo-Json -Compress
Write-Output '===TOOLS==='
where.exe python
where.exe cmake
where.exe cl
where.exe glslangValidator
where.exe vulkaninfo
Write-Output '===VULKAN==='
vulkaninfo --summary
Write-Output '===TARGET_DIR==='
Write-Output ("TARGET_EXISTS=" + (Test-Path -LiteralPath 'C:\recavsr_kimi31_rerun'))
Write-Output '===DISK==='
Get-PSDrive C | Select-Object Name,Free,Used | ConvertTo-Json -Compress
Write-Output '===GPU_LOAD==='
Get-Counter '\GPU Engine(*)\Utilization Percentage' -ErrorAction SilentlyContinue | Select-Object -ExpandProperty CounterSamples | Where-Object {$_.CookedValue -gt 0} | Select-Object InstanceName,CookedValue | ConvertTo-Json -Compress
