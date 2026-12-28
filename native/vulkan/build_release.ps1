param(
  [string]$Headers='E:\ReCaVSR_kimi_01\deps\Vulkan-Headers\include',
  [string]$Glslang='E:\ReCaVSR_kimi_01\deps\glslang-build\StandAlone\Release\glslang.exe',
  [string]$OutDir="$PSScriptRoot\..\..\build\native-vulkan"
)
$ErrorActionPreference='Stop'
$vs='C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
$shaders=Join-Path $OutDir 'shaders_full'
New-Item -ItemType Directory -Path $shaders -Force | Out-Null
$names=@('gemm','epilogue','pointwise','norm','prepare_dit_qkv','attention_dit','attention_flash','cross','preprocess','im2col','patch','flash_prepare','finish_decoder','cache_dit','rope','swiglu','attention_dit_warp','attention_flash_warp','cross_fast')
# Production attention selections: correct BM256 DiT and small-tile high-quality decoder fallback.
& $Glslang --target-env vulkan1.3 -V -I"$PSScriptRoot\shaders" "$PSScriptRoot\shaders\attention_dit_256q.comp" -o "$shaders\attention_dit_warp.spv"
if($LASTEXITCODE-ne 0){throw 'DiT attention compile failed'}
& $Glslang --target-env vulkan1.3 -V -I"$PSScriptRoot\shaders" "$PSScriptRoot\shaders\attention_flash_q32.comp" -o "$shaders\attention_flash_warp.spv"
if($LASTEXITCODE-ne 0){throw 'Flash attention compile failed'}
foreach($n in $names){
  if($n -in @('attention_dit_warp','attention_flash_warp')){continue}
  & $Glslang --target-env vulkan1.3 -V -I"$PSScriptRoot\shaders" "$PSScriptRoot\shaders\$n.comp" -o "$shaders\$n.spv"
  if($LASTEXITCODE-ne 0){throw "shader failed: $n"}
}
foreach($a in @(11,13,15,21,22,23,26,27,28)){
  foreach($b in @(0,1,2)){
    & $Glslang --target-env vulkan1.3 -V -I"$PSScriptRoot\shaders" -DSPECIALIZED -DFUSED "-DA_ID=$a" "-DB_ID=$b" "$PSScriptRoot\shaders\gemm_m256.comp" -o "$shaders\gemm256_${a}_${b}.spv"
    if($LASTEXITCODE-ne 0){throw "GEMM failed: $a/$b"}
  }
}
$exe=Join-Path $OutDir 'recavsr_vulkan.exe'
$cmd="`"$vs`" >nul && cl /nologo /std:c++17 /O2 /MT /EHsc /utf-8 /I`"$Headers`" `"$PSScriptRoot\src\runtime.cpp`" `"$PSScriptRoot\src\executor.cpp`" /Fe:`"$exe`""
& cmd.exe /d /s /c $cmd
if($LASTEXITCODE-ne 0){throw "MSVC failed: $LASTEXITCODE"}
Get-FileHash -Algorithm SHA256 -LiteralPath $exe | Format-List
