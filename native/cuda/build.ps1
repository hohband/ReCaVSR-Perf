param(
  [string]$Target = 'test_gemm',
  [string]$Arch = 'sm_120'
)
# Build the native CUDA executor(s).  ASCII only (PowerShell 5.1 reads .ps1 as ANSI).
$ErrorActionPreference = 'Continue'
$CUDA = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe'
$VCVARS = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
$ROOT = $PSScriptRoot
$OUT  = Join-Path $ROOT 'build'
New-Item -ItemType Directory -Force -Path $OUT | Out-Null

# Import the MSVC x64 build environment into this process.
if (-not $env:VCToolsInstallDir) {
  $envLines = & cmd.exe /c ('call "' + $VCVARS + '" >nul && set')
  foreach ($line in $envLines) {
    if ($line -match '^([^=]+)=(.*)$') {
      Set-Item -Path ('env:' + $matches[1]) -Value $matches[2]
    }
  }
}

$SRC = Join-Path $ROOT 'src'
$INC = Join-Path $ROOT 'include'
$TST = Join-Path $ROOT 'tests'

switch ($Target) {
  'test_gemm' {
    $files = @((Join-Path $TST 'test_gemm.cu'), (Join-Path $SRC 'gemm.cu'))
    $exe = Join-Path $OUT 'test_gemm.exe'
  }
  'bench_gemm' {
    $files = @((Join-Path $TST 'bench_gemm.cu'), (Join-Path $SRC 'gemm.cu'))
    $exe = Join-Path $OUT 'bench_gemm.exe'
  }
  'bench_mma' {
    $files = @((Join-Path $TST 'bench_mma.cu'))
    $exe = Join-Path $OUT 'bench_mma.exe'
  }
  'test_lqnorm' {
    $files = @((Join-Path $TST 'test_lqnorm.cu'), (Join-Path $SRC 'lqproj.cu'))
    $exe = Join-Path $OUT 'test_lqnorm.exe'
  }
  'calibrate_mma' {
    $files = @((Join-Path $TST 'calibrate_mma.cu'))
    $exe = Join-Path $OUT 'calibrate_mma.exe'
  }
  'test_mma_frag' {
    $files = @((Join-Path $TST 'test_mma_frag.cu'))
    $exe = Join-Path $OUT 'test_mma_frag.exe'
  }
  'recavsr_cuda' {
    $files = @(
      (Join-Path $SRC 'main.cpp'),
      (Join-Path $SRC 'pack.cpp'),
      (Join-Path $SRC 'gemm.cu'),
      (Join-Path $SRC 'norms.cu'),
      (Join-Path $SRC 'attn_dit.cu'),
      (Join-Path $SRC 'attn_flash.cu'),
      (Join-Path $SRC 'lqproj.cu'),
      (Join-Path $SRC 'model.cu')
    )
    $exe = Join-Path $OUT 'recavsr_cuda.exe'
  }
  default { throw "unknown target $Target" }
}

$argList = @('-O3', '-std=c++17', "-arch=$Arch", '-I', $INC, '-o', $exe)
if ($env:RCVR_PTXAS_VERBOSE -eq '1') { $argList += '-Xptxas', '-v' }
$argList += $files
Write-Output "building $Target -> $exe"
& $CUDA @argList
$code = $LASTEXITCODE
if ($code -ne 0) { throw "nvcc failed with $code" }
Write-Output "built $exe"
