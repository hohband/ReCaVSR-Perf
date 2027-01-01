param(
  [string]$Python = 'E:\PycharmProjects\SR_Deblur_DeNoise\ReCaVSR\.venv\Scripts\python.exe',
  [string]$CondaPython = 'C:\Users\hohba\anaconda3\python.exe',
  [string]$Pack = 'E:\ReCaVSR_minimax_01\pack\recavsr_b1.rcvspk',
  [string]$Evidence = 'E:\ReCaVSR-minimax-perf\benchmarks\evidence\20270101_recheck',
  [string]$ExportDir = 'E:\ReCaVSR-minimax-perf\benchmarks\export\b1',
  [string]$TrtLib = 'E:\trt_runtime\tensorrt_libs'
)

# Re-measures the whole B1 matrix after the checkpoint was re-downloaded.
#
# The first download of transformer.safetensors was corrupt (the parallel range
# downloader accepted a full 200 response and wrote it at the chunk offset),
# so every number that was taken with those weights describes the wrong model.
# This script rebuilds the artefacts from the verified checkpoint and repeats
# every measurement:
#
#   1. pack the weights            (tools/pack_weights.py)
#   2. export the ONNX graphs      (benchmarks/scripts/export_onnx.py)
#   3. the native CUDA executor    (native/cuda/build/recavsr_cuda.exe)
#   4. ONNX Runtime FP16 / FP32    (benchmarks/scripts/bench_onnx*.py)
#   5. TensorRT FP16 / FP32        (build_trt_engine.py + bench_trt.py)
#
# The script is pure ASCII on purpose: PowerShell 5.1 reads a UTF-8 file
# without a BOM as ANSI.

$ErrorActionPreference = 'Continue'
$repo = 'E:\ReCaVSR-minimax-perf'
$env:PATH = $TrtLib + ';' + $env:PATH
New-Item -ItemType Directory -Force -Path $Evidence, $ExportDir | Out-Null

function Step($name, $block) {
  Write-Host ""
  Write-Host "=== $name ==="
  & $block
  if ($LASTEXITCODE -ne 0) { Write-Host "!!! $name failed with $LASTEXITCODE" }
}

Step 'pack weights' {
  & $Python "$repo\tools\pack_weights.py" --checkpoint-dir "$repo\checkpoints" --out $Pack
}

$graphs = @(
  @{ kind = 'dit'; flag = '--prefix'; dtype = 'float16'; name = 'dit_prefix_fp16.onnx' },
  @{ kind = 'dit'; flag = '--body'; dtype = 'float16'; name = 'dit_body_fp16.onnx' },
  @{ kind = 'flash'; flag = ''; dtype = 'float16'; name = 'flashdecoder_fp16.onnx' },
  @{ kind = 'dit'; flag = '--prefix'; dtype = 'float32'; name = 'dit_prefix_fp32.onnx' },
  @{ kind = 'dit'; flag = '--body'; dtype = 'float32'; name = 'dit_body_fp32.onnx' },
  @{ kind = 'flash'; flag = ''; dtype = 'float32'; name = 'flashdecoder_fp32.onnx' }
)
foreach ($g in $graphs) {
  Step "export $($g.name)" {
    $args = @("$repo\benchmarks\scripts\export_onnx.py", '--kind', $g.kind)
    if ($g.flag) { $args += $g.flag }
    $args += @('--case', 'B1', '--dtype', $g.dtype, '--out', "$ExportDir\$($g.name)")
    & $Python @args *> "$Evidence\export_$($g.name).log"
    Get-Content "$Evidence\export_$($g.name).log" -Tail 1
  }
}

Step 'export the fp32 weight streaming graphs' {
  & $Python "$repo\benchmarks\scripts\export_onnx_fp32_stream.py" --case B1 `
    --out-dir "$repo\benchmarks\export\fp32_stream\b1" *> "$Evidence\export_fp32_stream.log"
  Get-Content "$Evidence\export_fp32_stream.log" -Tail 1
}

Step 'native CUDA executor' {
  & "$repo\native\cuda\build\recavsr_cuda.exe" --pack $Pack `
    --input 'E:\ReCaVSR_minimax_01\native\B1\input.rgb' `
    --output 'E:\ReCaVSR_minimax_01\native\B1\output.rgb' `
    --frames 61 --width 320 --height 240 --warmup 1 --runs 3
  & $Python "$repo\tools\run_native.py" --exe "$repo\native\cuda\build\recavsr_cuda.exe" `
    --pack $Pack --case B1 --reference 'E:\ReCaVSR_minimax_01\reference\B1' `
    --json "$Evidence\native_B1.json"
}

Step 'ONNX Runtime FP16' {
  & $Python "$repo\benchmarks\scripts\bench_onnx.py" --case B1 --dtype float16 `
    --manifest-dir $ExportDir --warmups 1 --runs 3 `
    --json-out "$Evidence\onnx_fp16_B1.json" --save-dir "$repo\benchmarks\outputs\onnx" `
    *> "$Evidence\bench_onnx_fp16.log"
  Get-Content "$Evidence\bench_onnx_fp16.log" -Tail 2
}

Step 'ONNX Runtime FP32 (weight streaming)' {
  & $Python "$repo\benchmarks\scripts\bench_onnx_fp32.py" --case B1 --warmups 1 --runs 3 `
    --json-out "$Evidence\onnx_fp32_B1.json" --save-dir "$repo\benchmarks\outputs\onnx_fp32" `
    *> "$Evidence\bench_onnx_fp32.log"
  Get-Content "$Evidence\bench_onnx_fp32.log" -Tail 2
}

$engines = @(
  @{ name = 'dit_prefix_fp16'; extra = '' },
  @{ name = 'dit_body_fp16'; extra = '' },
  @{ name = 'flashdecoder_fp16'; extra = '' },
  @{ name = 'dit_prefix_fp32'; extra = '--weight-streaming' },
  @{ name = 'dit_body_fp32'; extra = '--weight-streaming' },
  @{ name = 'flashdecoder_fp32'; extra = '' }
)
foreach ($e in $engines) {
  Step "build $($e.name).engine" {
    & $CondaPython "$repo\benchmarks\scripts\build_trt_engine.py" `
      --onnx "$ExportDir\$($e.name).onnx" --out "$ExportDir\$($e.name).engine" `
      --workspace-mib 2048 --opt-level 0 --max-tactics 1 --progress $e.extra `
      *> "$Evidence\build_$($e.name).log"
    Get-Content "$Evidence\build_$($e.name).log" -Tail 1
  }
}

Step 'TensorRT FP16' {
  & $Python "$repo\benchmarks\scripts\bench_trt.py" --case B1 --dtype float16 `
    --manifest-dir $ExportDir --warmups 1 --runs 3 `
    --json-out "$Evidence\trt_fp16_B1.json" --save-dir "$repo\benchmarks\outputs\trt" `
    *> "$Evidence\bench_trt_fp16.log"
  Get-Content "$Evidence\bench_trt_fp16.log" -Tail 2
}

Step 'TensorRT FP32 (weight streaming)' {
  & $Python "$repo\benchmarks\scripts\bench_trt.py" --case B1 --dtype float32 `
    --manifest-dir $ExportDir --warmups 1 --runs 3 --weight-streaming-budget-mib 4096 `
    --json-out "$Evidence\trt_fp32_B1.json" --save-dir "$repo\benchmarks\outputs\trt" `
    *> "$Evidence\bench_trt_fp32.log"
  Get-Content "$Evidence\bench_trt_fp32.log" -Tail 2
}

Write-Host ""
Write-Host "=== done, evidence in $Evidence ==="
