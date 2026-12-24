@echo off
REM Re-verify the B1 baseline matrix (PyTorch / ORT FP16 / TRT FP16 / TRT FP32 / ORT FP32-stream)
REM from the dcafe7c baseline scripts, writing large artifacts to D: (E: is full).
setlocal
set ROOT=E:\PycharmProjects\SR_Deblur_DeNoise\ReCaVSR-glm-5.4-perf
set OUT=D:\recavsr_glm_perf
set PATH=C:\Users\hohba\anaconda3\envs\video;C:\Users\hohba\anaconda3\envs\video\Library\bin;C:\Users\hohba\anaconda3\envs\video\Scripts;C:\Windows\system32;C:\Windows;C:\Users\hohba\anaconda3\Lib\site-packages\tensorrt_libs
set PYTHONIOENCODING=utf-8
set PY=E:\PycharmProjects\SR_Deblur_DeNoise\ReCaVSR\.venv\Scripts\python.exe
cd /d %ROOT%
if not exist %OUT%\export\b1 mkdir %OUT%\export\b1
if not exist %OUT%\results mkdir %OUT%\results
if not exist %OUT%\logs mkdir %OUT%\logs
if not exist %OUT%\outputs mkdir %OUT%\outputs
echo [%date% %time%] start >> %OUT%\logs\pipeline.log

echo [%date% %time%] pytorch >> %OUT%\logs\pipeline.log
%PY% benchmarks\scripts\bench_pytorch.py --case B1 --warmups 2 --runs 3 --reference-dir benchmarks\reference\B1 --json-out %OUT%\results\pytorch_B1.json > %OUT%\logs\bench_pytorch_B1.log 2>&1
echo [%date% %time%] pytorch rc=%errorlevel% >> %OUT%\logs\pipeline.log

echo [%date% %time%] export fp16 >> %OUT%\logs\pipeline.log
%PY% benchmarks\scripts\export_onnx.py --kind dit --case B1 --prefix --dtype float16 --out %OUT%\export\b1\dit_prefix_fp16.onnx > %OUT%\logs\export_dit_prefix_fp16.log 2>&1
echo [%date% %time%] export prefix rc=%errorlevel% >> %OUT%\logs\pipeline.log
%PY% benchmarks\scripts\export_onnx.py --kind dit --case B1 --body --dtype float16 --out %OUT%\export\b1\dit_body_fp16.onnx > %OUT%\logs\export_dit_body_fp16.log 2>&1
echo [%date% %time%] export body rc=%errorlevel% >> %OUT%\logs\pipeline.log
%PY% benchmarks\scripts\export_onnx.py --kind flash --case B1 --dtype float16 --out %OUT%\export\b1\flashdecoder_fp16.onnx > %OUT%\logs\export_flash_fp16.log 2>&1
echo [%date% %time%] export flash rc=%errorlevel% >> %OUT%\logs\pipeline.log

echo [%date% %time%] bench onnx fp16 >> %OUT%\logs\pipeline.log
%PY% benchmarks\scripts\bench_onnx.py --case B1 --dtype float16 --manifest-dir %OUT%\export\b1 --warmups 1 --runs 3 --json-out %OUT%\results\onnx_fp16_B1.json --save-dir %OUT%\outputs\onnx > %OUT%\logs\bench_onnx_fp16_B1.log 2>&1
echo [%date% %time%] bench onnx rc=%errorlevel% >> %OUT%\logs\pipeline.log

echo [%date% %time%] build trt fp16 >> %OUT%\logs\pipeline.log
%PY% benchmarks\scripts\build_trt_engine.py --onnx %OUT%\export\b1\dit_prefix_fp16.onnx --out %OUT%\export\b1\dit_prefix_fp16.engine --workspace-mib 2048 --opt-level 0 --max-tactics 1 --progress > %OUT%\logs\build_trt_prefix_fp16.log 2>&1
echo [%date% %time%] build prefix rc=%errorlevel% >> %OUT%\logs\pipeline.log
copy /Y %OUT%\export\b1\dit_prefix_fp16.engine.build.json %OUT%\results\ >>nul
%PY% benchmarks\scripts\build_trt_engine.py --onnx %OUT%\export\b1\dit_body_fp16.onnx --out %OUT%\export\b1\dit_body_fp16.engine --workspace-mib 2048 --opt-level 0 --max-tactics 1 --progress > %OUT%\logs\build_trt_body_fp16.log 2>&1
echo [%date% %time%] build body rc=%errorlevel% >> %OUT%\logs\pipeline.log
copy /Y %OUT%\export\b1\dit_body_fp16.engine.build.json %OUT%\results\ >>nul
%PY% benchmarks\scripts\build_trt_engine.py --onnx %OUT%\export\b1\flashdecoder_fp16.onnx --out %OUT%\export\b1\flashdecoder_fp16.engine --workspace-mib 1024 --progress > %OUT%\logs\build_trt_flash_fp16.log 2>&1
echo [%date% %time%] build flash rc=%errorlevel% >> %OUT%\logs\pipeline.log
copy /Y %OUT%\export\b1\flashdecoder_fp16.engine.build.json %OUT%\results\ >>nul

echo [%date% %time%] bench trt fp16 >> %OUT%\logs\pipeline.log
%PY% benchmarks\scripts\bench_trt.py --case B1 --dtype float16 --manifest-dir %OUT%\export\b1 --warmups 1 --runs 3 --json-out %OUT%\results\trt_fp16_B1.json --save-dir %OUT%\outputs\trt > %OUT%\logs\bench_trt_fp16_B1.log 2>&1
echo [%date% %time%] bench trt fp16 rc=%errorlevel% >> %OUT%\logs\pipeline.log

echo [%date% %time%] export fp32 >> %OUT%\logs\pipeline.log
%PY% benchmarks\scripts\export_onnx.py --kind dit --case B1 --prefix --dtype float32 --out %OUT%\export\b1\dit_prefix_fp32.onnx > %OUT%\logs\export_dit_prefix_fp32.log 2>&1
echo [%date% %time%] export prefix fp32 rc=%errorlevel% >> %OUT%\logs\pipeline.log
%PY% benchmarks\scripts\export_onnx.py --kind dit --case B1 --body --dtype float32 --out %OUT%\export\b1\dit_body_fp32.onnx > %OUT%\logs\export_dit_body_fp32.log 2>&1
echo [%date% %time%] export body fp32 rc=%errorlevel% >> %OUT%\logs\pipeline.log
%PY% benchmarks\scripts\export_onnx.py --kind flash --case B1 --dtype float32 --out %OUT%\export\b1\flashdecoder_fp32.onnx > %OUT%\logs\export_flash_fp32.log 2>&1
echo [%date% %time%] export flash fp32 rc=%errorlevel% >> %OUT%\logs\pipeline.log

echo [%date% %time%] build trt fp32 (weight streaming) >> %OUT%\logs\pipeline.log
%PY% benchmarks\scripts\build_trt_engine.py --onnx %OUT%\export\b1\dit_prefix_fp32.onnx --out %OUT%\export\b1\dit_prefix_fp32.engine --workspace-mib 2048 --opt-level 0 --max-tactics 1 --weight-streaming --progress > %OUT%\logs\build_trt_prefix_fp32.log 2>&1
echo [%date% %time%] build prefix fp32 rc=%errorlevel% >> %OUT%\logs\pipeline.log
copy /Y %OUT%\export\b1\dit_prefix_fp32.engine.build.json %OUT%\results\ >>nul
del /Q %OUT%\export\b1\dit_prefix_fp32.onnx.data
%PY% benchmarks\scripts\build_trt_engine.py --onnx %OUT%\export\b1\dit_body_fp32.onnx --out %OUT%\export\b1\dit_body_fp32.engine --workspace-mib 2048 --opt-level 0 --max-tactics 1 --weight-streaming --progress > %OUT%\logs\build_trt_body_fp32.log 2>&1
echo [%date% %time%] build body fp32 rc=%errorlevel% >> %OUT%\logs\pipeline.log
copy /Y %OUT%\export\b1\dit_body_fp32.engine.build.json %OUT%\results\ >>nul
del /Q %OUT%\export\b1\dit_body_fp32.onnx.data
%PY% benchmarks\scripts\build_trt_engine.py --onnx %OUT%\export\b1\flashdecoder_fp32.onnx --out %OUT%\export\b1\flashdecoder_fp32.engine --workspace-mib 2048 --opt-level 0 --max-tactics 1 --progress > %OUT%\logs\build_trt_flash_fp32.log 2>&1
echo [%date% %time%] build flash fp32 rc=%errorlevel% >> %OUT%\logs\pipeline.log
copy /Y %OUT%\export\b1\flashdecoder_fp32.engine.build.json %OUT%\results\ >>nul

echo [%date% %time%] bench trt fp32 >> %OUT%\logs\pipeline.log
%PY% benchmarks\scripts\bench_trt.py --case B1 --dtype float32 --manifest-dir %OUT%\export\b1 --warmups 1 --runs 3 --weight-streaming-budget-mib 4096 --json-out %OUT%\results\trt_fp32_B1.json --save-dir %OUT%\outputs\trt > %OUT%\logs\bench_trt_fp32_B1.log 2>&1
echo [%date% %time%] bench trt fp32 rc=%errorlevel% >> %OUT%\logs\pipeline.log

echo [%date% %time%] export onnx fp32 stream >> %OUT%\logs\pipeline.log
if not exist %OUT%\export\fp32_stream\b1 mkdir %OUT%\export\fp32_stream\b1
%PY% benchmarks\scripts\export_onnx_fp32_stream.py --case B1 --out-dir %OUT%\export\fp32_stream\b1 > %OUT%\logs\export_fp32_stream_B1.log 2>&1
echo [%date% %time%] export fp32 stream rc=%errorlevel% >> %OUT%\logs\pipeline.log
%PY% benchmarks\scripts\bench_onnx_fp32.py --case B1 --warmups 1 --runs 3 --json-out %OUT%\results\onnx_fp32_B1.json --save-dir %OUT%\outputs\onnx_fp32 --export-dir %OUT%\export\fp32_stream\b1 > %OUT%\logs\bench_onnx_fp32_B1.log 2>&1
echo [%date% %time%] bench onnx fp32 rc=%errorlevel% >> %OUT%\logs\pipeline.log

echo [%date% %time%] done >> %OUT%\logs\pipeline.log
endlocal
