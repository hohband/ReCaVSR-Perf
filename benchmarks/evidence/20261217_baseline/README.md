# 20261217_baseline — ReCaVSR B1 PyTorch / ONNX / TensorRT 基线证据

日期：2026-12-17。目标机：Windows 11 + NVIDIA GeForce RTX 5060 Ti 16 GB（CC 12.0, driver 595.97）。
用例 **B1**：`assets/bench/demo_2.mp4` 61 帧，320×240 → 1280×960，seed=42，window=22×40，
`--no-compile-blocks --no-compile-decoder`（与 `benchmarks/reference/B1` 冻结参考一致）。

## 文件

| 文件 | 内容 |
| --- | --- |
| `pytorch_B1.json` | PyTorch BF16/mixed 基线（`bench_pytorch.py`） |
| `onnx_fp16_B1.json` | ONNX Runtime CUDA EP FP16 基线（`bench_onnx.py`） |
| `onnx_fp32_B1.json` | ONNX Runtime CUDA EP FP32 全流程权重图输入流式基线（`bench_onnx_fp32.py`） |
| `trt_fp16_B1.json` | TensorRT 11.1 strongly-typed FP16（`bench_trt.py`） |
| `trt_fp32_B1.json` | TensorRT 11.1 strongly-typed FP32 + weight streaming（`bench_trt.py`） |
| `build/*.engine.build.json` | 引擎构建参数/耗时/大小 |
| `build/*.onnx.manifest.json` | 固定 shape 的 ONNX 输入/输出/action 清单 |
| `build/export_*.log` | ONNX 导出日志 |
| `build/fp32_stream/*.manifest.json` | FP32 权重流式子图输入/输出清单 |
| `build/bench_onnx_fp32_B1.log` / `build/export_fp32_stream_B1.log` | FP32 流式基准/导出日志 |

## 摘要（B1 steady，61 帧）

| 后端 | loop s | fps | DiT prefix / body-decoder s | 外部 GPU 峰值 MiB | PSNR-Y / SSIM-Y / 最低帧 PSNR-Y |
| --- | ---: | ---: | --- | ---: | --- |
| PyTorch BF16 | 12.606 | 4.839 | DiT 9.977 / decoder 1.907 | 15284.6 | 参考 |
| ONNX Runtime FP16 | 15.828 | 3.854 | 4.227 / 11.601 | 15598.6 | 45.24 / 0.997 / 38.42 |
| ONNX Runtime FP32（权重图输入流式，全 FP32 attention） | 91.655 | 0.666 | 4.226 / 86.777 | 15636.6 | 45.43 / 0.997 / 38.50 |
| TensorRT FP16（strong typed，attention 例外见主文档） | 13.572 | 4.495 | 3.971 / 9.601 | 15714.6 | 42.99 / 0.994 / 37.20 |
| TensorRT FP32（strong typed + weight streaming 4096 MiB） | 21.863 | 2.790 | 6.741 / 15.122 | 15344.6 | 43.22 / 0.994 / 37.33 |

- 质量参考是 `benchmarks/reference/B1/frames`（PyTorch 冻结 raw PNG 帧，非 MP4）；逐帧完整指标在 JSON 的
  `summary.quality_vs_reference` / `per_frame`。
- 引擎 SHA-256、ONNX SHA-256 都已记录在对应 JSON 的 `files` 字段。
- 大型产物（ONNX external data、`.engine`）在 `benchmarks/export/b1/`，受 `.gitignore` 管理不入库；
  FP32 `dit_prefix_fp32.onnx` / `dit_body_fp32.onnx` 的 `.onnx.data` 在构建 FP32 引擎后已删除以节省磁盘，
  保留 `.onnx` 与 `.manifest.json`（重建需重新导出）。
- ONNX FP32 权重流式产物在 `benchmarks/export/fp32_stream/b1/`（脚本 `export_onnx_fp32_stream.py` /
  `bench_onnx_fp32.py`）：权重不作为 ONNX initializer，按层流式从主机拷贝到共享 GPU 图输入缓冲；全 FP32
  attention（`use_tf32=0`，无 FP16 cast）；三次 steady 输出哈希一致；方法与坑见基线与交接文档。

完整方法、精度说明、复现命令与已知坑见
[`docs/性能基线-20261217.md`](../../../docs/性能基线-20261217.md)。
