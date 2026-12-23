# 20261223_opt 优化证据索引

分支 `other-model-opt`，严格基于 `dcafe7c0259bb4f830d01fb688003b3d772b7a53`。完整方法、命令、表格、失败实验和未达标项见：

- `../../../docs/性能优化报告-20261223-other-model-opt.md`
- `../../../native_cuda/README.md`
- `../../../vulkan_executor/README.md`

## 核心结论

- NVIDIA 原生 CUDA B1 完整 61 帧通过全部质量、确定性、驱动外依赖审计：
  - 最快档（BF16 常驻）稳态中位数 **9.6040 s**（TRT FP16 基线 13.5718 s，快 29.2%），PSNR-Y **46.5254 dB**、SSIM-Y **0.997157**。
  - 最快、均衡 65% 流式、全流式最低显存、模拟 8 GiB 部分流式四个档位，各自 5 次以及 no-PTX-JIT 3 次原始 RGB 输出 SHA-256 全部为 `2928c41c2d0e7733944bd362f852f2347513ae9db5b457cce66ab7b876a04e9b`。
  - 8 GiB 档明确是在 RTX 5060 Ti 16 GB 上的**模拟预算**验证，不是 8 GB N 卡实机。
- AMD RX 9060 XT Vulkan 为**部分交付**：有真机 GEMM 精度/吞吐、能力/heap 和 8 GiB 内主机权重流式线性子图证据，但**未交付完整 61 帧 B1 Vulkan 推理**，未声称质量或速度门槛通过。

## 文件说明

| 文件 | 内容 |
| --- | --- |
| `baseline_verification.json`、`repro_pytorch_B1.json` | dcafe7c 证据/参考/原始权重哈希复核，新跑 PyTorch B1 JSON |
| `cuda_fastest_resident.json`、`cuda_balanced_partial65.json`、`cuda_lowmem_full_stream.json`、`cuda_sim8g_partial33.json` | 最终同一 CUDA EXE 四档 5 次完整 B1 计时、三种显存口径、质量和 SHA256 |
| `cuda_optimization_history.json` | 优化对照、CUTLASS tile 反例、回退和根因修复 |
| `cuda_runtime_audit.json`、`cuda_dumpbin_*`、`cuda_cuobjdump_*` | 只依赖驱动证明、`CUDA_DISABLE_PTX_JIT=1` 完整推理、模块列表 |
| `cuda_memcheck.log` | Compute-sanitizer memcheck 最终日志/结果 |
| `pack_summary.json`、`pack_manifest.txt`、`input_manifest.json` | pack 与预处理输入哈希/结构（大文件不入库） |
| `vulkan_*.json`、`vulkan_dumpbin_dependents.txt` | AMD 探针、coopmat 能力、12 矩阵精度/吞吐、线性流式子图 heap/PDH 数据、依赖审计 |
| `manifest.json` | 全部证据/源码/二进制/SPV/pack 文件哈希与验收布尔值汇总 |
