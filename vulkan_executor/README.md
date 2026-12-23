# Vulkan RDNA4 执行器与权重流式基准（部分交付）

> **重要范围声明**：本目录交付的是自写原生 Vulkan C++ 运行时、cooperative-matrix GEMM 着色器、真实 RX 9060 XT 能力探针、单层矩阵数值验证和 6 步 DiT 线性 GEMM 权重流式子图基准。**它尚不是完整的 ReCaVSR B1 Vulkan 推理程序**；未在 Vulkan 上执行完整 61 帧 B1，因而未声称通过 B1 质量门禁、3 次 SHA-256 确定性或 TRT FP16 速度门槛。

运行时只动态加载 `vulkan-1.dll`，通过 `VK_NO_PROTOTYPES` 获取入口；静态导入只有 `KERNEL32.dll`。构建使用 Vulkan-Headers 1.4.363（已 vendored 到 `third_party/vulkan-headers`）和离线 glslang。

## 文件与哈希

- `src/probe.cpp` → `prebuilt/vk_probe.exe`（290,816 B，SHA-256 `ba166eb4e43e14a5afbeb93da03efc6c8d364ad97177b15608d4f444462a0226`）
- `src/vk_gemm_bench.cpp` → `prebuilt/vk_gemm_bench.exe`（400,896 B，SHA-256 `d565f8527b7245ab2be6e7af0b44104dfa9b59743713104d11ea2ff056da4cb9`）
- `shaders/gemm_fp16.comp` → `spv/gemm_fp16.spv`（9,512 B，SHA-256 `ff42a2a8ffcad14d9d7db4423bc394a36547487fff38dbd1b23e65fc2dbb1cdd`）
  - 256 线程/工作组（AMD wave64 下 4 个 subgroup），64×64 C tile，K-tile 64 共享内存双缓冲式 LDS 装载（sa/sb 各 8 KB + sc 4 KB = 20 KB），每个 subgroup 4 个 16×16 FP16→FP32 accumulator；边界通过 clamped load 和 guarded store 支持非 64 倍数 M/N（K 需为 16 倍数）。B 权重布局为离线转置的 `[K,N]` FP16，BF16 权重在正常数值范围内无损转 FP16。

## 构建

默认使用 `C:\Users\hohba\anaconda3\envs\video\Library\bin\glslang.exe`（16.2.0），也可用环境变量 `GLSLANG` 指定其它支持 `GL_KHR_cooperative_matrix` 的 glslang：

```bat
vulkan_executor\build.cmd
```

注：开发期间另一个外部 `.toolchains` 中的 glslang 16.6 二进制在本 shell 下反复报 `Failed to open file ... .spv`（即使在 TEMP 目录），改用上述 conda 环境的 glslang 16.2 后正常编译并验证。

## 离线权重/测试输入导出

先从 CUDA packer 生成 `native_cuda/pack`（只读取原始权重）：

```powershell
$env:PATH = "C:\Users\hohba\anaconda3\envs\video;C:\Users\hohba\anaconda3\envs\video\Library\bin;C:\Users\hohba\anaconda3\envs\video\Scripts;C:\Windows\system32;C:\Windows"
python vulkan_executor\tools\export_stream_subset.py --source-layers 8
python vulkan_executor\tools\export_shape_suite.py
```

`dit_linear_fp16_bt_8src.bin`（2,315,255,808 B，SHA-256 `715aa18e0fec3523e6b096452eae4cfd7fbb6ca439ebe7741368e5af7649aa7b`）含前 8 层真实 DiT 线性权重（FP16 `[K,N]` 转置）；线性流式测试将 8 组权重循环映射到 30 个逻辑层。这是用于测试 PCIe/DMA 与 GEMM 瓶颈的子图代理，不是完整模型推理，也不是 30 组互不重复权重。

## 在 AMD 目标机复现子基准

构建后可用脚本一键部署到 `win-6800xt` 的独立目录 `C:\recavsr_vk_opt` 并运行探针、单 GEMM 验证和 8GB 预算线性流式调度：

```powershell
python vulkan_executor\tools\run_remote_benchmarks.py
# 已传过权重时：
python vulkan_executor\tools\run_remote_benchmarks.py --skip-weights-transfer --runs 3 --warmups 1
```

直接运行单矩阵测试：

```powershell
vk_gemm_bench.exe --mode single --spv gemm_fp16.spv --a single_a_fp16.bin --b single_b_fp16.bin --M 7200 --N 9216 --K 3072 --reps 20 --warmups 2 --runs 5 --json single.json --out c.bin
```

`per_gemm_gpu_ms` 字段为历史字段名，**实际计时口径是 CPU wall（`vkQueueSubmit` + `vkQueueWaitIdle`）包住一组 reps 次 dispatch 的总墙钟除以 reps**（当前报告已在其它字段标注 `timing_basis`）。线性流式 JSON 使用 `wall_ms_median` / `wall_ms_values`，每个 chunk 为 5 个逻辑层（避免 Windows TDR 2 秒单提交超时），累计 `queueSubmit`+`queueWaitIdle` 墙钟。

## 结果摘要与证据

详见 `docs/性能优化报告-20261223-other-model-opt.md` 和 `benchmarks/evidence/20261223_opt/vulkan_*.json`。关键事实：单 QKV 算子在 RX 9060 XT 上为 30.07 ms（13.56 TFLOPS），大矩阵约 12.8–13.8 TFLOPS，抽样行与 FP16 矩阵乘法参考 MAE 约 1e-7 量级；6 步 DiT 线性子图（1080 个 GEMM，不含 LQ/注意力/归一化/残差/FlashDecoder）compute-only 为 10.758 s，主机权重池流式为 18.546 s。显式 device-local Vulkan 分配峰值 0.659 GiB，外部 PDH Dedicated Usage 峰值 7.02 GiB（含驱动记账），低于 8 GiB，但完整 B1 速度/质量验收未完成。

---

## 2026-12-23 v2 更新：端到端原生 Vulkan B1 模型（真实 RX 9060 XT 8GB）

新增完整模型执行器源码：`src/vk_b1_executor.cpp`、`src/vk_model_common.hpp`、24 个模型 shader（`shaders/model/`，预编译 `.spv` 在 `spv_model/`）以及预编译 `prebuilt/vk_b1_executor.exe`。
静态导入仅 `KERNEL32.dll`；运行时只动态加载 `vulkan-1.dll`（Vulkan loader + AMD ICD + 系统 DLL），不使用 PyTorch/ORT/TRT/cuBLAS/cuDNN。

### 结果定位（诚实说明）
- 在真实 AMD RX 9060 XT 8GB 上完成 DiT（LQ + 30 层 + KV cache + local attention + cross attention + FFN）与 FlashDecoder 的完整端到端推理，7 个稳态输出 SHA-256 完全一致。
- 设备常驻显存（Vulkan allocator）约 **4.93 GiB**，外部 Windows PDH 适配器显存峰值在同次干净运行中为 **4.97 GiB**，远低于 8 GiB 预算。
- 稳态 loop wall（含 batch host sync 与 D2H）中位数约 **14.05 s**，**未达到** ≥NVIDIA（~7.1s）的速度目标，也略慢于 TRT FP16（13.57s）。
- 全模型质量均值约 **PSNR-Y 41.79 / SSIM-Y 0.9932**，略低于冻结质量门（42.99 / 0.9940）。对照实验：将 CUDA 的 latents 输入同一 Vulkan FlashDecoder，得到 **PSNR-Y 45.79 / SSIM-Y 0.99635**，说明 FlashDecoder 实现满足质量门，差距主要来自 INT8 量化与 FP16/BF16 数值差异经 DiT 累积后的 latent 偏差。
- 计算核心改进：FP16 coopmat GEMM 从 ~15 TFLOPS 提升到 ~44 TFLOPS（`gemm_fp16_256pipe16`），INT8 权重在 LDS 反量化后走 FP16 coopmat（~41 TFLOPS），6 步线性纯计算从 10.76s 降到 ~3.74–3.76s。

详细数据、原始循环值、哈希与复现步骤见 `benchmarks/evidence/20261223_vulkan_full/` 和 `docs/性能优化报告-20261223-v2-other-model-opt.md`。
