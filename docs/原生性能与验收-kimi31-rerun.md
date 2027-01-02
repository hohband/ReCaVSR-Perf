# ReCaVSR 原生性能与验收（kimi-k3.1-pro-rerun）

## 状态摘要

本分支从唯一基线 `dcafe7c0259bb4f830d01fb688003b3d772b7a53` 独立实现，未使用其他优化分支的代码、成绩或产物。

- NVIDIA 原生 CUDA：完整 61 帧、质量与跨进程确定性已通过；按层权重流式配置也在 8 GB 级别显存预算内。当前速度仍低于 TensorRT FP16 目标。
- AMD 原生 Vulkan：完整 61 帧已跑通，prefix 前 21 帧质量通过；body 数值误差尚未达到质量门禁，不作为合格配置交付。
- 五类基线均已独立复测。冻结参考 SHA-256 与任务指定值一致。

## 固定基准与原始依据

- B1：前 61 帧，320×240→1280×960，25 fps，seed 42，22×40 attention window，FlashDecoder。
- 输入 SHA-256：`18ec399da9018ef5072975660ba888fd723b67ffd0d87b607a8c4ed8edf00319`。
- 冻结 RGB SHA-256：`09519f2a47a5b808fc805deda8f5b31a9c07a9696f522783fb96a9b1a456a2c1`。
- 模型包：`model_bf16.rcv`，9,601,214,304 B，882 个张量，SHA-256 `10ad9f3bcc91445eb7d7a89a5d4a1bcffe94203fb874ed37e2210879d35a47a6`。
- 输入包：`input_B1.rci`，28,865,552 B，SHA-256 `9eeef71ff4c7962f583361c4dfab5c9087775e383d76a49b8e25431a3aa2225a`。
- 权重包只包含输入无关权重、转置线性权重、FP32 norm master、固定 prompt/timestep、cross-K/V、modulation 和 RoPE 条件；不包含视频预测或跨轮次缓存。原始 checkpoint 未修改。

## 环境

| 项目 | win-home | AMD 远程机 |
|---|---|---|
| GPU | RTX 5060 Ti 16 GB，CC 12.0，36 SM | Radeon RX 9060 XT 8 GB |
| OS | Windows 11 build 26200 | Windows 10 19045 |
| 驱动 | 595.97 | 32.0.32029.2010 |
| 编译器 | nvcc 12.8.61、MSVC 17.6.4 | 同左，glslang 16.7.0 |
| 主要运行时 | CUDA Runtime 静态链接 | Vulkan 1.4.359，动态 `vulkan-1.dll` |
| 其他 | PyTorch 2.10、ORT 1.25.1、TRT 11.1.0.106 | heap0 budget 7,403,888,128 B |

RDNA4 实测支持 16×16×16 cooperative matrix、BF16/FP16/FP8，`maxComputeSharedMemorySize=32768`。RTX 5060 Ti `sharedMemPerBlockOptin=101376`。

## 基线复测

| 配置 | 稳态中位数（秒） | FPS | PSNR-Y | SSIM-Y |
|---|---:|---:|---:|---:|
| PyTorch BF16 | 9.9714 | 6.1175 | 参考 | 参考 |
| ONNX Runtime FP16 | 13.1684 | 4.6323 | 45.2379 | 0.996731 |
| ONNX Runtime FP32 weight streaming | 79.0653 | 0.7715 | 45.4301 | 0.996822 |
| TensorRT FP16 | 11.4097 | 5.3463 | 42.9877 | 0.993542 |
| TensorRT FP32 weight streaming | 20.3093 | 3.0035 | 43.2164 | 0.993708 |

用户固定门禁为 PSNR-Y 42.99、SSIM-Y 0.9940。本次 TRT FP16 两项均略低，TRT FP32 的 SSIM-Y 略低；不能用这些基线替代原生质量门禁。

## NVIDIA 实现

### 架构

- 独立 C++/CUDA 可执行文件，静态 CUDA Runtime，无 Python、ORT、TensorRT、cuBLAS、cuDNN 或其他推理库。
- 完整 6 次 DiT 和 16 次 FlashDecoder，包含预处理、recycle、两级因果 LQ 卷积、KV routing、RGB 回读。
- 自写 BF16 WMMA GEMM、warp-tiled DiT/cross/Flash attention、WMMA Flash refinement、norm、RoPE、pixel layout 和输出内核。
- GEMM 16 B 向量装载；attention 使用 `exp2` 和固定 40 宽度索引快速路径。
- `dumpbin /dependents` 仅显示 `KERNEL32.dll`。

### 当前实测配置

| 配置 | 稳态时间（秒） | 质量 | 显存/主机内存 |
|---|---:|---|---|
| 最快常驻权重，正式 2+3 | 40.7060 | 46.3671 / 0.997067 | 外部峰值 15297 MiB |
| 最快配置第二独立进程 | 40.6397 | 同一 RGB 哈希 | 外部峰值 15297 MiB |
| 按层固定主机权重流式 | 46.5931 | 46.3671 / 0.997067 | 外部峰值 7291 MiB；分配器 7,227,814,096 B；pinned host 9.60 GB |

最快 RGB SHA-256：`4107e5485a46d42d41f07d7458c4ba49bccb40eb5e31abff7d726c93fb244bac`。两组正式输出一致，六轮中位数 40.6729 秒。流式每轮传输 52,106,158,080 B。当前最快仍慢于 TRT FP16 的 11.4097 秒，速度目标未完成。

### 主要实验

| 编号 | 假设与结果 | 决定 |
|---|---|---|
| E01 | 融合 QKV 的历史 V 行 stride 错误；改用紧凑 `vnorm` | 采用，恢复全部后续帧质量 |
| E02 | warp-tiled attention，标量 255.175→59.0455 s | 采用 |
| E03 | 128×128 GEMM tile 降低占用 | 回退 |
| E04 | 16 B 向量 GEMM，约 10–12.5→15.8–19.9 TFLOPS | 采用 |
| E05 | Flash pair query，几乎无收益 | 回退 |
| E06 | DiT WMMA 32/64 key，仍慢于 warp | 回退；Flash refinement 采用 WMMA |
| E07 | `exp2` 与固定 40 宽度快速索引 | 采用，39.8062 s 单轮版本 |
| E08 | 首次 decoder KV current+current-only 语义 | 采用；避免未初始化读取及多余历史 |
| E09 | 按层固定主机权重流式 | 采用为低显存配置，约 13% 速度代价 |

## AMD Vulkan 实现

### 架构与显存

- 独立 C++ host、动态 Vulkan loader、自写 SPIR-V compute shaders。
- FP32 cooperative-matrix GEMM + BF16 epilogue；小 K 保留标量回退。
- 完整模型与流式状态，无 PyTorch、ORT、DirectML、TensorRT 或 ROCm 推理框架。
- 4096 行 im2col 分块，将临时空间从约 2.92 GB 降至约 604 MB。
- prefix 分配器峰值约 5.1 GiB，完整 B1 峰值 5,426,632,928 B，满足 8 GB 物理预算。

### 已验证的正确性修复

- push constants 由 15 改为 16 个 uint，修复 `a14` 越界和 `a11` 错位。
- 分块 im2col 先求全局行，再计算空间/时间坐标。
- decoder 使用 `60×80=4800` 而非 DiT 的 1200 span；latent 改为 NHWC。
- norm3 使用第 3/4 段 modulation。
- 首次 FlashDecoder 仅使用 current K/V，不重复历史。
- GLSL 时间窗所有参与减法比较的表达式转为有符号 int，避免全 key 被跳过。
- RoPE、KV 物理 slot、FP32 norm master 和后续 cache 语义均逐项对拍。

### 当前结果和剩余问题

prefix 前 21 帧 PSNR-Y 45.7330、SSIM-Y 0.997178；首个 attention MAE 0.00249。最新完整 B1 用时 206.249 秒，分配器峰值 5,426,632,928 B，但 PSNR-Y 仅 36.8678、SSIM-Y 0.957572，未达到 42.99/0.9940 门禁。当前没有可接受的 AMD A/B/C 配置。

已做但未解决 body 误差的实验：64-key online softmax、BF16 probability、标量 FP32 GEMM、cooperative tile、past-K/V/RoPE 对拍。第二步 latent MAE 约 0.11，prefix latent MAE 约 0.0104；前 30 层误差逐步累积，未发现新的单点跳变。

## 计时与证据边界

- 稳态计时包含 resize、归一化、全部 DiT/FlashDecoder、后处理和 RGB 回读，不包含模型加载和 MP4 编解码。
- 正式 CUDA 配置均执行 2 次预热、3 次稳态；最快配置另用独立新进程执行相同流程。
- `native_v10` 曾被其他任务 GPU 负载污染，已排除其 205.848 s 成绩，不用于结论。
- 所有输出以编码前 RGB 和基线原始质量函数评分。
- 微基准仅用于选择候选，不替代完整 B1。

证据目录：`benchmarks/evidence/kimi31_rerun/`。本文和证据不包含大型权重、引擎、视频或中间张量。

## 交付与清理

- Windows ZIP：`build/kimi31-rerun-b1-win64.zip`，含 CUDA/Vulkan EXE、生产 SPIR-V、运行脚本、README、LICENSE 和内部 SHA-256 清单；已验证 ZIP 与全部内部哈希。
- ZIP SHA-256：`4f44677392d1456859dd695269a03cb5dba32e6623c3b25bf314dc4655343768`。
- 本机清理前 C/E 可用空间：53.78/14.55 GiB；清理后 160.84/70.38 GiB。
- AMD 清理前/后 C 盘可用空间：279.98/346.35 GiB。
- 已删除临时 ONNX/TRT、可再生模型包、诊断 RGB 和测试构建目录；保留原始权重、原始输入、独立冻结参考、最终源码/文档/证据、最终 RGB 和 ZIP。
