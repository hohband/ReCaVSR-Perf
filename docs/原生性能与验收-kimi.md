# ReCaVSR 原生 CUDA / Vulkan 性能与验收（kimi）

> 工作分支：`kimi-perf-opt`。统一基线：`dcafe7c0259bb4f830d01fb688003b3d772b7a53`。
> 本文只使用本分支独立生成的实现和实测数据。最终验收数值以 `benchmarks/evidence/kimi/` 中 JSON 为准；优化中途的版本用于说明取舍，不冒充最终入选配置。

## 1. 固定任务与数值契约

- B1：`assets/bench/demo_2.mp4` 前 61 帧，320×240 → 1280×960，25 fps，4× SR，seed=42，window=22×40，FlashDecoder。
- 输入 SHA-256：`18ec399da9018ef5072975660ba888fd723b67ffd0d87b607a8c4ed8edf00319`。
- 本分支独立冻结 RGB SHA-256：`09519f2a47a5b808fc805deda8f5b31a9c07a9696f522783fb96a9b1a456a2c1`，与指定哈希一致。
- 61 帧 = 6 次 DiT step（6/2/2/2/2/2 latent）+ 16 次 decoder latent-step。没有丢帧、跳帧、重复帧、降分辨率或改变时间步。
- 评分调用基线 `benchmarks/scripts/common.py` 的 `compare_videos`，对编码前 uint8 RGB 计算 BT.601 Y PSNR/SSIM 与 RGB-PSNR。门禁为 PSNR-Y ≥42.99 dB、SSIM-Y ≥0.9940。

## 2. 环境

### win-home

- Windows 11 26200，i5-13400，64 GiB RAM。
- NVIDIA GeForce RTX 5060 Ti 16311 MiB，CC 12.0，WDDM，驱动 595.97。
- CUDA Toolkit/Runtime 12.8，静态 cudart、静态 MSVC Runtime；nvcc 目标 `sm_120`。
- Python 3.11.14，PyTorch 2.10.0/CUDA 13.0；TensorRT 11.1.0.106，ONNX 1.22，ORT 1.25.1。
- 正式测试前 GPU 62 MiB、0% 利用率；实验串行执行。

### AMD（SSH `win-6800xt`，实际主机 WIN9600XT）

- Windows 10 19045，Xeon E5-2630 v4，64 GiB RAM。
- **AMD Radeon RX 9060 XT**，驱动 32.0.32029.2010。
- Vulkan instance 1.4.357 / device 1.4.359；wave64；LDS 32768 B；timestampPeriod=10 ns。
- device-local heap 8,271,167,488 B；探测时 budget 7,403,888,128 B。
- 支持 `VK_KHR_cooperative_matrix`、BF16、FP16、INT8 和 16-bit storage；实测存在 16×16×16 BF16 A/B → FP32 accumulator 组合。
- glslang 16.7.0（本任务独立源码构建），Vulkan-Headers 为本任务独立获取；运行时仅动态加载 `vulkan-1.dll`。

完整机器可读探测见 `amd_vulkan_probe.json`。

### 续作环境变化（2026-12-30）

- **win-home 的 NVIDIA dGPU 在本次续作中不可用**：自 2026-12-30 13:59 启动后 `PCI\VEN_10DE&DEV_2D04`（RTX 5060 Ti）在 PnP 中为 `CM_PROB_PHANTOM`，`nvlddmkm` 服务已停止，`nvidia-smi` 报权限不足；当前会话非管理员，无法重新枚举或重启该设备。
- 因此本次续作**没有重新编译运行或测量任何 CUDA 内核**；本文第 7 节的 CUDA 成绩仍然是本分支此前已验收的同一实现（`cuda2_*.json` 未改动）。
- Vulkan 工具链本次使用宿主机预装的 glslang 16.2.0 与第三方 Khronos Vulkan-Headers 1.4.363（上一轮为自建 glslang 16.7.0），SPIR-V 的 producer 版本因此不同，着色器语义未变。
- AMD 侧全部工作在真实 RX 9060 XT 上完成，不受该问题影响。

## 3. 离线包（输入无关预计算）

`native/common/pack_weights.py` 只读原始 checkpoints，不覆盖原文件：

- `weights.bin`：9,409,207,552 B，SHA-256 `8b5a71b300e92739b2b197cb8024eb5429e9c5370995dd6371b86fbb427afa28`。
  - 保留运行时实际需要的 DiT/FlashDecoder 权重；固定 prompt 的 text/time/cross-KV 投影不重复打包。
  - QKV 与 decoder gate/up 只做无算术拼接，矩阵保持 checkpoint `[N,K]` 布局。
- `fixed.bin`：231,535,104 B，SHA-256 `f1c8619caf3a3c1dd9fde45dcf2280ad5c6eeda95fdc71b6967c7080c074c409`。
  - 固定 prompt/timestep 的 cross-K/V、modulation、输出 scale/shift、RoPE、Wan mean/std 和 seed=42 noise。
  - 由未修改的 PyTorch 基线模型生成。noise 已逐位对照冻结 noise；不包含输入视频的 RGB、latent 或预测结果。
- `b1_input.rgb`：仅原始 MP4 解码出的 61 帧 RGB，SHA-256 `c130dc554f44cb4210b9656dc00108d2056d2761923ee42c371acd9c5e7a5753`；不是模型预测结果。
- 权重/fixed 包生成是离线一次性工作，不计入稳态；视频 resize、归一化、全部网络计算和 RGB 回读均在每轮原生推理内重新执行，没有跨轮次输入缓存。

AMD 传输后的 weights/fixed/input 哈希与 win-home 一致，传输不计入 GPU 稳态时间。

### 续作中的离线包重建（2026-12-30）

- `weights.bin` 重新生成，SHA-256 仍为 `8b5a71b300e92739b2b197cb8024eb5429e9c5370995dd6371b86fbb427afa28`（与上一轮逐位一致）。
- `fixed.bin` 因 dGPU 不可用而改为 CPU 生成，SHA-256 为 `894b93962023d8bcb461bd40ecf10b955a6dc4bad51c00dd925cc933c1742b03`（上一轮 GPU 版为 `f1c8619c…`）：
  - seed=42 的 6 组 noise **直接取自 `benchmarks/reference/B1/noise/noise_XX.npy`**，与 `TransformerSession.step()` 使用的 CUDA 生成器序列逐位相同（冻结脚本保存的即同一流）；
  - modulation / cross-KV / out scale-shift 由未修改的基线模型在 CPU 上计算，与 GPU 版只存在 bf16 累加顺序差异；
  - 影响量化：AMD 完整 B1 相对冻结参考的 PSNR-Y 为 45.8416 dB（上轮 GPU 包 45.8044 dB），无退化。
- `b1_input.rgb` 哈希不变：`c130dc554f44cb4210b9656dc00108d2056d2761923ee42c371acd9c5e7a5753`。
- `pack_weights.py` 新增 `--device` 与 `--noise-dir` 两个参数，用于在无 dGPU 主机上复现同样的固定条件。

## 4. CUDA 架构

### 4.1 执行计划

1. 原生 GPU 双线性 resize + 归一化。
2. 本轮内计算全部 31/16 个 LQ 因果卷积时间平面；流式 history 与全局绝对时间端点等价。按 512 行分块物化 im2col，避免每个 N tile 重复生成虚拟 A，也避免数 GB 全量 im2col。
3. 6 次 DiT step：30 层、静态 KV router、物理 slot、recycle latent、固定 cross-KV/modulation。
4. 16 次 decoder step：12 层 backbone + 2 层 refinement，保留有界 KV 和相对 RoPE。
5. clamp/round/RGB D2H 后结束稳态计时；原始 RGB 文件写出在计时外单独处理。

### 4.2 内核

- BF16 WMMA GEMM，FP32 累加。生产大矩阵为 64×128 CTA、K=64，16 B `uint4` 装载；小矩阵保留 64×64 回退。
- 在线 Flash Attention，BM=256（16×8×2 query）、BN=32，Q/K/V tensor core，FP32 softmax/累加。
- D=64 与 D=128 分模板，避免 FlashDecoder 一半无效工作。
- sm_120 accumulator 行映射由独立探针实测：`row=lane/4 + ((e&2)?8:0)`。错误的 online 版本均先被单元测试拒绝，未进入入选实现。
- DiT 每层只计算一次时间 RoPE；decoder 历史原始 K 在窗口开始时生成相对位置副本，current Q/K 单独旋转，保留窗口语义。
- 前段/LR/decoder 工作区按生命周期复用。最快配置 DiT 权重常驻；`--stream-weights` 仅保留前段、FlashDecoder 和最大单层权重工作区。

### 4.3 运行时依赖

推理 EXE 不调用 Python、PyTorch、ONNX Runtime、TensorRT、Triton、cuBLAS/cuBLASLt、cuDNN 或其他推理库。Python 仅用于离线打包、基准启动和原始指标评分。最终 dumpbin/运行模块审计见证据。

## 5. 基线复测

| 后端 | 稳态中位数 | FPS | 说明 |
| --- | ---: | ---: | --- |
| PyTorch BF16 | 12.613691 s | 4.8360 | 2 预热 + 3 正式；三轮 RGB 哈希均等于冻结参考 |
| ONNX Runtime FP16 | 16.101024 s | 3.7886 | PSNR-Y 45.2379 / SSIM 0.996731 |
| TensorRT FP16 | 13.868122 s | 4.3993 | PSNR-Y 42.9877 / SSIM 0.993542 |
| TensorRT FP32 + weight streaming | 22.218168 s | 2.7460 | PSNR-Y 43.2164 / SSIM 0.993708；attention 内部 FP16 |
| ONNX Runtime FP32 权重图输入流式 | 93.552190 s | 0.6521 | 全 FP32 attention；PSNR-Y 45.43 / SSIM 0.9968 |

历史基线仅作方法参考，速度对比使用上述本分支复测。

## 6. 优化实验摘要

| 实验 | 单项改动 | 结果 | 决策 |
| --- | --- | --- | --- |
| E01 | 初版 64×64 GEMM、16-query attention | 88.14 s；修复布局后质量通过 | 保留为起点 |
| E02 | 64-query、两遍 attention | 数值正确但 prefix attention 984.5 ms | 回退 |
| E03 | 在线行映射初版 | 自检失败 | 拒绝；独立探针定位映射 |
| E04 | 128-query 在线 attention | prefix 193.4 ms | 采纳后继续 |
| E05 | 256-query/BN32 + 独立 P | prefix 125.3 ms | 采纳 |
| E06 | K/V 4×BF16 向量复制 | prefix 102.9 ms，body+6 48.0 ms | 采纳 |
| E07 | BM256/P 原位覆盖 scores | 自检失败 | 回退 |
| E08 | BN40 非 16 对齐 | 需要越界 fragment 数据 | 回退 |
| E09 | 128×128 GEMM | 仅 FFN1 微幅收益，其余回退 | 不作为通用路线 |
| E10 | 64×128 GEMM | 14.7–17.0 TFLOPS | 采纳 |
| E11 | GEMM K=64 | 21.4–23.3 TFLOPS | 采纳 |
| E12 | GEMM K=128 | 占用率下降，约 12 TFLOPS | 回退 |
| E13 | GEMM 16 B `uint4` 装载 | 约 24–33 TFLOPS | 采纳 |
| E14 | 64×256 GEMM | sanitizer 找到 warp 布局越界；修复后仍更慢 | 回退 |
| E15 | 分块 im2col | 准备 4.64→2.70 s | 采纳 |
| E16 | D=64 attention 模板 | decoder 10.57→7.84 s（当时组合） | 采纳 |
| E17 | decoder 相对 RoPE 预计算 | decoder 4.89→4.38 s；质量仍过门禁 | 保留速度/质量取舍 |
| E18 | key 坐标 shared 化 | 收益小于噪声 | 回退 |
| E19 | 缓冲区生命周期复用 | 减少约 0.82 GB 分配；后续独立验收未复现预期收益 | 未纳入最终性能声明 |
| E20 | Pack staging 异步复制 | 跨进程权重损坏、质量失败；定位到 pinned buffer 覆盖竞态 | 全部作废并改为逐 chunk 同步复制后重新验收 |
| E21 | staging 低显存流式 | 约 90.3 s，5,346 MiB | 功能正确但同步开销大 |
| E22 | 页锁定主机权重 + 直接层 H2D | 24.3055 s，5,346 MiB，主机约 9.39 GB | 采纳为最低显存配置 |
| E23 | CUDA fragment-warp local softmax | prefix 105.9→55.1 ms，body+6 49.5→25.5 ms | 采纳 |
| E24 | CUDA fragment-warp cross-attention | prefix 16.6→3.05 ms，body 6.6→1.1 ms | 采纳；完整 CUDA 13.2326 s |
| E25 | Vulkan 完整主机图与 16 个基础着色器 | 首版 76.5 s，逐层修复 Q/hidden 冲突后质量通过 | 采纳并继续优化 |
| E26 | RDNA 矩阵数组 direct-softmax | 驱动 pipeline 编译崩溃 | 改为独立标量矩阵对象 |
| E27 | Vulkan 256-query 分批 Q + fragment softmax | DiT attention 约 3.67 s | 采纳 |
| E28 | Vulkan 分层 staging + 每 5 层提交 | DiT 32.6→22.37 s（当时组合） | 采纳 |
| E29 | Vulkan buffer 特化 + bf16vec4 GEMM | 总时间约 31.8→27.6 s | 采纳 |
| E30 | Vulkan 64×256 GEMM | 29.51 s，慢于 27.62 s | 回退 |
| E31 | direct FlashDecoder attention | 最快约 2.8 s，但完整质量未过门禁 | 回退到高质量旧路径 |
| E32 | 双 layer 预取 | 无可确认净收益，额外约 290 MiB | 回退 |
| E33 | 直接全局 GEMM | `VK_ERROR_DEVICE_LOST` | 回退到 shared+fused GEMM |
| E34 | Vulkan 融合 BF16 epilogue + cross-fast | 最终正确候选 26.4687 s | 采纳；AMD 速度仍未达标 |
| E35 | FlashDecoder BN32/BN64 | 分别约 15.8/18.4 s，慢于 BN16 | 回退 |
| E36 | K32 双缓冲 GEMM | 28.11 s，慢于 26.47 s | 回退 |
| E37 | FlashDecoder 4 lanes/行 softmax | 总时间 25.31 s，质量通过 | 采纳 |
| E38 | FlashDecoder 32-query/两 wave64 | 总时间 22.35 s，质量通过 | 采纳 |
| E39 | GEMM 128×64 / 256×64 | 分别 20.77 / 19.71 s | 采用 256×64 |
| E40 | GEMM 128×128 / K16 | 20.53 / 22.11 s | 回退到 256×64/K32 |
| E41 | 独立 transfer queue 双层预取 | 20.19 s，fence 开销抵消收益 | 回退 |
| E42 | 最佳组合正式复验 | **19.7687 s**，45.8044 dB，三轮一致 | 采纳；AMD 速度仍未达标 |
| E43 | 源码可重建性复验 | 19.783733 / 19.796395 / 19.774541 s，中位 19.783733 s；三轮哈希与 E42 完全相同 | 通过；与 E42 差约 0.08%，不替换最佳中位 |
| E44 | 第二 compute queue 重叠 decoder | 21.983345 s 且质量失败 | 拒绝；未进入生产源码、Pareto 或交付包 |

| E45 | 续作：Vulkan 层权重双缓冲预取 + 54/55/56 新绑定 | 19.917 s（同机基线 19.801 s） | 回退；AMD 大 BAR 使主机可见 staging 为 device-local，拷贝本就不是瓶颈 |
| E46 | 续作：rb/rf/rv/wb 由 if 链改为 switch | 19.62 s，映射逐项核对一致 | 采纳（语义等价，隔离测量略快） |
| E47 | 续作：归一化改为 wave shuffle 归约 + 编译期 buffer 特化 | 19.62 s（省约 0.35 s） | 采纳；**首版数值错误**（单遍方差 + 4 路展开只累加 2 个累加器，质量 17.1 dB），经质量门禁发现并修复为两遍方差 + 4 累加器 |
| E48 | 续作：FlashDecoder attention BN16→BN32 | 19.11 s，与基线同档 | 回退（中性） |
| E49 | 续作：DiT KV cache 按 router 容量精确分配、通用 GEMM 暂存降为 4 MB | 设备分配 6.885→5.287 GB，时间不变 | 采纳（-23% 显存） |
| E51 | 续作：前 N 层 DiT 权重常驻设备内存（RVK_RESIDENT_LAYERS） | N=5：18.9119 s / 6,735,014,656 B；N=3：19.1820 s / 6,155,787,008 B；N=0：19.6099 s / 5,286,945,536 B；三者输出逐位一致 | 采纳，形成 AMD 的最快/均衡/最低显存三个 Pareto 点 |
| E50 | 续作：逐管线“跳过法”差分剖析 | 得到真实成本模型：GEMM 6.15 s、FlashDecoder 注意力 4.32 s、DiT 注意力 3.66 s、权重流式+框架 4.95 s | 采纳为测量方法（时间戳归属不可靠，见 `amd_optimization_experiments.json`） |

完整原始版本日志保留在独立实验目录，Git 只收小型摘要和最终证据。

## 7. 最终 CUDA 实测与 Pareto 前沿

| 配置 | 稳态中位 | 外部显存峰值 | 主机内存 | PSNR-Y / SSIM-Y | 确定性 |
| --- | ---: | ---: | ---: | ---: | --- |
| A 最快（warp local+cross，resident） | **13.232605 s**（12.8330–13.2618） | 13,356 MiB | 418 MiB | 44.0362 / 0.995374 | 两进程 6 轮同哈希 |
| B 最低显存（warp + pinned stream） | **17.645148 s**（17.0523–17.6619） | **5,353 MiB** | 9,392 MiB | 44.0362 / 0.995374 | 3 轮同哈希 |
| C 推荐均衡/质量优先（warp + no-prerope） | **13.721935 s**（13.2763–14.0764） | 13,356 MiB | 418 MiB | **45.7823 / 0.996746** | 3 轮同哈希 |

- A/B RGB SHA-256：`63882858fff21cac0ad41e1abac84c0495ad3bcb447ffebb23e2072d377223cd`。
- C RGB SHA-256：`fa15e229923ce38b98cb894d4019d2ca3d5340e047b2071028098acf609a2467`。
- A 相对本次 TensorRT FP16（13.868122 s）加速 **1.048×**，达到并超过速度目标；C 也有约 **1.011×** 加速。
- B 每轮流式权重 H2D 为 52,130,488,320 B，主机页锁定权重为 9,409,207,552 B。
- A 的主要突破是 WMMA fragment 内直接 warp softmax：local attention prefix 约 105.9→55.1 ms，cross-attention prefix 约 16.6→3.05 ms；完整稳态从上轮 20.21 s 降到 13.23 s。
- 全部 61 帧逐帧指标见 `cuda2_fast_quality.json`、`cuda2_lowmem_quality.json`、`cuda2_balanced_quality.json`。
- A 速度最优，B 设备显存独立最优，C 以约 0.49 s 的代价换取更高质量，三者都有独立 Pareto 价值。

## 8. 完整 AMD Vulkan 实测

完整自写 Vulkan 主机图和计算着色器已在真实 RX 9060 XT 跑通 B1，并完成 2 次预热和 3 次正式稳态：

| 指标 | 实测 |
| --- | ---: |
| 正式三轮（2026-12-31 续作，RVK_RESIDENT_LAYERS=0） | 19.6013 / 19.6316 / 19.6099 s |
| 稳态中位 / FPS | **19.6099 s / 3.0604 fps** |
| 最快配置（RVK_RESIDENT_LAYERS=5） | **18.9119 s / 3.1874 fps**，设备分配 6,735,014,656 B，外部峰值 6,789,611,520 B |
| 均衡配置（RVK_RESIDENT_LAYERS=3） | **19.1820 s / 3.1300 fps**，设备分配 6,155,787,008 B，外部峰值 6,209,470,464 B |
| 同机同分支基线（HEAD 构建） | 19.791 / 19.811 s，6,931,189,760 B |
| 程序设备分配（最低显存配置） | **5,286,945,536 B**（续作前 6,885,106,432 B，-23%） |
| 外部 dedicated/local 峰值（最低显存配置） | **5,339,398,144 B** |
| heap budget / 最小预算余量 | 7,403,888,128 B / 约 1,968.6 MiB（最低显存）/ 585.9 MiB（最快配置） |
| 主机 WorkingSet 峰值 | 18,999,275,520 B（含独立权重包与分层 staging） |
| PSNR-Y / SSIM-Y | **45.841565 / 0.996775**（最差帧 14：37.4741 dB / 0.985857） |
| RGB-PSNR 均值 | 45.387316 dB（最差帧 14） |
| RGB SHA-256 | `e23bf26a1e090c31eafb62be570ade7e9667124aaf4edfb8e51ed54933197873`（三轮 + 最终输出 4 份一致） |

- 运行时只动态加载 Vulkan loader/AMD 驱动，dumpbin 仅 `KERNEL32.dll`；不依赖 PyTorch、ORT、DirectML、TensorRT、ROCm 或第三方 GEMM/Attention 库。
- 主机图包含完整 6 次 DiT、16 次 decoder step、静态 KV/recycle/RoPE、视频预处理和 RGB 回读。
- 设备只保留前段、FlashDecoder 和最大 DiT 单层权重；全部 30 层主机 staging 初始化一次，每 5 层一批提交。
- 生产优化包括 BF16 cooperative matrix、buffer/向量特化 GEMM、融合 BF16 epilogue、256-query fragment-softmax DiT、快速 cross-attention。
- 逐层诊断修复了 DiT Q/hidden buffer 冲突；第 0 层 self/cross/FFN 均与基线逐层对齐后才接受完整结果。
- **8 GB、完整帧数、质量和确定性目标已达到；19.77 s 仍慢于 13.868 s 目标，AMD 速度目标尚未完成。**
- 最新优化将旧 FlashDecoder 改为 32-query/两 wave64 共享 K/V，并将 GEMM 调整为 256×64/K32；AMD 中位从 26.47 s 降至 19.77 s。
- 完整证据：`vulkan_final_report.json`、`vulkan_final_quality.json`、`vulkan_external_memory.json`、`vulkan_final_hashes.txt`、`amd_optimization_experiments.json`。
- 续作新增：真实成本模型（差分法）、归一化专用化、显存下降 1.60 GB、前 N 层权重常驻（再省 0.70 s）；最快 18.9119 s，**AMD 速度目标仍未达成**。
- 三个配置的 RGB 输出完全一致（`e23bf26a…`）：常驻只改变权重放在显存还是走 PCIe，不改变任何数值。
- 常驻层数与显存/速度的关系（N=0/3/5）：19.6099 s / 5.29 GB、19.1820 s / 6.16 GB、18.9119 s / 6.74 GB。

## 9. 复现

```powershell
# CUDA 构建
powershell -ExecutionPolicy Bypass -File native\cuda\build_release.ps1

# 离线包（只读原始 checkpoints）
python native\common\pack_weights.py --weights-only --model-dir <CHECKPOINTS> --output-dir <NEW_PACK_DIR>
python native\common\pack_weights.py --fixed-only  --model-dir <CHECKPOINTS> --output-dir <NEW_PACK_DIR>
python native\common\pack_weights.py --input-only  --model-dir <CHECKPOINTS> --output-dir <NEW_PACK_DIR>

# 最快：BF16 权重常驻
build\native-cuda\recavsr_cuda.exe --pack <PACK> --output <NEW.rgb> --warmups 2 --runs 3 --warp-attention --report <NEW.json>

# 低显存：逐层流式权重
build\native-cuda\recavsr_cuda.exe --pack <PACK> --output <NEW.rgb> --warmups 2 --runs 3 --stream-weights --warp-attention --report <NEW.json>

# 原始指标和确定性
python native\common\score_output.py <RUN1.rgb> <RUN2.rgb> <RUN3.rgb> --gate --json-out <NEW.json>
```

### 完整 Vulkan 构建与 AMD 运行

```powershell
powershell -ExecutionPolicy Bypass -File native\vulkan\build_release.ps1
# 将 recavsr_vulkan.exe、shaders_full\ 和模型包部署到 AMD 专用目录后：
recavsr_vulkan.exe --pack <PACK> --shaders <SHADERS_FULL> --output <NEW.rgb> --warmups 2 --runs 3 --report <NEW.json>
```

### Vulkan 算子微基准与差分剖析（续作新增）

```powershell
# 构建独立算子微基准（复用同一 runtime，只绑定同一套 descriptor 编号）
powershell -ExecutionPolicy Bypass -File native\vulkan\build_micro.ps1
build\native-vulkan-g16\recavsr_vulkan_micro.exe --shader <SPV> --iters 20 --dispatch 224 --dispatch_y 29 \
  --buf 26=44175360 --buf 1=88080384 --buf 5=4194304 --u0 26 --u2 1 --u4 7200 --u5 14336 --u6 3072 --u8 26 --u11 1

# 常驻前 N 层 DiT 权重（默认 0；N=3/N=5 为 AMD 的均衡/最快配置）
set RVK_RESIDENT_LAYERS=5 & recavsr_vulkan.exe ...

# 差分成本模型：逐个跳过一类 dispatch，测总时间差
set RVK_SKIP_DISPATCH=0   &  recavsr_vulkan.exe ...   # 0=GEMM 16=DiT attention 17=FlashDecoder attention
set RVK_SKIP_DISPATCH=-2  &  recavsr_vulkan.exe ...   # 跳过全部 dispatch，只剩权重流式与框架开销
set RVK_PROFILE=1         &  recavsr_vulkan.exe ...   # 逐管线时间戳（仅用于交叉验证，归属存在一位偏移）
```

### Vulkan 工具自检

```powershell
powershell -ExecutionPolicy Bypass -File native\vulkan\build_probe.ps1
powershell -ExecutionPolicy Bypass -File native\vulkan\build_selftest.ps1
# 将 exe 与 gemm_selftest.spv 部署到 AMD 后：
recavsr_vulkan_gemm_selftest.exe gemm_selftest.spv
```

## 9.1 续作的清理记录（2026-12-30）

| 位置 | 清理对象 | 清理前后可用空间 |
| --- | --- | --- |
| win-home `E:\ReCaVSR_kimi_01` | 可重新生成的权重包（weights.bin 9.41 GB + split 9.41 GB）、固定条件包、全部中间 RGB 输出、调试 dump、临时构建目录与脚本 | E: 249.04 GiB → **269.70 GiB**（该目录 21 GB → 7.3 MB） |
| win-home `build/` | 中间编译目录（`native-vulkan*`）与 `.obj/.exp/.lib`；保留 `kimi-b1-win64-v6.zip` 等交付包与 CUDA 可执行文件 | 45 MB → 约 20 MB |
| AMD `C:\recavsr_kimi_01` | 权重包、输入包、部署的 EXE/SPIR-V、全部 RGB 输出与调试 dump；仅保留 `run/mem*.json`、`run/rep_mem*.json` 等小型证据 | C: 360.5 GiB（会话开始）→ 358.3 GiB（清理后，与开始基本持平；过程中的峰值占用已全部释放） |

未清理且不应清理的内容：原始 checkpoints、`assets/bench/demo_2.mp4`、冻结参考、`.venv`、本分支源码与证据、最终交付 ZIP、最终验证成片 `E:\ReCaVSR_kimi_01\final_vulkan_B1_v6.mp4`。

## 10. 限制

- 当前原生计划固定 B1 几何和 released checkpoint；B0/B2/B3 需要相应静态计划，不支持任意动态分辨率。
- B1 总 latent 数小于 22，DiT 预旋转缓存使用该固定时间原点；更长视频需恢复滚动原点时的重旋转路径。
- 不把微基准当作端到端成绩，不把 NVIDIA Vulkan 结果当作 AMD 结果，不把未实现的配置列为 Pareto 入选项。
- AMD 剩余瓶颈是共享/特化 GEMM 与高质量 FlashDecoder attention；直接全局 GEMM 和未通过质量的 direct-flash 候选均已回退，不能用于成绩。
- 续作实测的真实成本分布：BF16 cooperative-matrix GEMM 6.15 s、FlashDecoder attention 4.32 s、DiT attention 3.66 s、权重流式与框架 4.95 s。GEMM 隔离微基准为 46 TFLOP/s（约为该卡 bf16 峰值的一半），进一步提速需要重写分块与共享内存流水线，尚未实现。
- FlashDecoder attention 的 K/V tile 被相邻工作组重复读取，理论上 4 wave/工作组可摊薄一半流量，但 32 KB LDS 上限与 fp32 累加器限制了组内 query 数，本轮只实现了 BN32 变体（中性）。
- **本次续作无法验证 CUDA 侧**：win-home 的 RTX 5060 Ti 在系统层为幻影设备（第 2 节）。CUDA 结论沿用本分支此前同实现的验收数据。
## 11. 最终交付包

- `build/kimi-b1-win64-v5.zip`（上一轮）、`build/kimi-b1-win64-v6.zip` 与 `build/kimi-b1-win64-v7.zip`（本轮续作，最终）。
- SHA-256 与完整性结果记录于 `build/kimi-b1-win64-v*.zip.json` 和 `benchmarks/evidence/kimi/package_v*.json`。
- ZIP 完整性及全部内部文件哈希均已验证；包含完整 CUDA/Vulkan EXE、生产 SPIR-V、算子微基准、运行脚本和许可，不包含原始权重或可再生模型包。
- v6 相对 v5：更新 Vulkan EXE（归一化专用化 + 显存下降）、新增 `recavsr_vulkan_micro.exe` 与新增 SPIR-V（`norm_s_*`、`attention_flash_v2`）、更新说明与哈希清单。CUDA EXE 由同一份源码在本轮重新编译（源码未改动），其成绩仍沿用第 7 节。
- v6 ZIP：SHA-256 `289869a9d2285a547d89fd342c263cb437444cacedc344d21b5747394b9364e8`，3,181,485 B，94 个成员，ZIP 完整性与全部内部文件哈希均已校验。
- **v7 ZIP（最终）**：SHA-256 `d9c1123353077ea663260395284ca02efe106caafe4494fbcf5fcc269df3f3a1`，3,184,741 B，94 个成员，ZIP 完整性与全部内部文件哈希均已校验；内含常驻层数（`RVK_RESIDENT_LAYERS`）三个 AMD 配置所需的同一份可执行文件。
- 最终 EXE 哈希：`recavsr_cuda.exe` = `0F58E86543B2F00638F571AA972DC7114AF9A404BDD077D0EC79896FC40CEE2C`，`recavsr_vulkan.exe` = `33BA88855D0BAB5D5E444D3BFD7E02EB28F2EE54E5ACCB9B41C38217A42B5478`，`recavsr_vulkan_micro.exe` = `1A922E23EE66441CBA604CDD0548AAE6C3D66825ED032796E015007B6903953E`。
- 依赖审计：三个 EXE 的 `dumpbin /dependents` 均只列出 `KERNEL32.dll`（Vulkan 加载器在运行时按名显式加载，CUDA 运行时与 MSVC 运行时静态链接）。
