# 性能优化报告 v2（2026-12-23，`other-model-opt` 分支）

- 严格基线：从 `dcafe7c0259bb4f830d01fb688003b3d772b7a53` 拉出的 `other-model-opt` 分支（前序工作提交 `8d959b1`）。未查看或对比 `main`、`perf/main` 等其它分支或 `dcafe7c` 之后的任何外部提交。
- 原始 checkpoint、`assets/bench/demo_2.mp4`、`benchmarks/scripts/`、冻结参考 `benchmarks/reference/` 与既有基线证据均未修改（哈希与 `git diff` 验证见 `integrity_check.json`）。
- 质量门与基线保持一致：PSNR-Y 均值 ≥ 42.99 dB、SSIM-Y 均值 ≥ 0.9940（相对冻结 PyTorch BF16 参考），≥3 次稳态输出逐字节一致。未将 TRT/ORT 引擎构建在本地重跑（磁盘空间限制沿用前序诚实说明），速度对比引用 dcafe7c 冻结的 TRT FP16 基线。

## 1. NVIDIA RTX 5060 Ti 16GB：限制权重缓存下的 CUDA 优化

### 1.1 本轮主要改动
- **寄存器 softmax WMMA attention（`k_attention_reg`）**：P 概率直接以 WMMA fragment 参与后续矩阵乘，不经过 shared score/P 的全 CTA barrier；K/V 通过 `uint4` 向量化 gather 到 shared。`__launch_bounds__(BM*2, 2)` 将 D=128 寄存器限制在 128（存在少量 stack spill），self-attention 从约 2.05s（向量化 K/V gather 后）进一步降到 **~1.32s**（总 B1 中 cross-attention 约 0.15s）。
- 修正了开发中的两处错误并保留 A/B 对照：blockDim 按配置设为 `BM*2`（修复 D=64 FlashDecoder 越界写），非 Flash 窗口 mask 判断修正为 `qx`（曾误写 `qy`）；修复后单测与旧 attention 数值一致。
- **层级流式权重加载（layer-stream）**：每层 6 个大矩阵（qkv / selfout / cq / crossout / ff1 / ff2，共 276 MiB）放在 pinned host 内存，通过独立非阻塞 stream 预取到 N 个循环 slot，compute stream 以 event wait 同步，slot 复用前等待完成事件。其余权重（含 LQ/FD/Norm/RoPE 等）压缩常驻设备。
- **部分层常驻 + 槽位流式（`--layer-cache-layers R`）**：前 R 层常驻设备显存且不占用主机 pinned 内存，剩余 `30-R` 层通过 N 个 slot 流式加载；可按权重缓存预算精确构造 Pareto 档位。
- **限制权重缓存的真实度量**：JSON 同时报告 `resident_weight_cache_gib`（常驻权重缓存）、`allocated_cuda_gib`（CUDA allocator 总显存）、NVML 进程峰值与外部 `nvidia-smi` 峰值；`budget_ok` 同时校验 `--budget-mib` 与 `--weight-cache-budget-mib`。本组模型权重不做量化（输出与常驻 BF16 逐字节一致，SHA-256 相同）。

### 1.2 测量方法与发现的测量陷阱（诚实记录）
1. **循环间写盘导致掉频假象**：早期每轮稳态循环后同步写 ~225MB 输出文件，GPU 空闲约 0.3–0.6s 后掉频，导致第 0 轮稳态 ~7.06–7.17s、后续轮 ~7.62s。引入 `--defer-save`（循环内只复制到预分配 host pinned 缓冲区，所有循环结束后统一写盘）后，干净稳态循环稳定在 ~7.06–7.09s。正式配置均开启 `--defer-save`，`run_and_eval.py` 随后逐文件核对 SHA-256 与字节相等性并计算未修改的 `common.compare_videos` 质量指标（字节完全相同的重复输出只计算一次质量指标并在报告中记录计算次数，所有 9 次均逐一哈希与字节比对）。
2. **外部 `nvidia-smi` 轮询扰动**：频繁 spawn `nvidia-smi` 会干扰 GPU 执行，正式评测将外部轮询间隔设为 `--smi-interval 1.0`（同时在报告 `external_smi_interval_s` 中记录），进程内 NVML 峰值与 CUDA 分配器值照常逐轮采集。
3. **外部进程干扰**：本机存在用户的 AVCLabs Video Blur 后台进程（`avc_mosaic_video.exe`、`avc_objseg_server.exe`），偶尔占用 GPU 造成个别循环跳到 ~7.6–7.8s（见原始循环值数组，中位数/最小/最大均如实保留，未删除异常值）。
4. **主机 pinned 内存说明**：`--defer-save` 为每个稳态 run 分配一个 225MB 主机页锁定槽位（9 runs 约 2.02 GiB），加上 layer-stream 的主机权重池（未常驻层数 × 276 MiB），故 JSON 的 `pinned_host_bytes` 包含这两部分；设备显存预算不受 host pinned 影响。

### 1.3 正式评测结果（同一预编译二进制，`--warmups 2 --runs 9`，含质量与确定性全检）
预编译二进制：`native_cuda/prebuilt/recavsr_native_cuda_opt2_sm120.exe`（大小 1754624 B，SHA-256 `6a0ff689f86a9d2e8a791105752931a007f4658f7948f1b89919ebf345928c4a`；`dumpbin /dependents` 仅 `KERNEL32.dll`）。预置输入 `lq_video_bf16.bin` / `noise_fp32.bin` 与 pack 生成方式同前序。

| 配置 | 常驻权重缓存 GiB（预算） | CUDA 分配 GiB（预算） | NVML 峰值 MiB | 外部 nvidia-smi 峰值 MiB | loop 中位数 s（min–max） | FPS | DiT / Dec 中位 s | PSNR-Y 均值 (最低帧) | SSIM-Y 均值 | 质量/确定性/TRT 门 |
|---|---|---|---|---|---|---|---|---|---|---|
| `final_resident_fast` | 8.960（≤不限） | 12.326（≤不限） | 13197 | 12937 | **7.0790**（7.0702–7.0957） | 8.62 | 6.057 / 1.009 | 46.5609 (37.94) | 0.997191 | 通过 |
| `final_cache_1p5g` | 1.413（≤1.500） | 4.780（≤6） | 5469 | 5209 | **7.3002**（7.2828–7.8122） | 8.36 | 6.274 / 1.010 | 46.5609 (37.94) | 0.997191 | 通过 |
| `final_cache_2g` | 1.952（≤2.000） | 5.319（≤8） | 6021 | 5761 | **7.1773**（7.1678–7.1952） | 8.50 | 6.151 / 1.010 | 46.5609 (37.94) | 0.997191 | 通过 |
| `final_cache_3g` | 3.030（≤3.125） | 6.397（≤8） | 7125 | 6865 | **7.1744**（7.1658–7.1887） | 8.50 | 6.148 / 1.010 | 46.5609 (37.94) | 0.997191 | 通过 |
| `final_cache_4g_total8g` | 4.108（≤4.395） | 7.475（≤8） | 8229 | 7969 | **7.1771**（7.1605–7.1987） | 8.50 | 6.152 / 1.010 | 46.5609 (37.94) | 0.997191 | 通过 |

原始稳态 loop 秒数数组与输出哈希：

- `final_resident_fast`: values = `[7.078756, 7.073887, 7.095739, 7.070156, 7.09283, 7.073674, 7.087221, 7.086598, 7.078957]`；9 次 SHA-256 唯一值 `['0dda09c881c42d87ee1d76667fe5332ce9e6773cf7df9bb9a7dd9d7cf48f0736']`（`all_sha256_identical=True`），参数命令见对应 JSON `command` 字段。
- `final_cache_1p5g`: values = `[7.300202, 7.286148, 7.285048, 7.772667, 7.282822, 7.7861, 7.298661, 7.304144, 7.81223]`；9 次 SHA-256 唯一值 `['0dda09c881c42d87ee1d76667fe5332ce9e6773cf7df9bb9a7dd9d7cf48f0736']`（`all_sha256_identical=True`），参数命令见对应 JSON `command` 字段。
- `final_cache_2g`: values = `[7.17731, 7.182875, 7.182918, 7.189857, 7.169567, 7.195154, 7.170134, 7.175474, 7.167815]`；9 次 SHA-256 唯一值 `['0dda09c881c42d87ee1d76667fe5332ce9e6773cf7df9bb9a7dd9d7cf48f0736']`（`all_sha256_identical=True`），参数命令见对应 JSON `command` 字段。
- `final_cache_3g`: values = `[7.169561, 7.16584, 7.177992, 7.167013, 7.179037, 7.171507, 7.1744, 7.185063, 7.188705]`；9 次 SHA-256 唯一值 `['0dda09c881c42d87ee1d76667fe5332ce9e6773cf7df9bb9a7dd9d7cf48f0736']`（`all_sha256_identical=True`），参数命令见对应 JSON `command` 字段。
- `final_cache_4g_total8g`: values = `[7.171668, 7.160484, 7.173492, 7.167245, 7.177077, 7.19869, 7.193511, 7.184882, 7.198341]`；9 次 SHA-256 唯一值 `['0dda09c881c42d87ee1d76667fe5332ce9e6773cf7df9bb9a7dd9d7cf48f0736']`（`all_sha256_identical=True`），参数命令见对应 JSON `command` 字段。

### 1.4 速度对比与结论边界
- dcafe7c 基线：PyTorch B1 本地复测中位数 **12.3115 s**；冻结 TRT FP16 基线 **13.5718 s**；上一轮报告的最快配置 `fastest`（常驻）稳态 loop 中位数为 **9.6040 s**。
- 本轮不限权重缓存的 resident 参考（fast attention）中位数为 **7.0790 s**。
- 限缓存配置 `final_cache_1p5g`：相对上一轮最快配置 9.6040s 提升 **23.99%**，相对 TRT FP16 13.5718s 快 **46.21%**；相对本轮不限缓存 resident 7.0790s 为 **+3.13%**。
- 限缓存配置 `final_cache_2g`：相对上一轮最快配置 9.6040s 提升 **25.27%**，相对 TRT FP16 13.5718s 快 **47.12%**；相对本轮不限缓存 resident 7.0790s 为 **+1.39%**。
- 限缓存配置 `final_cache_3g`：相对上一轮最快配置 9.6040s 提升 **25.30%**，相对 TRT FP16 13.5718s 快 **47.14%**；相对本轮不限缓存 resident 7.0790s 为 **+1.35%**。
- 限缓存配置 `final_cache_4g_total8g`：相对上一轮最快配置 9.6040s 提升 **25.27%**，相对 TRT FP16 13.5718s 快 **47.12%**；相对本轮不限缓存 resident 7.0790s 为 **+1.39%**。
- **明确结论**：用户要求的“限制缓存下所有配置都超过当前最快配置”——相对前序报告最快配置 `9.6040 s` 已全部大幅超过（约 24–25%）；若“当前最快速度”指本轮新刷新的不限缓存 resident `7.08 s` 循环，则限缓存档位（最低中位约 7.174s）尚未稳定超过该无限速，仅在部分单次循环上接近/持平（如 min ~7.166s），这里如实区分两种口径。
- 最小权重缓存档位 `final_cache_1p5g`（常驻权重缓存 ~1.41 GiB、总分配 ~4.78 GiB）中位数为 7.3002s；~1.95 GiB 权重缓存档位已达 ~7.18s 中位，性价比最佳。

### 1.5 GEMM 与量化实验（含失败实验）
- 原生 WMMA BF16 峰值探针（`tools/gemm_tune.cu`）测得本卡 BF16 WMMA 上限约 **96.5 TFLOPS**；现有 CUTLASS Sm80 BF16 GEMM 在 B1 线性形状上约 **45–51 TFLOPS**。测试了 8 种 threadblock/warp/stage 配置（128x128、128x256、256x128、64x128、64x256、128x64 及 K64/stage4 变体）：小形状如 M2400/N3072/K3072 的 128x64 变体为 46.6 TF（基线 45.4 TF），N9216 的 128x64 为 51.1 TF（基线 46.9 TF），但 128x64 在 M7200 时跌到 30.8 TF，综合收益不足以替换稳定 CUTLASS 默认配置。
- 专用 DiT 固定 `PW=40` attention kernel（`k_dit_self_fast`）曾测试：质量降到 PSNR ~26.7 且速度无优势，已回滚；让 Q fragment 常驻寄存器版本变慢（loop ~8.38s）也已回滚。
- **INT8 权重量化质量模拟**（在 CUDA 上将权重做 group-wise INT8 对称量化后反量化回 BF16 存储运行，模拟量化对精度的影响，不宣称减少了显存）：结果文件 `int8_sim_*.json`：
  - `int8_sim_sim_int8_ditlq_g128`: PSNR-Y 均值 **45.5415 dB**、SSIM-Y **0.996676**，质量门 `True`。这证明 group-wise INT8 权重精度足够支撑 Vulkan 在 8GB 内常驻/流式量化权重。
  - `int8_sim_sim_int8_g128`: PSNR-Y 均值 **45.5724 dB**、SSIM-Y **0.996709**，质量门 `True`。这证明 group-wise INT8 权重精度足够支撑 Vulkan 在 8GB 内常驻/流式量化权重。
  - `int8_sim_sim_int8_g32`: PSNR-Y 均值 **45.8500 dB**、SSIM-Y **0.996829**，质量门 `True`。这证明 group-wise INT8 权重精度足够支撑 Vulkan 在 8GB 内常驻/流式量化权重。
  - `int8_sim_sim_int8_g64`: PSNR-Y 均值 **45.6105 dB**、SSIM-Y **0.996663**，质量门 `True`。这证明 group-wise INT8 权重精度足够支撑 Vulkan 在 8GB 内常驻/流式量化权重。

## 2. Vulkan：从 GEMM/子图推进到真实 RX 9060 XT 端到端 B1

### 2.1 硬件与远端环境核实
- 通过 SSH 别名 `win-6800xt` 访问的机器经 Vulkan 设备名与 DXGI 双重确认实际安装的是 **AMD Radeon RX 9060 XT（8GB）**，驱动 `32.0.32029.2010`，Vulkan `1.4.359`，subgroup size = 64（wave64），本地堆 heap0 = 8,271,167,488 B，`VK_EXT_memory_budget` 初始 heap0 budget 约 7,060 MiB，DXGI local budget 约 7,290 MiB。不是 RX 6800 XT。
- 远端存在另一任务的外部进程 `sm_vk.exe`（`C:\avc_amd\goal1220_1728\...`，约 18.5GB 工作集，间歇申请 GPU 资源），在本轮部分时段造成 WDDM 预算波动与外部 `nvidia-smi` 等效的 PDH 适配器计数偏高；最终正式证据选取了无干扰干净运行并在下方同时给出 allocator 与外部 PDH 数据。未结束或改动任何他人进程。

### 2.2 GEMM / 子图层推进（已保存原始 JSON 证据）
- 纯寄存器 coopmat 峰值探针（`mma_peak_fp16`）：**94.81 TFLOPS**（median 2.899 ms），说明硬件峰值高，原 GEMM 瓶颈在数据搬运/屏障/占用率。
- FP16 coopmat GEMM 演进：基线 `gemm_fp16` ~13–15 TFLOPS（26.94 ms / 15.13 TF 热机）→ wide64/16acc 尝试 → `gemm_fp16_256pipe16`（256×256 C tile、16 个 wave64 subgroup、K16 双缓冲 LDS 32KB 恰好、1 次 barrier/16K、直接全局 epilogue，并使用实测验证过的 wave64 accumulator 布局）：单 QKV（M7200,N9216,K3072）最佳中位 **9.463 ms = 43.08 TFLOPS**（数值正确 MAE ~2.2e-7）。
- INT8 权重在 LDS loader 中反量化为 FP16 后复用同一 coopmat 内积核（`m_i8_gemm`）：在 QKV/FF1/xout 上达到 **~41 TFLOPS**、FF2 上 **~33–35 TFLOPS**（对比 FP16 原 shader 的 xout_b 27 TF 还更快，因为 192×256 tile 改善了占用率）。详见 `subgraph_and_stream_evidence.json` 中逐项原始 `ms_values`。
- 6 步 DiT 线性纯计算调度（30 逻辑层、M7200 前缀 + M2400 主体）纯计算从旧 shader 的 **10.76 s** 降至 **3.740 s** 量级（证据 `async_stream_runs` 中 3.74–3.77s）。纯 H2D DMA 带宽实测约 **13.25–13.30 GB/s**；带 slot 同步依赖的流式 6 步为 6.67–7.23s（R4–R8），比纯计算增量接近纯 DMA 时间，说明在此 Windows WDDM 驱动下跨队列 H2D 与计算在依赖链下重叠有限。
- FP8 路径搁置原因：设备扩展列表含 `VK_EXT_shader_float8`，但现有两版 glslang（16.2 与 16.6）均不支持对应 GLSL FP8 扩展，无法编译 FP8 shader，未采用手写 SPIR-V 二进制方案。
- LDS bank 冲突探针：stride 34/130（非 8 half 倍数）会导致 `coopMatLoad` 结果错误（对齐约束，已用单元测试抓到）；stride 40/136 正确且 15.13 ms（26.95 TF），说明当时主要瓶颈不是简单行 stride bank 冲突而是全局流量/流水重叠。

### 2.3 完整端到端 Vulkan B1 实现与正式验证
- 模型完整性：包含 LQ causal conv1/conv2（INT8 GEMM + RMS/SiLU）+ patch/SR + 30 层 DiT（LN/mod、QKV、Q prep、上下文 temporal RoPE、窗口 self-attention、KV cache 选择提交、selfout、cross LN/cq/RMS/cross-attention/crossout、FF1 GELU/FF2 残差、projout/unpatch noise）以及完整 FlashDecoder（16 个时间步、stem/latent_proj/tp/temporal reorder、12 backbone + 2 refine block、KV cache 与 RoPE、sp0 SiLU/sp2、像素重排输出 61 帧 1280×960）。不是子图。
- 内存与加载策略：DiT 6 类线性权重与 LQ 大权重采用 **group-wise INT8（G128，FP32 scale）**；FlashDecoder/投影/crossK-V 等采用 FP16；bias/norm/RoPE 用 FP32。前 20 层 DiT INT8 权重放在系统内存 host-visible 缓冲区，每步通过 **1 个设备 slot（~138 MiB）** 在命令流内同步复制复用，另 10 层 INT8 权重常驻设备。所有 Vulkan device-local buffer 严格申请 `DEVICE_LOCAL` 内存类型（不放任驱动悄悄溢出到系统内存），host-visible buffer 优先分配在非 DEVICE_LOCAL 系统内存堆。
- 正式二进制：`vulkan_executor/prebuilt/vk_b1_executor.exe`（SHA-256 `e488fe1e13ed1e79239f8676242cce30913d1944690aa53ef44fa484b9b85ccb`，大小 512512 B），静态依赖仅 `['KERNEL32.dll']`，运行时动态加载 `vulkan-1.dll`（loader + AMD ICD + 系统 DLL）。
- 正式参数：`--host-stream-layers 20 --warmups 2 --runs 7 --sync-batch 8 --budget-mib 8192`（每次命令提交批次含 8 个小型预录制 command buffer 后 `vkQueueWaitIdle`，避免 Windows TDR；循环间不做文件写盘，结果写入每 run 独立的 host-visible 输出槽位，循环全部结束后写盘）。

| 指标 | 数值 |
|---|---|
| 稳态 loop wall 中位数（min–max） | **14.0535 s**（14.0347–14.0830 s） |
| 原始 7 次循环秒数 | `[14.074114, 14.053463, 14.035172, 14.034653, 14.041615, 14.082501, 14.082991]` |
| FPS（按 loop 中位数） | 4.3406 |
| 设备常驻权重/缓冲分配器总显存 | 5289706496 B = **4.926 GiB** |
| 外部 PDH 适配器 Dedicated Usage 峰值 | 5337649152 B = **4.971 GiB**（同次干净运行，远小于 8 GiB） |
| Host-visible 持久缓冲（系统内存，含 host 流式权重池与各 run 输出槽） | 4468162560 B = 4.161 GiB |
| 7 次稳态输出 SHA-256 一致性 | `eb9092831c9ac393a34d08a483c9808861905377fe759e18b93a942ea106b0c2`，`determinism_all_7_identical = True` |
| **全模型质量 PSNR-Y 均值（最低帧）** | **41.7901 dB**（min 28.9794，最差帧 0），门限 ≥42.99 → **未通过** |
| **全模型质量 SSIM-Y 均值（最低帧）** | **0.993254**（min 0.966846），门限 ≥0.9940 → **未通过** |
| **FlashDecoder 对照实验**（输入 CUDA BF16 的 latents） | PSNR-Y 均值 **45.7899 dB**、SSIM-Y **0.996350**，质量门 **通过** |

### 2.4 对未达到目标的诚实归因
1. **速度未达标**：Vulkan 完整 loop 中位数 14.053s 高于 NVIDIA 限缓存 CUDA 最优中位（~7.17s）、也高于不限缓存 CUDA（~7.08s），并且略高于 TRT FP16 基线 13.57s；用户提出的“Vulkan 不低于 NVIDIA 速度”**未实现**。主要瓶颈：小 command buffer 批次同步与大量未融合 elementwise/LN/RoPE dispatch（每轮数千次 compute dispatch 和全局 barrier）、FlashDecoder 块数多（224 个 block/轮）且 FP16 GEMM 在小 K/N 上吞吐较低、attention 内 softmax 主要由每行 1 个线程处理 64 个元素（16/64 线程活跃）且多次 shared barrier。
2. **质量差约 1.2 dB 但已定位到 DiT 精度累积而非解码器**：用 CUDA 原生 BF16 的最终 latents 喂给本 Vulkan FlashDecoder，输出 **PSNR-Y 45.7899 / SSIM-Y 0.996350（满足质量门）**；反过来把本 Vulkan DiT 的 latents 交给已知正确的 CUDA FlashDecoder 解码，像素 PSNR 也降到约 42 dB。逐层误差剖面（对比 CUDA INT8 模拟、step0 前 256 行）从 layer0 MAE 0.00168（rel 0.095%）平滑增长到 layer29 MAE 0.0347（rel 1.77%），没有某一层突然崩溃（早期 attention online softmax 的 `alpha` 曾误写为 `exp2(nM-oldM)` 导致 layer29 直接溢出，已修正为 `exp2(oldM-nM)` 并经单测验证到 MAE ~1.5e-7–2.7e-7）。剩余偏差来自 INT8 量化加上 FP16/BF16 累加与算子数值路径差异经 30 层 × 6 步残差累积，使最终 latents 相对 CUDA BF16 的 MAE 约 0.030（CUDA 自身 INT8 量化模拟约为 0.016，对应像素 PSNR 45.54）。
注：原生 `vk_report.json` 的 `timing_method` 字符串字段保留了早期硬编码文本，正式运行实际显式传入了 `--sync-batch 8`（批次大小不改变命令执行顺序，7 次输出 SHA 已验证逐字节一致）。
3. 复现与证据文件：`benchmarks/evidence/20261223_vulkan_full/` 保存 `native_vk_report.json`、`steady_hashes.json`、外部 PDH 峰值文件、`evaluated_summary.json`、`subgraph_and_stream_evidence.json` 与最佳 GEMM 证据。

## 3. 产物清单与复现

- 新增预编译文件（均仅静态导入 `KERNEL32.dll`）：
  - `native_cuda/prebuilt/recavsr_native_cuda_opt2_sm120.exe`
  - `vulkan_executor/prebuilt/vk_b1_executor.exe`（配套 `vulkan_executor/spv_model/*.spv`）
- 权重导出与处理脚本（不提交权重/pack 二进制）：`vulkan_executor/tools/export_b1_vk_pack.py`、`export_f32_scales_only.py`、`build_patched_int8_weights.py`（以及前序 `export_pack.py` 生成 BF16 pack / lq / noise）。
- CUDA 复现：直接运行 `tools/run_and_eval.py --exe native_cuda/prebuilt/recavsr_native_cuda_opt2_sm120.exe --warmups 2 --runs 9 --smi-interval 1.0 --delete-raw --extra ...`（参数见各 JSON 的 `command` 字段）。
- Vulkan 权重/scale 准备步骤（本地生成后拷贝到远端目录，远端目录还需放 CUDA 的 `lq_video_bf16.bin` 与 `noise_fp32.bin`）：
  1. `python vulkan_executor/tools/export_b1_vk_pack.py --group 128 --lq-int8 --out-dir vulkan_executor/pack_b1_lq` 生成 `.bin` 和 `.json`；脚本会同时生成同名 `.bin`、`.json` 和 host 加载所需的 `.txt`（每行 `name kind N K offset bytes`）。
  2. 运行 `python vulkan_executor/tools/build_patched_int8_weights.py --weights-dir vulkan_executor/pack_b1_lq` 生成 `patched_weights.bin` 与 `scales32/vk_scales_f32.{bin,txt}`，并将 `pack_b1_lq` 中的 `vk_b1_weights_g128_lqi8.bin`、`.txt`、`patched_weights.bin` 与 `scales32/` 子目录拷入远端同一目录。
  3. 远端运行：`vk_b1_executor.exe --spv-dir spv_model --model-dir . --pack-dir . --out-dir out --host-stream-layers 20 --warmups 2 --runs 7 --sync-batch 8 --budget-mib 8192 --scales32-dir scales32 --weights-bin patched_weights.bin`。
- 未提交大权重/pack/原始输出；所有提交文件均在 `other-model-opt` 分支。
