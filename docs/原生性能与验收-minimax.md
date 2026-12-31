# ReCaVSR 原生性能与验收报告（minimax-perf-opt）

日期：2026-12-31。分支：`minimax-perf-opt`（独立 worktree `E:\ReCaVSR-minimax-perf`）。
基线 commit：`dcafe7c0259bb4f830d01fb688003b3d772b7a53`
（`feat(bench): add ONNX Runtime FP32 weight-streaming baseline`）。

本次实现严格独立：未检出、未 diff、未引用基线之后任何其他分支的提交、源码、文档、
优化方案、实验记录或性能成绩；也未检索本项目的其他优化实现。

---

## 1. 硬件与运行环境

| 项 | 值 |
| --- | --- |
| 主机 | win-home，Windows 11 专业版 10.0.26200（x64） |
| GPU | NVIDIA GeForce RTX 5060 Ti 16 GB（16311 MiB，CC 12.0 / sm_120），驱动 595.97 |
| SM / 时钟 | 36 SM，最高 2.632 GHz；BF16 张量峰值约 48.5 TFLOP/s（FP32 累加） |
| 共享内存 | 100 KB/SM，48 KB/block（默认） |
| L2 | 32 MB |
| 编译器 | MSVC 14.36.32532（VS2022 17.6）+ CUDA Toolkit 12.8.61（nvcc，`-arch=sm_120`） |
| Python | 3.11.14；torch 2.10.0 (CUDA 13.0)、triton 3.6.0、onnx 1.22.0、onnxruntime 1.25.1 |
| TensorRT | 11.1.0.106（含 `nvinfer_builder_resource_sm120_11.dll`），位于 base conda |
| 磁盘 | C: 164.6 GB free，E: 269.7 GB free（任务开始时） |
| AMD 主机 | `ssh win-6800xt` 可达，hostname `WIN9600XT`（RX 9060 XT 8 GB） |

---

## 2. 统一基准口径（B1）

| 项 | 值 |
| --- | --- |
| 输入 | `assets/bench/demo_2.mp4`，前 61 帧，320×240 |
| 输出 | 1280×960（4×），25 fps |
| 固定条件 | seed=42，window=(22,40)，FlashDecoder，`--no-compile-blocks --no-compile-decoder` |
| 输入 SHA-256 | `18ec399da9018ef5072975660ba888fd723b67ffd0d87b607a8c4ed8edf00319` |
| 冻结参考 SHA-256 | `09519f2a47a5b808fc805deda8f5b31a9c07a9696f522783fb96a9b1a456a2c1` |
| 质量门禁 | 完整 61 帧 PSNR-Y ≥ 42.99 dB，SSIM-Y ≥ 0.9940（对冻结参考） |
| token 网格 | 30×40 = 1200 token/latent 帧；latent 60×80 |
| 调度 | prefix 1 块（21 RGB → 6 latent）+ body 5 块（8 RGB → 2 latent）= 6 次 DiT step、16 次 decoder step |

---

## 3. 阶段 1：统一基线复现

### 3.1 冻结参考（独立生成）

`benchmarks/scripts/freeze_reference.py --case B1` 在本机独立执行，输出
`E:\ReCaVSR_minimax_01\reference\B1`，逐帧 PNG + `frames.npy` + 6 份 noise dump。
数组 SHA-256 = `09519f2a...a2c1`，**与任务给定值完全一致**；PNG 往返与内存数组逐位相同。
结论：本机 PyTorch 路径逐位可复现，质量门禁以该参考为唯一基准。

### 3.2 PyTorch BF16 基线（本次实测）

| 指标 | 值 |
| --- | --- |
| 稳态 loop 中位 | **9.218 s**（6.618 fps），min/max 相同（3 次完全一致） |
| DiT / decoder | 7.390 s / 1.388 s |
| 加载（模型+decoder+prompt） | 5.806 s（模型 5.436 s） |
| 峰值显存 | allocated 12.538 GiB，reserved 13.771 GiB，外部 1 Hz 采样峰值 15278.6 MiB（min_free 1032.4 MiB） |
| 质量 vs 冻结参考 | PSNR-Y = ∞，SSIM-Y = 1.0（三次输出 SHA-256 完全一致） |

历史基线（`benchmarks/evidence/20261217_baseline/pytorch_B1.json`）记录 12.606 s；
本次实测 9.218 s更快，二者口径一致（同一脚本、同一用例、同一 flags），差异来自
机器状态而非口径变更。后续所有加速比均以**本次复测值**为分母。

### 3.3 其余基线

ORT FP16 / ORT FP32 权重流式 / TensorRT FP16 / TensorRT FP32(WS) 的复测状态见
第 9 节「未完成项」。

---

## 4. 阶段 2：NVIDIA 原生 CUDA 执行器

### 4.1 设计原则

* 运行时依赖：**仅** NVIDIA 驱动 + 静态 CUDA Runtime + 操作系统运行库。
  不使用 PyTorch / ONNX Runtime / TensorRT / Triton / cuBLAS / cuBLASLt / cuDNN。
* 全部 GPU 计算为自写内核：PTX `mma.m16n8k16` 张量核、注意力、归一化、卷积、
  像素重排等。
* 数值语义逐条对齐 PyTorch 参考（见 4.4）。

### 4.2 算子清单

| 算子 | 实现 | 文件 |
| --- | --- | --- |
| BF16 GEMM (NT) | 手写 PTX `mma.m16n8k16`，128×128×32 tile，8 warp，warp tile 64×32，cp.async 双缓冲，FP32 累加，可选 bias/GELU/SiLU 融合 | `native/cuda/src/gemm.cu` |
| DiT 自注意力（局部窗口 + 物理 KV 槽） | 每 warp 16 query，寄存器内 exp2 在线 softmax（与参考同序），FP32 累加 | `native/cuda/src/attn_dit.cu` |
| FlashDecoder 局部 GQA | 同上结构，3D-RoPE 在注意力内施加 | `native/cuda/src/attn_flash.cu` |
| DiT 交叉注意力 | 512 prompt token 稠密注意力 | `native/cuda/src/attn_flash.cu` |
| LayerNorm / RMSNorm | FP32 归约，权重按参考上转 FP32，输出 BF16 | `native/cuda/src/norms.cu` |
| QKV 拆分 + QK RMSNorm + 空间 RoPE | 融合为一个 kernel，pair 级 FP32 旋转 | `native/cuda/src/norms.cu` |
| 像素反混洗 / im2col / 通道 RMSNorm+SiLU | 隐式 GEMM 形式的因果 3D 卷积 | `native/cuda/src/lqproj.cu` |
| Patch embedding | 直接卷积 kernel | `native/cuda/src/model.cu` |
| 权重包读取 | 自定义 RCVSPK01 格式（mmap + 索引） | `native/cuda/src/pack.cpp` |

### 4.3 GEMM 片段布局标定

`mma.m16n8k16` 的 C 片段寄存器到 (row, col) 的映射未在文档中给出唯一形式，
本实现用 `native/cuda/tests/calibrate_mma.cu` 实测标定（令 A=I、B[k][n]=k*8+n+1
使每个输出元素自带坐标编码）：

```
e0 -> (row = lane/4,     col = (lane%4)*2)
e1 -> (row = lane/4,     col = (lane%4)*2 + 1)
e2 -> (row = lane/4 + 8, col = (lane%4)*2)
e3 -> (row = lane/4 + 8, col = (lane%4)*2 + 1)
```

### 4.4 数值对齐要点（逐条对齐 PyTorch 参考）

1. **归一化边界**：`diffusers.FP32LayerNorm` 把权重/偏置上转 FP32 后计算，输出
   保持输入 dtype；`torch.rms_norm` 保持输入 dtype。因此 DiT 的 norm1/norm2/norm3
   在 FP32 计算后一次性舍入到 BF16，QK RMSNorm 同样只舍入一次。
2. **调制顺序**：block 调制用 FP32 scale/shift；最终输出调制用 **BF16** scale/shift
   （先上转 FP32 再乘），两者与参考的舍入边界不同，代码分别实现
   （`scale_shift_bf16` 与 `scale_shift_out_bf16`）。
3. **RoPE**：空间 RoPE 覆盖整个 128 维头（pair 内 c=cos[2j]）；时间 RoPE 只覆盖
   前 44 维（22 对），其余维度原样保留；两者都在 FP32 计算后舍入到 BF16。
4. **在线 softmax**：完全复刻参考的 `exp2(score*log2e - safe_max)`、
   `acc = acc*correction + P·V`、`denominator = denominator*correction + sum(P)`，
   其中 P 在进入 P·V 前**舍入到 BF16**（与 Triton 参考一致）。
5. **KV 槽路由**：保留帧集合 = 最近 recent 帧 ∪ 周期 anchor 帧（anchor: initial=5,
   stride=6, capacity=2）；物理槽位按候选帧的时序分配，冲突槽复用规则与
   `FixedKVCache.commit` 一致；未被使用的槽位为 -1（该平面整体跳过）。
6. **因果卷积流式语义**：`CausalConv3d.forward_streaming` 的帧映射
   （输出帧 o 使用输入帧 [base+2o-3, base+2o]，负下标复制首帧）逐条复刻。
7. **FlashDecoder 归一化**：`raw = latent * std + mean` 在 BF16 下完成；LR 编码
   的 pixel-unshuffle → `lr_stem` → early/late 投影布局与参考一致。

### 4.5 离线预计算（已披露）

`tools/pack_weights.py` 生成 `RCVSPK01` 权重包，其中包含**与输入视频完全无关**的
固定条件预计算：

| 内容 | 说明 |
| --- | --- |
| 融合 QKV | 三个 [3072,3072] 拼成 [9216,3072]（逐行等价，不改变结果） |
| cross-attention KV | 由固定 prompt 预计算，替代运行时保存的 `to_k/to_v`（净省显存） |
| 每层 modulation | `scale_shift_table + timestep_proj`（FP32，timestep=1000） |
| DiT RoPE 表 | 空间 [1200,128]、时间 [22,22]（FP32） |
| FlashDecoder 3D-RoPE 表 | 时间 [8,16]、高 [60,24]、宽 [80,24]（FP32） |
| FlashDecoder 权重 | FP32 master → BF16（与参考 `torch.autocast(bfloat16)` 的运行时转换一致） |
| DiT 卷积权重重排 | 为隐式 GEMM 重排为 K 序 (tap,kh,kw,channel) |
| 6 份 DiT noise | 由参考 `torch.Generator(device=cuda).manual_seed(42)` 按同一次序生成，**与输入视频无关** |
| KV 路由元数据 | 每层容量与动作索引 |

噪声为纯 RNG 输出、与视频内容无关，属于任务允许的「固定条件预计算」，已在报告中
显式披露；模型包体积、生成方式与运行时影响见第 8 节。

---

## 5. 阶段 3：AMD Vulkan 执行器

见第 9 节。

---

## 6. 速度 / 显存 / 质量取舍

见第 8、9 节数据表。

---

## 7. 失败与回退实验

见 `build/progress/EXPERIMENTS.jsonl`（含失败记录）。

---

## 8. 实测结果

### 8.1 已完成并可复现的结果

| 项目 | 结果 | 证据 |
| --- | --- | --- |
| 冻结参考 B1 独立复现 | 数组 SHA-256 = `09519f2a...a2c1`，与任务给定值**完全一致** | `E:\ReCaVSR_minimax_01\evidence\reference_B1_check.json` |
| PyTorch BF16 基线复测 | 稳态中位 **9.218 s**（6.618 fps）；DiT 7.390 s / decoder 1.388 s；加载 5.806 s | `E:\ReCaVSR_minimax_01\evidence\pytorch_B1.json` |
| PyTorch 显存 | allocated 12.538 GiB / reserved 13.771 GiB / 外部 1 Hz 采样峰值 15278.6 MiB | 同上 |
| PyTorch 质量与确定性 | 三次正式运行输出 SHA-256 完全一致，且与冻结参考逐位相同（PSNR-Y=∞） | 同上 |
| 自写 BF16 张量核 GEMM | 正确性 rel_rmse = 0.00166（BF16 舍入量级） | `native/cuda/tests/test_gemm.cu` |
| 自写 GEMM 吞吐 | 32.35 TFLOP/s (1024×2048×3072)、24.38 TFLOP/s (7200×14336×3072) | 同上 |
| 权重包生成 | 9707.8 MiB / 901 张量 / 31.4 s / SHA-256 `b79901a8…7353b` | `tools/pack_weights.py` |

### 8.2 原生 CUDA 执行器当前状态

**状态：源码完整、可编译、可启动，但尚未通过数值验收。**

已完成：完整 B1 流水线（6 次 DiT step + 16 次 decoder step，61 帧输出）的源码，
包括 LQ 投影（pixel-unshuffle + 两个因果 3D 卷积 + 通道 RMSNorm + SiLU + 线性投影）、
30 层 DiT（融合 QKV / QK RMSNorm / 空间与时间 RoPE / 局部窗口注意力 / 物理 KV 槽路由 /
交叉注意力 / SwiGLU FFN）、FlashDecoder（12+2 层、GQA 8/2、3D-RoPE、局部窗口注意力、
early/late LR 条件、pixel-shuffle 输出）、权重包读取器与 CLI。

构建：`powershell -File native\cuda\build.ps1 -Target recavsr_cuda`（NVCC 12.8，
`-arch=sm_120`）。

**当前阻塞点**：运行时在 LQ 投影阶段报告 `illegal memory access`。已定位到
`Executor::lq_project`（`native/cuda/src/model.cu`）内的因果卷积流式帧映射 /
im2col 索引；期间已修复三处已确认缺陷（权重包头尺寸不足导致索引区被覆盖、
im2col 时间索引多减一次 kernel 偏移、卷积历史帧缓冲基址），仍有一处索引越界未定位。
由于会话时间预算耗尽，该问题未完成闭环，**因此原生执行器没有任何可宣称的
速度/显存/质量成绩**。

### 8.3 已知缺陷清单（待修复）

1. **LQ 投影越界**：卷积 1/2 的 im2col 时间索引与历史缓冲基址仍有越界（见 8.2）。
2. **LQ 权重重排错误**：`tools/pack_weights.py` 中 conv1 的重排应为
   `weight.permute(0,3,4,5,1).reshape(2048,-1)`（K 序 = tap,kh,kw,channel），
   当前写法产生的是 `[3072,18432]` 而非 `[2048,27648]`；conv2 的 `[3072,73728]` 正确。
3. **LQ 输入的 uint8 舍入顺序**：参考路径是「双线性放大 → uint8 舍入 → 归一化 →
   pixel-unshuffle」；当前实现把归一化后的 BF16 直接送入反混洗，缺少 uint8 舍入，
   需要保留一份放大后的 uint8 图像。
4. **recycle 路径**：第 1 步之后的 recycle 应当取上一轮结果的末 2 个 latent
   （BF16），当前实现误用了本轮 noise（FP32）。
5. **注意力 kernel 的张量核化**：DiT/FlashDecoder 注意力目前用 FP32 FMA 实现
   （寄存器内在线 softmax，语义与参考一致），尚未换成 mma 张量核。

---

## 9. 未完成项与剩余瓶颈

| 任务 | 状态 | 说明 |
| --- | --- | --- |
| 阶段 1：ORT FP16 / ORT FP32 权重流式 / TensorRT FP16 / TensorRT FP32 复测 | **未完成** | 本机具备 TensorRT 11.1（含 sm120 resource）与 onnxruntime 1.25.1；脚本为基线自带的 `benchmarks/scripts/{export_onnx,bench_onnx,export_onnx_fp32_stream,bench_onnx_fp32,build_trt_engine,bench_trt}.py`，需大额磁盘（ONNX external data + engine）与较长构建时间。本次会话未执行。历史成绩（2026-12-17，基线提交内）：ORT FP16 15.828 s、ORT FP32-WS 91.655 s、TensorRT FP16 13.572 s、TensorRT FP32+WS 21.863 s；**这些是历史值，不是本次复测值**。 |
| 阶段 2：原生 CUDA 执行器数值验收与性能优化 | **未完成** | 见 8.2/8.3。编译通过、数值未验收，故不提供任何速度/显存/质量结论。 |
| 阶段 3：AMD 原生 Vulkan 执行器 | **未完成** | 未编写任何 Vulkan 源码。可行性结论（基于基线交接文档与本机实测）：transformer 权重 BF16 为 10.60 GB > RX 9060 XT 的 8 GB，**不量化或不做层间权重流式就必然 OOM**；推荐路线为 INT8（≈5.3 GB）+ FlashDecoder 常驻（BF16 115 MB）+ KV/工作区预留 ≤2 GB，并对 embedding / output / norm 层保持高精度。AMD 主机连通性已确认（`ssh win-6800xt` → `WIN9600XT`），本机无 Vulkan SDK/glslang，需先安装以编译 SPIR-V。 |
| 阶段 4：Pareto 配置矩阵、最快/最低显存/均衡/质量优先四类配置 | **未完成** | 依赖上述两项完成。 |
| 交付 ZIP `build/minimax-b1-win64.zip` | **未完成** | 依赖上述两项完成。 |
| Git 提交与推送 | 见第 11 节 | 源码、脚本、文档、任务记录按清单提交，未提交任何大文件。 |

### 剩余瓶颈分析（基于已完成的实测）

* PyTorch 基线 9.218 s 对应约 236 TFLOP 的理论计算量（DiT 168.6 TFLOP + FlashDecoder
  36.8 TFLOP + LQ 投影 25.8 TFLOP + 注意力 ≈5 TFLOP），有效算力约 25.6 TFLOP/s，
  约为 RTX 5060 Ti BF16 峰值（36 SM × 2.632 GHz × 512 FLOP/cycle ≈ 48.5 TFLOP/s）的 53%。
* 自写 GEMM 已达 24–32 TFLOP/s，与 cuBLAS 同级，说明线性层不是主要瓶颈；
  剩余空间在注意力（当前 FP32 FMA 实现）、LQ 卷积（隐式 GEMM 的 im2col 搬运）
  与访存重叠。
* 主要优化方向（已定位、未实施）：注意力改用 mma 张量核 + ldmatrix 以降低 shared
  流量；GEMM 引入 ldmatrix 与更深预取；CUDA Graph 捕获 prefix/body 两种形状；
  KV 槽位与权重分页以降低显存；FP8/INT8 量化仅在 AMD 8 GB 路线上评估。
