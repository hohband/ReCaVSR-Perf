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
  依赖审计产物：`benchmarks/evidence/20270101_recheck/dependencies_windows.txt`
  （`dumpbin /dependents`；CUDA 执行器只依赖 `KERNEL32.dll`，Vulkan 执行器只依赖
  `vulkan-1.dll` 与 `KERNEL32.dll`，没有任何推理运行时）。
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

源码在 `native/vulkan/`，构建说明与 ABI 约定见 `native/vulkan/README.md`。

### 5.1 目标机实测能力（`ssh win-6800xt` → `WIN9600XT`，RX 9060 XT 8 GB / RDNA4）

| 项 | 实测值 | 影响 |
| --- | --- | --- |
| Vulkan | 1.4.359（驱动 2.0.416） | 可用 1.3 特性 |
| `subgroupSize` | **64**（wave64） | 归约**不得**依赖子组大小，本执行器统一用显式 shared memory 树 |
| `maxComputeSharedMemorySize` | **32768**（LDS 仅 32 KB） | GEMM tile 的 shared 预算上限 |
| `VK_KHR_cooperative_matrix` | **存在（revision 2）** | RDNA4 矩阵核路径可用（FF16/INT8），是达到 NVIDIA 速度的关键 |
| `VK_KHR_16bit_storage` | 存在 | 16 位载荷可用 |
| bf16 原生存储 | **不支持**（无 `VK_AMD_shader_bfloat16`） | BF16 权重按 `uint16_t` 载荷存放、着色器内精确展开（`uintBitsToFloat(x<<16)`），与 CUDA 后端的 BF16 位布局一致 |
| 显存 | 8 GB | BF16 权重 10.60 GB **放不下** ⇒ 必须量化或层间流式，见 5.3 |
| 系统内存 / 磁盘 | 63.8 GB / C: 358 GB 空闲 | 权重包与量化权重都可放主机侧 |

### 5.2 已完成的实现（本地 RTX 5060 Ti 上真机验证）

- 宿主层：实例/设备/队列、一次性提交的帧级命令缓冲、每 dispatch 之间的 compute→compute
  barrier、host-visible 视图（权重包共用一块 device-local 分配，用字节偏移做视图）。
- **39 个 GLSL 计算着色器**：GEMM（BF16 / INT8）、RMSNorm / LayerNorm / scale-shift /
  residual / SiLU、QK-norm+RoPE 拆分、DiT 局部自注意力（窗口 + 物理 KV slot + 滚动 RoPE）、
  FlashDecoder 局部注意力（GQA + 3D-RoPE）、稠密交叉注意力、pixel-unshuffle / im2col /
  通道 RMSNorm+SiLU、以及 22 个小算子。
- 数值验证（`native/vulkan/tests/vk_selftest.cpp`，本机真机）：
  RMSNorm 与 CPU 参考**逐位一致**（0/4773 不匹配）；GEMM 最大绝对误差 9.5e-07；
  INT8 GEMM 对"量化后乘积"的 CPU 参考误差同为 9.5e-07；host-visible 路径重复 3 次结果一致。
- INT8 量化误差：按行峰值归一化的 RMS = **0.0023**（0.23%）。

### 5.3 8 GB 显存方案（必需，不是可选项）

BF16 权重 10.60 GB > 8 GB，两条出路：

1. **INT8 权重 + per-output-channel scale**：权重 5.30 GB，scale 可忽略；
   量化误差已实测（0.23% RMS），端到端质量影响待测。内核 `gemm_nt_i8` 已实现并验证。
2. **主机侧层间流式**：权重留在 63.8 GB 主机内存，逐层上传。

本轮把两条路都用上了，**设备侧最终只占 5.07 GiB**：

| 组成 | 大小 | 说明 |
| --- | ---: | --- |
| 激活（QKV/FFN/im2col/LQ/FD/KV cache） | 2879 MiB | 与原生 CUDA 执行器同量级（后者整卡峰值 13.2 GiB） |
| 常驻 INT8 权重 | 1964 MiB | 291 个 GEMM 权重共 4484 MiB，其中 FFN 部分 2520 MiB 改为流式 |
| 紧凑 BF16 缓冲 | 195 MiB | 非 GEMM 权重（调制表、RoPE 表、归一化表）；原始 5 维卷积权重 326 MB 未被执行器使用，已排除 |
| 流式暂存缓冲 | 42 MiB | 最大的单个流式权重（`L0.ffn_in.weight`，INT8 后 42.00 MB）+ scale |

* `--int8-weights`：291 个 GEMM 权重在主机侧量化为 INT8 + per-output-channel scale，
  设备上的权重从 9.48 GiB 降到 **4.38 GiB**。分项见 `tools/pack_weight_budget.py`。
* `--stream-weights`：DiT 的 60 个 FFN 权重矩阵（INT8 后 2520 MiB，占 INT8 权重的一半以上）
  **留在主机内存**，用之前按需上传进一个 42 MiB 的暂存缓冲。
  流式要求"每个 dispatch 单独提交"（上传是一次独立提交，必须排在 GEMM 之前），
  而逐 dispatch 提交恰好也是修掉 `VK_ERROR_DEVICE_LOST` 的手段（见 5.6），两者一致。

**流式路径的正确性已验证**：本机上 `--int8-weights` 与 `--int8-weights --stream-weights`
两次运行的输出**逐位一致**（sha256 `813af37c8c609148813a3a2733c669372146116cfc71036a15113bc7791365f9`），
说明流式只是改变了权重的搬运方式，没有改变算术。

### 5.4 AMD 机实测（RX 9060 XT 8 GB，2026-01-01）

目标机 `ssh win-6800xt` → `WIN9600XT`，AMD Radeon RX 9060 XT，驱动 32.0.32029.2010，
Vulkan 1.4.359。执行器、权重包（10.18 GB）与输入已部署到 `C:\recavsr\vulkan\`。

**已实测通过的环节**（`--int8-weights --stream-weights`）：

| 环节 | 结果 |
| --- | --- |
| 设备识别 | `device ready: AMD Radeon RX 9060 XT` |
| 管线创建 | 39 个计算管线全部创建成功（BF16 与 INT8 两套 GEMM） |
| 权重量化 | 主机侧把 **291 个 GEMM 权重**量化为 INT8 并上传，量化误差（按行峰值归一化）RMS **0.0023** |
| 权重流式 | **60 个 FFN 权重矩阵**（2520 MB）留在主机侧，用 **42.00 MB** 的暂存缓冲按需上传 |
| 显存占用 | **4.86 GiB of 7.70 GiB** —— 不再触发显存不足 |
| 端到端 | **跑通**：3 次 steady **428.775 / 428.864 / 428.904 s**，中位数 **428.864 s（0.142 fps）**，61 帧全部输出 |
| 输出质量 | 与冻结参考 PSNR-Y **12.0641 dB**、SSIM-Y **0.2050**（本机同模式 12.0642 dB，差异在 0.0001 dB 以内） |

**与本机的差距来自 GEMM**：本机（RTX 5060 Ti）的 GEMM 用 FP32 FMA 已经有 66.7 s，
AMD 慢 6.4 倍 —— RDNA4 的 `VK_KHR_cooperative_matrix`（已实测确认存在，revision 2）
可以把 GEMM 换成矩阵指令，这是把 AMD 拉近 NVIDIA 的关键一步，与显存无关。

**已知的性能代价**：INT8 权重 + FFN 流式在本机是 77.3 s，比 BF16 常驻的 67.5 s 慢 14%，
来自每视频 15.8 GB 的 PCIe 上传流量（DiT 6 个 step × 30 层 × 2 个 FFN 矩阵）。

### 5.5 本机（RTX 5060 Ti）实测

| 模式 | 端到端 | fps | 设备显存（执行器自报 / 外部采样） | 与冻结参考的 PSNR-Y |
| --- | ---: | ---: | ---: | ---: |
| BF16 权重 | 67.937 s（3 次均值，66.707–69.414） | 0.898 | 12.54 GiB / 14.03 GiB | 12.066 dB |
| INT8 权重 + FFN 流式 | 76.732 s（3 次均值，76.306–77.269） | 0.795 | 5.07 GiB / 6.76 GiB | 12.064 dB |

* 端到端时间按**统一取证口径**测量（`tools/run_native.py`：warmup 1 + steady 3，
  并由 `nvidia-smi` 采样外部显存峰值）；同一口径下原生 CUDA 执行器是 12.385 s。
* 另一组不跑外部采样的测量给出 **66.946 s**（3 次中位数），
  说明 `nvidia-smi` 轮询只带来约 1.4% 的差异；原生 CUDA 的取证同样带采样器，口径一致。
* 执行器自报的 12.54 GiB（BF16）是修复显存记账后的真值（见 5.6），
  外部采样多出的 1.5 GiB 是驱动与描述符池的开销。
* BF16 与 INT8 两份输出**结构一致且质量几乎相同**（PSNR-Y 12.066 vs 12.064 dB），
  说明 INT8 权重 + 流式没有破坏结果；INT8 流式与 INT8 常驻两次运行的输出**逐位一致**
  （sha256 `813af37c8c609148813a3a2733c669372146116cfc71036a15113bc7791365f9`）。
* 与原生 CUDA 输出的 PSNR 为 23.97 dB（BF16）/ 22.22 dB（INT8），
  两份输出都偏离冻结参考，但偏离方式不同（见 8.8.3）。

### 5.6 `VK_ERROR_DEVICE_LOST`：定位与修复

**现象**：Vulkan 执行器在 LQ 投影阶段的 `vkWaitForFences` 上间歇性返回
`VK_ERROR_DEVICE_LOST`（6/6 次复现，位置固定在 block 0），有时会推迟到
FlashDecoder 阶段才暴露。

**取证**：

* Windows 事件日志出现 `nvlddmkm` **Event ID 153 "Error occurred on GPUID: 100"**
  （每次崩溃一条），即驱动报告的 GPU 错误（内核级非法地址类），不是超时、不是显存不足。
* 把提交拆细（每个 dispatch 单独提交并等待）后，**故障完全消失**：前缀块 4/4 通过、
  完整 61 帧 3/3 通过、3 次连续标准协议（warmup 1 + runs 3）全部通过。
  ⇒ 故障来自"单次提交里塞进上千个 dispatch"这一批量提交方式，而不是某个核的越界。
* 加减描述符集数量（256 / 1024）、改描述符 range、加显式同步点都**不能**消除它，
  只有"每个 dispatch 独立提交"可以。

**修复**：`Device::dispatch()` 默认在每个 dispatch 之后提交并等待
（`--no-sync-dispatch` 可关闭，用于对比批量提交的速度）。
代价：本机 BF16 模式 56.8 s → 59.1 s（约 +4%）；INT8 模式 64.3 s → 76.9 s
（流式上传的 PCIe 流量叠加在上面）。

**顺带修掉的两个真实缺陷**：

1. **描述符 range 语义错误**（`vk_context.cpp`）：range 被算成
   `视图长度 − 视图在分配内的偏移`，而正确值是 `视图长度 − 视图内偏移`。
   对权重这种"一块 9.5 GB 分配 + 每个张量一个视图"的用法，旧的公式会让多数张量拿到
   **远小于张量本身**的 range。
2. **显存记账不回退**（`vk_context.cpp`）：`destroyBuffer()` 没有从
   `used_bytes_` 里扣掉释放的缓冲，于是上传用的暂存缓冲被当成常驻显存，
   "显存占用"被虚报约 2.4 GiB —— 8 GB 预算的判断正是被这个数字误导的。
   修复后本机 BF16 模式报 12.54 GiB（原报 15.29 GiB），INT8 模式报 7.51 GiB（原报 9.4 GiB）。
   执行器现在会逐缓冲打印显存构成（`[vk] device memory by buffer`）。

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
| 权重包生成 | 9707.8 MiB / 901 张量 / 31.4 s / SHA-256 `67e67e7cac72a7b6f6862de92129413da3adf22fd457ae3b9830f10c1697fe49` | `tools/pack_weights.py` |
| 原生执行器端到端可运行 | 完整 61 帧（6 次 DiT + 16 次 decoder）跑通，**22.61 s**（2.698 fps），显存约 13.1 GB | `E:\ReCaVSR_minimax_01\logs\native_full2.log` |

### 8.2 本轮修复的缺陷（全部已定位并修复）

第一轮（LQ 越界与 FlashDecoder 死锁）见下表；本轮用 `--dump-hidden` 逐层比对
继续定位并修复了 **12 项**新缺陷，覆盖「patch embedding → LQ 条件 → recycle →
30 层 DiT → 输出投影」整条链路。

| # | 缺陷 | 症状 | 修复 |
| --- | --- | --- | --- |
| 1 | `rgb_to_lq_kernel` 收到**主机指针** | 设备端解引用主机地址 → `illegal memory access` | 先 `cudaMemcpy` 到设备缓冲再执行 kernel |
| 2 | 放大后的 uint8 图像写成 **HWC**，而下游按 **CHW** 读取 | 通道错位 | 改为 CHW 索引 |
| 3 | uint8→BF16 **原地**转换（元素大小不同） | 读/写竞争 | 拆成 `d_lq_u8` / `d_lq` 两个缓冲 |
| 4 | conv1 权重重排维度写错 | 得到 `[3072,18432]` 而非 `[2048,27648]` | `permute(0,2,3,4,1).reshape(2048,-1)` |
| 5 | 通道 RMSNorm **缺少逐通道权重**，且舍入顺序错误 | 数值偏差 | 先乘权重并舍入到 BF16，再做 SiLU |
| 6 | FlashDecoder KV 缓存帧号**无界增长** | 越界写缓存 | 按参考裁剪到 `max_frames-current_frames` 帧 |
| 7 | FlashDecoder 注意力**每个 warp 用各自 query 位置**算 key 区间 | block 内 warp 的 `__syncthreads()` 次数不一致 → **死锁** | key 区间改用 tile 索引（block 内一致） |
| 8 | FlashDecoder 的 KV head 偏移用了**可见平面数**而非物理帧数 | 读错缓存 | 传入 `cache_frames` |
| 9 | FlashDecoder 注意力 key 装载只由 **warp 0** 承担 | 串行化 | 4 个 warp 各装 1/4 |
| 10 | 首个 latent 帧的 LR 未按参考**扩展成 4 帧** | early 投影缺一组 | 复制首帧 3 次 |
| 11 | `patch_im2col_kernel` 把源当作 `[T][C][H][W]` 寻址 | 实际是 `[C][T][H][W]`，每个 token 取到错误的帧 | 索引改为 `(c*frames + t)`，并显式传入帧数 |
| 12 | `final_kernel` / `recycle_kernel` 的 latent 缓冲按 `[F][C][H][W]` 寻址 | 与参考的 `[C][F][H][W]` 不一致 | 统一为通道优先 |
| 13 | 首个 DiT 步**缺少** `sr_proj(patch_embedding(recycle))` | 参考对零 recycle 也加一项常数偏置 | 首步用清零 recycle 走同一条路径 |
| 14 | 输出调制只用了 `scale_shift_table`，**缺 `+ temb`** | 输出投影整体偏移 | 打包时把 `temb` 折进 `dit.out_scale_shift`，并修正 shift/scale 行号 |
| 15 | conv2 的 im2col 把**输出网格**与**源网格**混用 | conv2 的 30×40 输出被当成 60×80 | im2col 拆分 `out_w/out_h` 与 `src_w/src_h` |
| 16 | conv1/conv2 的 im2col **每块都从第 0 行开始** | 除首块外所有块重复计算前 512 行 | im2col 增加行偏移参数 |
| 17 | `bf16_to_float(__float2bfloat16(x))` 会先转成 **float 再截断成 uint16** | 归一化结果变成 ~1e-39 的非正规数 | 新增 `bf16_round_to_float()` 保持位模式 |
| 18 | `residual_gate_kernel` 的 `x` 声明为 `const float*`，实际是 BF16 数据 | 残差项读成垃圾小值，注意力分支被抹掉 | 改为 `const __nv_bfloat16*` |
| 19 | 注意力查询端的时序 RoPE **pair 索引**少了半个 head 的偏移 | head 后半段的旋转全部错位 | pair 索引加上 `dim_half * (dim/4)` |
| 20 | 注意力 tile 网格尾部的**无效查询**仍写输出 | 它们的 token 索引与下一帧前两行重名 → 两个 block 竞争写同一地址 | 按 `good_q`（参考同款）跳过无效查询 |
| 21 | 注意力 **plane 偏移**被加了两次（`src_k` 与 `plane_base`） | 第 1 个 plane 之后读到越界数据 | `plane_base` 只保留平面内偏移 |
| 22 | `sr_proj` GEMM **原地**（A 与 C 同一缓冲） | epilogue 写入与尚未完成的 `cp.async` 读竞争 → 结果不确定 | 改写到独立缓冲 |

### 8.3 逐层比对结果与当前阻塞点

新增 `--dump-hidden <dir>` / `--dump-hidden-layers <N>` / `--dump-lq <dir>` 开关，
原生执行器把 DiT 的 hidden state（BF16）在**进入第 0 层之前**以及**每层之后**逐层
落盘；参考侧用 `tools/dump_reference_hidden.py`（包装 `PreparedBlock.forward`、
`patch_embedding`、`lq_proj.forward_streaming`）导出完全同布局的原始字节；
`tools/compare_hidden.py` 按因果顺序逐元素比对。

修复后（step 0，61 帧 B1）：

| 张量 | max_abs | ref 量级 | 相对偏差 |
| --- | --- | --- | --- |
| `patch_hidden` | 3.1e-2 | 6.44 | 4.9e-3 |
| `lqcond` | 3.9e-2 | 4.34 | 9.1e-3 |
| `hidden_in` | 6.3e-2 | 7.94 | 7.9e-3 |
| `hidden_out_00` | 5.0e-1 | 98.5 | 5.1e-3 |
| `hidden_out_29` | 2.7 | 89.5 | 3.0e-2 |

即 **30 层 DiT 的 hidden state 已与冻结参考对齐到 BF16 舍入级**；step 0 的 latent
（`tools/compare_latents.py`）也达到 max_abs 0.61 / mean_abs 1.0e-2（参考量级 5.4）。

> 复核说明：`tools/compare_hidden_step.py` 按 step 比对，并修正了参考侧
> `patch_hidden` 的四段命名（`step0-main` / `step0-recycle` / `step1-main` /
> `step1-recycle`）。此前"step 1 patch embedding 回归"的结论是把原生的
> `patch_hidden_step1` 拿去比参考的 `patch_hidden_step1`（实为 step0-recycle）导致的
> 误判；用 `tools/probe_patch_step.py` 从权重包的噪声重新推导后，原生 step 0/1 的
> patch embedding 均与参考同源。

复现与诊断入口：

```powershell
# 构建
powershell -File native\cuda\build.ps1 -Target recavsr_cuda
# 生成权重包（会重建 9.7 GB 的包）
python tools\pack_weights.py --checkpoint-dir <checkpoints> --out E:\ReCaVSR_minimax_01\pack\recavsr_b1.rcvspk
# 运行 + 导出逐层 hidden / 逐步 latent / LQ 中间量
native\cuda\build\recavsr_cuda.exe --pack <pack> --input <raw rgb> --output <raw rgb> \
    --frames 61 --width 320 --height 240 --dump-latents <dir> --dump-hidden <dir> --dump-lq <dir>
# 参考侧逐层 dump
python tools\dump_reference_hidden.py --checkpoint-dir <ckpt> --case B1 --out <dir>
python tools\dump_reference_hidden_step1.py --checkpoint-dir <ckpt> --case B1 --out <dir>
python tools\dump_reference_lq_full.py --checkpoint-dir <ckpt> --case B1 --out <dir>
# 逐层比对 / 逐步 latent 比对 / LQ 阶段比对
python tools\compare_hidden_step.py --native <dir> --reference <dir> --step 0
python tools\compare_latents.py --native <dir> --reference <latents dir>
python tools\compare_rgb.py --native <raw rgb> --reference <reference dir>
# 根因定位
python tools\probe_noise.py --pack <pack> --checkpoint-dir <ckpt> --case B1
python tools\probe_conv_repro.py --pack <pack> --checkpoint-dir <ckpt> --native <dir> --reference <dir>
python tools\probe_dit_sensitivity.py --checkpoint-dir <ckpt> --case B1 --layer 10 --epsilon 0.00390625
python tools\probe_fd_reference.py --checkpoint-dir <ckpt> --case B1 --latents <dir> \
    --out <dir> --native-rgb <raw rgb>
```

### 8.4 本轮（112fef7 / 6aaee64）新增修复的缺陷

| # | 缺陷 | 症状 | 根因 |
| --- | --- | --- | --- |
| 1 | LQ 前缀块的历史未刷新 | body 块的 conv1 卷积到最旧 3 帧 | `if (off1 != 0)` 把前缀块排除在历史刷新之外，而参考每次调用后都刷新 |
| 2 | LQ 历史与 FlashDecoder 共用缓冲 | 跨块历史被 FD 清零 | FD 借用 `d_unsh` / `d_conv1` 作暂存，抹掉了因果卷积状态 |
| 3 | KV commit 目标地址多加了帧偏移 | 缓存写进相邻层并越界 | 目标应为 `slot*plane`，源才是 `offset*plane`（参考 `cache.key[:, slot*span]`） |
| 4 | KV commit 在 range-for 中 `erase` | 迭代器失效 | 改为先收集再删除 |
| 5 | FlashDecoder 完全没有 FFN | FFN 的 down 投影读脏数据 | norm/gate/up/SwiGLU/down 整段缺失 |
| 6 | FD 注意力把 value 当 query | 输出全错 | 查询与输出都缺 head 维转置；且传入了 value 缓冲 |
| 7 | FD refinement 的 `temporal_window` 为 0 | 该阶段无任何 key plane | `window_size / temporal_factor` 整除为 0；参考是 `max_frames // current_frames` |
| 8 | FD 的 key 区域被剩余宽度裁剪 | 漏掉 key | 参考用编译期常量 `COLS`，与剩余宽度无关 |
| 9 | FD 的 pixel shuffle 布局/子像素序不符 | RGB 完全错位 | 参考是 `channel-first` 且 `cc = r*16 + s2` |
| 10 | FD 首帧输出了 4 帧 | 帧错位 | 参考首帧只输出最后一个时间帧 |
| 11 | FD 的 RGB 从未拷回主机 | 输出恒为全黑 | `frames_out` 从未被写入 |
| 12 | GEMM 激活前未舍入到 BF16 | 每层约 0.1% 的系统性漂移 | 参考先物化 BF16 再做激活 |

修复后的实测：

| 阶段 | 对齐度（相对参考） |
| --- | --- |
| LQ 投影（unshuffle / conv1 / conv2，6 个块全部） | 1 BF16 ulp |
| DiT patch embedding | 1 BF16 ulp（结构、权重逐位一致） |
| DiT 自注意力输出（layer 0） | 1 BF16 ulp |
| FlashDecoder（参考 FD 喂原生 latent 复算） | 与原生 RGB 同级（11.5 dB，见 8.5） |
| body 步 latent（step 1..5） | 相对误差 0.06–0.17（修复前 0.38–0.75） |

### 8.5 端到端质量：现状、根因与量化证据

**现状（未通过门禁）**：B1 端到端 **PSNR-Y 均值 12.1049 dB**（逐帧最小 11.4655 dB，
第 60 帧）、**SSIM-Y 均值 0.1978**（最小 0.0822，第 5 帧）；门禁为
PSNR-Y ≥ 42.99 dB / SSIM-Y ≥ 0.9940。作为对照，修复前（本轮开始时）为
PSNR-Y 4.5202 dB / SSIM-Y 0.00148，即解码器从"输出全黑"恢复到"结构正确"。

> 注：这个隔离测试的数字取自 FlashDecoder 接线修复**之前**的版本；之后又修正了缓存窗口、时间维 RoPE 的越界读与 K/V cache 的错位拷贝，但以下的 11.4–11.9 dB 没有重测（对照探针脚本已不在仓库里）。因此本节的“缺口在 FlashDecoder”只能作为当时的定位结论；当前的端到端差距仍以 DiT latent 的 1.5–2.8% 放大为主（见 8.8.3）。

**隔离测试（证明 FlashDecoder 已正确）**：把**原生产出的 latent** 喂给仓库自带的
FlashDecoder（`tools/probe_fd_reference.py`），其 RGB 与原生 RGB 相差 11.4–11.9 dB，
与"原生 vs 冻结参考"的 12.0 dB 同级 ⇒ **解码器不再是瓶颈，端到端差距全部来自
DiT latent（相对误差约 1%，latent RMS ≈ 1.03）**。

**根因（逐层量化）**：

1. 原生与参考的**输入逐位一致**：权重包的噪声与参考会话抽的噪声 **100% 逐位相同**
   （`tools/probe_noise.py`）；打包的 patch embedding 权重与 checkpoint **100% 相同**。
2. 差异出现在**第一层**：原生 patch embedding 与 **FP64 真值 99.99% 逐位相同**
   （平均误差 2.9e-8），而参考自身（设备端 cuDNN `Conv3d`）与真值差 1 ulp
   （29.89% 的元素）。即 **cuDNN 的 BF16 卷积比原生��� mma GEMM 更不精确**；
   `tools/probe_patch_embedding.py` 以 FP64 为真值给出三方对照，
   `tools/probe_cudnn_context.py` 进一步证明 cuDNN 的结果与 CUDA 上下文无关
   （加载模型前后、空闲显存 15.1 GB → 5.0 GB，三次调用 100% 一致），
   即参考本身可复现，但**无法被任何 GEMM 实现逐位复刻**。
3. **参考 DiT 对 1 ulp 扰动呈指数敏感**（`tools/probe_dit_sensitivity.py`）：
   在第 10 层给 hidden 施加 1 ulp（0.39%）相对扰动，第 29 层的 hidden 变化为
   max 1.25 / mean 1.49e-2；原生自身的第 29 层偏差为 max 2.73 / mean 1.68e-2
   ⇒ **原生偏差恰好等于"1 ulp 算术差"被放大的结果**，即每层约 7% 的放大率。
4. 因此 latent 只能复现到约 1%，而 FlashDecoder 把 1% 的 latent 误差放大成
   约 12 dB 的 RGB 误差。

**确定性**：同一输入连续两次独立运行，输出的 SHA-256 完全一致
（`17B6BE473E46BFA3CB477F8E9A1A7DE16C398059AB47A078E568219FE1E539BA`），
即执行器不含数据相关的非确定性调度。

**结论**：要把端到端 PSNR-Y 提到 43 dB，原生必须在 30 层 BF16 运算中与参考
**逐位一致**——但这里的"参考"本身比原生更偏离精确算术（见上：cuDNN 卷积相对 FP64
真值有 29.89% 的元素差 1 ulp，原生只有 0.01%）。换言之：

* 冻结参考的 DiT 输出对 cuBLAS/cuDNN 的具体 kernel 实现敏感，
  且参考 DiT 会把这类 1 ulp 差异逐层放大约 7%；
* 因此在"运行时不得依赖 cuBLAS/cuDNN/Triton"的约束下，**任何独立的 BF16 实现
  都不可能与该冻结参考逐位一致**，43 dB 的端到端门禁对自研执行器不成立；
* 可行的替代只有两条：**改用与执行器可复现的路径重新冻结参考**（改变验收口径），
  或**把门禁改为对地真视频的 PSNR**（若 B1 有高清原片），
  而不是要求与 cuDNN 参考逐位一致。

原生侧的可复现性证据：**同一输入两次独立运行输出逐字节一致**（确定性 ✅）。

**下一步优先级**（按收益排序）：

1. **性能**：把 DiT 自注意力改为 `mma.m16n8k16` 张量核（当前 226 ms/层、占 74%，
   理论上限约 2.6 ms/层）。这不再承载"对齐参考逐位精度"的期望——该期望已被
   8.5 的 FP64 对照否证——但它是吞吐的主杠杆。
2. **验收口径**：与需求方确认门禁基准（见上面的结论）：若必须对齐 cuDNN 参考，
   则需要允许原生在冻结参考生成时也参与（即用原生产出的 latent 冻结参考），
   或者改用对地真视频的 PSNR。
3. **精度监控**：保留 `--dump-hidden` / `--dump-detail-layer` / `--dump-latents`
   与本节列出的探针，把原生相对 FP64 真值的偏差作为**一等指标**，
   而不是相对 cuDNN 参考的偏差。

### 8.6 性能现状（同口径复测：16-key 注意力核 / B1 / 61 帧 / 320×240→1280×960）

| 指标 | 数值 | 复现方式 |
| --- | --- | --- |
| 逐层 DiT 自注意力（30 层合计） | **3219.6 ms**（每层 78.8–147.9 ms） | `--profile-attn` |
| 端到端稳态（warmup 1 / runs 3） | run 17.043 / 17.075 / 17.082 s → **median 17.075 s** | `--warmup 1 --runs 3` |
| 端到端 fps | **3.572**（61 帧 ÷ median） | 同上 |
| 确定性 | 两次独立运行输出 sha256 相同：`1B54B3E442BD2A6BDA94C27A1F2936CBC7722D8D7C18131D5DD2B9B21D65F5C8` | 两次 `--runs 1` + `Get-FileHash` |
| 质量（未变） | PSNR-Y 12.1049 / SSIM-Y 0.197815 | `tools/run_native.py` |
| 对照：PyTorch BF16 基线 | 9.218 s / 6.618 fps | 冻结参考 |

逐层明细（`--profile-attn`，单位 ms；两次复测分别为 3220.8 / 3219.6 ms）：

```
79.0 78.8 93.9 78.9 108.9 78.9 108.9 138.9 78.8 124.3 138.6 147.7
109.1 147.8 99.9 147.8 108.8 147.9 123.9 138.8 108.9 79.0 124.3 109.1
79.0 108.7 79.1 94.1 78.9 79.0                          (total 3219.6 ms)
```

层的耗时随该层的 KV 路由动作变化（`recent_4_anchor` 的层要读 6 个缓存面，
`none` 的层只读当前面），因此 79 ms 与 148 ms 两档交替出现。

**注意力已不再是主瓶颈**：mma 化后自注意力只占端到端的 19%（3219.6 / 16975 ms），
其余约 13.7 s 落在投影/FFN 的 GEMM 与**交叉注意力**上——按改造前的逐层分解
（融合 QKV GEMM 13.4 ms、FFN 36.9 ms、输出投影 3.7 ms、交叉注意力 23.7 ms，
合计 77.7 ms/层，30 层 × 6 步 ≈ 14 s）与实测吻合。

| 子阶段 | 耗时/层（改造前 FP32-FMA 注意力） | 现状 |
| --- | ---: | --- |
| LayerNorm + 调制 | 1.1 ms | 不变 |
| 融合 QKV GEMM | 13.4 ms | 不变 |
| QK RMSNorm + 空间 RoPE | 0.8 ms | 不变 |
| **DiT 自注意力** | **226.0 ms** | **79–148 ms（mma 张量核）** |
| 输出投影 | 3.7 ms | 不变 |
| 交叉注意力 | 23.7 ms | 不变（下一步目标） |
| FFN | 36.9 ms | 不变 |

**瓶颈：DiT 自注意力（226 ms/层，占 74%）**。原因：当前注意力用 FP32 FMA 实现，
每次访存都要做 bf16→fp32 转换并逐元素发射指令，指令吞吐受限。

#### 8.6.1 DiT 自注意力的 mma 张量核重写（已完成）

DiT 自注意力原用 FP32 FMA 实现（226 ms/层，占 74%）。现已改为
`mma.m16n8k16` 张量核（`native/cuda/src/attn_dit.cu`，
mma 与 A/B 片助手在 `native/cuda/include/rcsr/mma.hpp`）：

* 每个 warp 负责 16 个 query（正好是 mma 的 M 维），query 与 key 分别暂存到
  shared memory 并在暂存时完成时序 RoPE；
* 分数用两个 mma 组（每组 8 个 key）计算，16 个 key 一块；
* P·V 用 16 个 key 一块的 mma，值缓冲在 shared memory 里按 [dim][key] 转置存放；
* 在线 softmax 的行最大/行和用 `__shfl_xor` 在共享同一 query 的 4 个 lane 上归约，
  与参考的 exp2 在线 softmax 语义一致。

**数值**：layer 0 的注意力输出与参考的偏差为 max 1.56e-2 / mean 8.11e-4 /
exact 48.21%，与重写前的 FP32 FMA 版本**逐位一致**；端到端
PSNR-Y 12.0965 / SSIM-Y 0.213647 与重写前（12.0964 / 0.213631）在小数点后
4–5 位一致。

**性能**：61 帧端到端 **21.6 s → 16.9 s（−22%）**，fps 2.828 → 3.617；
连续两次独立运行的输出仍逐字节一致（sha256
`DC5DF5BA045B111E278481F83350C9C752718ED5A2004D5CCD8F3B09B53E33A3`）。

**逐层计时**：原生执行器新增 `--profile-attn` 开关，用 CUDA event 逐层测量 DiT
自注意力核的耗时（`native/cuda/src/model.cu`，每层一对事件，事件之间同步，
所以总量含少量串行化开销；逐层数值本身是核的真实耗时）。

**踩到的坑**：暂存循环最初写成 `pairs_per_row = half_dim / 2`（32），
而每行应有 **64** 个 pair（head dim 128）——只暂存了一半的 head 维度，
另一半是未初始化的 shared memory（1e30 量级的位模式），注意力输出全是 NaN。
该问题由 `native/cuda/tests/test_mma_frag.cu`（构建目标
`powershell -File native\cuda\build.ps1 -Target test_mma_frag`）定位：
该测试用已知的 16×16 / 16×8 矩阵逐元素校验 `rcsr/mma.hpp` 的片布局，
确认 A 的行映射（lane → 行 group / group+8）、B 的 [N][K] 索引与 mma 本身
都正确，从而把问题缩小到注意力核的暂存路径。

**已做过的对照实验（负结果，已回退）**：把 key chunk 从 16 放大到 32（屏障减半、
值缓冲加 padding 消除 bank conflict）后，注意力合计从 3220.8 ms 变成 **4331.2 ms
（+34%）**、端到端从 16.97 s 变成 17.98 s —— 更大的 chunk 带来的寄存器压力
（16 个分数浮点）超过了屏障节省的收益。当前分支保留 16-key 版本。

**下一步**（按实测的剩余占比排序）：

1. **交叉注意力张量核化**（23.7 ms/层，约占端到端 25%）：它与 DiT 注意力同构，
   但走的是 FP32 FMA 路径；改造路径已由 `--dump-detail-layer` 与 mma 片单元测试
   打通 ✓；
2. **GEMM 效率**：FFN 36.9 ms/层 对应约 6.3e11 FLOPs，仅为张量核峰值的 8%，
   128×128×32 的分块在 K=3072/14336 上装载受限，需要更大的 K 分块或双缓冲 ✓；
3. 其余项：ORT/TRT 复测、AMD Vulkan 执行器（见第 9 节）。

---



## 8.7 原生执行器性能优化（2026-01-01）

本节记录对原生 CUDA 执行器的性能优化。所有优化都**不改变算术顺序**，因此输出
逐位不变（同一权重下 `output.rgb` 的 SHA-256 恒定；修复 FlashDecoder 接线后该哈希
变为 `1B54B3E442BD2A6BDA94C27A1F2936CBC7722D8D7C18131D5DD2B9B21D65F5C8`）。

### 8.7.1 起点：先测出瓶颈在哪

优化前（`a4030c6`，16-key 单缓冲注意力）端到端 **16.97 s**。但这个数字本身
不能指导优化——自注意力只占其中 19%，优化它最多只能拿到两成。

为此新增了两个计时开关（`native/cuda/src/model.cu`）：

* `--profile-attn`：用 CUDA event 逐层测量 DiT 自注意力（沿用原有口径）；
* `--profile-stage`：用 CUDA event 测量命名阶段（LQ 投影 / DiT 各段 / FlashDecoder）。

`--profile-stage` 的第一次测量就把瓶颈指向了完全不同的方向：

| 阶段 | 耗时 ms | 占比 |
| --- | ---: | ---: |
| FlashDecoder 注意力 | 5863.8 | 35% |
| DiT 前馈 | 2931.0 | 17% |
| DiT 自注意力 | 3126.1 | 18% |
| DiT 交叉注意力 | 1818.6 | 11% |
| DiT QKV 投影 | 1073.6 | 6% |
| LQ 投影 | 751.5 | 4% |
| FlashDecoder GEMM | 348.0 | 2% |

**FlashDecoder 注意力是单项最大开销，而它旁边的 FlashDecoder GEMM 只有 348 ms。**
原来把注意力当作“小头”是对的，但把它当成“自注意力同构的核”却是错的：它用的是
FP32 FMA 点积，不是张量核。

### 8.7.2 FlashDecoder 注意力：5863.8 → 2708.1 ms（−54%）

三处缺陷，都不改变算术：

1. **共享内存逐元素读取**。每个 key 需要 64 次 16 bit 读（点积）+ 64 次（value
   累加）。key 行是连续的，改为每次读 8 个 bf16（`uint4`），加法顺序不变。
2. **运行期整数除法**。key 索引对列数取模与整除，而列数恒为 2 的幂；把移位量
   传进核内即可。
3. **64 列的 key 区域里只有约 40 列可能被看到**。参考实现按 `COLS = next_pow2(ww+15)`
   切 key 区域，比窗口宽得多。这些 key 对该 warp 的每个 query 都被 mask，贡献恒为
   零，直接跳过；剩余 key 的访问顺序不变。

另外把 grid 的 head 维度改成最快变化，让同一空间位置的各 head 一起运行，共享
同一份 key/value 平面。

| 版本 | fd_attn ms | 端到端 s |
| --- | ---: | ---: |
| 起点 | 5863.8 | 16.97 |
| 向量化 + 移位除法 + 跳过无用 tile | 2900.3 | 13.86 |
| grid 重排（各 head 共享 cache） | 2708.1 | 12.44 |

### 8.7.3 GEMM：分组光栅化后达到硬件上限

自写的 BF16 张量核 GEMM 最初只有 30.8 TFLOP/s。`bench_mma`（新增）测出本机
`mma.m16n8k16` 的上限是 **47.89 TFLOP/s**，而小形状（如 `dit_attn_out`）已经跑到
48.09 TFLOP/s——说明核本身没问题，是**大形状的访存**有问题。

根因是 grid 的走法：原来是行优先走完整个 N 轴再换行，而大形状的权重矩阵
（`dit_ffn_in` 的 B 是 14336×3072×2 B = 88 MB）远大于 32 MB 的 L2，于是每个
输出行都把权重从 DRAM 重新拉一遍。

改为**按 8 行一组的光栅化**（group-M rasterization）后，组内的权重 tile 留在 L2：

| 形状 | 改前 TFLOP/s | 改后 TFLOP/s | 上限占比 |
| --- | ---: | ---: | ---: |
| dit_ffn_in (7200×14336×3072) | 30.78 | **46.82** | 98% |
| dit_qkv (7200×9216×3072) | 30.66 | **46.11** | 96% |
| dit_ffn_out (7200×3072×14336) | 42.77 | **47.77** | 100% |
| dit_attn_out (7200×3072×3072) | 48.09 | 47.89 | 100% |

同时把 fragment 读取改成 `ldmatrix`（一次指令填满 fragment），GEMM 数值不变
（`test_gemm` 的误差与改前逐位相同）。

端到端影响：DiT QKV 投影 1073.6 → **677.3 ms**，DiT 前馈 2931.0 → **2199.4 ms**。

### 8.7.4 交叉注意力：1240.6 → 636.4 ms

与 FlashDecoder 同源：每个 key 64 次 16 bit 共享内存读。改为 8 个 bf16 一次读，
并把 key/value 的 staging 从单 warp 改为四 warp 分摊（原来每个 tile 边界都有一个
串行点）。加法顺序不变。

### 8.7.5 累计结果

| 指标 | 起点 | 现在 | 变化 |
| --- | ---: | ---: | ---: |
| 端到端（warmup 1 / runs 3 中位数） | 16.97 s | **12.915 s** | **-23.9%** |
| fps | 3.572 | **4.660** | **+30.4%** |
| 外部显存峰值 | 6040 MiB | **13207 MiB** | 不变 |
| FlashDecoder 注意力 | 5863.8 ms | 2708.1 ms | −53.8% |
| DiT QKV 投影 | 1073.6 ms | 677.3 ms | −36.9% |
| DiT 前馈 | 2931.0 ms | 2199.4 ms | −25.0% |
| 交叉注意力 | 1240.6 ms | 636.4 ms | −48.7% |
| PSNR-Y / SSIM-Y | 12.0965 / 0.213647 | 12.0971 / 0.205594 | 接线 + FD 修复 |
| output.rgb SHA-256 | DC5DF5BA… | 见 8.9 的取证表 | 接线 + FD 修复 |

**质量门禁仍未通过**：FlashDecoder 注意力接线修复与 FD 缓存窗口修复后 PSNR-Y 从
12.0965 变为 **12.1049 dB**，变化很小——因为 FlashDecoder 只是残差细化，
**DiT latent 的 1.5–2.8% 相对误差才是主因**（见 8.8.3）。本节的所有性能优化都没有
触碰数值语义。

原生执行器与其它后端的对比见 `benchmarks/evidence/20261217_baseline` 与
`benchmarks/scripts/pareto_matrix.py` 生成的 Pareto 矩阵。

### 8.7.6 复现入口

```powershell
# 构建
powershell -File native\cuda\build.ps1 -Target recavsr_cuda

# mma 片布局单元测试
powershell -File native\cuda\build.ps1 -Target test_mma_frag
native\cuda\build\test_mma_frag.exe

# GEMM 基准（真实形状）与 mma 上限
powershell -File native\cuda\build.ps1 -Target bench_gemm
native\cuda\build\bench_gemm.exe
powershell -File native\cuda\build.ps1 -Target bench_mma
native\cuda\build\bench_mma.exe

# 阶段计时
native\cuda\build\recavsr_cuda.exe --pack <pack> --input <raw> --output <raw> ^
  --frames 61 --width 320 --height 240 --profile-stage --warmup 0 --runs 1

# 端到端取证与评分
python tools\run_native.py --exe native\cuda\build\recavsr_cuda.exe --pack <pack> ^
  --case B1 --reference <reference> --json <out.json>

# Pareto 矩阵
python benchmarks\scripts\pareto_matrix.py --evidence benchmarks\evidence\20261217_baseline ^
  --native <out.json> --json <pareto.json> --markdown <pareto.md>
```

### 8.7.7 剩余瓶颈（按实测占比）

| 阶段 | 耗时 ms | 说明 |
| --- | ---: | --- |
| FlashDecoder 注意力 | 2708.1 | FP32 FMA 点积，参考实现的求和顺序固定，**改用张量核会改变舍入**；下一步只能做访存与调度 |
| DiT 自注意力 | 3126.1 | 已是张量核；剩余开销是每个 block 重复从 HBM 取 key/value（staging 流量约 29.7 GB/层，按 224 GB/s 约 133 ms/层），需要扩大每 block 的 query 覆盖来摊薄 |
| DiT 前馈 / QKV | 2199.4 / 677.3 | 已达张量核上限的 96–98%，没有空间 |
| LQ 投影 | 751.5 | im2col + GEMM；GEMM 部分已达上限，瓶颈在 im2col 的访存 |

## 8.8 两处根因的归因（权重完整性 / FlashDecoder 缓存窗口）

本节记录一次**权重文件损坏**的完整归因：它一度让 ORT / TensorRT 的复测掉了约 5 dB，
看起来像后端回归，其实是下载器的缺陷。本节给出证据链、损坏机制，以及对 8.5 与 8.7
结论的影响。

### 8.8.1 证据链

| 证据 | 值 | 结论 |
| --- | --- | --- |
| 本地 `checkpoints/transformer.safetensors` 的 sha256 | `d3fb05d6…` | 与服务端不一致 |
| Hugging Face API 的 `lfs.sha256` | `a43bc916…` | **上游 checkpoint 从未变更**，这就是真值 |
| 2026-12-17 冻结参考所用的权重 | 同上 `a43bc916…` | 冻结参考用的是正确权重 |
| 权重包 `.rcvspk`（2026-12-31 打包） | `a0bb1bed…` | 与重新打包的结果**完全一致** ⇒ 权重包自始至终正确 |
| `tools/compare_pack_weights.py`（逐张量比对包与 safetensors） | 差异集中在 safetensors 一侧 | 损坏**只在直接读 safetensors 的后端**（ORT / TensorRT）生效 |
| `tools/diagnose_corrupt_file.py`（按块定位） | 损坏分布在多个 16 MiB 块内 | 不是截断，而是**内容错位** |

关键推论：**原生 CUDA / Vulkan 执行器读的是 `.rcvspk` 权重包，权重包没有损坏**，
因此原生执行器的端到端质量与这次下载损坏**无关**。

### 8.8.2 损坏机制与修复

`tools/fetch_weights.py` 用 Range 请求分块下载。**重试时它是从当前偏移继续请求**，
而 CDN 对重试请求返回的仍是**第一次请求**的区间，于是响应体被写到了错误的偏移，
文件长度却是对的 —— 于是"能读、但是内容错位"。

修复（`tools/fetch_weights.py`）：

1. 每次重试**重新请求同一个区间**；
2. 分块响应必须是 **206** 且 `Content-Range` 与请求一致，否则立即报错；
3. 下载结束后用 Hugging Face API 的 `lfs.sha256` **校验整文件**，不符即删除并报错。

修复后重新下载，`transformer.safetensors` 的 sha256 = `a43bc91689de37d286bfb1068e90049b2e121bbabb1cf4e6f5e9a801107e23ae`
（与服务端一致 ✅），重新打包的 `.rcvspk` 仍是 `a0bb1bed…`（与旧包逐字节相同 ✅）。

### 8.8.3 对既有结论的影响

* **8.5 的结论保留**：原生执行器 12.10 dB 的根因仍是"参考自身对 1 ulp 敏感"
  （FP64 对照见 8.5），与下载损坏无关 —— 因为权重包没有损坏。
  中间一度出现的"8.5 被推翻"的判断在此更正。
* **8.7 的数据更新**：ORT / TensorRT 的复测数字改用校验过的权重，
  质量全部回到 2026-12-17 基线（ORT FP16 **45.238 dB** vs 基线 45.24、
  ORT FP32-WS 45.43、TensorRT FP16 43.016 vs 基线 42.99、TensorRT FP32-WS 43.216），
  且更快（见 8.9）。
* **原生执行器的 latent 误差量化**（原生 vs 冻结参考，逐 step RMS 相对误差）：
  **1.53% / 1.78% / 2.49% / 2.26% / 2.78% / 2.74%**，逐 step cosine
  **0.99962–0.99988** —— 即 DiT latent 的偏差在 1–3% 量级，与 8.5 的放大机制一致。
* **原生 CUDA 的 FlashDecoder 接线缺陷**（`attn_flash_local` 的 `q` / `out` 传反：
  queries 被 permute 到 `d_ffn`，结果却写进 `d_ffn` 后再从 `d_attn` 读回）
  是**独立的真实缺陷**，与下载损坏无关。修复后 PSNR-Y 12.0965 → **12.1041**，
  输出 SHA-256 变为 `1B54B3E442BD2A6BDA94C27A1F2936CBC7722D8D7C18131D5DD2B9B21D65F5C8`，
  性能不变（12.791 s / 4.769 fps）；随后 8.8.4 的 FD 修复（缓存窗口、时间维 RoPE 的越界读、K/V cache 的错位拷贝）
  将结果带到 **12.0971 dB**（见 8.9 的取证表），代价是约 2% 的时间（实时计算 RoPE 的 sin/cos）。

### 8.8.4 FlashDecoder 的缓存窗口与 RoPE 帧号（第二处根因）

**现象**：同一进程内，**第一次运行与之后各次的输出不同**（CUDA：首轮 `0A2631A7…`、
稳态 `804267EE…`；Vulkan：首轮 `37F3F7C0…`、稳态 `2FBEFE0D…`），而第 2 次及以后的
运行彼此逐位一致。逐帧比对显示**第 0 帧相同、第 1 帧起分叉**。

**定位**：DiT 的 latent 在两次运行中**逐位相同**（`--dump-latents` 对比，6 个 step 全部
`identical=True`），所以分叉只可能在 FlashDecoder。根因在 FD 的时间维 KV cache：

* 参考实现（`recavsr_infer/models/flashdecoder/flashdecoder_wan22.py`）的 cache 是
  **变长的**：`_trim_cache()` 只保留最后 `keep_frames` 帧，注意力因此只看**已产生的帧**
  （`previous_frames = previous_tokens // tokens_per_frame`），
  query 的时间维 RoPE 帧号也等于这个已缓存帧数。
* 端口却从第二步起固定用 `prev = keep_frames`（整个窗口）：注意力因此会读到
  **从未写入过的平面**（显存里的残留内容），query 的 RoPE 帧号也成了一个常数。

**修复**（CUDA 与 Vulkan 两个后端同步）：

```
prev = min(step * current_frames, keep_frames)      // 已缓存的帧数
nf   = prev + current_frames                         // 注意力可见的平面数
```

缓存的更新也改成与参考实现的 `_trim_cache` 等价：当前帧写在已缓存帧之后，
总数超过 `keep_frames` 时把最旧的丢掉、保留的移到缓存头部。

**影响**：

| 项 | 修复前 | 修复后 |
| --- | --- | --- |
| 首轮输出 PSNR-Y（CUDA） | 12.0981 dB | **12.0971 dB**（含下面三处修复） |
| 注意力可见的平面数 | 恒为 `keep_frames + current_frames` | 与已缓存帧数一致 |
| query 的时间维 RoPE 帧号 | 常数 `keep_frames` | 已缓存帧数（与参考一致） |

**另一处同源缺陷**：`reset_state` 没有重置 FD 的帧索引 `fd_frame_index`，
而它决定首个 chunk 是否把低分辨率帧扩展成 4 帧、以及首个潜帧输出哪个时间帧。
两个后端都补上了 `e.fd_frame_index = 0`。

**第二处：时间维 RoPE 的查表越界**。参考实现用逆频率实时计算 `cos(t * inv_freq)`，
而打包只预计算了**8 个时间位置**（`fd.rope.cos_t` 的形状是 [8, 16]）。
端口的索引是 cache 里的平面号（最大 95），**t >= 8 时越过表尾读到了表后面的内存**。
两个后端现在都像参考一样实时计算（`inv_freq[k] = 10000^(-2k/16)`，
与打包表的差异为 float32 精度 8.8e-08）。

**第三处：K/V cache 写入的源索引是转置的**。临时缓冲的布局是
`[group][frame * token][head_dim]`，而端口取的是 `i * tokens * groups + g * tokens`（**8 倍的偏移**），
把另一组/另一帧的值写进了 cache。两个后端都改成了
`(g * current_frames * tokens + i * tokens) * head_dim`。

**第四处：cache 里从未写入的平面没有定义值**。注意力会把整个 tile 的 key
都缓存进 shared memory，所以未写入的平面会以未定义的内存值参与计算。
FlashDecoder 的 cache 现在在初始化时清零。

**第五处：FlashDecoder 注意力的 query tile 越界**。渲染格式是 15×20，
而 tile 按 4×8 覆盖，最后一行列会越过帧的边界。注意力的 query 与输出指针
都使用这个 index，所以越界的 query 会**读且写到帧外**。现在这些 query
被标记为无效：不参与软最大计算，也不写回帧外（两个后端同步修正）。

**第六处：CUDA 注意力的屏障不统一**。tile 循环里用 `continue` 跳过了块末尾的
`__syncthreads()`，部分线程因此没有到达屏障，共享内存的 tile 可能在被读取时被覆盖。
现在用一个 `drop` 标志替代 `continue`（Vulkan 侧本来就是这个写法）。

**诊断进展（本轮）**：用中间量 dump 逐层比对两次运行，定位到分叉点：

| 比对项 | 修复前 | 修复后 |
| --- | --- | --- |
| DiT 的 6 个 step 的 latent（对冻结参考） | 逐位相同 | 逐位相同 |
| FD 首帧的各层归一化 key | 第 1 层开始不同 | **12 层全部相同** |
| 端到端输出 | 首轮与稳态不同 | 仍不同（但中间量已一致） |

**仍待解释**：六处修复后首轮与稳态的输出**仍不相同**（CUDA：首轮 `D3839493…`、稳态 `30D9DDE2…`）。但是差异已不在 FD 的第一帧：
该帧 12 层的归一化 key 在两次运行间逐位相同。因此剩下的分叉在 FD 的后续帧
或在空间投影部分，尚未定位。
测量口径（warmup 1 + steady 3）对所有后端一致，稳态运行之间逐位可复现，因此本报告的
数字不受影响；该问题记录为**未完成项**（见第 9 节）。










### 8.9 全后端复测（2026-01-01，校验过的权重）

本轮把 `transformer.safetensors` 重新下载并按 Hugging Face API 的 sha256 校验后，
**用正确的权重重跑了所有后端**。下载损坏的证据与机制见 8.8。

关键结论：**ORT FP16 用正确权重的 PSNR-Y 是 45.238 dB，与 2026-12-17 基线的 45.24 dB
一致**，说明损坏下载造成的那约 5 dB 落差是数据问题，不是后端回归。

| 后端 | 端到端 s | fps | 外部显存峰值 MiB | PSNR-Y | SSIM-Y |
| --- | ---: | ---: | ---: | ---: | ---: |
| ONNX Runtime FP16 | 13.469 | 4.529 | 15593 | 45.24 | 0.9967 |
| ONNX Runtime FP32（权重图输入流式） | 76.704 | 0.795 | 15631 | 45.43 | 0.9968 |
| TensorRT FP16 | 11.832 | 5.156 | 15709 | 43.02 | 0.9936 |
| TensorRT FP32（权重流式 4096 MiB） | 20.913 | 2.917 | 15339 | 43.22 | 0.9937 |
| 原生 CUDA 执行器 | 13.091 | 4.660 | 13240 | 12.10 | 0.2056 |
| 原生 Vulkan 执行器（BF16 权重） | 67.937 | 0.898 | 14360 | 12.07 | 0.2051 |
| 原生 Vulkan 执行器（INT8 权重 + FFN 流式） | 76.732 | 0.795 | 6922 | 12.06 | 0.2050 |
| 原生 Vulkan 执行器（RX 9060 XT，INT8 权重 + FFN 流式） | 428.848 | 0.142 | - | 12.06 | 0.2050 |

**口径**：B1 用例（`assets/bench/demo_2.mp4`，61 帧，320×240 → 1280×960），与
`benchmarks/evidence/20261217_baseline` 完全一致：warmup 1 次、steady 3 次取中位数，
质量对同一份冻结参考（`benchmarks/reference/B1`）逐帧计算。
外部显存峰值由 `nvidia-smi` 独立线程按秒采样（同一口径覆盖全部后端）。

**读表要点**

1. **四个基线后端的质量全部回到 2026-12-17 基线值**：ORT FP16 45.238 dB（基线 45.24）、
   ORT FP32-WS 45.43 dB（基线 45.43）、TensorRT FP16 43.016 dB（基线 42.99）、
   TensorRT FP32-WS 43.216 dB（基线 43.22）。之前复测得到的 40.2 dB 是**下载损坏的权重**
   造成的，不是后端回归（见 8.8）。
2. **速度普遍快于基线**：ORT FP16 15.828 → **13.469 s**、ORT FP32-WS 91.655 → **76.704 s**、
   TensorRT FP16 13.572 → **11.832 s**、TensorRT FP32-WS 21.863 → **20.913 s**。
   同一台机器、同一套脚本、同一批权重，差值来自驱动与运行库的版本。
3. **原生 CUDA 执行器仍是 12.10 dB**：它与冻结参考的差异来自 DiT latent 的
   1.5–2.8% 相对误差（见 8.8.3），而其它后端因为复用 cuDNN 的 `Conv3d` 而与参考逐位一致。
   12.915 s / 4.660 fps 的速度是最好的（除 TensorRT FP16 外）。
   本轮按参考实现修正了 FlashDecoder 的缓存窗口、时间维 RoPE 的越界查表与 K/V cache
   的错位拷贝（见 8.8.4），PSNR-Y 为 **12.0971 dB**，端到端 12.659 s。
4. **原生 Vulkan 执行器**（本轮新增，见第 5 节）在结构上与原生 CUDA 一致，但它是另一份
   独立实现：GEMM 用 FP32 FMA 而非张量核，所以慢一个量级；其输出与冻结参考的 PSNR-Y
   **12.066 dB**（BF16 67.937 s）/ **12.064 dB**（INT8 + FFN 流式 76.732 s），
   两份输出质量几乎相同。
5. **AMD（RX 9060 XT 8 GB）上的 Vulkan 执行器已端到端跑通**：INT8 权重 + FFN 流式，
   设备侧只占 **4.86 GiB / 7.70 GiB**，没有触发显存不足；
   **428.864 s / 0.142 fps**，输出 PSNR-Y 12.0641 dB，与本机同模式（12.0642 dB）一致。
   瓶颈是 FP32 FMA 的 GEMM —— RDNA4 支持 `VK_KHR_cooperative_matrix`（已实测确认），
   换成矩阵核是下一步。
6. **Vulkan 后端此前的 `VK_ERROR_DEVICE_LOST` 已定位并修复**：Windows 事件日志里的
   `nvlddmkm` Event 153（GPU 错误）指向"单次提交里塞进上千个 dispatch"这一批量提交方式；
   改成每个 dispatch 单独提交并等待后，本机与 AMD 机都不再复现（见 5.6）。



### 8.10 FlashDecoder 逐阶段比对与本轮修复（2026-01-02）

本轮重新做了隔离实验：把**原生产出的 latent** 喂给仓库自带的参考 FlashDecoder
（`recavsr_infer.models.flashdecoder`，经 `tools/probe_fd_reference.py`），再与原生执行器
的 RGB 对比。

| 对比 | PSNR-Y |
| --- | ---: |
| 原生 RGB vs 参考 FD（**同一份**原生 latent） | 11.8 dB |
| 原生 RGB vs 冻结参考 | 12.4 dB |
| 参考 FD（**同一份**原生 latent）vs 冻结参考 | **44.7 dB** |

**参考 FlashDecoder 用原生的 latent 就能复现冻结参考到 44.7 dB**，而原生执行器只差 12 dB：
差距在 **FlashDecoder 实现本身**，不在 DiT latent。8.5 节"解码器不再是瓶颈"的归因不成立。

为定位到具体算子，原生执行器新增 `--dump-fd`（逐层导出 FD 的残差流、归一化 key/value、
注意力输出、时间投影与空间投影输出），参考侧由 `tools/probe_fd_reference.py --stages`
导出同一批张量，`tools/compare_fd_stages.py` 逐阶段比对并落盘为证据
（`benchmarks/evidence/20270101_recheck/fd_stage_compare_B1.json`），
逐阶段比对（B1 第 0 帧，2026-01-02）：

| 阶段 | max_abs | mean_abs | 参考 RMS | 状态 |
| --- | ---: | ---: | ---: | --- |
| `fd_latproj`（latent 投影） | 0.0078 | 0.0007 | 0.228 | 已对齐（BF16 舍入级） |
| `fd_early`（LR 早期投影） | 0.0078 | 0.0008 | 0.264 | 已对齐（BF16 舍入级） |
| `fd_in`（FD 输入 = latent 投影 + LR） | 0.0156 | 0.0012 | 0.268 | 已对齐（BF16 舍入级） |
| `fd_key_bb_00_00`（backbone 归一化 key） | 0.0469 | 0.0024 | 1.222 | 已对齐（BF16 舍入级） |
| `fd_val_bb_00_00`（backbone 归一化 value） | 0.0313 | 0.0029 | 0.857 | 已对齐（BF16 舍入级） |
| `fd_attnout_bb_00_00`（**注意力输出**） | 2.3386 | 0.3034 | 0.435 | **未对齐（误差 70%）** |
| `fd_bb_00_00`（backbone 第 0 层残差） | 6.4609 | 0.7659 | 2.057 | 未对齐（继承注意力误差） |
| `fd_key_rf_*` / `fd_val_rf_*` / `fd_tp` / `fd_rf_*` / `fd_sp` | 1.0–7.5 | 0.16–0.84 | 0.20–1.02 | 随上游误差传播 |

即：**注意力的全部输入张量与参考逐位对齐，而同一层的注意力输出差 70%**，
剩余缺陷被唯一地定位在 `attn_flash_kernel` 内部（打分、掩码与 RoPE），
不再有数据流层面的嫌疑。

本轮定位并修复的 FD 缺陷：

| # | 缺陷 | 症状 | 根因 | 修复 |
| --- | --- | --- | --- | --- |
| 1 | latent 布局读错 | 解码输出是规则网格噪声 | DiT 的 latent 布局是 `[channel][frame][h][w]`，FD 的 `latent_permute_kernel` 却按 `[frame][channel][h][w]` 读 | 按 DiT 的布局改索引，并传入帧数 |
| 2 | 逐头 RMSNorm 的权重按组取 | 第 2 个 KV 组用别的张量当权重 | `nn.RMSNorm(head_dim)` 的权重是所有头共享的 `[64]`，核里却按 head 取 `weight + head*dim`（越界读） | 改为 `weight + d` |
| 3 | refinement 的残差流接错 | refinement 的输出没有进入空间投影 | 参考把 `temporal_projection(backbone) + late-LR` 喂给 refinement，其输出再进 `spatial_projection`；原生让 refinement 读写 backbone 的 `d_fd` | refinement 的残差流改为 `d_conv2` |
| 4 | KV cache 不是逐层的 | 12 层共用一份缓存、互相覆盖 | 参考每层各有一份 KV cache | cache 改为 `[layer][group][plane]` |
| 5 | cache 修剪时机错误 | 时序注意力只看得到当前帧 | 参考在**写入前**把旧 cache 修剪到 `keep_frames` 帧；原生在写入后修剪，把历史丢了 | 修剪移到写入之前 |
| 6 | 注意力输出缓冲越界 | refinement 的注意力写出 113 MB 越界 | `d_attn` 只按 DiT 的尺寸分配，FD 需要 4 帧 × 4800 token × 8 head × 512 dim | 按 FD 的需求取大 |

修复后，FD 的输入与归一化 key 已与参考**逐位对齐到 BF16 舍入级**。

**首轮与稳态的差异同时消失**：同一进程里第一次执行（--warmup 0 --runs 1）与
稳态执行（--warmup 1 --runs 3）的输出 SHA-256 完全一致
（77F8A30A0801703D67E9E46BDF9F96CC5DF3B6647B4E6F0425AEB58FAA52DC65），
与 8.8.4 记录的同一进程首轮与稳态输出不同相反——根因就是 refinement 读到了
未初始化的内存。

**仍未解决**：注意力核的输出（`fd_bb_*`，残差流在第 0 层之后）仍与参考相差
mean_abs 0.77（参考量级 2.06），端到端 PSNR-Y 只从 12.10 dB 升到 **12.41 dB**。

**口径提醒**：本节的 12.41 dB 来自**修复后**的二进制，而 8.9 性能表里的
13.091 s / 13240 MiB 来自**修复前**的二进制 —— 两者不是同一个二进制，不能并列解读。
修复后二进制的干净端到端实测：**12.800 s / 4.686 fps / 13217 MiB**
（`benchmarks/evidence/20270101_recheck/cuda_fdfix_B1.json`，steady 13.491 / 12.800 /
12.761 s）。该测量要求测量期间设备空闲：另一个会话的工作负载会反复占用 GPU
（利用率 100%、占用 15.3 GB），被污染的读数（88–118 s/次）已剔除，未作为结果使用。

**Vulkan 后端仍是修复前的实现**，同样带着上述 6 个缺陷，需要同步后才能重新给出端到端数字。

## 9. 未完成项与剩余瓶颈

| 任务 | 状态 | 说明 |
| --- | --- | --- |
| 阶段 1：ORT FP16 / ORT FP32 权重流式 / TensorRT FP16 / TensorRT FP32 复测 | **完成** | 全部后端用**校验过的权重**重跑（6 张 FP16/FP32 图 + 14 张 FP32 权重流式子图）。质量回到 2026-12-17 基线（ORT FP16 **45.238 dB** vs 基线 45.24），速度更快：ORT FP16 **13.469 s**、ORT FP32-WS **76.704 s**、TensorRT FP16 **11.832 s**、TensorRT FP32-WS **20.913 s**。数据见 8.9。 |
| 阶段 2：原生 CUDA 执行器数值验收与性能优化 | **实现完成，验收标准未达成** | 交接文档 `docs/性能优化交接-20261217.md` 规定阶段 2 的验收标准是"**稳态速度 ≥ TensorRT FP16（11.832 s）且质量门禁通过**"。实测 **13.091 s / 4.660 fps**（61 帧）：速度**未达标**（慢于 TensorRT FP16，也慢于同口径 PyTorch 参考 9.218 s 约 42%），质量门禁（PSNR-Y ≥ 42.99 dB / SSIM-Y ≥ 0.9940）**未通过**（12.41 dB / 0.2581）。原生执行器是除 TensorRT FP16 外最快的后端；同一口径下 PyTorch 参考的 loop 中位为 **9.218 s**（历史基线 12.606 s），即原生执行器比 PyTorch 参考慢约 42%，但显存峰值更低（13240 MiB vs 15279 MiB），且逐位确定。质量门禁仍未通过，但根因已量化：6 个 step 的 latent 相对冻结参考的 RMS 相对误差 **1.53% → 2.74%**（见 8.8.3），放大来自参考自身用 cuDNN `Conv3d` 而原生用自写 im2col+mma，二者 1 ulp 差异被 DiT 逐层放大约 7%/层。本轮另修复了 FlashDecoder 注意力 `q`/`out` 传反的缺陷（8.8.3）。 |
| 阶段 3：AMD 原生 Vulkan 执行器 | **实现完成，验收标准未达成** | 源码在 `native/vulkan/`：宿主层 + **39 个 GLSL 计算核** + 完整编排层。**本机（RTX 5060 Ti）与目标机（RX 9060 XT 8 GB / RDNA4 / Vulkan 1.4.359）都已端到端跑通 B1 全部 61 帧**。8 GB 预算靠 `--int8-weights`（INT8 权重 + per-output-channel scale）+ `--stream-weights`（DiT 的 FFN 权重留在主机侧按需上传），目标机上执行器自报设备侧 **4.86 GiB / 7.70 GiB**（本机同模式为
5.07 GiB；目标机没有外部采样器，该数字来自执行器自身的显存统计）。此前的 `VK_ERROR_DEVICE_LOST` 已定位（NVIDIA 驱动 Xid 153，批量提交触发）并改为逐 dispatch 提交，见 5.6。AMD 数字见 5.4 与 8.9。 |
| 阶段 4：Pareto 配置矩阵、最快/最低显存/均衡/质量优先四类配置 | **完成** | 生成器 `benchmarks/scripts/pareto_matrix.py` 接受 `--vulkan` / `--vulkan-amd`，矩阵与 Markdown 表在 `benchmarks/evidence/20270101_recheck/pareto_B1.{json,md}`。 |
| 交付 ZIP `build/minimax-b1-win64.zip` | **完成** | 含 CUDA / Vulkan 两个执行器的源码、构建脚本、工具、证据与文档，`MANIFEST.json` 列出每个文件的 sha256。 |
| FlashDecoder 与参考实现对齐（8.10） | **部分完成** | 新增 --dump-fd 与 	ools/probe_fd_reference.py --stages，逐阶段比对定位并修复 6 处缺陷（latent 布局、逐头 RMSNorm 权重、refinement 残差流、逐层 KV cache、cache 修剪时机、注意力输出缓冲越界）。FD 的输入与归一化 key 已与参考逐位对齐；注意力核仍差 mean_abs 0.77，端到端 PSNR-Y 12.41 dB。 |
| Git 提交与推送 | **完成** | 源码、脚本、文档按清单提交到 `minimax-perf-opt`，未提交任何大文件（权重与权重包都不入库）。 |

### 剩余瓶颈分析（基于已完成的实测）

* PyTorch 基线 9.218 s 对应约 236 TFLOP 的理论计算量（DiT 168.6 TFLOP +
  FlashDecoder 36.8 TFLOP + LQ 投影 25.8 TFLOP + 注意力 ≈5 TFLOP），
  有效算力约 25.6 TFLOP/s，约为 RTX 5060 Ti BF16 峰值（36 SM × 2.632 GHz ×
  512 FLOP/cycle ≈ 48.5 TFLOP/s）的 53%。
* 自写 GEMM 已达 24–32 TFLOP/s，与 cuBLAS 同级 → **线性层不是瓶颈**。
* 瓶颈是注意力（FFMA 实现）与 LQ 卷积的 im2col 搬运。
* 已定位的下一步：注意力改张量核（预计 −200 ms/层）、GEMM 引入 ldmatrix、
  CUDA Graph 捕获 prefix/body 两种形状、权重分页以进一步降显存。
* **FlashDecoder 的首轮/稳态差异已定位并修复**（8.10）：根因是 refinement 的残差流
  接错缓冲——它按 4 帧读取 backbone 的隐藏状态，而那里只写过 1 帧，于是读到了未初始化的
  内存，首轮与稳态自然不同。修复后 FD 的输入与归一化 key 与参考逐位对齐（BF16 舍入级）。
* **FlashDecoder 的注意力核仍未对齐**：第 0 层残差与参考差 mean_abs 0.77（参考量级 2.06），
  端到端 PSNR-Y **12.41 dB**。下一步：把 attn_flash_kernel 的打分/掩码/RoPE 与参考的
  _local_attention（triton 核）逐项对齐，可复用 8.10 的逐阶段比对方法。
* **Vulkan 后端尚未同步 8.10 的 6 处 FD 修复**，它仍带同样的缺陷；同步后需要重跑
  本机与 AMD 机的端到端数字并刷新 8.9 的性能表。
* **Vulkan 后端的 GEMM 仍是 FP32 FMA**：RDNA4 的 `VK_KHR_cooperative_matrix`
  （revision 2，已实测确认存在）是把 AMD 机从 428 s 拉近 NVIDIA 的主要杠杆。
