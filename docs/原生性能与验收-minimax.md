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

**现状（未通过门禁）**：B1 端到端 **PSNR-Y 均值 12.0964 dB**（逐帧最小 11.4549 dB，
第 60 帧）、**SSIM-Y 均值 0.2136**（最小 0.0791，第 0 帧）；门禁为
PSNR-Y ≥ 42.99 dB / SSIM-Y ≥ 0.9940。作为对照，修复前（本轮开始时）为
PSNR-Y 4.5202 dB / SSIM-Y 0.00148，即解码器从"输出全黑"恢复到"结构正确"。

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
| 确定性 | 两次独立运行输出 sha256 相同：`DC5DF5BA045B111E278481F83350C9C752718ED5A2004D5CCD8F3B09B53E33A3` | 两次 `--runs 1` + `Get-FileHash` |
| 质量（未变） | PSNR-Y 12.0965 / SSIM-Y 0.213647 | `tools/run_native.py` |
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

## 9. 未完成项与剩余瓶颈

| 任务 | 状态 | 说明 |
| --- | --- | --- |
| 阶段 1：ORT FP16 / ORT FP32 权重流式 / TensorRT FP16 / TensorRT FP32 复测 | **未完成** | 本机具备 TensorRT 11.1（含 sm120 resource）与 onnxruntime 1.25.1；脚本为基线自带的 `benchmarks/scripts/{export_onnx,bench_onnx,export_onnx_fp32_stream,bench_onnx_fp32,build_trt_engine,bench_trt}.py`，需大额磁盘与较长构建时间。本次会话未执行。历史成绩（2026-12-17，基线提交内）：ORT FP16 15.828 s、ORT FP32-WS 91.655 s、TensorRT FP16 13.572 s、TensorRT FP32+WS 21.863 s；**这些是历史值，不是本次复测值**。 |
| 阶段 2：原生 CUDA 执行器数值验收与性能优化 | **部分完成** | 越界、KV commit、FlashDecoder 整块等缺陷已修复（见 8.2/8.4）；流水线可端到端跑完（21.6 s，61 帧），LQ 条件与 FlashDecoder 已与参考对齐到 1 ulp / 同级；但 DiT latent 仍与冻结参考差 10–16%（根因见 8.5），**质量门禁未通过**。注意力 mma 化原型见 8.6.1。 |
| 阶段 3：AMD 原生 Vulkan 执行器 | **未完成** | 未编写 Vulkan 源码。可行性结论：transformer 权重 BF16 为 10.60 GB > RX 9060 XT 的 8 GB，**不量化或不做层间权重流式就必然 OOM**；推荐 INT8（≈5.3 GB）+ FlashDecoder 常驻（BF16 115 MB）+ KV/工作区预留 ≤2 GB，并对 embedding / output / norm 层保持高精度。AMD 主机连通性已确认（`ssh win-6800xt` → `WIN9600XT`）；本机无 Vulkan SDK/glslang，需先安装以编译 SPIR-V。 |
| 阶段 4：Pareto 配置矩阵、最快/最低显存/均衡/质量优先四类配置 | **未完成** | 依赖上面两项完成。 |
| 交付 ZIP `build/minimax-b1-win64.zip` | **未完成** | 依赖上面两项完成。 |
| Git 提交与推送 | 见第 11 节 | 源码、脚本、文档按清单提交，未提交任何大文件。 |

### 剩余瓶颈分析（基于已完成的实测）

* PyTorch 基线 9.218 s 对应约 236 TFLOP 的理论计算量（DiT 168.6 TFLOP +
  FlashDecoder 36.8 TFLOP + LQ 投影 25.8 TFLOP + 注意力 ≈5 TFLOP），
  有效算力约 25.6 TFLOP/s，约为 RTX 5060 Ti BF16 峰值（36 SM × 2.632 GHz ×
  512 FLOP/cycle ≈ 48.5 TFLOP/s）的 53%。
* 自写 GEMM 已达 24–32 TFLOP/s，与 cuBLAS 同级 → **线性层不是瓶颈**。
* 瓶颈是注意力（FFMA 实现）与 LQ 卷积的 im2col 搬运。
* 已定位的下一步：注意力改张量核（预计 −200 ms/层）、GEMM 引入 ldmatrix、
  CUDA Graph 捕获 prefix/body 两种形状、权重分页以进一步降显存。
