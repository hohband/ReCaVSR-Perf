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

完整原始版本日志保留在独立实验目录，Git 只收小型摘要和最终证据。

## 7. 最终 CUDA 实测与 Pareto 前沿

| 配置 | 稳态中位 | 外部显存峰值 | 分配器 | 主机内存 | PSNR-Y / SSIM-Y | 确定性 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| A 最快（resident + prerope） | **20.2108 s**（19.5795–20.5231） | 13,352 MiB | 13,681,434,160 B | 417 MiB | 44.0677 / 0.995385 | 两进程 6 轮同哈希 |
| B 最低显存（pinned stream） | **24.3055 s**（23.6296–24.3252） | **5,346 MiB** | **5,282,633,264 B** | 9,391 MiB（含 9.41 GB pinned 权重） | 44.0677 / 0.995385 | 3 轮同哈希 |
| C 推荐均衡/质量优先（no-prerope） | **20.5007 s**（20.0937–20.5200） | 13,352 MiB | 13,681,434,160 B | 417 MiB | **45.8213 / 0.996759** | 3 轮同哈希 |

- 最快配置 RGB SHA-256：`524072ebfb230e05beb10c571116388110585cc35f0ff00b698ed13fdc0e541f`。
- 均衡配置 RGB SHA-256：`32b9ad6c84d0cf29942d05e9e4c7330a88f9dae6f8b7dd11baf58b537f35ae4c`。
- 最快配置相对本次 TensorRT FP16（13.8681 s）吞吐比 **0.686×**，相对 PyTorch（12.6137 s）为 **0.624×**。**未达到超过 TensorRT FP16 的目标，不能宣称速度达标。**
- 低显存每轮流式权重 H2D 为 52,130,488,320 B；页锁定主机权重为 9,409,207,552 B。它降低的是设备显存，不是消除权重存储。
- 逐帧均值/最小值/最差帧与全部 61 帧数据见 `cuda_fast_quality.json`、`cuda_lowmem_quality.json`、`cuda_balanced_quality.json`。三者的最差 PSNR-Y 均在第 14 帧；均衡配置最低 PSNR-Y 37.6304、最低 SSIM-Y 0.985696（第 26 帧），RGB-PSNR 均值 45.3709、最低 37.4477（第 14 帧）。
- 在仅含 `C:\\Windows\\system32;C:\\Windows` 的 PATH 下完整推理通过，输出与最快配置同哈希；dumpbin 仅 `KERNEL32.dll`。
- 最终 MP4：`E:\\ReCaVSR_kimi_01\\final_cuda_B1.mp4`，61 帧、25 fps、libx264 CRF18/medium，编码 4.063 s。

这些配置构成当前有限实测前沿：A 速度最优，B 设备显存独立最优，C 以约 0.29 s 的代价换取更高质量。没有将其他未验证版本列入前沿。

## 8. Vulkan 状态与实现约束

已完成真实 AMD 探测、权重包部署和两类 BF16 cooperative-matrix GEMM 自检：

- 16×16×16 基础 GEMM：最大误差 `1.19e-7`。
- 64×128/K=64、8 wave64、约 27 KiB LDS 的生产 tile：最大误差 `2.38e-7`。
- 大 GEMM 使用 FP32 scratch 输出，随后独立 BF16 epilogue，避免超过 32 KiB LDS。
- 计划采用前段/FlashDecoder 常驻 + 最大 DiT 单层工作区，避免 9.41 GB 权重要求常驻 8 GB 显存。

这些是**算子正确性证据，不是完整 B1 成绩**。完整 Vulkan 主机图、逐层数值验收和正式性能数据在对应证据文件存在之前不得宣称完成。

## 9. 复现

```powershell
# CUDA 构建
powershell -ExecutionPolicy Bypass -File native\cuda\build_release.ps1

# 离线包（只读原始 checkpoints）
python native\common\pack_weights.py --weights-only --model-dir <CHECKPOINTS> --output-dir <NEW_PACK_DIR>
python native\common\pack_weights.py --fixed-only  --model-dir <CHECKPOINTS> --output-dir <NEW_PACK_DIR>
python native\common\pack_weights.py --input-only  --model-dir <CHECKPOINTS> --output-dir <NEW_PACK_DIR>

# 最快：BF16 权重常驻
build\native-cuda\recavsr_cuda.exe --pack <PACK> --output <NEW.rgb> --warmups 2 --runs 3 --report <NEW.json>

# 低显存：逐层流式权重
build\native-cuda\recavsr_cuda.exe --pack <PACK> --output <NEW.rgb> --warmups 2 --runs 3 --stream-weights --report <NEW.json>

# 原始指标和确定性
python native\common\score_output.py <RUN1.rgb> <RUN2.rgb> <RUN3.rgb> --gate --json-out <NEW.json>
```

### Vulkan 工具自检

```powershell
powershell -ExecutionPolicy Bypass -File native\vulkan\build_probe.ps1
powershell -ExecutionPolicy Bypass -File native\vulkan\build_selftest.ps1
# 将 exe 与 gemm_selftest.spv 部署到 AMD 后：
recavsr_vulkan_gemm_selftest.exe gemm_selftest.spv
```

## 10. 限制

- 当前原生计划固定 B1 几何和 released checkpoint；B0/B2/B3 需要相应静态计划，不支持任意动态分辨率。
- B1 总 latent 数小于 22，DiT 预旋转缓存使用该固定时间原点；更长视频需恢复滚动原点时的重旋转路径。
- 不把微基准当作端到端成绩，不把 NVIDIA Vulkan 结果当作 AMD 结果，不把未实现的配置列为 Pareto 入选项。
- 优化结果是有限实测前沿，不是数学意义的全局最优。
