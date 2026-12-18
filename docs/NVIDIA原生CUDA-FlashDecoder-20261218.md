# NVIDIA 原生 CUDA FlashDecoder 优化（2026-12-18）

范围：只优化 native CUDA B1 执行器中的 FlashDecoder 阶段（12 backbone + 2
temporal refinement 块、LR stem/early/late、temporal/spatial projection、KV cache、
workspace、weights），DiT（INT8 W8A8-G128）与旧 BF16 参考路径保持不变或兼容。
本地显卡 RTX 5060 Ti 16 GB（sm_120，CUDA 12.8 nvcc，静态 cudart `/MT`）。
**本机没有真实 8 GB 显卡**，8 GB 可用显存验证使用占位块模拟（见第 5 节）。

## 1. 结论与前后对比

默认配置（`--quant-mode int8`，`--memory-budget-mib` 默认 4096 MiB）：

| 指标 | 优化前（20261218 原生 CUDA 量化基线） | 优化后（本次） | 变化 |
| --- | ---: | ---: | ---: |
| 稳态总 wall 中位（2 warmup + 5 run） | 5.53794 s | **5.23969 s** | -0.298 s（-5.39%） |
| FPS（61 帧） | 11.0149 | **11.6419** | +0.627（+5.69%） |
| **FlashDecoder 阶段中位** | 779.492 ms | **651.512 ms** | **-127.98 ms（-16.42%）** |
| DiT 阶段中位 | 4758.38 ms | 4588.13 ms | -170.25 ms（见说明） |
| `flash_weights` | 109.095 MiB | **68.407 MiB** | **-40.688 MiB（-37.3%）** |
| `flash_kv_caches` | 93.750 MiB | 93.750 MiB | 0（ring/no-copy，BF16 保留） |
| `flash_workspace` | 220.312 MiB | **84.668 MiB** | **-135.644 MiB（-61.6%）** |
| **FlashDecoder 显存合计** | 423.157 MiB | **246.825 MiB** | **-176.332 MiB（-41.67%）** |
| 显式 GPU 分配峰值 | 3983.78 MiB（3.890 GiB） | 3968.44 MiB（3.875 GiB） | -15.34 MiB |
| 外部采样峰值 / 最小自由 | 5330.6 / 10980 MiB | 5314.6 / 10996 MiB | -16.0 / +16.0 MiB |
| 输出帧 SHA-256 | `b75cc651…a961` | `e723f63c…4c2c` | 量化路线变更（见第 4 节） |
| 输出 FNV-1a 64（5/5 逐字节一致） | `b6881e51f024e06a` | `34e001b8ad87d8c0` | 确定性 |

说明：默认预算仍是 4096 MiB。FlashDecoder 释放的 176.3 MiB 使
`dit_prepare_layer_storage` 在同一预算下多驻留 1 层 DiT（resident 6→7，streamed
24→23，+160.99 MiB），因此显式峰值只降 15.3 MiB，但 DiT 少流式 1 层、整体更快；
FlashDecoder 分类显存本身下降 41.67%。若要极低总显存，可用第 2 节的最低显存配置，
显式峰值 3017.84 → **2841.51 MiB**（-176.33 MiB）。

### 质量（完整 B1 61 帧 vs 冻结 PyTorch 参考 `benchmarks/reference/B1/frames.npy`）

| 指标 | 当前基线（DiT INT8 + 旧 BF16 decoder） | 本次默认 | 门禁 |
| --- | ---: | ---: | --- |
| PSNR-Y 均值 / 最小（最差帧 14） | 44.1528 / 37.5966 dB（最差帧 14） | **43.7734 / 37.4639 dB** | ≥42.99 ✅ |
| SSIM-Y 均值 / 最小 | 0.9957279 / 0.9858089 | **0.9952932 / 0.9852125** | ≥0.994 ✅ |
| PSNR-RGB 均值 | 43.8229 dB | **43.4554 dB** | — |
| mean_abs / max_abs | 0.9643 / 51.84 | **1.0144 / 131.0**（帧均值 52.98） | — |

通过质量门禁（PSNR-Y 余量 +0.783 dB，SSIM 余量 +0.00129），相对旧量化基线低
0.379 dB / 0.00043 SSIM。所有 Pareto 配置输出帧 SHA-256 完全一致：
`e723f63c683ce839f827d416771e1ed78b99aed0937f33c370af4885f5084c2c`。

### 旧模式兼容性

`--quant-mode bf16 --no-low-memory` 仍走未改动的 `flash.cuh`/旧 BF16 路径，输出
SHA-256 = `ca43f193d3831df54972062dcd360e86164dcbf1cb5aa842fa318685e6c0e94a`
（与旧基线逐字节一致；FNV `165ab05548edfb35`），`flash_weights 109.095 /
flash_kv_caches 93.75 / flash_workspace 220.312 MiB`，峰值 12719.1 MiB。
`--quant-mode int8` 下的 `--no-low-memory`、`--memory-budget-mib`、
`--simulate-free-mib`、`--profile` 全部可用。

## 2. Pareto 配置

| 配置 | 模式 / 参数 | resident/streamed | 稳态 wall | Decoder | 显式峰值 | 外部峰值 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 最快（旧 5.5249 s / 7525.57 MiB，dec 781.07 ms） | `--no-low-memory` | 30 / 0 | **5.2005 s** | 651.5 ms | **7349.23 MiB（7.18 GiB）** | 8716.6 MiB |
| **默认均衡**（旧 5.5379 s / 3983.78 MiB，dec 779.49 ms） | 默认预算 4096 | 7 / 23 | **5.2397 s** | **651.5 ms** | **3968.44 MiB（3.875 GiB）** | 5314.6 MiB |
| **最低显存**（旧 5.6068 s / 3017.84 MiB，dec 779.18 ms） | `--memory-budget-mib 2900` | 0 / 30 | **5.3361 s** | 652.5 ms | **2841.51 MiB（2.775 GiB）** | 4180.6 MiB |
| 模拟 5000 MiB 自由（默认配置） | `--simulate-free-mib 5000` | 7 / 23 | 5.2568 s | 651.3 ms | 3968.44 MiB | 15492.6 MiB |
| 模拟 4000 MiB 自由（minmem 2900） | `--simulate-free-mib 4000 --memory-budget-mib 2900` | 0 / 30 | 5.3546 s | 653.5 ms | 2841.51 MiB | 15358.6 MiB |

三种无模拟配置与两个模拟配置输出帧 SHA-256 全相同（`e723f63c…4c2c`），
5/5 稳态 FNV 也一致（`34e001b8ad87d8c0`）。默认配置相对旧基线：
FlashDecoder 分类 -176.3 MiB、decoder -128.0 ms；最低显存配置总峰值 -176.3 MiB、
decoder -126.7 ms，仅比旧默认慢 5.336 vs 5.538 s（-0.202 s 总时间）。

## 3. 实现要点（`benchmarks/native_cuda/`）

新增 `flash_i8.cuh`（旧 `flash.cuh` 原样保留）与 `quant_gemm.cuh` epilogue 扩展：

1. **选择性量化（默认 mask=47）**：
   - 两段 attention 的 QKV+O 投影、temporal/spatial1/spatial2 投影保持 BF16
     （质量敏感；实测将这些线性层量化会把 PSNR-Y 从 43.8 拉到 42.9 以下）。
   - 所有 14 层的 FFN `gate/up/down` 采用 W8A8-G128 INT8：权重按 `[N][K]` int8 +
     per-row per-128-K FP32 scale 主机端量化；激活由融合 RMSNorm+量化核按
     128-K 分组量化；权重和 bias 合计 68.4 MiB（原 109.1 MiB）。
   - Q/K/V 三个权重拼成一个 `[768][512]` GEMM 输出 `[rows][768]`（Q 0..511，
     K 512..639，V 640..767），三路独立缩放仍保留，显著减少 launch 和输入读取。
   - prelude 的 latent/lr_stem/lr_early/lr_late 小投影保持 BF16（K=48/192/768、
     N=48，量化收益小且质量敏感）。
2. **融合内核与 epilogue**（`quant_gemm.cuh` 新增 `EPI_SWIGLU`/`EPI_SILU`/pair 打包）：
   - `flash_rmsnorm_quant512_kernel` 将 512 维 RMSNorm（FP32 weight）+ BF16 舍入
     + per-128-group INT8 量化融合；去掉独立 BF16 norm 缓冲和量化 kernel。
   - `int8_gemm_v2_kernel` epilogue 支持无 bias/residual 融合/SwiGLU 融合/SiLU 融合；
     输出按相邻列打包成 32-bit BF16 pair 存储/读取，SwiGLU/SiLU 使用 `__expf`
     （与旧 BF16 路径输出逐字节一致的验证见第 4 节）。`up` GEMM 直接原地写回
     gate 缓冲，去掉 `swiglu_kernel`、`ffn_up`/`ffn_gate` 双缓冲；O/down GEMM
     融合残差更新，去掉 `add_bf16_kernel`/`residual_gate_kernel`。
   - spatial1 使用融合 SiLU epilogue；spatial2、pixel_shuffle 按输出帧（4800
     token）分块，去掉 `spatial_projection` 全量中间缓冲。
3. **KV cache ring 与注意力优化**：
   - cache 不再做每步 D2D 搬移：新帧按 `write_base=(frame_index%2)` 或
     `(4*frame_index)%8` 写入，K/V 读取按 `ring_base=(-prev+write_base) mod
     frames_max` 取槽，省去每层每步的 `cudaMemcpyAsync` 链。
   - 每层每步先由 `flash_rope_precompute_kernel` 一次性生成全部 nf 帧的 3D
     RoPE 旋转 K 到 `k_rot`（refine 最大 9.375 MiB，backbone 2.34 MiB），
     避免每个 CTA/每个 key tile 重复计算 `flash_rope_cs`+`rot_pair`（原
     refine 每层每 CTA 计算 8 帧×~729 keys×64 维）。
   - `flash_attn_i8_kernel` 使用预旋转 K、ring V、lazy softmax（当本 tile 未
     提高 running max 时跳过 `corr=1` 的 acc/rsum 乘法）；backbone 保持
     4 qhead 共享 KV，refine 4 qframe 共享 KV（128 线程/4 warp，保持 4 chunk
     全局加载 ILP）。K/V 共享内存转置 swizzle 沿用旧实现。
   - 输出按单帧 `pixel_shuffle_frame_u8_kernel` 写入复用 staging 并立即
     异步 D2H（3.516 MiB 缓冲别名到已死亡的 `sp_mid` 槽）。
4. **Workspace 84.67 MiB 单 arena 别名**（原 220.31 MiB）：
   - 精确按生命周期划分 5 个槽（S0 28.125、S1 18.75、S2 18.75、S3 9.668、
     S4 9.375 MiB）：refine QKV/attention/FFN chunk、backbone 各阶段、prelude
     early/late、k_rot、u8 staging 均复用已死亡区域；refine FFN 按 4800 行
     chunk（4 chunks），gate/SwiGLU 中间量从 75/37.5 MiB 降到 18.75/9.375 MiB。
   - `flash_weights`（68.407）与 workspace（84.668）均在 `CAT_FLASH_*`
     正确计入 `g_gpu_peak`；缓存仍 93.75 MiB。

## 4. 失败/否决的尝试与发现（如实记录）

1. **全量 W8A8-G128 decoder（默认 mask=0）**：PSNR-Y **42.9275**、SSIM 0.994272，
   未过 PSNR 门禁（差 0.063 dB）；权重 56.5 MiB、workspace 84.7 MiB、decoder
   **0.641 s**。说明 FlashDecoder 的输出/attention 对激活/权重 128 组量化比 DiT
   更敏感。
2. **按类别回退 BF16 的消融（同一工作区/融合路径，1 run 质量）**：
   - 仅 backbone attention BF16（mask32）：43.613 dB，权重 63.8 MiB，dec 0.708 s
     （该次运行外部干扰，wall 5.911 s；仅质量/内存用于选型）。
   - 仅 backbone FFN BF16（mask64）：43.113 dB，权重 91.4 MiB，dec 0.680 s。
   - 仅 refine attention BF16（mask8）：43.012 dB，权重 57.8 MiB，dec 0.639 s。
   - 仅 refine FFN BF16（mask16）：42.975 dB，权重 62.4 MiB，dec 0.664 s。
   - 结论：backbone attention 量化是主要质量损失源，但 BF16 回退只需 +7.3 MiB；
     backbone FFN 回退 +36 MiB 只换 +0.20 dB，性价比低。
   - 组合 mask47（两段 attention + temporal/spatial 全部 BF16，两段 FFN 仍 INT8）：
     43.773 dB / 0.995293，权重 68.4 MiB，dec 0.652 s → 选为默认。
   - mask63（refine FFN 也 BF16）：43.831 dB，权重 74.2 MiB，dec 0.678 s；
     mask127（全部线性 BF16 + 融合/新调度）：44.043 dB，权重 109.1 MiB，dec 0.719 s
     （说明新调度/合并 QKV/预旋转 K 自身带来约 0.11 dB 的数值路径差异，仍高于门禁）。
   - mask40/41/43/45/47 微调：43.698 / 43.737 / 43.755 / — / 43.773 dB；spatial/temporal
     BF16 合计只多 ~3.4 MiB、+0.036 dB，保留。
3. **512 线程 refine attention（4 qhead ×4 qframe 共享 KV，16 warps/CTA）**：
   原 128 线程 4-warp CTA 的 refine attention 从 230.47 ms 退化到 **246.19 ms**
   （`flash_attn_rf` 32 calls 7.693 ms/call）。原因是每线程只做 1 个 16B chunk
   加载（原 4 个 unrolled chunk 提供 4× MLP），且 512 线程 barrier 串行化
   16 warps；退回 128 线程/4-warp、保留预旋转 K、ring V、lazy softmax 后降到
   **204.15 ms**（-26.3 ms vs 基线）。
4. **量化 KV cache（INT8/FP8，原目标 93.75→~47 MiB）**：未采用。注意力 Q/K/V
   本身对量化敏感（backbone attention 量化导致 -0.69 dB；refine -0.08 dB），
   KV cache 量化会直接作用于 attention 操作数，风险高于收益；且本次时间
   优先保证质量门禁与稳定交付。**这是剩余最大显存杠杆（理论 -46.9 MiB）**。
5. **旧 `int8_gemm_v2_kernel` 标量 epilogue**：首版 INT8 路径 decoder 仅 0.747 s
   （vs 0.779），主要被逐元素 16-bit 标量读出/写回拖慢。改为 BF16 pair 32-bit
   打包 + 融合 epilogue + `__expf` 后 decoder 0.641→0.652 s（不同 mask）并
   使 BLOCK 关键 GEMM 时间下降（swiglu 102.9→79.6 ms、gate 74.9→49.6 ms 等）。
6. **BF16 融合 epilogue 与旧路径数值**：新路径默认的 attention/spatial/temporal
   BF16 仍用原 CUTLASS 路径；BF16 兼容模式输出 SHA 逐字节保持 `ca43f193…`。
   仅 INT8 FFN 的 `__expf`/pair 打包在消融中与旧 `expf`/标量路径逐字节一致
   （mask0 输出哈希前后均为 `b0dc6e43afca9109`）。

## 5. 解码时间分解（`prof_final.log`，默认配置 `--profile`）

profile 运行 decoder 657.7 ms（默认无 profile 中位 651.5 ms，event 开销约 6 ms）：

| 组成 | 旧基线（ms） | 新默认（ms） | 说明 |
| --- | ---: | ---: | --- |
| flash attention kernel（rf+bb） | 323.48 | **287.06** | rf 230.47→204.15；bb 93.01→82.91 |
| attention BF16 投影（QKV+O，backbone+refine） | （含在 GEMM 292.73） | 46.05 | 4 组 CTA |
| FFN INT8（gate/up-swiglu/down） | — | 191.38 | gate 49.62 + up-swglu 79.77 + down 61.99 |
| FFN 量化/norm 核 | — | 13.28 | quant swiglu 8.51 + fused normq 4.77 |
| spatial/temporal BF16 GEMM | — | 37.89 | spatial1+temporal 17.60 + spatial2 20.29 |
| prelude BF16 小 GEMM | 2.75 | 2.76 | 未量化 |
| KV RoPE 预计算 | — | 3.68 | bb 2.34 + rf 1.34 |
| 其余 elementwise/norm_scatter/add/silu/permute/pixel_shuffle/D2H/launch 间隔 | ~163.3 | **~69.4** | 融合/去拷贝/分块后的大头节省 |
| **Decoder 合计** | **779.49** | **651.51** | **-127.98 ms** |

注：旧基线 GEMM 合计 292.73 ms（含所有 attention/spatial/temporal/FFN 的 BF16
CUTLASS）。新路径 GEMM+融合量化合计 291.36 ms 基本持平，但融合 epilogue 把
原来的 swiglu/add/silu/residual/quant 等 elementwise 由约 163 ms 压到约 69 ms；
attention 自身再降 36.4 ms。

## 6. 模拟 8 GB 显存验证（**无真实 8 GB 硬件**）

`simulated_free_proof.json`：

| 项目 | 默认配置 + 模拟 5000 MiB 自由 | 最低显存 2900 + 模拟 4000 MiB 自由 |
| --- | ---: | ---: |
| 加载前自由 / 占位块 | 15172.0 / 10172.0 MiB | 15172.0 / 11172.0 MiB |
| 占位后 `free_before_load` | 5000.0 MiB | 4000.0 MiB |
| resident / streamed | 7 / 23 | 0 / 30 |
| 显式分配峰值 | 3968.44 MiB | **2841.51 MiB（2.775 GiB）** |
| 加载后自由 / 最小自由 | 817.9 MiB | 951.9 MiB |
| 外部已用起始 / 峰值 / 增量 | 11310.6 / 15492.6 / 4182.1 MiB | 12310.6 / 15358.6 / 3048.1 MiB |
| 稳态中位（2 warmup+3 run） | 5.2568 s | 5.3546 s |
| FNV 哈希 / 输出 SHA-256 | `34e001b8…` ×3 / `e723f63c…` | `34e001b8…` ×3 / `e723f63c…` |

占位块在模型加载前分配，使 `cudaMemGetInfo` 报告目标自由显存；外部应用增量
峰值比显式分配多约 207–214 MiB（CUDA 驱动/上下文等追踪外开销）。两个模拟配置
输出与无模拟默认逐字节一致，完整 61 帧质量同为
PSNR-Y 43.7734 / SSIM-Y 0.995293。**真实 8 GB 显卡的驱动/桌面/WDDM 行为可能
不同，仍需在实机复验。**

## 7. 复现命令（PowerShell / cmd）

```bat
:: 构建（静态 cudart /MT，CUTLASS 仅头文件；输出 exe + dependencies.txt）
cmd /c benchmarks\native_cuda\build.cmd
dumpbin /dependents benchmarks\native_cuda\bin\recavsr_native.exe > benchmarks\evidence\20261218_native_cuda_flashdecoder\dependencies.txt
cuobjdump -lelf benchmarks\native_cuda\bin\recavsr_native.exe > ...\cubin_elf.txt
cuobjdump -lptx benchmarks\native_cuda\bin\recavsr_native.exe > ...\cubin_ptx.txt

:: 默认均衡（2 warmup + 5 run，输出到有空间盘；本机 E 盘紧张用 C:\Temp）
benchmarks\native_cuda\bin\recavsr_native.exe --model-dir checkpoints ^
  --work-dir benchmarks\native_cuda\work ^
  --out-frames C:\Temp\reca_work\out_final_default.bin ^
  --out-json benchmarks\evidence\20261218_native_cuda_flashdecoder\report_final_default.json ^
  --warmups 2 --runs 5

:: 最快（30 层全驻留）
... --no-low-memory --warmups 1 --runs 2 --out-json ...\report_final_fastest.json

:: 最低显存（0 驻留 + 30 流式）
... --memory-budget-mib 2900 --warmups 2 --runs 3 --out-json ...\report_final_minmem.json

:: 模拟 8 GB（默认 5000 MiB 自由；最低显存 4000 MiB 自由）
... --simulate-free-mib 5000 --warmups 2 --runs 3 --out-json ...\report_final_sim5000.json
... --memory-budget-mib 2900 --simulate-free-mib 4000 --warmups 2 --runs 3 --out-json ...\report_final_minmem_sim4000.json

:: 质量（CSV/samples 见 compare.py 输出 JSON 与 samples_default）
.venv\Scripts\python.exe benchmarks\native_cuda\compare.py ^
  --native-frames C:\Temp\reca_work\out_final_default.bin ^
  --out-json benchmarks\evidence\20261218_native_cuda_flashdecoder\metrics_final_default.json ^
  --sample-dir benchmarks\evidence\20261218_native_cuda_flashdecoder\samples_default
sha256sum C:\Temp\reca_work\out_final_default.bin

:: 旧 BF16 参考模式兼容（输出 SHA 应等于 ca43f193…e94a）
... --quant-mode bf16 --no-low-memory --warmups 1 --runs 1 ^
  --out-json ...\report_bf16old.json --out-frames C:\Temp\reca_work\out_bf16old.bin

:: 性能分桶（默认配置）
... --profile --warmups 1 --runs 1 --out-json ...\report_profile_final.json
```

消融复现：加载器保留 `FLASH_I8_BF16_MASK` 环境变量覆盖（默认 47，bit0 temporal、
bit1 spatial1、bit2 spatial2、bit3 refine attention、bit4 refine FFN、
bit5 backbone attention、bit6 backbone FFN），仅用于调优实验；最终默认不依赖该环境变量。

## 8. 哈希（完整清单见 `sha256.txt`）

| 对象 | SHA-256 |
| --- | --- |
| `benchmarks/native_cuda/bin/recavsr_native.exe` | `055689ab0ad165c4b239928095eec2ae45efe83b07d1038fd4554cffdb7addd4` |
| `benchmarks/native_cuda/flash_i8.cuh` | `847752ae99fae667723747974c4b5e10263828b6bbccad3a843acc8cb7d53e16` |
| `benchmarks/native_cuda/quant_gemm.cuh` | `3e0305654ab0cfe4892328c744892f9a7b98005c7382de5c3b4e89634bf18d6a` |
| `benchmarks/native_cuda/recavsr_native.cu` | `dba76808826a3b52fc8a025da3c999b54dd9ea194c8b855da54b435187634b76` |
| `benchmarks/native_cuda/flash.cuh`（旧 BF16，未改） | `9719a199b1c74df7745971f727daf7bc523cd6142a098f9c4a0193de9b5baed0` |
| `benchmarks/native_cuda/attn.cuh`（未改） | `2711c03e999f84169475f0805bc4ad3674f63fe70c95094121672dd745b436e7` |
| `benchmarks/native_cuda/dit.cuh`（未改） | `03e981f0d18df2c4784d95380270e314f14db9e164dfd8ce4029b14e13d64565` |
| `benchmarks/native_cuda/native_common.cuh` | `db47b5073a86538c3d576da5022b745682f7d04561c78b27c16bb1e311a2a9da` |
| `benchmarks/native_cuda/kernels.cuh` | `647515ffdc0126752b917cd968ee83b989b238ad5d617ecc794b6b1cd39b377d` |
| `benchmarks/native_cuda/cutlass_ops.cuh` | `477a47a314a8ee7fe480adde5442be79bd2617b14d75b59a12aca8ba22557136` |
| `benchmarks/native_cuda/build.cmd` | `ce2c45df602d31ccce85c12305a93687a5dcb00e014a6211a5a3ea74a0f8700f` |
| `checkpoints/flashdecoder.safetensors` | `f4feb3e7b0b65f98e15bb709a1ba28dfaada7c06bf7fc0ce4cdbcb58803034e8` |
| `checkpoints/transformer.safetensors` | `a43bc91689de37d286bfb1068e90049b2e121bbabb1cf4e6f5e9a801107e23ae` |
| 最终输出帧（全部 Pareto/模拟配置一致） | `e723f63c683ce839f827d416771e1ed78b99aed0937f33c370af4885f5084c2c` |
| 旧 BF16 兼容输出帧 | `ca43f193d3831df54972062dcd360e86164dcbf1cb5aa842fa318685e6c0e94a` |

Cubin/PTX：`recavsr_native.1.sm_120.cubin` `3a9ee0db…a08`、
`recavsr_native.2.sm_120.cubin` `b948c06b…afb`、
`recavsr_native.1.sm_120.ptx` `02776d3f…080`；EXE 依赖仅 `KERNEL32.dll`。

## 9. 证据文件（`benchmarks/evidence/20261218_native_cuda_flashdecoder/`）

- `report_final_default.json` / `bench_final_default.log`：默认 2 warmup+5 run。
- `report_final_fastest.json` / `bench_final_fastest.log`：30 全驻留最快。
- `report_final_minmem.json` / `bench_final_minmem.log`：2900 MiB 预算 0 驻留+30 流式。
- `report_final_sim5000.json` / `bench_final_sim5000.log`、
  `report_final_minmem_sim4000.json` / `bench_final_minmem_sim4000.log`：模拟自由显存。
- `report_profile_final.json` / `prof_final.log`：默认配置 event 分桶。
- `report_bf16old.json` / `bench_bf16old.log`：旧 BF16 模式逐字节兼容。
- `metrics_final_default.json`、`metrics_final_minmem.json`、
  `per_frame_metrics_default.csv`、`quality_final_default.txt`、`out_sha256_default.txt`、
  `samples_default/compare_frame_{00,14,30,60}.png`。
- `pareto_summary.json`、`simulated_free_proof.json`。
- `dependencies.txt`、`cubin_elf.txt`、`cubin_ptx.txt`、`cubin_sha256.txt`、
  `nvidia_smi_before.txt`、`nvidia_smi_after.txt`、`build_final.log`、`sha256.txt`。

## 10. 限制与说明

1. **无真实 8 GB 硬件**：仅用占位块模拟 5000/4000 MiB 自由显存；真实 8 GB 卡的
   驱动/WDDM/桌面占用行为仍需实机复验。
2. **质量**：PSNR-Y 43.7734 / SSIM-Y 0.995293，过门禁（42.99 / 0.994），但相对
   旧基线 44.1528 / 0.9957279 低 0.38 dB / 0.00043；相对 BF16 decoder 全量参考
   （44.043 dB with new path，旧 46.18 dB with old path）仍有选择性 FFN 量化误差。
   如需更高精度可设环境 `FLASH_I8_BF16_MASK=127`（全 BF16，权重 109.1 MiB，
   dec 0.719 s，PSNR-Y 44.043），或进一步实现 W8A16/混合量化。
3. **KV cache 仍为 BF16 93.75 MiB**：ring 布局已消除每步 D2D 拷贝，但未做
   INT8/FP8 量化（质量敏感）；这是剩余最大显存优化空间（理论 -46.9 MiB）。
4. **Workspace** 84.668 MiB 是可复用的单 arena；进一步压缩需更激进地按单帧
   chunk refine attention/O（当前 QKV `[19200][768]` 28.125 MiB 决定 S0 下限），
   会带来更多小 GEMM launch 与效率损失。
5. **B1 固定几何特化**（4800 token、768 QKV、24×24 window、61 帧调度），其他
   case 需重新特化验证。
6. **测量环境**：本地 RTX 5060 Ti 桌面共享卡；最终数据在 `nvidia-smi` 外部占用
   低（启动前 51–64 MiB、0% 利用率，进程列表仅桌面 AVCLabs/QQ 常驻；外部采样
   增量峰值与显式分配差约 207–214 MiB）时采集，稳态 5 次 wall 5.207–5.247 s
   一致；早期 mask32 一次 run 因外部干扰 wall 5.911 s，仅用于质量/内存消融，
   未计入性能结论。`--simulate-free-mib` 运行期间外部峰值约 15.3–15.5 GiB，属于
   占位块占用，非真实显存压力。
7. **旧 BF16 路径**：`--quant-mode bf16` 未修改，仍使用 109.1 MiB 权重 + 220.3 MiB
   workspace；本次未尝试把旧 BF16 路径也迁移到新 workspace。
