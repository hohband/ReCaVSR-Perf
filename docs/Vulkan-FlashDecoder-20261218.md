# ReCaVSR AMD Vulkan FlashDecoder 阶段优化（2026-12-18）

日期：2026-12-18。目标机：`win-6800xt`（AMD Radeon RX 9060 XT 8 GB，RDNA4，Windows 10，驱动 32.0.32029.2010，Vulkan 1.4.359）。
范围：仅优化 FlashDecoder 阶段（12 backbone + 2 refinement block、LR stem/projection、spatial projection + pixel shuffle、per-frame KV state/workspace/output staging）。仅修改 `benchmarks/vulkan_executor/**`、新增 `benchmarks/evidence/20261218_vulkan_flashdecoder/**` 与本文件；未改动 `benchmarks/native_cuda/**`、原生 CUDA 文档、旧证据目录、`weights.bin`/`assets.bin` 原始文件；未使用本地 CUDA；未 git commit/push。

## 0. 结论摘要

| 项目 | 优化前（`docs/Vulkan优化-20261218-量化.md` 默认档） | 优化前本机复测（未改 HEAD，首次运行） | 本轮默认（FlashDecoder 全线性 W8A16 + 融合 QKV + 4x4 tiled attn + 融合 epilogue + 61 帧直写输出） | 变化 / 判定 |
| --- | ---: | ---: | ---: | ---: |
| B1 稳态 model loop（2 预热 + 5 稳态） | 6.610 s（9.23 fps） | 6.526 s（单次，9.35 fps） | **6.541 s（9.33 fps）** | 相对文档基线 -0.069 s（-1.0%）；DiT 仍占 85%+，Decoder 降幅见下行 |
| DiT / FlashDecoder（稳态中位数） | 5.609 / 1.002 s | 5.540 / 0.986 s | **5.627 / 0.916 s** | **Decoder -0.086 s（-8.6% vs 文档；-7.1% vs 本机复测）**；默认 61 帧 host buffer 直写，无 CPU 拷贝 |
| FlashDecoder 纯 GPU 计算估计（Vulkan timestamp 汇总） | —（原 flash_attn 0.481 s） | — | **~0.865 s**（flash_attn_t4 0.455 s，Decoder GEMM 0.321 s，其余 ~0.084 s，decoder dequant ~0.005 s） | attention 0.481→0.455 s（-5.4%）；GEMM 融合 epilogue 消去 silu_mul/buffer 与残差 add |
| heap0 usage（结束，`VK_EXT_memory_budget`） | 3,155,599,360 B（2.939 GiB） | 3,155,599,360 B | **3,100,286,976 B（2.887 GiB）** | **-55,312,384 B（-52.75 MiB）**，全部来自 FlashDecoder 权重量化 |
| heap0 峰值（conditioning 前 `after-persistent-alloc`） | 3,333,595,136 B（3.105 GiB） | 3,333,595,136 B | **3,278,282,752 B（3.053 GiB）** | -55,312,384 B；预算 7,403,888,128 B（6.895 GiB），余 4.12 GiB |
| heap0 `load_weights` 后 | 1,569,353,728 B（1.462 GiB） | 1,569,353,728 B | **1,514,041,344 B（1.410 GiB）** | 权重文件读取字节同样减少（group31 114.5→59.2 MB） |
| 输出 host 可见缓冲 | 224,870,400 B（heap1 系统内存） | 224,870,400 B（heap1 系统内存） | **224,870,400 B 直写（默认，heap1，无拷贝）**；`--out-staging` 可选 14,745,600 B staging + 224.9 MB CPU 缓冲 | `out_frames_host` 位于 **heap1（HOST_CACHED 主机可见系统内存）而非 heap0**；默认恢复直写以保速度；staging 仅可选（+0.038 s，同字节）；见 §1.5/§3.3 |
| Decoder-only arena workspace 峰值 | —（共享 arena 477 MiB，DiT high_water 496.7 MB/99.3%） | — | **117,964,800 B（112.5 MiB）** | 融合 up/aproj/down 临时缓冲后仍远低于 DiT 峰值；arena 不能下调（DiT 需要 473.7/477 MiB） |
| 质量（vs PyTorch B1 `frames.npy`） | PSNR-Y 45.4233 / SSIM-Y 0.996616（min 37.8689） | 同左（输出逐位 `63d2045e…`） | **PSNR-Y 45.1903 ± 1.9550（min 37.5417, frame 14）；SSIM-Y 0.996399（min 0.986219）；RGB 44.7879；mean_abs 0.8549；max_abs 136** | 高于门禁 **42.99 / 0.9940** 且 >45 dB；相对全 BF16-decoder + 量化 DiT 基线 -0.233 dB（量化 decoder 线性层所致）；另提供保质量档 45.2965/0.996527 |
| 输出 SHA-256 | `63d2045e…ae1c1e` | `63d2045e…ae1c1e` | **`f5536c244c4f96fd34480c46c4087b5b263165f6a6ebb74a7d448d534729fca7`** | 7/7 次独立进程逐位一致；直写与 `--out-staging` 输出逐位一致；量化/QKV 融合与未融合版亦逐位一致（见 §1.2） |
| 遗留回退 | — | — | `--manifest-file weights_q8_manifest.txt`（BF16 decoder）输出 `7385af6b…`；`--weights-file weights.bin --manifest-file weights_manifest.txt --cache-blocks 11` 输出 `91ee151b…` | 两条旧配置均实测可运行 |

**默认配置**：`weights_q8.bin`（DiT/lq_proj/condition/misc 不变）+ 新增 `weights_fdec.bin`（group 31 FlashDecoder 全部线性权重 W8A16 group-128 + QKV 融合）+ `weights_q8d_manifest.txt`（`F 31 weights_fdec.bin` 覆盖 group31），无需重写 5.96 GB 主权重文件；旧 `weights_q8_manifest.txt`/`weights.bin`/`weights_manifest.txt` 全部保留。

## 1. 本轮实现

### 1.1 FlashDecoder 全线性权重量化（W8A16，group=128）

- 新增 `benchmarks/vulkan_executor/scripts/pack_decoder_only.py`：从 `checkpoints/flashdecoder.safetensors` 重新打包 group 31（flashdecoder），输出独立小文件 `weights_fdec.bin` 与完整 manifest（在原 `G 31` 后写 `F 31 weights_fdec.bin`，group31 offset=0；其它 group 偏移保持指向原 `weights_q8.bin`）。
- 量化范围：所有 14 个 block 的 `attention.{query,key,value,output}.weight`（QKV 融合后为 `attention.qkv.weight` + `attention.output.weight`）与 `feed_forward.{gate,up,down}.weight`，以及 `latent_projection`、`lr_stem`、`lr_early_projection`、`lr_late_projection`、`temporal_projection`、`spatial_projection.0/.2`。无 bias 的 `lr_*` 投影仍按原格式写 `qscale`；所有 norm 权重保持 FP32，bias/其它保持 BF16。共 77 个量化权重张量（融合 QKV 后），与 `add_quant_linear_weight` 的 per-group per-column 对称 INT8 格式完全一致（`B_T[K,Npad] i8` + `qscale[ceil(K/128),Npad] f32`）。
- 几何覆盖：实际全量 B1 运行验证了 `N=48→Npad=128`（`lr_stem`）、`N=512`、`N=768`（融合 QKV）、`N=2048`、`K=48/128/192/512/768/2048` 与 edge `M=4800/19200`（均为 192 的整数倍）；反量化仍走既有 `dequant_i8_bf16` + BF16 192x128 GEMM（`dequant_i8_bf16` 复用 DiT 的 88 MB scratch，decoder 最大张量仅 3.1 MB）。
- 组大小：group 31：114,502,656 B（BF16，109.2 MiB）→ **59,160,576 B（56.4 MiB）**，节省 **55,342,080 B 文件 / 55,312,384 B heap0**（量化张量 59,160,576 B 含 285 个张量，对齐后）；`pack_assets.py` 同步将 `--quant-decoder` 阈值改为 `--quant-decoder-min-elems`（默认 0=全部），保持全量重打包可复现。
- 对比档：`weights_fdec_sel.bin`（`--min-elems 1000000`：仅 FFN gate/up/down + temporal/spatial0/spatial2，共 45 个量化权重，68,283,392 B）质量 45.2965/0.996527，decoder 0.946–0.948 s，heap0 3,109,462,016 B；因速度无差异且少省 9.18 MB，仅作为保质量备选保留在目标机 `data/`。

### 1.2 QKV 融合（消除 dequant/GEMM 调度开销）

- 融合后每层 Q/K/V 权重与 bias 合并为 `attention.qkv.weight` `[N=768,K=512]`（列序 q0..511, k512..639, v640..767）与 `attention.qkv.bias[768]`；`pack_decoder_only.py` 在 `key.weight` 位置一次性写出并跳过原 6 个张量。
- 执行侧检测 manifest 是否存在 `backbone.blocks.0.attention.qkv.weight`：存在则走融合路径（一次 `gemmW(norm, 512, qkv.weight, qkv.bias, qkv, ldc=768, M, N=768, K=512)`，输出 `t_qkv` 行主序 `[token][768]`），新增 `flash_rope_q_qkv_t4.comp`（Q 在词偏移 0..255）与 `flash_kv_norm_qkv.comp`（K 词偏移 256..319、V 320..383）；不存在则回退原分开路径。
- 每层减少 2 个 GEMM dispatch + 2 个 dequant dispatch（全线性量化下共 4 个/层，全模型 14×16×4=896 个 dispatch），实测抵消了无融合全线性量化带来的 ~0.020 s CPU 记录开销；融合版输出与非融合全量化版**逐位一致**（`f5536c24…`），说明 192x128 tile 的 N 方向列分块结果完全等价。

### 1.3 GEMM epilogue 融合（SwiGLU + 残差加）

- 新增 `shaders/gemm_bf16_192x128_epi.comp`（binding 4 = `extra`，push constant `epiMode`）：
  - `epiMode=1`：up GEMM 写结果时从 `gate` 缓冲同索引读取 gate，`C = bf16(bf16(silu(bf16(g))) * bf16(up_acc))`，**原地写回 gate 缓冲**（每 lane 读-算-写同一元素，无跨 lane 竞争），与独立 `silu_mul` 的舍入步骤逐位一致。消除 `up` 缓冲（refine 峰值 75 MiB / backbone 18.75 MiB）与全部 224 次 `silu_mul` dispatch。
  - `epiMode=2`：`C = bf16(bf16(acc) + bf16(extra))`，用于 `attention.output`、`feed_forward.down` 与 `latent_projection + lr_early` 残差加（原地或独立输出），消除 aproj/down/latProj 缓冲与对应 bf16_add（Decoder 侧 448+ 次）。
  - 未融合 epilogue 的普通 GEMM 保持原 `gemm_bf16_192x128`；`M` 全部为 192 倍数（4800/19200），无需 padding 边界处理。

### 1.4 FlashDecoder attention：4x4 空间分块 + 平面内循环（`flash_attn_t4`）

- 原实现：每个 subgroup 处理 1 行 ×16 个 x 位置的 query（16 个 token），key 按 24 行 y × 2.6 个 x-tile 遍历；平均每个 query block 56.16 个 key-tile（每 tile 8 次 MMA + softmax + sP 屏障），其中 x 方向因 24 宽窗口与 16 宽 MMA tile 错位浪费大。
- 新实现：Q/K/V 由 `flash_rope_q_t4`/`flash_rope_kv_vis_t4`（或融合版 `flash_rope_q_qkv_t4`/`flash_kv_norm`+`flash_rope_kv_vis_t4`）按 **4×4 空间块（16 token）分块** 存放：`[head/kvh][frame*300+ty*20+tx][ly*4+lx][64]`；query block 为 4×4（仍是 300 block/frame/head，nBlocks 语义不变）。
- 空间窗口仍为 24×24（dx,dy∈[-12,11]）；query 4×4 块的 key tile 窗口为 7×7（边界截断），平均每 query block **39.68 个 key-tile（-29%）**；可见性按 lane 分量用无符号范围判定 `(keyY+12-qy)<24 && (keyX+12-(qx0+c))<24`（每分量 2 次减法+比较）。
- 把 `plane` 循环放到 tile 外层（`tyK/txK` 外、plane 内）：每个 tile 的可见性只算一次、供所有 plane 复用，`kbase0` 也只算一次；softmax 去掉了冗余 `safe/fin` 选择变量并把 `p` 复用于行和 (sum) shuffle，`sP` 写完后立即做求和/scale。输出 `storeTile` 按 `tokenBase + (mrow>>2)*80 + (mrow&3)` 散射回行主序 `[frame*4800+y*80+x][512]`，GEMM 消费端不变。
- 实测（GPU timestamp）：`flash_attn_t4` 224 次调用 **0.455 s**（avg 2.031 ms，原 `flash_attn` 0.481 s / 2.148 ms）；Decoder 整体（默认直写）0.986→0.916 s。
- 其它 decoder 小 kernel：`rmsnorm_fp32w` 改为每 64-lane subgroup 处理一个 512 维向量（每 lane 4 pair，6 次 shuffle 归约，无 shared/barrier，grid=(nVec+3)/4），448 次调用 GPU 时间 0.010 s；`flash_rope_q_qkv_t4` 0.009 s、`flash_kv_norm_qkv` 0.006 s、`flash_rope_kv_vis_t4` 0.015 s。

### 1.5 输出缓冲与显存归属确认（默认 61 帧直写；staging 作为可选开关）

- **显存归属实测**：通过 `VkPhysicalDeviceMemoryProperties` 确认 host-visible 分配被 `make_buffer` 选到 **heap1（系统 RAM，`HOST_VISIBLE|HOST_COHERENT|HOST_CACHED`，heapFlags=0）**，而 `VK_EXT_memory_budget` 的 heap0 是 device-local VRAM。`out_frames_host`（`61*960*1280*3 = 224,870,400 B`）在改动前后都不计入 heap0；4 帧 staging 也不能降低 heap0（实测 heap0 各阶段字节不变）。
- **默认恢复 61 帧直写**：`flash_pixel_shuffle_u8` 直接写入 `out_frames_host` 的 `outFrameStart` 位置，结束时整体 `fwrite`；无 CPU 拷贝，Decoder 0.916 s（2 预热 + 5 稳态中位数），输出 SHA `f5536c24…`。
- **可选小 staging**：新增 CLI `--out-staging`（或环境变量 `VK_OUT_STAGING=1`）：分配 4 帧 host-visible `out_stage`（`14,745,600 B`），每帧写 staging（`outFrameStart=0`），`record_end_submit()` 完成后 CPU `memcpy` 到 `std::vector<uint8_t> out_frames_cpu`（224,870,400 B 主机内存），最终 fwrite。与默认路径输出逐位一致（实测 `f5536c24…`），但 Decoder 为 0.954 s（+0.038 s，拷贝计入 decoder 计时），host-visible Vulkan 分配减少 210 MiB、CPU 向量增加 225 MB；**heap0 仍不变**。因此默认选直写，staging 仅保留为可选低 host-visible 分配档。

### 1.6 工程/诊断改动

- manifest 新增可选 `F <group_id> <file>` 行（`GroupInfo.file`），`load_weights_and_assets` 按 group 打开对应权重文件（未写 `F` 的旧 manifest 行为不变）；`read_weight_file_bytes` 同步支持。
- `gemm` 包装层新增 `epiMode/extraBuf/extraOff` 参数；`vk_common.hpp` 描述符更新只写实际使用的 binding 数量（由 16 降为调用方传入数，减少 CPU 更新开销）。
- 新增 `VK_GPU_PROFILE=1`：用 Vulkan timestamp 在每次 dispatch 前后记录 GPU 时间并按 label 聚合打印（`[gputime]`），用于本文件 decoder 分解；默认关闭无开销。
- Arena 增加 `live/peak` 统计并打印 `[arena] decoder_workspace_peak=...`；保留 `VK_FLASH_T4=0` 可切回原 `flash_attn` 路径（原 `flash_attn.comp/spv` 已恢复为 HEAD 原版）；`VK_PROFILE=1` 原 CPU 同步 profile 保留。

## 2. 最终 B1 基准（2 预热 + 5 稳态独立进程，`win-6800xt` 独占 GPU）

命令：`cd C:\recavsr_vk_exec && .\recavsr_vulkan.exe --out-frames out_fin_N.bin`（默认即 `weights_q8.bin` + 默认 `weights_q8d_manifest.txt` → `weights_fdec.bin`，`cache_blocks=1`，`--arena-mb 477`）。

| run | 角色 | vk_init s | load_weights s | conditioning s | model_loop s | DiT s | Decoder s | fps | 输出 SHA-256 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | warmup | 0.14 | 3.97 | 0.416 | 6.493 | 5.586 | 0.907 | 9.40 | `f5536c24…729fca7` |
| 2 | warmup | 0.15 | 3.88 | 0.416 | 6.496 | 5.587 | 0.908 | 9.39 | 同 |
| 3 | steady | 0.15 | 3.85 | 0.416 | **6.539** | 5.627 | 0.912 | 9.33 | 同 |
| 4 | steady | 0.14 | 3.88 | 0.416 | **6.523** | 5.609 | 0.914 | 9.35 | 同 |
| 5 | steady | 0.15 | 3.85 | 0.416 | **6.545** | 5.629 | 0.916 | 9.32 | 同 |
| 6 | steady | 0.15 | 3.86 | 0.416 | **6.545** | 5.629 | 0.916 | 9.32 | 同 |
| 7 | steady | 0.14 | 3.87 | 0.416 | **6.541** | 5.624 | 0.917 | 9.33 | 同 |

- 稳态中位数 **6.541 s（9.33 fps）**；DiT 5.627 s，Decoder **0.916 s**；7/7 输出 SHA 完全一致 `f5536c244c4f96fd34480c46c4087b5b263165f6a6ebb74a7d448d534729fca7`。
- 分步（run 5）：step0 6 latent：dit 2.10 s + dec 0.35 s；body step1–5 dit 0.703–0.706 s + dec ~0.115 s。
- 与文档基线（6.610 / DiT 5.609 / Decoder 1.002）对比：Decoder -0.086 s（-8.6%），总循环 -0.069 s（-1.0%，受 DiT 波动影响）；本机同日未改 HEAD 首测 6.526/5.540/0.986，Decoder 对比 -0.070 s（-7.1%），总循环差异主要来自 DiT 时钟波动。
- 可选 `--out-staging` 实测：6.614 s（DiT 5.660 / Decoder 0.954），输出 SHA 仍为 `f5536c24…`（见 `logs/optional_out_staging.log`）。

### 2.1 Decoder GPU 时间分解（`VK_GPU_PROFILE=1`，逐 dispatch timestamp）

日志：`benchmarks/evidence/20261218_vulkan_flashdecoder/logs/final_default_gpuprof.log`（`sum=6.473 s span=7.022 s dispatches=9167`）。

| Decoder 项 | 调用数 | GPU wall（s） | 说明 |
| --- | ---: | ---: | --- |
| `flash_attn_t4` | 224 | **0.455** | average 2.031 ms（原 `flash_attn` 0.481 s / 2.148 ms） |
| `gemm_epi` 合计 | 688 | **0.188** | `4800x2048x512`(up) 0.058；`4800x512x2048`(down) 0.047；`4800x512x512`(out) 0.015；`19200x2048x512` 0.034；`19200x512x2048` 0.024；`19200x512x512` 0.009；`4800x512x48` 0.001 |
| `gemm_bf16` Decoder 合计 | — | **0.133** | gate+temporal `4800x2048x512` 0.049（208 次含 16 temporal）；`19200x2048x512` 0.038；融合 QKV `4800x768x512` 0.018（192）；`19200x768x2048` spatial2 0.017；融合 QKV refine `19200x768x512` 0.009；lr_stem 等 0.002 |
| `dequant_i8_bf16` | 2732（含 DiT 1500） | 0.237（全部） | Decoder 新增 1232 次，相对 DiT-only 0.232 s 仅约 **+0.005 s**（所有量化权重共用 88 MB scratch） |
| `flash_pixel_shuffle_u8` | 16 | 0.021 | 写 225 MB u8（host-visible 系统内存） |
| `flash_pack_lr` | 16 | 0.019 | 读 225 MB raw u8（assets host-visible）+ 写 lrPack |
| `flash_rope_kv_vis_t4` | 224 | 0.015 | K rope + V 复制到 4x4 tile 布局 |
| `rmsnorm_fp32w` | 448 | 0.010 | 新 warp64 版 |
| `flash_rope_q_qkv_t4` | 224 | 0.009 | 从融合 QKV 读 Q 写 4x4 tile |
| `flash_kv_norm_qkv` | 224 | 0.006 | 从融合 QKV 读 K/V 归一化 |
| `bf16_add`（Decoder 份额） | 19/211 | ~0.003 | 仅剩 refineIn + lrLate（19 次） |
| `flash_temporal_perm`/`flash_group_early`/`flash_latent_norm` | 16 each | ~0.002 | — |

Decoder 纯 GPU 总计约 **0.865 s**；Decoder wall 0.916 s 的其余部分为 CPU 命令录制/提交/等待间隙约 **0.051 s**（默认直写无输出拷贝；可选 `--out-staging` 时额外 +0.038 s）。

## 3. 显存账（`VK_EXT_memory_budget`，heap0 device-local，预算 7,403,888,128 B = 6.895 GiB）

### 3.1 总量前后对比

| 阶段 | 优化前文档基线 | 本轮最终 | 差值 |
| --- | ---: | ---: | ---: |
| `load_weights` 后 | 1,569,353,728 B（1.462 GiB） | **1,514,041,344 B（1.410 GiB）** | **-55,312,384 B** |
| `after-persistent-alloc`（峰值，含 condition_embedder） | 3,333,595,136 B（3.105 GiB） | **3,278,282,752 B（3.053 GiB）** | **-55,312,384 B** |
| `after-pinned` / 结束 | 3,155,599,360 B（2.939 GiB） | **3,100,286,976 B（2.887 GiB）** | **-55,312,384 B** |
| `free_budget`（结束） | 4,248,288,768 B | **4,303,601,152 B** | +55,312,384 B |
| heap2 usage | 0 | 0 | — |
| arena high_water | 496,717,824 / 500,170,752 B（99.3%） | 496,717,824 / 500,170,752 B（99.3%） | 不变 |
| decoder-only workspace 峰值 | — | **117,964,800 B（112.5 MiB）** | 融合后实测（共用 arena 477 MiB，DiT 决定） |

> 注：`VK_GPU_PROFILE=1` 时会额外分配 512 KiB timestamp query pool，结束时 heap0 为 3,100,811,264 B；正常运行（默认关闭）为 3,100,286,976 B。

### 3.2 FlashDecoder 相关持久/临时内存分解（最终默认）

| 项 | 字节 | 归属 |
| --- | ---: | --- |
| FlashDecoder group（量化后，含融合 QKV） | **59,160,576**（原 114,502,656） | heap0 常驻权重 |
| `deq_buf`（复用 DiT/Decoder 最大 INT8→BF16 scratch） | 88,080,384 | heap0 常驻（未变） |
| flash prev K/V（12×1 + 2×4 帧） | 49,152,000 | heap0 常驻（BF16，未变） |
| flash new K/V（共享 4 帧） | 19,660,800 | heap0 常驻（BF16，未变） |
| Decoder arena 临时峰值 | 117,964,800 | 共享 arena（固定 477 MiB，DiT 决定） |
| `out_frames_host`（61 帧直写，默认） | 224,870,400 | **heap1 host-visible**（默认；替代 `out_stage` + CPU 缓冲） |
| `out_stage`（4 帧，仅 `--out-staging`） | 14,745,600 | **heap1 host-visible**（可选路径；另需 224.9 MB CPU 缓冲） |
| `out_frames_cpu`（仅 `--out-staging`） | 224,870,400 | 普通 CPU 内存（非 Vulkan heap；默认直写不分配） |

未变的大项：DiT KV cache 973.2 MB、cross KV 188.7 MB、lq_hist 39.3 MB、lq_proj BF16 598 MB、INT8 block0 168.8 MB、stream buffers 337.7 MB、condition_embedder 177.8 MB（condition 后释放）、misc 21.7 MB、arena 500.2 MB。

### 3.3 显存优化总结

- **实际降低 heap0 VRAM 55.31 MB**：FlashDecoder group 114.50→59.16 MB（量化全部线性层，融合 QKV 保持输出逐位一致）。
- **host-visible 输出缓冲（heap1，不计入 heap0）**：默认恢复 61 帧直写 `out_frames_host`（224.87 MB，无拷贝、最快）；可选 `--out-staging` 将 host-visible Vulkan 分配降到 14.75 MB（-210.1 MiB），但需 225 MB CPU 缓冲且 Decoder +0.038 s；两种模式 heap0 相同。
- **workspace 降低**：融合 SwiGLU 进 up GEMM 消除 `up` 缓冲（refine 75 MiB / backbone 18.75 MiB 峰值）与 silu_mul dispatch；融合残差加消除 aproj/down/latProj 缓冲；decoder-only arena 峰值实测 112.5 MiB（共享 arena 477 MiB 由 DiT 决定，无法仅靠 decoder 下调）。
- **未做（剩余杠杆）**：KV state INT8（prev/new K/V 58.98 MB → 约 31.3 MB，含 per-token/head scale，可再省 ~27 MB）；ring-buffer 会因每层需保存 prev+cur 帧数从当前 24 帧增至 40 帧反而更耗显存，故未采用；arena 整体下调需 DiT 侧改动。

## 4. 质量验证（vs `benchmarks/reference/B1/frames.npy`，SHA `914389bc…691b2637`）

| 配置 | 权重 | PSNR-Y mean ± std | min（最差帧） | SSIM-Y mean | SSIM-Y min | PSNR-RGB | mean_abs | max_abs | 判定 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **默认（最终）** | `weights_fdec.bin`（全部线性 W8A16 g128 + QKV 融合） | **45.1903 ± 1.9550** | 37.5417（frame 14） | **0.996399** | 0.986219 | 44.7879 | 0.8549 | 136 | ✅ >42.99/0.9940 且 >45 dB |
| 备选保质量档 | `weights_fdec_sel.bin`（仅 ≥1M 元素线性量化 + QKV 融合） | 45.2965 ± 1.9551 | 37.6997（frame 14） | 0.996527 | 0.986418 | 44.9007 | 0.8426 | 111 | ✅ |
| 优化前文档默认（对照） | `weights_q8.bin`（decoder BF16） | 45.4233 ± 1.9696 | 37.8689（frame 14） | 0.996616 | 0.986859 | 45.0304 | 0.8260 | 140 | ✅ |
| 旧 BF16 decoder + 新 attn/融合 | `weights_q8_manifest.txt`（回退测试） | 中间 t4c 验证：SSIM-Y 0.996626，PSNR-Y min 37.8927（mean 未单独落盘） | 37.8927（frame 14） | 0.996626 | 0.986685 | 45.0450 | 0.8250 | 147 | 输出 `7385af6b…`，可运行 |
| 门禁 | — | ≥42.99 dB | — | ≥0.9940 | — | — | — | — | ✅ |

- 逐帧 CSV/JSON：`benchmarks/evidence/20261218_vulkan_flashdecoder/quality_default.json`、`quality_default.csv`；样本：`samples_default/`（frame 0/14/30/60 candidate/reference + frame14 diff×8）。
- 确定性：默认配置 7 次独立进程（2 预热 + 5 稳态）输出 SHA 全为 `f5536c244c4f96fd34480c46c4087b5b263165f6a6ebb74a7d448d534729fca7`；融合 QKV 版与未融合全量化版逐位一致；备选档两次运行 SHA `c72816d4…` 一致。
- 回归/回退验证：
  - `--manifest-file weights_q8_manifest.txt --out-frames out_fb_q8.bin`：6.587 s（DiT 5.632 / Dec 0.954），heap0 结束 3,155,599,360 B，输出 `7385af6b8c6e4a46c1e28a11e4f45fbcbbde1719f59ee3f32ba34ba40b0520a0`。
  - `--weights-file weights.bin --manifest-file weights_manifest.txt --cache-blocks 11 --out-frames out_fb_bf16.bin`：load_weights 7.43 s，6.755 s（DiT 5.802 / Dec 0.953），heap0 结束 7,364,059,136 B，输出 `91ee151b5660e5768ed73e785feb6430c02d0221bf1b55b405d95b8ad0f45f40`。

## 5. 失败/未采用尝试（均有实测）

| 尝试 | 结果 | 处理 |
| --- | --- | --- |
| `flash_attn` lazy-max（margin 32）+ 预计算 vis bitmask | decoder 变慢到 ~1.09–1.12 s（body 0.138–0.139 s/step vs 0.125）；数值等价但该 kernel 对分支/寄存器布局敏感 | 回退，原 `flash_attn` 保留为 `VK_FLASH_T4=0` 路径 |
| `flash_attn` head-remap（同 WG 4 subgroups 对应同 KV head 的 4 query head，同地址 L1 复用） | decoder 1.144 s（body 0.146 s/step）；输出与基线逐位一致 `d252fc1a…` | 未采用 |
| `flash_attn` 分量串行 softmax（降寄存器峰值） | decoder 1.454 s（body 0.156 s/step）；串行 shuffle/exp2 依赖链损失 ILP | 未采用 |
| `flash_attn` shared-memory KV 共享（WG 协作加载 K/V tile + barrier） | decoder 1.310 s（body 0.167 s/step）；workgroup barrier 与 shared 转换开销超过 4× global load 收益 | 未采用 |
| `flash_attn32` 相邻两 query 行配对共享 K/V（DiT self_attn32 思路） | body 0.126 s/step（≈基线）；K/V load 减半但寄存器与边界冗余抵消 | 未采用 |
| 4x4 tiling 初版（plane 外层，t4） | decoder 0.973 s（body 0.123，staging 构建）；比原 attention 略快但 vis 每 plane 重算 | 改为 t4c（tile 外层、plane 内层、vis 只算一次）→ staging 0.952 s / 默认直写 **0.916 s** |
| t4b 相对循环边界 + 去 safe/fin | 0.978 s（body 0.124）；基本中性，保留其 softmax 简化（无 `safe/fin`、`p` 复用于 sum）进入 t4c | 部分保留 |
| FlashDecoder 全线性量化但**不融合** QKV | decoder 0.968–0.971 s（body 0.123，staging 构建）；105 个权重/次 ×16 = 1680 次 dequant 调度使 CPU 录制 +0.020 s；质量 45.1903/0.996399 | 被融合 QKV 取代（同质量同输出，staging 0.948–0.952 s / 直写 0.916 s） |
| 仅 ≥1M 元素选择性量化（融合 QKV） | decoder 0.946–0.948 s，质量 45.2965/0.996527，但 heap0 多 9.18 MB | 仅作为备选档 `weights_fdec_sel.bin` |
| 输出 staging（4 帧 host-visible + CPU 拷贝）作为默认 | heap0 不变（原缓冲在 heap1）；Decoder 0.952 vs 0.916（+0.038 s） | 默认恢复 61 帧直写；staging 保留为可选 `--out-staging`/`VK_OUT_STAGING=1`（输出逐位一致） |

## 6. 构建、部署、打包命令与哈希

```powershell
# 本地编译 shader（glslang 16.7.0）
C:\Users\hohba\avc_vk_work\glslang\bin\glslang.exe --target-env vulkan1.3 -V benchmarks\vulkan_executor\shaders\flash_attn_t4.comp -o benchmarks\vulkan_executor\shaders\flash_attn_t4.spv
# 同样编译：flash_attn / flash_rope_q_t4 / flash_rope_kv_vis_t4 / flash_rope_q_qkv_t4 / flash_kv_norm_qkv / rmsnorm_fp32w / gemm_bf16_192x128_epi
call benchmarks\vulkan_executor\scripts\build_executor.cmd

# 增量打包 FlashDecoder group（全部线性 W8A16 g128 + 融合 QKV；不重写 5.96 GB 主权重）
.venv\Scripts\python.exe benchmarks\vulkan_executor\scripts\pack_decoder_only.py ^
  --base-manifest benchmarks\vulkan_executor\_work\pack_q8\weights_q8_manifest.txt ^
  --out benchmarks\vulkan_executor\_work\pack_dec_qkv ^
  --weights-name weights_fdec.bin --manifest-name weights_q8d_manifest.txt
# 可选保质量档：追加 --min-elems 1000000 --weights-name weights_fdec_sel.bin --manifest-name weights_q8d_sel_manifest.txt

# 部署
scp benchmarks\vulkan_executor\recavsr_vulkan.exe win-6800xt:C:/recavsr_vk_exec/
scp benchmarks\vulkan_executor\shaders\{flash_attn,flash_attn_t4,flash_rope_q_t4,flash_rope_kv_vis_t4,flash_rope_q_qkv_t4,flash_kv_norm_qkv,rmsnorm_fp32w,gemm_bf16_192x128_epi}.spv win-6800xt:C:/recavsr_vk_exec/spv/
scp benchmarks\vulkan_executor\_work\pack_dec_qkv\weights_fdec.bin benchmarks\vulkan_executor\_work\pack_dec_qkv\weights_q8d_manifest.txt win-6800xt:C:/recavsr_vk_exec/data/
# 可选备选档 weights_fdec_sel.bin / weights_q8d_sel_manifest.txt 同目录

# 目标机基准（2 预热 + 5 稳态）
ssh win-6800xt "cd /d C:\recavsr_vk_exec && recavsr_vulkan.exe --out-frames out_fin_N.bin"
# GPU 分解
ssh win-6800xt "cd /d C:\recavsr_vk_exec && set VK_GPU_PROFILE=1&& recavsr_vulkan.exe --out-frames out_fin_prof.bin"
# 可选小 staging 输出（4 帧 staging + CPU 拷贝，同字节，Decoder +~0.038 s）
ssh win-6800xt "cd /d C:\recavsr_vk_exec && recavsr_vulkan.exe --out-staging --out-frames out_fin_stg.bin"
# 回退验证
ssh win-6800xt "cd /d C:\recavsr_vk_exec && recavsr_vulkan.exe --manifest-file weights_q8_manifest.txt --out-frames out_fb_q8.bin"
ssh win-6800xt "cd /d C:\recavsr_vk_exec && recavsr_vulkan.exe --weights-file weights.bin --manifest-file weights_manifest.txt --cache-blocks 11 --out-frames out_fb_bf16.bin"

# 质量（本地 CPU）
.venv\Scripts\python.exe benchmarks\vulkan_executor\scripts\validate_output.py ^
  --candidate benchmarks\vulkan_executor\_work\out\out_final_flashdec_5.bin ^
  --reference benchmarks\reference\B1\frames.npy ^
  --report benchmarks\evidence\20261218_vulkan_flashdecoder\quality_default.json ^
  --samples-dir benchmarks\evidence\20261218_vulkan_flashdecoder\samples_default
```

### 6.1 部署产物哈希（本地 = 目标机一致，全部 52 个 SPV 哈希逐一一致）

| 文件 | 大小（B） | SHA-256 |
| --- | ---: | --- |
| `recavsr_vulkan.exe` | 526,336 | `ea5d7db582417338ffd9b76186ce93344b4a16f6418fcb3c5149b9514d17c50a` |
| `spv/flash_attn_t4.spv`（4x4 tiling t4c） | 28,356 | `ab44f596bcc79edd7e2f727a8adf3c0a5c25fa955d830972516e11ba3fa61a08` |
| `spv/flash_rope_q_t4.spv` | 5,484 | `7b82124db149a16ebae4fa8b5245ac52aa191ced35158554dbb3cac74c356f37` |
| `spv/flash_rope_kv_vis_t4.spv` | 7,456 | `5e7e29335bc7e3aa7531ff7719ed0503c4a14f55f32667746923bcb5b6bfaa3d` |
| `spv/flash_rope_q_qkv_t4.spv` | 5,500 | `44b9b7fc9e5e54dcd4ebe18b8ef80c02fe855a312f7ad86a1dd164e9a69bb4b4` |
| `spv/flash_kv_norm_qkv.spv` | 6,716 | `7599bed628d2f86c701c58be8e2fbdacfd3858de54b3dc81a9456983d05ac2c9` |
| `spv/rmsnorm_fp32w.spv` | 5,956 | `74c299b9d792890bb61937399b2c5ce1e9e4dfee593aaf3010823573f827e0b8` |
| `spv/gemm_bf16_192x128_epi.spv` | 30,376 | `f22ed771cff0350480462d06247f013ade117421c9ce32c4077acbb2e474a487` |
| `spv/flash_attn.spv`（已恢复 HEAD 原版） | 30,364 | `41a76e16ff2631e83e3944caa2f316b5b2e46bd17a960f584fd7bb162b947b83` |
| 其余 44 个 SPV | — | 本地/目标机逐一一致，见 `remote_spirv_hashes.txt` / `local_spv_hashes.txt` |
| `data/weights_fdec.bin`（默认，全量化 + QKV 融合） | 59,160,576 | `72f5e8aa4243f014dad262aa5a793bb7ecc4853a58c532a504d1a60a335556f4` |
| `data/weights_q8d_manifest.txt`（默认） | 93,755 | `4d067d353f88b1eb3bf8c51657545c8d61fc6a2b06c999fa238493c93ec5e3cb` |
| `data/weights_fdec_sel.bin`（备选保质量） | 68,283,392 | `0b0303b97e04239e3e8810e479965c74a0c956fb74fa3103ab298d1088329d` |
| `data/weights_q8d_sel_manifest.txt` | 91,386 | `2631cd6a54dae2a33f240028c5c121db6d588efabcf3d30bff938555035ca61c` |
| `data/weights_q8.bin`（未改，主文件） | 5,964,503,040 | `85d85236de731010e16b99c63d4ecaa1afef8c2e67976a086cd698a07186cb52` |
| `data/weights_q8_manifest.txt`（旧版默认，回退） | 90,538 | `8c32fcb984d5b57b8c8edc28e9dd4a328c6f49480af48d4b47017ad9e2932fb5` |
| `data/weights.bin`（旧 BF16，保留） | 10,718,484,480 | `194434b2a4008a98e4f4758d82829fa6a2d914feaeac12c40f12b4fd8f9233ae` |
| `data/assets.bin`（未改） | 264,704,512 | `f429bf716e26fe55c6a5a615711bc58e33dcf7513016700af0eca0dde41cc707` |
| `benchmarks/reference/B1/frames.npy` | 224,870,528 | `914389bc5d512bdb7899311dff70d59b019e7cc41e7ec2c8786d5ca6911b2637` |
| 默认输出 `out_fin_3..7.bin` | 224,870,400 | `f5536c244c4f96fd34480c46c4087b5b263165f6a6ebb74a7d448d534729fca7` |

完整本地/目标机哈希见 `benchmarks/evidence/20261218_vulkan_flashdecoder/manifest.json`。

## 7. 证据目录与限制

`benchmarks/evidence/20261218_vulkan_flashdecoder/`：

- `results.json`：机读结果（基线/本机复测、最终 7 次运行、稳态中位数、GPU timestamp 分解、heap/arena、decoder 内存分解、质量、确定性、备选档、回退、失败尝试、命令、限制）。
- `manifest.json`：本地+目标机文件/SPV SHA-256 与大小；`remote_spirv_hashes.txt`/`local_spv_hashes.txt`。
- `logs/final_default_{1..7}.log`、`logs/final_default_gpuprof.log`、`logs/final_default_hashes.txt`、`logs/optional_out_staging.log`、`logs/fallback_q8old_decoder_bf16.log`、`logs/fallback_bf16_weights.log`、`logs/remote_file_hashes.txt`。
- `steady_default_raw.txt`：7 次运行的关键行汇总。
- `quality_default.json` / `quality_default.csv`、`samples_default/`（默认逐帧质量与样本）。

限制：

1. 仅验证固定 B1 几何/输入（320×240→1280×960、61 帧、scale 4、seed 42、FlashDecoder、color-fix none）；B0/B2/B3 与任意输入未测。
2. 默认 FlashDecoder 全线性 W8A16 量化输出不再与 Baseline 逐位一致；PSNR-Y 45.1903 / SSIM-Y 0.996399 通过 42.99 dB / 0.9940 门禁并 >45 dB，但低于未量化 decoder 基线 45.4233 / 0.996616（-0.233 dB/-0.000217）；如需更高质量可用备选 `weights_fdec_sel.bin`（45.2965/0.996527）或旧 manifest（~45.42）。
3. `out_frames_host` 实际位于 heap1（host-visible cached system RAM），不在 heap0 VRAM 预算内；默认已恢复 61 帧直写（最快，无拷贝）；可选 `--out-staging` 节省 210 MiB host-visible 分配但增加 ~0.038 s 拷贝且不改变 heap0。
4. KV cache 仍为 BF16（prev/new K/V 合计 58.98 MB）；INT8 KV 可再省 ~27 MB（需新增 KV 量化/反量化 shader 并重走质量门禁），未在本轮实现。
5. 未量化 decoder 回退（`weights_q8_manifest.txt`）与最终版仅用不同的 manifest 切换；`weights_q8.bin` 保持原样，`weights_fdec.bin` 为增量小文件（59.2 MB），未重写 5.96 GB 主文件。
6. 共享 arena 仍为 477 MiB（DiT high_water 496.7 MB / 99.3%），不能仅下调 `--arena-mb`；decoder-only workspace 峰值 112.5 MiB。
7. 显存口径为 `VK_EXT_memory_budget` heap0（+ arena 高水位）；目标机最终基准期间无外部 GPU 作业；未提交 git。
