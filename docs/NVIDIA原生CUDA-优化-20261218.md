# ReCaVSR 原生 NVIDIA CUDA 执行器：W8A8-G128 量化、显存压缩与速度优化（B1，2026-12-18）

本文件记录在本地 RTX 5060 Ti 16 GB（sm_120，驱动 595.97 / CUDA 13.2 驱动，编译工具链 CUDA 12.8 + VS2022）
上对原生 CUDA 执行器 B1（61 帧）的新一轮优化结果：**权重+激活 group-128 对称 INT8（W8A8-G128）
tensor-core GEMM**、**INT8 隐式 GEMM 3×3 卷积**、**attention 共享内存 swizzle**、**工作区生命周期别名**、
**条件预计算临时化**，以及 **半尺寸 INT8 层的双缓冲流式路径**。

> **未在真实 8 GB 显卡上运行。** 8 GB 验证使用加载前 `cudaMalloc` 占位块把 `cudaMemGetInfo` 报告的
> 可用显存压到 **5000 MiB（默认配置）/ 4000 MiB（最低显存配置）** 后完整跑完 B1 并校验质量；
> 详见第 5 节与 `benchmarks/evidence/20261218_native_cuda_quant/simulated_free_proof.json`。

## 1. 结果摘要（Pareto 表）

全部配置均跑 **2 warmup + 3 steady**（旧 BF16 兼容性检查为 1+1），本地 GPU 独占（`nvidia-smi`
外部占用 0–4 MiB / 0% 时计时；若外部进程占用则弃用并重跑）。B1 共 61 帧，输出 224,870,400 字节。

| 配置 | 启动参数 | 布局/层驻留 | model loop 稳态中位 | fps | DiT / Decoder 中位 | 显式 GPU 峰值 | 外部应用增量峰值 | 宿主 pinned 权重 | 质量 PSNR-Y / SSIM-Y |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **最快** | `--quant-mode int8 --no-low-memory` | 30 驻留 + 0 流式 | **5.525 s** | 11.041 | 4.744 s / 0.781 s | 7525.6 MiB（7.35 GiB） | 7756 MiB | 0 | 44.1528 / 0.995728 |
| **默认均衡**（全局默认） | 无额外参数（int8，预算 4096 MiB） | 6 驻留 + 24 流式 | **5.538 s** | 11.015 | 4.758 s / 0.779 s | **3983.8 MiB（3.89 GiB）** | 4192 MiB | 3.77 GiB | 44.1528 / 0.995728 |
| **最低显存** | `--quant-mode int8 --memory-budget-mib 3100` | 0 驻留 + 30 流式 | **5.607 s** | 10.880 | 4.827 s / 0.779 s | **3017.8 MiB（2.95 GiB）** | 3220 MiB | 4.72 GiB | 44.1528 / 0.995728 |
| 模拟 5000 MiB 自由（默认） | 无额外参数 + `--simulate-free-mib 5000` | 6 驻留 + 24 流式 | 5.536 s | 11.020 | 4.756 s / 0.780 s | 3983.8 MiB（3.89 GiB） | 4198.1 MiB | 3.77 GiB | 44.1528 / 0.995728 |
| 模拟 4000 MiB 自由（最低显存） | `--memory-budget-mib 3100 --simulate-free-mib 4000` | 0 驻留 + 30 流式 | 5.632 s | 10.831 | 4.852 s / 0.780 s | 3017.8 MiB（2.95 GiB） | 3226.1 MiB | 4.72 GiB | 44.1528 / 0.995728 |
| 旧 BF16 全量（兼容性检查 1+1） | `--quant-mode bf16 --no-low-memory` | 30 驻留 BF16 | 6.823 s | 8.940 | 6.048 s / 0.775 s | 12719.1 MiB（12.42 GiB） | 12988 MiB | 0 | 46.1797 / 0.997008 |
| 旧基线（20261218 证据） | BF16 full_resident | 30 驻留 BF16 | 7.135 s | 8.549 | 6.355 s / 0.780 s | 13067.6 MiB（12.76 GiB） | 13374 MiB | 0 | 46.1797 / 0.997008 |

各配置逐次 steady 用时 / 哈希：

| 配置 | steady wall (s) | warmup (s) | 3 次 FNV 输出哈希 | 输出帧 SHA-256 |
| --- | --- | --- | --- | --- |
| 最快 | 5.520 / 5.533 / 5.525 | 5.603 / 5.502 | `b6881e51f024e06a` ×3 | `b75cc651839f666d64a1518d1f969cdaab51ce5e2e5375bb3d3c02a18049a961` |
| 默认均衡 | 5.529 / 5.538 / 5.568 | 5.715 / 5.601 | `b6881e51f024e06a` ×3 | 同上，逐字节一致 |
| 最低显存 | 5.626 / 5.599 / 5.607 | 5.705 / 5.643 | `b6881e51f024e06a` ×3 | 同上，逐字节一致 |
| 模拟 5000（默认） | 5.522 / 5.568 / 5.536 | 5.663 / 5.528 | `b6881e51f024e06a` ×3 | 同上，逐字节一致 |
| 模拟 4000（最低显存） | 5.639 / 5.632 / 5.598 | 5.778 / 5.626 | `b6881e51f024e06a` ×3 | 同上，逐字节一致 |
| 旧 BF16 全量（1+1） | 6.823（run 1） | 6.881 | `165ab05548edfb35` | `ca43f193d3831df54972062dcd360e86164dcbf1cb5aa842fa318685e6c0e94a`（与旧证据一致） |

结论：

- **双轴同时大幅改善**：默认配置相对旧 BF16 全量基线（7.135 s / 12.76 GiB）达到
  **5.538 s（-22.4%，11.02 fps）+ 3.89 GiB 显式峰值（-69.5%）**；最快配置为 5.525 s（-22.6%，7.35 GiB）；
  最低显存配置为 **2.95 GiB 显式峰值**，速度仅比最快慢 1.5%（5.607 s）。
- **流式几乎零代价**：INT8 层大小从 312.115 MiB 降到 160.99 MiB（-48.4%），双缓冲 2 槽异步拷贝被
  每层计算完全覆盖；即使 30 层全部流式（0 驻留）也只增加 ~82 ms（默认 24 层流式仅 +13 ms）。
- **质量门禁通过且跨配置一致**：全部 5 个 INT8 配置输出 SHA-256 完全相同（`b75cc651...`），
  相对冻结 PyTorch B1 参考帧 **PSNR-Y mean = 44.1528 dB（最低帧 37.5966 dB，帧 14）/ SSIM-Y mean = 0.9957279
  （min 0.9858089）**，远高于 TRT FP16 门禁 PSNR-Y ≥ 42.99 dB / SSIM-Y ≥ 0.994
  （余量 +1.163 dB / +0.00173）；RGB-PSNR 43.8229 dB，mean_abs 0.96432，max_abs 115。相对 BF16 基线
  （46.1797 dB / 0.997008）量化损失约 2.03 dB / 0.00128，比 Vulkan 的 per-token W8A8（40.21 dB，未过门禁）
  高 3.94 dB。
- **旧 BF16 路径保持可用且逐字节一致**：`--quant-mode bf16 --no-low-memory` 输出 SHA-256 仍为
  `ca43f193...e0e94a`（与 20261218 旧证据逐字节一致）；由于 attention swizzle 与工作区别名，其速度从
  7.135 s 提升到 6.823 s、显存从 12.76 GiB 降到 12.42 GiB。
- 依赖仍仅 `KERNEL32.dll`（静态 cudart，无 torch/Python/ORT/TensorRT/cuDNN/cuBLAS）。
- 说明：本轮量化输出与 BF16 基线**不逐字节相同**（`b75cc651...` vs `ca43f193...`），但同一二进制在
  16 GB 全量驻留、4096 MiB/3100 MiB 流式、模拟 5000/4000 MiB 自由以及多次 steady 运行下输出完全逐字节一致，
  确定性成立。

## 2. 显存分解（`g_gpu_peak` 精确分类，MiB）

| 类别 | 旧 BF16 全量基线 | INT8 最快（30 驻留） | **INT8 默认（6 驻留 + 24 流式）** | **INT8 最低显存（0 驻留 + 30 流式）** |
| --- | ---: | ---: | ---: | ---: |
| `dit_layer_weights_resident` | 9363.5 | 4829.7 | 965.9 | 0 |
| `dit_stream_slots` | 0 | 0 | 322.0 | 322.0 |
| `dit_other_weights`（conv/投影/emb 等） | 747.8 | 316.7 | 316.7 | 316.7 |
| `dit_conditioning_kv_mod_rope` | 186.7 | 182.7 | 182.7 | 182.7 |
| `dit_kv_caches`（30 层 retained K/V，66 槽） | 928.1 | 928.1 | 928.1 | 928.1 |
| `dit_workspace` | 503.6 | 287.3 | 287.3 | 287.3 |
| `lq_workspace` | 618.8 | 530.3 | 530.3 | 530.3 |
| `flash_weights` | 109.1 | 109.1 | 109.1 | 109.1 |
| `flash_kv_caches` | 93.8 | 93.8 | 93.8 | 93.8 |
| `flash_workspace` | 479.7 | 220.3 | 220.3 | 220.3 |
| `inputs`（raw 帧 + frozen noise） | 27.5 | 27.5 | 27.5 | 27.5 |
| `misc_temps`（峰值时小临时） | 9.1 | 0 | 0 | 0 |
| **合计 = `gpu_peak_alloc_mib`** | **13067.6** | **7525.6** | **3983.8** | **3017.8** |
| 外部应用增量峰值（含驱动/上下文 ~208 MiB） | 13374.1 | 7756 | 4192 | 3220 |

主要压缩手段：

1. **DiT 每层权重 INT8-G128 布局**：312.115 MiB → **160.99 MiB**（-48.4%）：8 个 3072×3072 矩阵
   （q/k/v/o/cq/ck/cv/co）、FFN up [14336×3072]、FFN down [3072×14336] 全部 int8（1 B/权重），
   每输出通道每 128 个 K 一个 FP32 scale（每层 4.875 MiB），bias/norm 仍 BF16。
   30 层合计 4829.7 MiB（旧 9363.5）。
2. **LQ4xProj 卷积权重量化 + 隐式 GEMM**：conv1/conv2 权重从 BF16 566 MiB 降至 INT8+scale 约 292 MiB；
   且条件预计算权重（time/text/proj/prompt ~177 MiB）不再常驻：INT8 模式下在分配层槽/工作区之前作为临时
   buffer 加载并释放（`dit_init_conditioning_q`），跨层 cross-K/V 权重按层现量化到 19 MiB 复用缓冲区，
   因此不进入稳态峰值。`dit_other_weights` 747.8 → 316.7 MiB。
3. **工作区别名/收缩**：
   - `dit_workspace` 503.6 → 287.3 MiB：INT8 路径把 FFN 按 2 帧（M=2400）分块，FFN 中间
     [2400][14336] BF16（68.8 MiB）与 GELU+量化的 int8（34.4 MiB）别名进 attention 阶段 5 槽池中
     死掉的 tmp2..tmp4 区域；O/CO/FFN-down 的 residual+gate 融合进 INT8 GEMM epilogue，去掉 tmp6 与
     residual kernel；`aq`/`ffn_q` 量化缓冲全部复用。
   - `lq_workspace` 618.8 → 530.3 MiB：conv1 gather/out、conv2 gather/out 与 lq_out 的 `lq_aq`+`tokens_out`
     按阶段别名进一个 86 MB scratch；融合 `gather_quant_g128` 去掉 BF16 gather2（78.6 MiB）与 gather1
     （29.5 MiB）中间缓冲。
   - `flash_workspace` 479.7 → 220.3 MiB：按 prelude/backbone → refine → spatial 阶段严格顺序，
     把 27 个缓冲别名进 3×[rf][512] + 2×[rf][2048] 的 206.25 MiB arena。
4. **主机内存**：INT8 流式层 host-pinned 每层 160.99 MiB（默认 24 层 3.77 GiB；最低显存 30 层 4.72 GiB），
   输出 pinned 214.5 MiB；主机需相应 RAM（本机 64 GB）。
5. **未压缩项**：DiT KV cache 928.1 MiB（最大剩余项）、cross-K/V 182.7 MiB、FlashDecoder 权重 109.1 MiB
   与工作区/激活仍为 BF16。若后续把 retained KV cache 量化为 per-token/head INT8（预计再省 ~450 MiB，
   最低峰值可到 ~2.5 GiB）、量化 cross-K/V/Flash 权重，可继续下探；本轮为质量余量与风险控制未做。

## 3. 速度分解（最终默认配置，`--profile` 1+1，单次 steady 桶汇总）

`prof_final.log`（总 steady ≈ 5.6 s；`dit` 4.758 s + `dec` 0.779 s）主要桶：

| 类别 | 调用次数 | 总耗时 (ms) | 说明 |
| --- | ---: | ---: | --- |
| `dit_self_attn` | 180 | 1433.0 | 30 层×6 步；旧 1635.8，shV swizzle 去掉转置写 16 路 bank conflict 后 -12.4% |
| INT8 GEMM 合计（6 个 shape 桶） | 1560 | 2506.6 | M2400 N3072 K14336 res 728.8；M2400 N14336 K3072 725.0；M2400 N3072 K3072 376.2；M7200 N3072 K3072 280.6；M2400 N3072 K3072 res 230.8；M7200 N3072 K3072 res 165.2 |
| INT8 conv1/conv2（`i8conv`） | 31 / 16 | 284.9 / 170.1 | 旧 CUTLASS BF16 conv 425.4 / 238.8–244；9.19 / 10.63 ms/次 vs 13.72 / 14.93–15.24 |
| `dit_cross_attn` | 180 | 109.3 | 旧 162.2（swizzle 后 -33%） |
| `i8gelu` + `i8quant` + `i8gather` | 240+960+47 | 58.0 + 54.1 + 8.0 | GELU+量化和激活量化已融合/向量化；LQ gather+量化融合 |
| DiT 小矩阵 BF16 GEMM（patch/sr_proj/proj_out/lq_out） | ~20 | ~20 | 保持 BF16（对质量敏感或 K=192/48 小形状） |
| DiT 其余（LayerNorm/RMSNorm+RoPE/cache copy/launch 间隙等） | — | ~115 | 残差项 |
| FlashDecoder 合计（`dec`） | — | 779.5 | BF16 GEMM ~293 ms + `flash_attn` 323.5 ms（rf 230.5 / bb 93.0）+ 其余 ~163 ms |

相对旧基线（DiT 6.355 s / dec 0.780 s）：

- DiT GEMM（旧 CUTLASS BF16 合计 ~3.59 s）→ INT8 GEMM **2.51 s**（v2 128×128 CTA 实测 70–85 TFLOPS，
  旧 BF16 CUTLASS ~50 TFLOPS；微基准：BF16 mma 48.46 TFLOPS、FP8 e4m3 101.4 TFLOPS、INT8 s8 193.75 TOPS）。
- self-attn 1.64 → **1.43 s**，cross-attn 0.162 → **0.109 s**，conv 合计 0.67 → **0.455 s**。
- FlashDecoder（0.779 s）未量化，保持 BF16 质量；其注意力 swizzle 与工作区别名已继承，速度与旧基本持平。
- 在完整 B1 上，INT8 默认配置比 20261218 旧原生 CUDA BF16 全量基线快 **1.597 s（-22.4%）**，
  显存峰值低 **9.08 GiB（-69.5%）**。

## 4. 实现要点（均在 `benchmarks/native_cuda/`）

- **`quant_gemm.cuh`（新增）**：
  - 权重：`[N][K]` int8 行主序 + 每输出通道每 128-K-group 的 FP32 scale `[N][K/128]`；主机端多线程
    （`std::thread`，按行/组）对称量化 `max_abs/127`，舍入到最近整数并 clamp [-127,127]。
  - 激活：`quantize_act_g128_kernel`（每行一块，8 warps，每 warp 处理一个 128 组；32 lanes×4 bf16，
    向量化 `uint2` 读取与 `uint32` 写 4×int8，warp shuffle 求组 max）；`gelu_quant_g128_kernel` 将
    GELU(tanh)（保持 BF16 舍入边界）与按组量化融合；`gather_quant_g128_kernel` 将时序 gather 与量化融合。
  - **INT8 GEMM v2**（`int8_gemm_v2_kernel`）：`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`；
    CTA tile 128×128×64，8 warps（2×4），warp tile 64×32（MT=4×NT=4），2 级 `cp.async.cg`（16 B，
    越界 `src-size=0` 零填充）；共享内存行步长 80 B 填充 + `ldmatrix.x4/x2` 无 bank conflict；
    CTA 顺序按 8 个 M-tile 分带 swizzle 提高 L2 复用（消除大 K 形状的 2× 退化）；
    每 128 K 将 int32 group 累加乘 `a_scale[row,g]*w_scale[col,g]` 累加到 FP32 累加器；
    epilogue 可融合 bias、BF16 舍入、(residual + gate*out) 更新，语义与 `residual_gate_kernel` 一致。
  - **INT8 conv3x3**（`int8_conv3x3_kernel`）：对 KRSC 打包权重（`[O][3][3][4*C]`；与旧 BF16 打包一致）
    按行/128 组量化；输入为 NHWC `[H*W][4*C]` int8 + 每像素每 128 通道 scale；隐式 im2col
    通过 `conv_load_tile` 在 `cp.async` 时按 (kh,kw) 偏移与 pad=1 边界谓词从 int8 NHWC 直取，
    复用 128×128×64 INT8 GEMM 计算与按组 scale 重缩放（激活 scale 按目标像素查 `sRowInfo` 映射到输入像素）。
- **`dit.cuh`**：INT8 层布局 `make_layer_weight_offs(true)`（160.99 MiB/层，含 scale/bias/norm）；
  `quantize_layer_weights_from_st`（宿主机量化后一次 H2D 或直接写入流式 pinned 缓冲）；
  `dit_init_conditioning_q`（条件权重临时化 + 每层 cross-KV 权重现量化到 19 MiB 复用 GPU 缓冲）；
  `dit_step_int8`（语义与原 step 相同：norm→quant→QKV→RoPE→self-attn→cache commit→O 残差融合→cross→
  FFN 2 帧分块 up→gelu+quant→down 残差融合→out norm/proj_out）；`LqRunner` INT8 路径复用
  `launch_gather_quant_g128` + `launch_int8_conv3x3` 与 scratch 别名；`DitWorkspace::init(int8)` 5 槽池。
- **`attn.cuh`**：`shv_pair_swz` 将 shared V 转置布局的 key-pair 索引按 `(dim>>3)&15` 异或，
  写转置由 16 路 bank conflict 降为 ≤2 路，PV 的 uint32 pair 读取保持无冲突（数学结果逐位不变）；
  `flash_attn_kernel` 增加 `__launch_bounds__(128, 4)` 把寄存器压回 128，保持 4 CTA/SM（16 warps/SM）。
- **`flash.cuh` / `dit.cuh` 工作区**：按阶段生命周期别名（见第 2 节），所有别名均经完整 B1 质量与逐字节哈希验证。
- **`recavsr_native.cu` / 默认参数**：
  - `--quant-mode int8|bf16`，默认 **`int8`**；默认 int8 走 `low_memory_streaming`，默认预算
    **4096 MiB**（可用显存不足时夹到 `free-512 MiB`），自动按 `(budget - 现有分配 - 48 MiB)/160.99 MiB`
    计算 layer 槽（≥30 全驻留，否则 2 个流式槽 + 其余驻留）。
  - `--no-low-memory`：INT8 30 层全驻留（最快，7.35 GiB）。
  - `--memory-budget-mib N`：显式预算；**N=3100** 时 0 驻留 + 30 层流式（2.95 GiB）。
  - `--simulate-free-mib M`：加载前 `cudaMalloc` 占位使可用显存 ≈ M MiB。
  - `--quant-mode bf16` 保留旧 BF16 路径（可用 `--low-memory`/`--no-low-memory`/预算），输出逐字节一致。
  - `--profile`：CUDA event 分桶计时（仅调试用，默认关）。

## 5. 模拟 8 GB 验证（**未在真实 8 GB 硬件运行**）

`simulated_free_proof.json` + `report_final_sim5000.json` / `report_final_sim4000.json`：

| 项目 | 默认配置（6 驻留+24 流式） | 最低显存配置（0 驻留+30 流式） |
| --- | ---: | ---: |
| 加载前 `cudaMemGetInfo` 自由（本地 16 GB 卡） | 15172.0 MiB | 15172.0 MiB |
| 占位块大小 `dummy_reserved_mib` | 10172.0 MiB | 11172.0 MiB |
| 占位后自由 `device_free_before_load_mib` | **5000.0 MiB** | **4000.0 MiB** |
| 显式分配峰值 `gpu_peak_alloc_mib` | 3983.8 MiB（3.89 GiB） | 3017.8 MiB（2.95 GiB） |
| 加载后自由 `device_free_after_load_mib` | 801.9 MiB | 773.9 MiB |
| 外部起始已用 `external_start_used_mib`（含占位块） | 11310.6 MiB | 12310.6 MiB |
| 外部峰值已用 `external_peak_used_mib` | 15508.6 MiB | 15536.6 MiB |
| 外部应用增量峰值 `external_app_delta_peak_mib` | 4198.1 MiB | 3226.1 MiB |
| 采样最小自由 `external_min_free_mib` | 801.9 MiB | 773.9 MiB |
| 稳态 3 次中位 / FNV 哈希 | 5.536 s，`b6881e51f024e06a` ×3 | 5.632 s，`b6881e51f024e06a` ×3 |
| 输出帧 SHA-256 | `b75cc651...49a961`（与无模拟一致） | `b75cc651...49a961`（与无模拟一致） |

说明：占位块在模型加载前分配，因此 `cudaMemGetInfo` 报告的可用显存等于目标值；外部应用增量峰值
（约 4.20 GiB / 3.23 GiB）已包含 CUDA 驱动/上下文等追踪外开销（比显式 `gpu_peak_alloc` 多约 208–214 MiB）。
在 5000 MiB / 4000 MiB 自由条件下完整跑完 61 帧且质量逐字节一致。**真实 8 GB 显卡的驱动/桌面/WDDM 行为
可能不同，仍需在 8 GB 硬件复验。**

## 6. 失败/否决的尝试与发现（如实记录）

1. **在 W8A8-G128 中同时量化非层线性投影 `sr_proj` / `proj_out` / `lq_out`**：
   PSNR-Y 从 44.10 dB 跌到 **42.5820 dB**、SSIM-Y 0.994233（PSNR 未过 42.99 门禁），故回退为 BF16
   （仅多占 ~20 MiB、~20 ms）；说明输出投影和 LQ token 路径量化敏感，必须保持 BF16。
2. **W8A8 per-token 方案（参考 Vulkan 结果 40.21 dB 未过门禁）**：因此 CUDA 采用 **group-128 双向
   per-group scale（权重+激活）**，质量 44.15 dB 通过门禁；未再实现纯 per-token 版本。
3. **W8A16 权重反量化路径**：微基准显示 BF16 tensor core 峰值 48.46 TFLOPS 已与 CUTLASS BF16 实际吞吐
   （~50 TFLOPS）相当，权重反量化只会省显存而不会带来 GEMM 加速，而 W8A8-G128 已过质量门禁且 INT8
   tensor core 峰值 193.75 TOPS（4×），故主线选 W8A8-G128；W8A16 作为未来若需 >45 dB 的备选（参考 Vulkan
   W8A16 45.54 dB）。FP8 e4m3 峰值 101.4 TFLOPS（2×BF16）不如 INT8，也未采用。
4. **self-attention 8 行 query tile（BSH=8、256 线程、20 spatial tile）**：希望减半 K/V 流量，
   实测 self-attn 1420 → **1478 ms**（key 窗口 union 增大带来额外计算，且在线 softmax 分块变化导致哈希变化），
   总时间 5.943 → 5.996 s，已回退到 BSH=4。
5. **QK^T 8 个 nt 累加器循环互换做 ILP**：ptxas 寄存器从 self 175 / cross 168 / flash 128 暴涨到
   255（spill 32–40 B）/ 251 / 206；flash 占用率从 4 CTA/SM 掉到 2 CTA/SM，flash attn 从 322 → 493 ms；
   即使 self 略快也净亏，已回退。仅保留 `__launch_bounds__(128,4)` 修复 flash 占用率。
6. **128×128 CTA tile（v2）与无重缩放诊断**：无组重缩放时纯 INT8 kernel 达 86–114 TFLOPS，
   带 group-128 int32→FP32 重缩放为 68–85 TFLOPS；再增大 tile 受 255 寄存器上限限制（例如 256×128
   需要 256+ 累加器寄存器），未强行尝试；group=256 可减半重缩放/scale 内存，但质量余量仅 1.16 dB，未冒险。
7. **未量化项**：DiT KV cache（928 MiB）、cross-K/V（183 MiB）、FlashDecoder（权重 109 MiB + 工作区）
   仍未量化；FlashDecoder 保持 BF16/FP32-cast 以保证质量，速度停在 ~0.78 s。
8. 观测到非独占 GPU 时会因 WDDM 分页导致加载/暖机 2–10× 变慢与外部峰值顶满；本文所有计时均在
   `nvidia-smi` 外部占用 0–4 MiB / 0% 时采集，受污染运行已丢弃重测。

## 7. 复现命令（PowerShell / cmd）

```bat
:: 0) 资产（若尚未生成）
.venv\Scripts\python.exe benchmarks\native_cuda\prepare_assets.py --case B1

:: 1) 构建（静态 cudart /MT，CUTLASS 仅编译期头文件）
benchmarks\native_cuda\build.cmd
dumpbin /dependents benchmarks\native_cuda\bin\recavsr_native.exe > benchmarks\evidence\20261218_native_cuda_quant\dependencies.txt
cuobjdump -lelf benchmarks\native_cuda\bin\recavsr_native.exe
cuobjdump -lptx benchmarks\native_cuda\bin\recavsr_native.exe

:: 2) 默认均衡配置（int8 W8A8-G128 + 4096 MiB 流式，6 驻留 + 24 流式）
env -i "SystemRoot=C:\WINDOWS" "PATH=C:\Windows\System32;C:\Windows" ^
  benchmarks\native_cuda\bin\recavsr_native.exe ^
  --model-dir checkpoints --work-dir benchmarks\native_cuda\work ^
  --out-frames benchmarks\native_cuda\work\out_final_default.bin ^
  --out-json benchmarks\evidence\20261218_native_cuda_quant\report_final_default.json ^
  --warmups 2 --runs 3

:: 3) 最快配置（30 层全驻留 INT8）
... --no-low-memory --out-json ...\report_final_fastest.json --warmups 2 --runs 3

:: 4) 最低显存配置（0 驻留 + 30 流式，预算 3100 MiB）
... --memory-budget-mib 3100 --out-json ...\report_final_minmem.json --warmups 2 --runs 3

:: 5) 模拟 8 GB 证明（默认 + 可用 5000 MiB；最低显存 + 可用 4000 MiB）
... --simulate-free-mib 5000 --out-json ...\report_final_sim5000.json --warmups 2 --runs 3
... --memory-budget-mib 3100 --simulate-free-mib 4000 --out-json ...\report_final_sim4000.json --warmups 2 --runs 3

:: 6) 质量（与冻结 PyTorch B1 reference frames.npy 对比；五路输出 SHA-256 相同）
.venv\Scripts\python.exe benchmarks\native_cuda\compare.py ^
  --native-frames benchmarks\native_cuda\work\out_final_default.bin ^
  --out-json benchmarks\evidence\20261218_native_cuda_quant\metrics_final_default.json ^
  --sample-dir benchmarks\evidence\20261218_native_cuda_quant\samples_default

:: 7) 旧 BF16 模式兼容性（逐字节等于旧基线 ca43f193...）
... --quant-mode bf16 --no-low-memory --out-frames ...\out_bf16old.bin --warmups 1 --runs 1
sha256sum ...\out_bf16old.bin

:: 8) 分桶 profile（可选）
... --profile --warmups 1 --runs 1
```

## 8. 证据文件（`benchmarks/evidence/20261218_native_cuda_quant/`）

- `report_final_default.json` / `bench_final_default.log`：默认均衡（int8，预算 4096 MiB，6+24 流式）。
- `report_final_fastest.json` / `bench_final_fastest.log`：最快（30 驻留）。
- `report_final_minmem.json` / `bench_final_minmem.log`：最低显存（预算 3100 MiB，0+30 流式）。
- `report_final_sim5000.json` / `bench_final_sim5000.log`、`report_final_sim4000.json` / `bench_final_sim4000.log`：
  模拟可用显存 5000 / 4000 MiB 的完整 B1 运行（含占位块、加载后自由、外部峰值/最小自由）。
- `pareto_summary.json`：三档 + 两个模拟配置的汇总（速度、显存分类、外部增量、质量、门禁）。
- `simulated_free_proof.json`：模拟 8 GB 证明汇总（占位块、自由、显式峰值、外部增量、最小自由、哈希）。
- `metrics_final_{default,fastest,minmem,sim5000,sim4000}.json`、`per_frame_metrics_default.csv`：
  逐帧 PSNR-Y/SSIM-Y/RGB-PSNR/mean_abs/max_abs 及汇总（五路输出字节一致，指标相同）。
- `samples_default/compare_frame_{00,14,30,60}.png`：默认配置与冻结参考的并排样本。
- `prof_final.log`：默认配置 `--profile` 分桶（GEMM/conv/attention/量化桶明细）。
- `dependencies.txt`（仅 `KERNEL32.dll`）、`cubin_elf.txt` / `cubin_ptx.txt`（sm_120 cubin + PTX 列表）、
  `cubin_sha256.txt`（嵌入 cubin/PTX 的 SHA-256）。
- `build_final.log`：最终构建日志；`report_bf16old.json` / `bench_bf16old.log`：旧 BF16 逐字节兼容验证。
- `weights_sha256.txt`、`sha256.txt`：权重、EXE、cubin、源码、脚本、文档、证据与输出帧的 SHA-256 清单。
- 大的输出帧二进制保留在忽略目录 `benchmarks/native_cuda/work/out_final_default.bin`
  （其余配置输出已在核对 SHA-256 后清理；五路 SHA-256 均为 `b75cc651...49a961`）。

## 9. 哈希（详见 `sha256.txt`）

| 对象 | SHA-256 |
| --- | --- |
| `benchmarks/native_cuda/bin/recavsr_native.exe` | `15caa7918948b19214b77d019512d7557dc72281367b80e46d6d26fb509b77ab` |
| `quant_gemm.cuh` | `bb31114e3b73fab46dba30dce5c4500b860910a5231d817ec2ebf69749b941db` |
| `dit.cuh` | `03e981f0d18df2c4784d95380270e314f14db9e164dfd8ce4029b14e13d64565` |
| `attn.cuh` | `2711c03e999f84169475f0805bc4ad3674f63fe70c95094121672dd745b436e7` |
| `flash.cuh` | `9719a199b1c74df7745971f727daf7bc523cd6142a098f9c4a0193de9b5baed0` |
| `native_common.cuh` | `db47b5073a86538c3d576da5022b745682f7d04561c78b27c16bb1e311a2a9da` |
| `kernels.cuh` | `647515ffdc0126752b917cd968ee83b989b238ad5d617ecc794b6b1cd39b377d` |
| `cutlass_ops.cuh` | `477a47a314a8ee7fe480adde5442be79bd2617b14d75b59a12aca8ba22557136` |
| `recavsr_native.cu` | `94b5f829143a4580d92773897ed86455babec086f2435725921922c438a2e708` |
| `build.cmd` | `ce2c45df602d31ccce85c12305a93687a5dcb00e014a6211a5a3ea74a0f8700f` |
| `compare.py` | `04624529830a0f461b08976e2605d37784ecf399bf269c5d797373be28c29a85` |
| `checkpoints/transformer.safetensors` | `a43bc91689de37d286bfb1068e90049b2e121bbabb1cf4e6f5e9a801107e23ae` |
| `checkpoints/flashdecoder.safetensors` | `f4feb3e7b0b65f98e15bb709a1ba28dfaada7c06bf7fc0ce4cdbcb58803034e8` |
| `checkpoints/prompt.safetensors` | `325ee3b5ec7d8bd43bc7ab186be5272dec0877c04e7c01a46fd0893260c9c6a5` |
| 最终 INT8 输出帧（五配置一致） | `b75cc651839f666d64a1518d1f969cdaab51ce5e2e5375bb3d3c02a18049a961` |
| 旧 BF16 输出帧（兼容性检查） | `ca43f193d3831df54972062dcd360e86164dcbf1cb5aa842fa318685e6c0e94a` |
| 冻结参考 `benchmarks/reference/B1/frames.npy` | 见 `metrics_final_default.json` 的 `ref_sha256` |

Cubin 列表：`recavsr_native.1.sm_120.cubin`、`recavsr_native.2.sm_120.cubin`；PTX：`recavsr_native.1.sm_120.ptx`；
依赖：仅 `KERNEL32.dll`。

## 10. 限制与说明

1. **无真实 8 GB 硬件**：仅用占位块模拟 5000/4000 MiB 可用显存；真实 8 GB 卡的驱动上下文、桌面/WDDM
   行为可能不同，仍需实机复验。
2. **主机内存**：低显存模式依赖 host-pinned 层缓冲（默认 3.77 GiB，最低显存 4.72 GiB）+ 输出 pinned 214.5 MiB；
   本机 64 GB RAM。主机内存紧张时需增大预算/减少流式层。
3. **质量**：PSNR-Y 44.1528 dB / SSIM-Y 0.9957279，通过门禁（42.99 / 0.994）但低于 BF16 基线
   （46.1797 / 0.9970078，约 -2.03 dB / -0.00128），也低于 Vulkan W8A16 参考 45.54 dB；若需要 >45 dB，
   可用 `--quant-mode bf16`（6.82 s，12.42 GiB）或后续实现 W8A16/混合精度路径。
4. **量化输出非逐字节等于 BF16 基线**（SHA 不同），但五配置及多次运行逐字节一致、FNV 哈希一致。
5. **B1 固定几何特化**（30×40 token、60×80 latent、window 22×40、61 帧块调度）；其他 case 需重新特化/验证。
6. **FlashDecoder 仍为 BF16**：占总时间 ~0.78 s；未量化以保质量。DiT KV cache/cross-KV 未量化。
7. **加载时间**：约 18–20 s（含 30 层 INT8 主机端多线程量化与权重读取/拷贝；与旧 BF16 全量 12–13 s
   相比略增，冷文件缓存波动），不属于稳态计时；权重不预先生成量化文件，保持检查点单一份来源。
8. **测量条件**：本地 RTX 5060 Ti 为桌面共享卡；外部进程占用时会触发 WDDM 分页使加载/运行严重变慢，
   所有最终数据均在 `nvidia-smi` 外部占用 0–4 MiB / 0% 时采集并核对外部峰值与 `min_free`。
