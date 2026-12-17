# ReCaVSR 原生 NVIDIA CUDA 执行器：8 GB 显存低内存流式路径（B1，2026-12-18）

本文件记录在 16 GB RTX 5060 Ti 上以**模拟 8 GB 可用显存**方式验证原生 CUDA 执行器
B1（61 帧）低内存路径的结果、实现、命令、证据与限制。**未在真实 8 GB 显卡上运行**；
模拟方式是模型加载前用 `cudaMalloc` 预留占位块，使 `cudaMemGetInfo` 报告的剩余可用显存
为 7500 MiB，然后完整跑完 B1 并对比 PyTorch 冻结参考帧。

## 1. 结果摘要

| 项目 | 16 GB 全量常驻（默认） | 模拟 8 GB 低内存（自由 7500 MiB） | 旧 16 GB 基线（2026-12-17） |
| --- | --- | --- | --- |
| 模式 | `full_resident`，30 层全驻 GPU | `low_memory_streaming`，8 层驻 GPU + 22 层 host-pinned 流式 | `full_resident` |
| 稳态 model loop（2 warmup + 3 次，中位） | **7.135 s**（8.549 fps） | **8.878 s**（6.871 fps） | 7.102 s（8.589 fps） |
| 各 steady 用时 | 7.105 / 7.154 / 7.135 s | 8.844 / 8.878 / 9.031 s | 7.102 / 7.096 / 7.630 s |
| warmup 用时 | 7.151 / 7.127 s | 9.026 / 8.801 s | 7.162 / 7.696 s |
| 加载/初始化 | 12.55 s（OS 文件缓存冷暖有波动，同二进制另测 7.99 s） | 16.58 s（冷缓存；同二进制暖缓存另测 9.29 s） | 7.79 s |
| DiT / FlashDecoder 拆分（稳态中位） | 6.355 s / 0.780 s | 8.051 s / 0.826 s | 6.328 s / 0.774 s |
| 应用显式 GPU 分配峰值 | 13067.6 MiB（12.761 GiB） | **6825.3 MiB（6.665 GiB）** | 13045 MiB（12.739 GiB，旧统计未含 raw 输入） |
| 外部采样峰值（含上下文/占位块） | 14512.6 MiB | 15904.6 MiB（含 7672.0 MiB 占位块） | 14442.6 MiB |
| 外部采样应用增量峰值（峰值−启动前已用） | 13374.1 MiB | **7094.1 MiB（6.928 GiB）** | — |
| 加载后剩余自由显存 | 1809.9 MiB | **405.9 MiB**（占位后总计只剩 7500 MiB） | 1867.9 MiB |
| 稳态输出 FNV 哈希（3 次） | 3 次均 `165ab05548edfb35` | 3 次均 `165ab05548edfb35` | 3 次均 `165ab05548edfb35` |
| 输出帧 SHA-256 | `ca43f193d3831df54972062dcd360e86164dcbf1cb5aa842fa318685e6c0e94a` | 同左，**逐字节一致** | 同左 |
| PSNR-Y mean / min | **46.1797 dB / 38.1780 dB（帧 14）** | 同左，逐帧指标完全一致 | 46.18 dB / 38.18 dB |
| SSIM-Y mean / min | **0.9970078 / 0.9873760（帧 26）** | 同左，逐帧指标完全一致 | 0.9970 / 0.9874 |
| RGB-PSNR / mean_abs | 45.7390 dB / 0.75675 | 同左 | 45.74 dB / 0.75675 |
| 运行依赖 | 仅 `KERNEL32.dll`（静态 cudart） | 同左 | 仅 `KERNEL32.dll` |

结论：
- 低内存路径使用 **BF16 无损流式**（无量化），输出与旧 16 GB 常驻路径**逐字节相同**，
  3 次 steady 哈希相同，质量指标完全不变，超过 TRT FP16 门禁
  （PSNR-Y ≥ 42.99、SSIM-Y ≥ 0.994）一大截：PSNR-Y 46.18 dB、SSIM-Y 0.9970、最低帧 38.18 dB。
- 在 7500 MiB 可用显存的模拟环境下完整跑完 B1：应用显式分配峰值 6825.3 MiB（6.665 GiB，
  低于 7.5 GiB 目标），外部采样应用增量 7094.1 MiB（6.93 GiB），占位后仍剩 405.9 MiB。
- 代价：稳态比全量常驻慢约 1.74 s（+24.4%，8.878 s vs 7.135 s）；加载阶段额外把
  22 层权重（6.71 GiB）复制进 host-pinned 缓冲，暖缓存加载约 +1.5 s。同一二进制在两次
  探索性单次运行中曾录得 7.52–7.55 s（PCIe/主机内存状态影响流式开销），最终 2+3 基准
  以 8.878 s 中位数为准保守记录。

## 2. 显存分解（源内测量，`g_gpu_peak` 精确分类）

所有设备分配统一经 `gpu_alloc/gpu_free`（`native_common.cuh`）并按 `AllocCatScope` 分类
记录；发生全局峰值时快照各类别，因此表中 at-peak 各项之和等于 `gpu_peak_alloc_mib`。
raw 输入帧原先使用裸 `cudaMalloc` 未被统计，本次改为 `gpu_alloc` 并计入 `inputs`（+13.4 MiB）。
`host pinned`（输出 214.5 MiB + 流式权重 6866.5 MiB）属主机内存，不计入 GPU 显式分配。

| 类别 | 16 GB 全量常驻（MiB） | 模拟 8 GB 低内存（MiB） |
| --- | ---: | ---: |
| `dit_layer_weights_resident` | 9363.46（30 层） | 2496.92（8 层） |
| `dit_stream_slots` | 0 | 624.23（2 槽） |
| `dit_other_weights`（patch/sr/proj/LQ conv+out/条件 embedder） | 747.85 | 747.85 |
| `dit_conditioning_kv_mod_rope`（cross K/V、mod、out_mod、rope、prompt） | 186.70 | 186.70 |
| `dit_kv_caches`（30 层 retained K/V，共 66 slots） | 928.13 | 928.13 |
| `dit_workspace` | 503.61 | 503.61 |
| `lq_workspace` | 618.75 | 618.75 |
| `flash_weights` | 109.10 | 109.10 |
| `flash_kv_caches` | 93.75 | 93.75 |
| `flash_workspace` | 479.74 | 479.74 |
| `inputs`（raw 帧 13.4 + frozen noise 14.1） | 27.47 | 27.47 |
| `misc_temps`（峰值时活着的小临时缓冲区） | 9.09 | 9.09 |
| **合计 = `gpu_peak_alloc_mib`** | **13067.6** | **6825.3** |

逐层 DiT 权重（BF16）打包尺寸：**312.115 MiB/层**（`LayerWeightOffs`，256 B 对齐）：
8 个 3072×3072 矩阵（q/k/v/o 与 cq/ck/cv/co）+ 对应 bias、norm_q/norm_k/cnorm_q/cnorm_k/
norm2 w/b；FFN up/down 14336×3072 与 3072×14336 及 bias。30 层合计 9363.5 MiB。
`cross_k/v`（180 MiB）、per-layer `mod`、KV cache 不随层流式，常驻 GPU。

## 3. 低内存实现（`benchmarks/native_cuda/`）

### 3.1 权重布局与模式选择
- `dit_load` 拆成 `dit_load_nonlayer`（非层权重、conv KRSC 打包、每层 KV cache/cross KV/mod）
  与 `dit_prepare_layer_storage`（层权重槽位分配）。后者在 `flash_load`、`lq.init`、
  `dw.init`、`fw.init` 之后调用，因此可按**实际** `g_gpu_bytes` 计算剩余预算，而不是估算。
- 模式由启动参数/可用显存决定：
  - 默认自动：`free_before_load < 13.5 GiB` 进入低内存；16 GB 卡（约 15172 MiB 自由）
    自动保持原来的全量常驻路径，旧命令无需修改。
  - `--low-memory` 强制流式；`--no-low-memory` 强制全量常驻。
  - `--memory-budget-mib N` 指定低内存应用分配预算（显式 GPU 分配上限）。
  - `--simulate-free-mib N`：在模型加载前根据 `cudaMemGetInfo` 计算并 `cudaMalloc`
    一个占位块，使剩余自由显存约等于 N MiB，用于 16 GB 卡模拟 8 GB 环境。
  - 未显式给预算时低内存默认预算 7168 MiB，并夹到 `free_before_load - 512 MiB`；
    7500 MiB 模拟下自动得到预算 6988 MiB。
- 槽位计算：`slots = floor((budget - g_gpu_bytes - 48 MiB 预留) / 312.115 MiB)`；
  若 `slots >= 30` 全部常驻；否则保留 2 个双缓冲流式槽，前 `slots-2` 层永久驻 GPU，
  其余层从 host-pinned 流式加载。7500 MiB 模拟下 `slots=10` → 8 层驻留 + 22 层流式。
- 每个常驻层分配一块连续 256 B 对齐 GPU 缓冲；每个流式层分配一块同尺寸 host-pinned
  缓冲（`cudaHostAlloc` 按层分配——在 Windows 上单次申请 ~6.7 GiB 连续 pinned 会报
  `cudaErrorMemoryAllocation`，逐层 312 MiB 申请稳定）。权重从 mmap 的 safetensors
  按位复制，不转换精度、不量化。
- 层权重指针通过 `bind_layer_weight_ptrs` 从当前槽位基址重绑（所有 30 个张量指针），
  CUTLASS/kernel 看到的数值与旧路径完全相同。

### 3.2 双缓冲异步流式流水线
- 专用低优先级/非阻塞复制流 `copy_stream` + 5 个 CUDA event（2 个 `ev_ready`、
  2 个 `ev_slot_free`、1 个 `ev_step_start`）。
- `dit_stream_begin_step`：在计算流记录 `ev_step_start`，复制流等待它（保证不覆盖上一步
  仍在使用的槽），随即预取前 2 个流式层到 slot0/slot1；这部分复制与前 8 个驻留层计算
  重叠。
- 每层开始：计算流等待该槽 `ev_ready`，将 `m.layers[li]` 指针重绑到槽位后发射该层全部
  kernel。每层结束：记录 `ev_slot_free[slot]`，复制流等待后在后台把 `li+2` 层拷贝进同槽
  并记录新的 `ev_ready`。最后一个流式层之后不再发起拷贝；下一步通过 `ev_step_start`
  与上一步计算完成建立顺序，避免槽位竞争。
- 条件预计算（`dit_init_conditioning`）阶段流式层的 `ck/cv` 权重复用到 slot0：在计算流上
  `cudaMemcpyAsync` 后立即做 cross K/V GEMM；循环内每层已有 stream 同步，安全。
- 每层复制是单次 312.115 MiB `cudaMemcpyAsync(H2D)`（连续 host-pinned → 连续 GPU 槽），
  整层只需 1 个传输命令。

### 3.3 工作区/可复用性分析（未改）
按生命周期检查了 `DitWorkspace`（503.6 MiB = hidden 44.2 + tmp1..tmp6 各 44.2 +
ffn 206.4 + aux 2.8 + recycle/result ~5.5）：
- self-attention 期间同时活跃 `hidden,tmp1,tmp2,tmp4,tmp5`；FFN 期间活跃
  `hidden,tmp1,ffn,tmp6`；`tmp3` 与 `tmp6` 生命周期不重叠，`tmp2/4/5` 可与 `ffn` 复用。
  理论上可做 arena 复用节省约 0.17 GiB（约半层），但在 7500 MiB 模拟下仍不足以增加
  一个完整常驻层（需要 312 MiB，当前预算余量约 163 MiB），且会改动已验证的 kernel
  参数布局；为保持逐字节输出与最小风险，本次未改工作区布局。其余大块（LQ 历史
  `lr_buf`/`c1_buf`、DiT KV caches、Flash 缓存）均为跨帧持久状态或每步必需。
- FlashDecoder workspace 479.7 MiB、LQ workspace 618.8 MiB、Flash 权重 109.1 MiB 均保留原样。

## 4. 命令（可复现）

```powershell
# 0) 构建期资产（原始帧/frozen noise/DiT RoPE）
.venv\Scripts\python.exe benchmarks\native_cuda\prepare_assets.py --case B1

# 1) 构建（VS2022 + CUDA 12.8, sm_120, 静态 cudart, /MT；保留原 build.cmd）
benchmarks\native_cuda\build.cmd

# 2) 16 GB 默认路径（自动 full_resident，旧命令）
env -i "SystemRoot=C:\WINDOWS" "PATH=C:\Windows\System32;C:\Windows" ^
  benchmarks\native_cuda\bin\recavsr_native.exe ^
  --model-dir checkpoints --work-dir benchmarks\native_cuda\work ^
  --out-frames benchmarks\native_cuda\work\out_frames_full16gb.bin ^
  --out-json benchmarks\evidence\20261218_native_cuda_8gb\report_full16gb.json ^
  --warmups 2 --runs 3

# 3) 模拟 8 GB：加载前预留占位块使自由显存为 7500 MiB，自动进入 low_memory_streaming
env -i "SystemRoot=C:\WINDOWS" "PATH=C:\Windows\System32;C:\Windows" ^
  benchmarks\native_cuda\bin\recavsr_native.exe ^
  --model-dir checkpoints --work-dir benchmarks\native_cuda\work ^
  --out-frames benchmarks\native_cuda\work\out_frames_sim8gb_7500.bin ^
  --out-json benchmarks\evidence\20261218_native_cuda_8gb\report_sim8gb_7500.json ^
  --warmups 2 --runs 3 --simulate-free-mib 7500

# 4) 质量对比（两路输出均与冻结 PyTorch B1 参考帧比较）
.venv\Scripts\python.exe benchmarks\native_cuda\compare.py ^
  --native-frames benchmarks\native_cuda\work\out_frames_full16gb.bin ^
  --out-json benchmarks\evidence\20261218_native_cuda_8gb\metrics_full16gb.json ^
  --sample-dir benchmarks\evidence\20261218_native_cuda_8gb\samples_full16gb
.venv\Scripts\python.exe benchmarks\native_cuda\compare.py ^
  --native-frames benchmarks\native_cuda\work\out_frames_sim8gb_7500.bin ^
  --out-json benchmarks\evidence\20261218_native_cuda_8gb\metrics_sim8gb_7500.json ^
  --sample-dir benchmarks\evidence\20261218_native_cuda_8gb\samples_sim8gb_7500

# 5) 依赖与 cubin 审计
dumpbin /dependents benchmarks\native_cuda\bin\recavsr_native.exe > benchmarks\evidence\20261218_native_cuda_8gb\dependencies.txt
cuobjdump -lelf benchmarks\native_cuda\bin\recavsr_native.exe
cuobjdump -lptx benchmarks\native_cuda\bin\recavsr_native.exe
```

低内存可选显式参数：`--low-memory`、`--memory-budget-mib N`；在真实 8 GB 卡上默认
`free_before_load < 13.5 GiB` 会自动选择低内存，无需额外参数。

## 5. 证据文件（`benchmarks/evidence/20261218_native_cuda_8gb/`）

- `report_full16gb.json` / `bench_full16gb.log`：16 GB 全量常驻运行（load、warmup/steady、
  显存分类分解、外部采样、哈希）。
- `report_sim8gb_7500.json` / `bench_sim8gb_7500.log`：模拟 8 GB（7500 MiB 自由）运行
  （含占位块大小、剩余自由、层驻留/流式数量、host-pinned 权重、完整显存分解）。
- `metrics_full16gb.json` / `metrics_sim8gb_7500.json`：逐帧 PSNR-Y/SSIM-Y/RGB-PSNR/
  mean_abs/max_abs；两文件完全一致（diff 为空）。`samples_*` 为帧 0/14/30/60 并排图。
- `dependencies.txt`：`dumpbin /dependents` 仅 `KERNEL32.dll`（静态 cudart，未引入 torch/
  Python/ORT/TensorRT/cuDNN/cuBLAS）。
- `cubin.txt`：`recavsr_native.1/2.sm_120.cubin` 与 `.1.sm_120.ptx`。
- `sha256.txt`：EXE、修改源码、脚本、报告/指标/日志/文档及输出帧 SHA-256。
- 输出帧二进制较大，保留在忽略的 `benchmarks/native_cuda/work/out_frames_*.bin`；两路
  SHA-256 均为 `ca43f193d3831df54972062dcd360e86164dcbf1cb5aa842fa318685e6c0e94a`。

## 6. 限制与说明（如实记录）

1. **未在真实 8 GB 显卡上测试**：本地是 RTX 5060 Ti 16 GB；模拟仅通过占位块把
   `cudaMemGetInfo` 的可用显存压到 7500 MiB。模拟成功证明应用显式分配 6825.3 MiB、
   外部应用增量 7094.1 MiB 可在该自由显存内完成，但真实 8 GB 卡的驱动上下文/OS/桌面
   占用、WDDM 行为可能不同，仍应在 8 GB 硬件上复验。
2. 自动模式在自由显存不足 13.5 GiB 时启用流式，并把预算限制为 `free - 512 MiB`；
   例如真实 8 GB 卡若加载前自由约 7000 MiB，则预算约 6488 MiB，槽位自动降为 8（6 驻留
   +2 流式，峰值约 6.1 GiB 显式），仍有约 0.9 GiB 余量；显存更小时槽位继续减少，低于
   2 个流式槽所需空间时抛出预算不足错误而不是盲目 OOM。
3. **主机内存要求**：低内存模式把未驻留层放在 host-pinned 内存（7500 MiB 模拟下
   6866.5 MiB），另加 214.5 MiB pinned 输出；需要足够系统 RAM。本次本机 64 GB RAM，
   逐层 `cudaHostAlloc` 成功。若主机内存紧张或 pinned 分配失败，需减小驻留/流式策略或
   改用页锁定分块暂存（未实现）。
4. **性能代价**：7500 MiB 模拟下稳态 8.878 s，较全量常驻 7.135 s 慢 1.743 s（+24.4%），
   主要来自 22 层×6 步约 41.2 GiB 的 PCIe 流式传输（与驻留层/前一层计算部分重叠）。
   加载时间增加（暖缓存约 +1.5 s，冷缓存观测 16.6 s vs 12.5 s），因为需将 6.7 GiB 权重
   复制到 host-pinned 缓冲。
5. 未使用量化、未修改数值路径；输出与旧 16 GB 路径逐字节相同（SHA-256 与旧证据相同，
   指标逐位相同），确定性 3 次一致。
6. 仍为 B1 固定几何特化（30×40 token grid、60×80 latent、window 22×40）；其他 case 需
   重新编译/泛化。`--simulate-free-mib` 占位块会计入外部采样峰值（因此模拟运行
   `external_peak_used_mib` 15904.6 含 7672.0 MiB 占位），判断应用自身占用应看
   `gpu_peak_alloc_mib` 与 `external_app_delta_peak_mib`。
