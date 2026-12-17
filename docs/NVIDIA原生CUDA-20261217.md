# ReCaVSR 原生 NVIDIA CUDA 执行器（B1，2026-12-17）

本文件记录第二阶段 NVIDIA 原生 CUDA 执行器的实现、验证与证据。目标机：Windows 11，
NVIDIA GeForce RTX 5060 Ti 16 GB（CC 12.0 / sm_120），驱动 595.97，CUDA 12.8 nvcc，
CUTLASS 3.9.2 仅编译期头文件。推理 EXE 运行期只依赖 Windows 与 NVIDIA 驱动。

## 1. 结果摘要（B1，61 帧，seed 42，frozen reference noise）

| 项目 | 结果 |
| --- | --- |
| 原生执行器 | `benchmarks/native_cuda/bin/recavsr_native.exe`（sm_120，静态 cudart，/MT） |
| 稳态 model loop（2 warmup + 3 次，中位数） | **7.102 s**（4.839 fps；各次 7.102/7.096/7.630 s） |
| 拆阶段（中位 run） | LQ4xProj + DiT 6 步：6.328 s；FlashDecoder 16 步 + 输出转换/拷贝：0.774 s |
| 对比目标 | ≥ TensorRT FP16 13.572 s（4.495 fps），快 1.91×；也快于 PyTorch BF16 12.606 s |
| 加载/初始化 | 7.79 s（读取/上传 10.6 GB BF16 transformer + FlashDecoder + prompt + conditioning/cross-KV 预计算 + workspace） |
| 显存 | 显式峰值分配 12.74 GiB；外部采样峰值 14442.6 MiB，最低剩余 1867.9 MiB（16 GB 内无 OOM） |
| 质量（对比冻结 PyTorch B1 帧） | **PSNR-Y 46.18 dB（σ 1.9），最低帧 38.18 dB（帧 14），SSIM-Y 0.9970，RGB-PSNR 45.74 dB，mean_abs 0.757** |
| 确定性 | 3 次 steady 输出 FNV 哈希完全相同（`165ab05548edfb35`）；与早前同配置运行一致 |
| 依赖审计 | `dumpbin /dependents`：仅 `KERNEL32.dll`；无 torch/Python/ORT/TensorRT/cuDNN/cuBLAS/nvml 运行库 |

质量高于 TRT FP16（42.99 / 0.9940 / min 37.20）与 TRT FP32*（43.22），与 ONNX FP16
（45.24）同档略优；最低帧 38.18 dB 略低于 ONNX FP16 的 38.42 dB，高于 TRT FP16 的 37.20 dB。
逐帧指标、样本对比图（帧 0/14/30/60 左右并排）见
`benchmarks/evidence/20261217_native_cuda/`。

## 2. 计算图边界与输入输出契约

- **视频解码/编码不在推理 EXE 内**（与基线脚本一致的 Python/OpenCV/PyAV 边界）。
- 输入边界：`prepare_assets.py` 从 `assets/bench/demo_2.mp4` 导出原始 RGB 帧
  `frames_b1.bin`（uint8 `[61,240,320,3]`），并从 `benchmarks/reference/B1/noise` 导出
  frozen FP32 noise（原生内部布局 `[T,48,60,80]`，`T=6` prefix / `T=2` body），以及
  DiT RoPE 查表（`rope_dit.bin`，由 `RollingRoPE` 精确导出，含 spatial pair cos/sin 与
  temporal pair cos/sin）。Python 仅用于构建期准备与结果对比，不是 EXE 运行依赖。
- **EXE 内完成的模型数学**：
  - LQ 预处理：uint8 原始帧 → 4× 线性 resize（与 cv2 对齐的半像素坐标+round-half-up；
    在少数像素与 OpenCV 固定点实现差 ±1 LSB，见 §5）→ `/127.5-1` → BF16 → 16×16
    pixel-unshuffle 到 `[T,60,80,768]`；后续 block 的历史帧复制/padding 也在 EXE 内。
  - 完整 `LQ4xProj` 两级因果 Conv3d（时间 stride 2、kernel (4,3,3)，空间 stride 1/2；
    CUTLASS BF16 implicit GEMM conv + bias）、ChannelRMSNorm + SiLU、out_proj。
  - DiT 30 层：patch_embedding（im2col + BF16 GEMM）、`sr_proj` recycle、FP32 LayerNorm
    + modulation、QKV/O 投影、RMSNorm（Q/K）、spatial RoPE、paired local self-attention
    （window 22×40，物理 KV slot + static_kv_router 最近帧/anchor 保留，rolling RoPE）、
    cross-attention（固定 prompt 的 K/V 预计算在 EXE 初始化时由原生 GEMM+RMSNorm 完成）、
    GELU(tanh) FFN、gated residual、output norm/proj_out、noise 减法与 recycle；
    6 次 DiT step（prefix 6 latent + 5×body 2 latent）= 16 latent 帧。
  - FlashDecoder-S 完整 12 层 backbone + 2 层 temporal refinement：latent 反归一化
    （与 PyTorch BF16 mean/std 边界一致）、LR stem + early/late 投影、GQA 8/2 local
    attention（window 24×24，3D RoPE，2/8 帧 streaming KV 窗口与重排）、SwiGLU FFN、
    temporal projection/permutation、spatial projection + pixel shuffle；16 次 latent-step
    输出 1+15×4=61 视频帧；clamp + round-to-nearest-even 转 uint8 在 EXE 内完成。
- 输出：`out_frames.bin`（uint8 `[61,3,960,1280]` CHW RGB）以及 JSON 报告
  （load/各 run 时间、哈希、外部显存采样）。`compare.py` 转为 NHWC 后用
  `benchmarks/scripts/common.py::compare_videos` 计算 PSNR-Y/SSIM-Y 等指标。

## 3. 实现结构（`benchmarks/native_cuda/`）

```text
build.cmd                  # VS2022 vcvars + nvcc 12.8 -arch=sm_120 --cudart=static /MT + CUTLASS 3.9.2
recavsr_native.cu          # 主程序、权重/资产加载、benchmark/计时/显存采样、JSON/帧输出
native_common.cuh          # mmap safetensors 解析、GPU 分配、BF16 工具、dump 工具
kernels.cuh                # resize/unshuffle、conv gather、RMSNorm/LayerNorm、RoPE、激活、输出转换等
cutlass_ops.cuh            # CUTLASS BF16 GEMM/3x3 conv + 融合 bias epilogue
attn.cuh                   # 手写 PTX mma.m16n8k16 flash-attention：DiT paired local / cross / Flash GQA local
dit.cuh                    # DiT 权重/conditioning/LQ4xProj/30 层 step
flash.cuh                  # FlashDecoder 权重/workspace/streaming step
prepare_assets.py          # 构建期：导出原始帧、frozen noise、RoPE 表
compare.py                 # 质量对比（common.py 指标）与样本图
validate_stages.py         # 开发期逐 stage 对照 PyTorch（可选）
dump_flash_ref.py          # 开发期 FlashDecoder 逐 stage 参考
```

关键数值边界（均按 PyTorch eager 参考路径核对）：

- Transformer 权重/激活为 BF16，GEMM 使用 CUTLASS BF16 tensor core + FP32 accumulator，
  bias 在 epilogue 中于 FP32 累加后与结果一起舍入 BF16；所有大矩阵 Linear 与 PyTorch
  `F.linear` 在测试形状上逐位一致。
- LayerNorm 在 FP32 进行，modulation（`scale_shift_table + timestep_proj.float()`）保持
  FP32；output modulation 的 BF16 add 舍入也按 PyTorch 路径保留。
- DiT self-attention Q/K RMSNorm 输出先舍入 BF16，再做 spatial/temporal RoPE（FP32 乘加）
  并舍入 BF16；softmax 采用 online 形式，`exp2` + `log2e` 缩放，概率在 PV 前舍入 BF16，
  与参考 Triton kernel 的舍入边界一致；attention 输出在 FP32 归一化后舍入 BF16。
- `lq_proj` 的 Conv3d 权重在加载时重排为 CUTLASS KRSC（时间 4 帧折叠进输入通道），
  conv 输出 FP32 累加+bias 舍入 BF16，再做 FP32 ChannelRMSNorm 与 SiLU（保留中间 BF16）。
- FlashDecoder master 权重 FP32，在加载时把 Linear 权重/bias 转 BF16（RN），RMSNorm
  权重保持 FP32；RMSNorm 按 PyTorch autocast 实测路径（BF16 输入 + FP32 权重 → FP32
  计算 → BF16 输出）实现；SwiGLU 按 `F.silu(gate)` 先舍入 BF16 再与 `up` 相乘舍入 BF16。
- **非连续 Linear 特殊路径**：PyTorch eager 对 `latent_projection`（输入 `[1,60,80,48]`
  非连续，stride 4800）与 `lr_stem`（pixel-unshuffle+permute 后非连续）走 strided GEMM，
  即先矩阵乘舍入 BF16、再加 BF16 bias；EXE 对这两个 Linear 采用“无 bias GEMM + 独立
  BF16 bias add”复现该舍入边界（逐位对齐实测）。
- FlashDecoder attention 与 Triton `_forward` 保持相同 mask/window/GQA/RoPE/概率 BF16
  舍入语义；由于 query/key tile 划分与 online softmax 分块顺序不同，存在 1-ulp 级数值差，
  但端到端视频质量远高于门禁（见 §1）。

## 4. 验证与复现命令

```powershell
# 0) 构建期资产（原始帧、frozen noise、DiT RoPE 表）
.venv\Scripts\python.exe benchmarks\native_cuda\prepare_assets.py --case B1

# 1) 构建（需要 VS2022 + CUDA 12.8 + CUTLASS 3.9.2 headers；脚本内已设置路径）
benchmarks\native_cuda\build.cmd

# 2) 干净环境运行 B1（无 conda/Python/Toolkit PATH）
env -i SystemRoot=C:\WINDOWS PATH=C:\Windows\System32;C:\Windows ^
  benchmarks\native_cuda\bin\recavsr_native.exe ^
  --model-dir checkpoints --work-dir benchmarks\native_cuda\work ^
  --out-frames benchmarks\native_cuda\work\out_frames_final.bin ^
  --out-json benchmarks\evidence\20261217_native_cuda\report.json ^
  --warmups 2 --runs 3

# 3) 质量对比（PSNR-Y / SSIM-Y / RGB-PSNR / mean_abs / max_abs + 逐帧）
.venv\Scripts\python.exe benchmarks\native_cuda\compare.py ^
  --native-frames benchmarks\native_cuda\work\out_frames_final.bin ^
  --out-json benchmarks\evidence\20261217_native_cuda\metrics_B1.json ^
  --sample-dir benchmarks\evidence\20261217_native_cuda\samples

# 4) 开发期逐 stage 对照（可选）
.venv\Scripts\python.exe benchmarks\native_cuda\validate_stages.py --dump-ref
.venv\Scripts\python.exe benchmarks\native_cuda\validate_stages.py --compare
```

## 5. 证据与已知差异/剩余项

证据目录 `benchmarks/evidence/20261217_native_cuda/`：
- `report.json`：load_s、warmup/steady wall 与 GPU event 拆分、哈希、显存、fps；
- `bench.log`：干净环境运行日志；
- `metrics_B1.json`：逐帧 PSNR-Y/SSIM-Y/RGB-PSNR/mean_abs/max_abs；sample PNG 位于 `samples/`；
- `dependencies.txt`（`dumpbin /dependents`，仅 KERNEL32.dll）、`cubin.txt`（sm_120 ELF 检查）、
  `sha256.txt`（EXE、权重、输入视频哈希）。

已验证的精度账本要点：
1. DiT latent（frozen noise）：相对 PyTorch latent 平均绝对误差约 0.010–0.016（rel 1.4–2.0%，
   corr >0.9996）；python 参考 decoder 直接解码 native latent 得到 PSNR-Y 46.47 dB，
   说明 DiT 数值路径质量充足。
2. FlashDecoder 逐 stage 对照：在相同输入（native lq + native latent）下 `raw/lr_feat/early/late/bb_in`
   逐位一致；attention 输出有 ~1e-4 量级差异（tile/online-softmax 分块顺序与 Triton 不同），
   经 12+2 层放大后像素差 mean ~0.003（BF16），端到端仍达 46.18 dB。
3. LQ resize 与 OpenCV `cv2.resize` 不是逐位一致：在约 12–18% 像素上差 1 个 uint8 LSB
   （OpenCV 的 8U 固定点实现与精确半像素双线性+round-half-up 的差异）；LQ tokens 相对 PyTorch
   mean_abs ~0.0009（rel 0.5%），最终端到端质量已远超门禁。

已知限制/未覆盖（如实记录）：
- 原生执行器为 **B1 固定几何/配置特化**（1280×960 → 30×40 token grid、60×80 latent grid、
  window 22×40、30 层 router 动作表硬编码自 `model_config.json`）；B0/B2/B3 需要按各自几何/动作
  重新编译或泛化，当前未验证。
- 未使用 CUDA Graph、权重预打包为 GEMM 专用 tile 布局（直接使用 safetensors 行主序，B 矩阵以
  ColumnMajor 视图参与 CUTLASS）或进一步 kernel 融合；当前 7.1 s 已满足 ≥ TRT FP16 13.57 s 目标，
  深度优化（LQ conv 复用、attention tiling、GEMM 调优）留作后续。
- FlashDecoder 输出 RGB 的最终 uint8 转换在 EXE 内完成；视频解码/编码仍由 Python helper 负责
  （与验收边界一致）。
- 未做视觉人工逐帧抽查报告（仅保存了 4 个代表性帧并排 PNG，指标显著优于 TRT/ONNX FP16）；
  若需作为默认发布路径，建议补 LPIPS/DISTS 与人工抽查。
- 运行依赖审计基于 `dumpbin /dependents`（仅 KERNEL32.dll）与干净 PATH 运行验证；未测试最低驱动版本。
