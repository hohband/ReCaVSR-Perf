# ReCaVSR 性能优化交付报告（branch: other-model-opt）

日期：2026-12-23  
起始 commit：`dcafe7c0259bb4f830d01fb688003b3d772b7a53`（`feat(bench): add ONNX Runtime FP32 weight-streaming baseline`）  
工作分支：`other-model-opt`（独立 worktree：`E:\PycharmProjects\SR_Deblur_DeNoise\ReCaVSR-dcafe7c-opt`，工作树起始 HEAD 严格为 `dcafe7c`）。未 checkout、未查看 `git log` 或引用 dcafe7c 之后的任何优化提交；后续优化代码全部由本工作树内从零编写。原 checkout 的 `main` 未修改。

## 1. 交付结论一览

| 阶段 | 交付状态 | 关键结果 |
| --- | --- | --- |
| 1. 基线矩阵与冻结参考 | **已核验并复测 PyTorch** | dcafe7c 的 PyTorch/ORT/TRT 五份证据 JSON、输入和参考哈希全部核对通过；原始三个 checkpoint 的 SHA-256 未变。新复测 PyTorch B1 稳态中位数 **12.3115 s**（11.8027–12.3823）。其它框架本机未重建大引擎，原因见 §2。 |
| 2. NVIDIA 原生 CUDA 执行器 | **完成，全部门禁通过且超过验收线** | 自写 C++/CUDA + WMMA 注意力 + CUTLASS 头文件 BF16 GEMM。最快档稳态中位数 **9.6040 s**（6.35 fps），比 TensorRT FP16 基线 `13.5718 s` 快 **29.2%**（1.413×）；PSNR-Y **46.5254 dB**、SSIM-Y **0.997157**；连续 5 次及 no-PTX-JIT 3 次原始 RGB 输出 SHA-256 完全一致。 |
| 2b. 原生 CUDA 低显存/模拟 8 GiB 档位 | **完成，质量与确定性全部通过；速度按 Pareto 取舍** | 最低显存档显式分配 **3.991 GiB**、外部 `nvidia-smi` 峰值 **4,406 MiB（4.30 GiB）**；模拟 8 GiB 预算档显式分配 **6.558 GiB**、NVML 峰值 **7,296.7 MiB**、外部 `nvidia-smi` **7,036 MiB（6.87 GiB）**，均在 **模拟预算**内完成 B1。它们不是 8 GB N 卡实机测试。 |
| 3. AMD RX 9060 XT 8 GB Vulkan | **部分交付，未完成端到端 B1 验收（如实披露）** | 在真实 RX 9060 XT 上完成能力/内存 heap 探针、自写原生 Vulkan 运行时与 cooperative-matrix GEMM 着色器、12 个真实模型 GEMM 矩阵精度与吞吐、6 步 DiT 线性子图主机权重流式基准及依赖审计。子图流式显式 device-local 分配 0.659 GiB，外部 PDH Dedicated Usage 峰值 7.02 GiB；但**未交付完整 61 帧 Vulkan DiT+FlashDecoder 推理**，因此未运行 Vulkan B1 质量/哈希门禁，也未达到 TRT 速度。量化瓶颈见 §6。 |

质量门禁定义（用户任务）：完整 61 帧 uint8 RGB 相对冻结 PyTorch BF16 参考，Y 通道 PSNR 均值 ≥42.99 dB、Y 通道 SSIM 均值 ≥0.9940；指标实现为未修改的 `benchmarks/scripts/common.py`（BT.601 Y、11×11 Gaussian σ=1.5、有效边界裁剪）。

---

## 2. 阶段 1：基线、冻结参考与可复现性

### 2.1 输入、参考与原始权重核验

- B1 输入：`assets/bench/demo_2.mp4`，61 帧，320×240 → 1280×960，FPS 25；SHA-256 `18ec399da9018ef5072975660ba888fd723b67ffd0d87b607a8c4ed8edf00319`（匹配）。
- 冻结参考：`benchmarks/reference/B1`，`frames.npy` 数组 SHA-256 `09519f2a47a5b808fc805deda8f5b31a9c07a9696f522783fb96a9b1a456a2c1`；61 个 noise dump 和 6 个 latent dump 的逐张量 SHA-256 全部与 `report.json` 匹配。
- 原始 checkpoint 保持只读硬链接/未写入；复核三个 safetensors SHA-256 与打包前完全一致：
  - `transformer.safetensors`：`a43bc91689de37d286bfb1068e90049b2e121bbabb1cf4e6f5e9a801107e23ae`
  - `flashdecoder.safetensors`：`f4feb3e7b0b65f98e15bb709a1ba28dfaada7c06bf7fc0ce4cdbcb58803034e8`
  - `prompt.safetensors`：`325ee3b5ec7d8bd43bc7ab186be5272dec0877c04e7c01a46fd0893260c9c6a5`（完整字符串以 `baseline_verification.json` 为准）

### 2.2 B1 基线矩阵

| 后端/配置 | 稳态 loop 中位数（范围） | DiT / Decoder | 加载 | 显存峰值 | PSNR-Y / 最低帧 / SSIM-Y / RGB-PSNR（相对 PyTorch 参考） |
| --- | ---: | ---: | --- | --- | --- |
| PyTorch BF16（dcafe7c 证据） | 12.6062 s（12.595–12.792） | DiT 9.977 s / dec 1.907 s | model 10.91 + dec 0.71 s | alloc 12.54 / res 13.77 GiB；外部 15,284.6 MiB | 参考（inf / — / 1.0 / —） |
| PyTorch BF16（本轮新复测，2 warm + 3 steady） | **12.3115 s**（11.8027–12.3823） | DiT 9.8732 / dec 1.8733 s | model 19.333 + dec+prompt 1.113 s | alloc 12.538 / res 13.771 GiB；外部 15,284.7 MiB | 参考（与冻结参考逐位一致） |
| ORT CUDA FP16（dcafe7c 证据） | 15.8282 s | prefix 4.227 / body+dec 11.601 s | dec 2.30 / prefix 49.20 / body 49.58 s | 外部 15,598.6 MiB | 45.238 / 38.419 / 0.996731 / 44.832 |
| ORT CUDA FP32 权重图输入流式（dcafe7c 证据） | 91.6546 s（89.067–92.232） | 分层+weight copy 主体 | host 9.59 s + setup 23.51 s | alloc 6.195 GiB；外部 15,636.6 MiB | 45.430 / 38.503 / 0.996822 / 45.01 |
| TensorRT 11.1 FP16 strongly typed（dcafe7c 证据） | 13.5718 s（speed 对照线） | prefix 3.971 / body+dec 9.601 s | prefix 10.97 / body 6.74 / dec 0.17 s | 外部 15,714.6 MiB（余量 595.9 MiB） | **42.9877** / 37.195 / **0.993542** / 42.580（四舍五入为 42.99/0.9940） |
| TensorRT FP32* + WS 4096 MiB（dcafe7c 证据） | 21.8629 s | prefix 6.741 / body+dec 15.122 s | prefix 27.61 / body 27.84 / dec 0.46 s | 外部 15,344.6 MiB | 43.216 / 37.332 / 0.993708 / 42.817 |

注：
1. 用户门禁为未四舍五入阈值 42.99/0.9940；dcafe7c 的 TRT FP16 原始均值 42.9877/0.993542 四舍五入后才显示为 42.99/0.9940，处于门槛边缘。我们的原生实现为 46.5254/0.997157，裕量充足。
2. ORT FP32 非流式单 session 权重约 17.8 GiB > 16 GiB，物理不可运行；dcafe7c 用权重流式补齐并如实记录。TRT FP32 的 attention 内部为 FP16（TRT11 无 FP32 IAttention），以基线文档为准。
3. 本轮新复测了 PyTorch B1。没有重建 TensorRT/ONNX 大引擎：本地原始导出/引擎文件不在 dcafe7c 树中，重建 prefix/body FP16 ONNX external data 与 engine 合计约 38 GB，而工作盘可用空间仅约 25–26 GiB；TRT 引擎也与本机驱动/架构绑定。因此保留并逐项核验 dcafe7c 的证据 JSON 哈希、manifest、输入/参考/权重哈希，不虚构新 TRT/ORT 重测数字。见 `baseline_verification.json`。

---

## 3. NVIDIA 原生 CUDA 执行器

### 3.1 架构与依赖边界

- 语言/编译：C++17、CUDA 12.8（nvcc 12.8.61，目标 `sm_120`）、MSVC 14.36 `/MT` 静态运行时、`--cudart static`。
- 矩阵乘法：编译期 CUTLASS 4.3.4 头文件 `Gemm<bf16, RowMajor, bf16, ColumnMajor, float, RowMajor>`（Sm80 TensorOp 兼容 sm_120，threadblock 128×128×32，stage 3），输出 FP32 accumulator 缓冲后由自写 kernel 完成 bias、BF16 舍入和激活，以贴近 PyTorch 精度边界。
- 注意力：自写 CUDA `wmma` m16n16k16 BF16 kernel（online softmax、FP32 累加、BF16 P/V），支持 DiT 局部窗口 `(22,40)`、当前/保留物理 KV 平面、滚动 temporal RoPE，以及 cross-attention（512 prompt token）；FlashDecoder 使用 D=64 GQA（8 query heads / 2 KV heads）局部 `(24,24)` 窗口 kernel。未链接任何外部注意力库。
- 预处理与 DiT：LQ `LQ4xProj` 两级因果 Conv3D 用分块 im2col（每次 1024 行）+ CUTLASS GEMM；conv1 历史采用 16 槽环形缓冲（B1 最大因果感受野跨度安全覆盖）。静态 KV router（recent/anchor 规则）与全部 6×30 层元数据在初始化时一次算好并上传 GPU；模型循环内无逐层 H2D 元数据拷贝。每个视频维护 recycle latent 与 conv history。
- FlashDecoder：12 层 backbone + 2 层 temporal refinement、3D RoPE（频率表直接由模型 `_RotaryEmbedding3D.frequencies` 导出）、LR stem/early/late 分支、SwiGLU、pixel shuffle 16×16、clamp 和四舍五入到 uint8 全部原生实现。每个 block 完整跑 6 次 DiT 和 16 次 latent 解码，输出 61 帧（未减帧、未降分辨率、未改 timestep 或 window）。
- 权重：不量化、不剪枝，直接保存原 BF16 值（cross K/V、modulation 和 RoPE 预计算/打包）。因此提供回到原始 BF16 路径的天然方法，也不需要反量化；`balanced`/`lowest-memory`/`sim8g` 也传输完全相同的 BF16 矩阵字节，所有档位最终 RGB 输出逐字节相同。

### 3.2 计时与预处理口径（明确区分）

| 阶段 | 是否计入原生 `loop_wall_s` |
| --- | --- |
| 进程启动、pack 文件读取、权重 H2D、离线 cross K/V/modulation 打包加载 | 否；单独报告 `pack_load_s`（最终四档 3.01–3.32 s）和 `process_to_ready_s`（3.47–5.56 s，流式档需额外分配槽并读 pinned 权重池） |
| 视频解码、cv2 INTER_LINEAR 4× 放大、/127.5-1、转 BF16 并上传 61 帧 LQ/noise | 否；离线一次性准备，常驻输入 LQ BF16 约 428 MiB、noise FP32 约 14 MiB 已在 loop 前上传到 GPU |
| LQ 因果卷积/LQ 投影 + 6 次 DiT（含注意力、FFN、KV commit） | 是；CUDA event 合计最快档中位 8.296 s（LQ 单独中位 0.807 s） |
| FlashDecoder 16 个 latent step + RGB clamp/uint8 + 61 帧 D2H 到 pinned host buffer | 是；Decoder GPU event 合计稳定约 **1.292 s** |
| 把已复制的 raw RGB 写入磁盘 | 否；在 loop 计时结束后写文件 |

基线 PyTorch 的 `model_loop` 包含每步 `prepare_block`（CPU resize 已在 `bench_pytorch.py` 的 `prepare_block` 内？见代码：`cv2.resize` 在 `prepare_block` 内执行、张量转换/上传也在其中），新复测 `loop - DiT - decoder` 残差为 `12.3115 - 9.8732 - 1.8733 ≈ 0.565 s`（含准备与拷贝等）。为保守消除原生离线 LQ 预处理的口径优势，把 0.565 s 全部补偿加回原生最快档：9.6040 + 0.565 ≈ **10.169 s**，仍比 TRT FP16 的 13.572 s 快 **25.1%**。权重加载（原生约 3.2 s 到 ready vs PyTorch model+decoder load 20.45 s 新复测/基线约 11.6 s）和编码边界也已在 JSON 单列。

### 3.3 最终档位实测（同一最终二进制，SHA-256 `c3ed8885...4a26`）

测试条件：Windows 11，RTX 5060 Ti 16 GB（CC 12.0，36 SM，16,310.6 MiB，驱动 595.97），桌面/后台基线 GPU 占用约 63–77 MiB、起始 SM 时钟 240 MHz；进程列表中常驻外部程序 `avc_mosaic_video.exe`、`avc_objseg_server.exe` 和 `QQ.exe`（测试前后 PID 列表已原样记录在 JSON；未持续记录它们的 GPU 利用率，测后曾观察到一次外部/残留阶段的 100% util 与 63 MiB 占用组合）。原生 EXE 在干净 PATH `C:\Windows\system32;C:\Windows` 下运行。所有档位：2 次完整预热 + 5 次正式稳态，完整 61 帧。

| 档位（对应 `run_profiles.py`） | 稳态 loop 中位数（min–max，全部 5 次见 JSON） | fps | DiT / Decoder 中位 | 分配器累计 CUDA 分配 | NVML 峰值 MiB | 外部 `nvidia-smi` 峰值 MiB | pinned 主机内存 | 相对 TRT 13.5718 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **最快配置 `fastest`**（BF16 全常驻） | **9.6040 s**（9.0536–10.1555） | **6.352** | 8.296 / 1.292 s（LQ 0.807） | **12.326 GiB** | 13,202.7 | 12,942 MiB（12.64 GiB） | 221.5 MiB（I/O） | **快 29.2%**（通过） |
| **均衡默认 `balanced`**（65% 权重常驻+流式） | **11.2083 s**（10.7708–11.5571） | 5.442 | 9.801 / 1.500 s（LQ 0.814） | **9.909 GiB** | 10,726.7 | 10,466 MiB（10.22 GiB） | **9,852,829,696 B（9.18 GiB）** | **快 17.4%**（通过） |
| **最低显存 `lowest-memory`**（全矩阵流式） | 15.9083 s（15.8283–17.0182） | 3.834 | 13.621 / 2.292 s（LQ 1.100） | **3.991 GiB** | 4,666.7 | **4,406 MiB（4.30 GiB）** | 9,852,829,696 B（9.18 GiB） | 慢 17.2%（显存优先取舍，未达速度线） |
| **模拟 8 GiB 档 `sim8g`**（33% 常驻+流式） | **13.9253 s**（13.4786–14.6743） | 4.381 | 11.823 / 1.694 s（LQ 1.084） | **6.558 GiB** | **7,296.7** | **7,036 MiB（6.87 GiB）** | 9,852,829,696 B（9.18 GiB） | 慢 2.6%（模拟预算通过，速度未达线） |

内存预算与显存说明：
- `budget_ok` 是程序按显式 `--budget-mib` 对累计分配的硬检查，四档全部通过各自预算；同时报告了 NVML 与 `nvidia-smi` 外部整机占用，避免只看 allocator。
- **`sim8g` 是在 RTX 5060 Ti 16 GB 上做的显式预算/流式模拟验证，不是在真实 8 GB NVIDIA 显卡上实机测试。** 若放到真实 8 GB 卡上，桌面合成器/驱动常驻约 0.45–0.7 GiB 是否已计入上述 `nvidia-smi` 峰值取决于当时桌面状态；`lowest-memory` 的外部峰值只有约 4.30 GiB，对真实 8 GB 余量更大。
- 主机流式档的代价主要是约 **9.18 GiB pinned 内存**（其中权重池 9,174.9 MiB + pinned 输出/临时缓冲）和同步 H2D 拷贝导致的串行开销。`balanced` 使用 12 GiB 预算检查、实际外部峰值约 10.22 GiB，是显存/速度/主机内存三者更均衡的档位。

### 3.4 质量、确定性与依赖审计

所有上表四个档位的 **全部 5 次稳态输出原始字节 SHA-256 完全相同**：

`2928c41c2d0e7733944bd362f852f2347513ae9db5b457cce66ab7b876a04e9b`

| 质量指标（相对冻结 PyTorch BF16 61 帧 PNG） | 实测（所有档位、所有稳态轮次相同） | 门禁 | 结果 |
| ---: | ---: | --- |
| PSNR-Y 均值 | **46.525419 dB** | ≥42.99 | 通过（+3.535 dB） |
| PSNR-Y 最低帧 | **38.047832 dB** | 报告项 | 最差帧为帧 **14**（0 起始索引） |
| SSIM-Y 均值 | **0.99715663** | ≥0.9940 | 通过（+0.003157） |
| SSIM-Y 最低帧 | 0.98725854 | 报告项 | 已记录于各 JSON |
| RGB-PSNR 均值 | **46.052308 dB** | 报告项 | — |
| mean abs diff | 0.734723 / 255 | 报告项 | — |

潜变量对照（native 与冻结 PyTorch 逐 step）：各 step latent MAE 约 **0.010–0.016**（step 0 为 0.00974、corr 0.99990），属于同精度 GEMM/注意力累加顺序差异，扩散 1-step 未放大到质量失真。LQ 单独验证 MAE 约 0.00034（参考 std 0.252）。首次 DiT step 中 LQ+DiT 约 3.18–3.43 s，body step 约 0.9–1.3 s（流式档相应增加）。

依赖与清洁环境证据（`cuda_runtime_audit.json`）：
- `dumpbin /dependents`：**只有 `KERNEL32.dll`**。`dumpbin /imports` 无 cuBLAS、cuDNN、TensorRT、ONNX Runtime、PyTorch、Python 或动态 MSVC 运行库。`cuobjdump --list-elf` 有 sm_120 cubin，`--list-ptx` 含 PTX 后备。
- 实际进程监控（`psutil` 每 30 ms 扫描 `memory_maps`）：加载的 NVIDIA 组件只有驱动 `nvcuda.dll`、`nvcuda64.dll`、`nvml.dll` 路径（位于 DriverStore/System32），没有 `cublas`/`cudnn`/`torch`/`onnxruntime`/`nvinfer`/`python`。
- 干净 PATH（仅 `System32;Windows`）+ `CUDA_DISABLE_PTX_JIT=1` 完整跑 B1，返回码 0，3 次 SHA-256 均为 `2928c41c...`，质量仍为 46.5254 / 0.997157。证明默认执行使用预编译 sm_120 cubin，且不依赖 Toolkit/conda PATH。
- `compute-sanitizer --tool memcheck` 全模型插桩运行了约 6 分 45 秒仍未完成（CUTLASS 大 GEMM 内存访问插桩成本极高），人工终止时日志中尚无错误报告；因此 `manifest.json` 如实标记 `memcheck.completed=false, pass=null`，**不声称全模型 memcheck 通过**。终止后 GPU 出现外部后台进程 100% util 的瞬时读数，也可能拖慢插桩。已完成的定向证据包括最终 DiT 注意力 kernel 的 `racecheck`（0 hazards）以及多档、多轮、重编译和 no-JIT 下完全逐字节一致的完整 B1 输出。

### 3.5 复现命令与哈希

```powershell
# 1) 构建（产出 native_cuda\build\recavsr_native_cuda.exe）
native_cuda\build.cmd

# 2) 离线打包权重与 B1 输入（原始权重只读，需 clean PATH 防 torch DLL 问题）
$env:PATH = "C:\Users\hohba\anaconda3\envs\video;C:\Users\hohba\anaconda3\envs\video\Library\bin;C:\Users\hohba\anaconda3\envs\video\Scripts;C:\Windows\system32;C:\Windows"
E:\PycharmProjects\SR_Deblur_DeNoise\ReCaVSR\.venv\Scripts\python.exe native_cuda\tools\export_pack.py --case B1 --out-dir native_cuda\pack

# 3) 命名档位完整 B1 + 质量 + 5 次 SHA256（Python 只需 numpy/cv2；原生 EXE 在干净 PATH 下运行）
python native_cuda\tools\run_profiles.py fastest --runs 5
python native_cuda\tools\run_profiles.py balanced --runs 5 --delete-raw
python native_cuda\tools\run_profiles.py lowest-memory --runs 5 --delete-raw
python native_cuda\tools\run_profiles.py sim8g --runs 5 --delete-raw
```

交付预编译 EXE：`native_cuda/prebuilt/recavsr_native_cuda_sm120.exe`，SHA-256 `c3ed88850b76346fb5953a03821087334d7461b16d28fd7da564592ca3345a26`。离线 pack 本次实例大小 9,620,585,984 B、SHA-256 `8a39d8e6f2117d70f6c548974ab7e8dff7b51dd998a672098b9236968e4a305f`。

### 3.6 原生优化实验与失败/回退记录

| 实验/假设 | 单项改动 | 结果（中位数 / 分配 / 决策） |
| --- | --- | --- |
| 首版可通过 BF16 常驻 | CUTLASS 128×128×32 stage3，im2col 2048，31 槽 LQ 特征 | 9.6510 s，alloc 12.871 GiB，通过；作为基线对照 |
| K 分块增大可减少 LDS 装载 | CUTLASS threadblock K 32→64、warp 64×64×64 | **回退**：9.7736 s（`resident_k64`） |
| 增大 N tile 减少权重复读 | threadblock 128×256×32 | **回退**：9.7875 s（`resident_m128n256`） |
| 减小 im2col 工作区不损速度 | im2col chunk M 2048→1024 | **采用**：省 144 MiB，速度中性（9.6524 s） |
| LQ conv1 历史只需覆盖当前窗口因果跨度 | 31 槽全局特征改为 16 槽环形缓冲 | **采用**：省约 281 MiB；ring16 版本 9.6868 s |
| context arena 不必按 12 平面最坏理论值常驻 | 离线计划证明 B1 最大同时 context 平面数为 7，按 8 分配；SR 临时 scratch 与 attention scratch 生命周期复用 | **采用**：最终常驻分配降至 **12.326 GiB**（初始 12.871） |
| 双层缓冲异步主机权重流式 | 2 个 device slot + copy stream 事件流水 | **回退**：产出非确定性哈希（输出字节轮间变化）；同步 pinned-host 流式则与常驻逐字节一致。为确定性放弃异步双缓冲 |
| 32%–33% 常驻权重降低 VRAM | 同步流式 + 部分常驻 | 33% 档在 8 GiB 模拟预算内约 13.93 s；65% 档 11.21 s。属于可用 Pareto 点，非最快路径 |

调试期发现并修复的关键正确性根因（均有对照证据）：WMMA `sScore` 读漏 warp 行偏移、BN=64 时 PV 和 QK 各只算了两块 16×16（由独立算子测试与 `racecheck` 定位）、context 构造只写每行前 256 通道且未按每个 head 做 temporal RoPE、cross Q 误用 self `norm_q` 权重、Flash Q RoPE 用全维下标而非 head 内 pair 下标，以及**页锁主机元数据缓冲被 CPU 在异步 H2D 完成前覆盖**导致轮间非确定性。预计算元数据彻底消除了循环内 H2D 元数据拷贝。

---

## 4. 限制与未支持范围（NVIDIA）

- 当前原生静态图仅支持 B1（输出 960×1280、30×40 token 网格、FlashDecoder、window 22×40、固定 timestep=1000、prompt 文件给定、color-fix=none、61 帧块调度 21+5×8）。B0/B2/B3、非 32 对齐空间 padding、SDPA 小网格分支和 Wan VAE decoder 未在原生 EXE 实现；程序对不匹配的 pack/几何应视为不支持，不能外推成绩。
- 原生 EXE 与视频容器 I/O 分离：PyAV/cv2 解码与 resize 在离线输入准备脚本中完成，不在 EXE 依赖内；原始无损 RGB 直接从 EXE 输出，评测避免 crf=18 MP4 有损干扰。
- 未提供真实 8 GB NVIDIA 硬件测试；所有 8 GiB 结论均明确标为模拟预算。流式档对主机 pinned 内存要求约 9.2 GiB，内存受限主机应选常驻档。
- Windows WDDM 下仍有少数轮间长尾（如 9.05 s 与 10.15 s 同组出现）；报告全部原始值和范围，没有挑选最快一次替代中位数。

---

## 5. 阶段 3：AMD RX 9060 XT 8 GB Vulkan 实测与未达标分析

### 5.1 目标机与探针事实

通过 SSH 别名 `win-6800xt` 在独立目录 `C:\recavsr_vk_opt` 部署自写二进制，没有使用或覆盖 `C:\avc_amd` 下既有执行器作为本实现。

- GPU：AMD Radeon RX 9060 XT（`vendor_id=4098, device_id=30096`），驱动 `32.0.32029.2010`，Vulkan API `1.4.359`；`subgroup_size=64`，`maxComputeSharedMemorySize=32,768 B`（硬上限）。
- 特性：`shaderFloat16=true`、`storageBuffer16BitAccess=true`、`VK_KHR_cooperative_matrix=true` 且带该特性创建逻辑设备成功。`vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` 报告 16×16×16、Subgroup scope、FP16 A/B → FP32 accumulator 的组合（`atype=0,btype=0,ctype=1,rtype=1`）。
- Vulkan memory heaps：
  - heap0：size **8,271,167,488 B（7.70 GiB）**，flags=3（DEVICE_LOCAL 位）；
  - heap1：size 34,275,000,320 B，flags=0（非 device-local，系统 RAM 型 heap）；
  - heap2：size 268,435,456 B，flags=3。
- 在同一 GPU 上运行了外部既有小型 Vulkan smoke 确认驱动正常（一次 3.26 ms 的 CNN 冒烟测试仅作健康检查，与 ReCaVSR 性能无关）。

### 5.2 自写 Vulkan GEMM 算子与精度/吞吐

实现：`vulkan_executor/shaders/gemm_fp16.comp` 使用 cooperative matrix 16×16，K-tile 64 分块进 LDS（总 shared 20 KB < 32 KB），每个 256 线程工作组计算 64×64 输出 tile、4 个 subgroup 各持有 4 个 FP32 accumulator；clamp load 和 guarded store 处理非 64 倍数边界。BF16 原始权重离线转 FP16 `[K,N]`（正常数值范围精确）后用于 GEMM。计时口径为 CPU wall（完整批次 `vkQueueSubmit + vkQueueWaitIdle` 除以 reps，原始批次值见 JSON）。

在 **真实 RX 9060 XT** 上、干净 PATH 下，使用真实模型层 0 的 QKV 或对应层权重矩阵，每个配置 1 warm + 3 steady（每轮命令缓冲 5 次 GEMM），并与同输入的 FP32 numpy `A@B` 参考在抽样 8 行上对比：

| 代表 GEMM（M×N×K） | 中位 ms/GEMM | TFLOPS | 抽样 MAE |
| --- | ---: | ---: | ---: |
| DiT QKV prefix（7200×9216×3072） | 30.069 | 13.56 | 2.10e-7 |
| DiT QKV body（2400×9216×3072） | 10.510 | 12.93 | 2.11e-7 |
| DiT FFN1 prefix（7200×14336×3072） | 46.796 | 13.55 | 1.76e-7 |
| DiT FFN1 body（2400×14336×3072） | 16.182 | 13.06 | 1.77e-7 |
| DiT FFN2 prefix（7200×3072×14336） | 45.996 | 13.79 | 2.76e-6 |
| DiT FFN2 body（2400×3072×14336） | 16.573 | 12.75 | 2.81e-6 |
| DiT cross/out body（2400×3072×3072） | 4.660 | 9.72 | 2.08e-7 |
| DiT cross/out prefix（7200×3072×3072） | 10.484 | 12.96 | 2.04e-7 |
| Flash gate+up 融合 backbone（4800×4096×512） | 3.242 | 6.21 | 2.11e-8 |
| Flash down backbone（4800×512×2048） | 2.955 | 3.41 | 7.94e-8 |
| Flash QKV backbone（4800×768×512） | 0.282 | 13.41 | 3.41e-8 |
| Flash gate+up refinement（19200×4096×512） | 9.641 | 8.35 | 2.22e-8 |

（独立一次 20 reps、2 warm + 5 runs 的 QKV 测试为 26.78 ms / 15.22 TFLOPS；上表统一取自固定脚本 `run_shape_suite_remote.py` 的 JSON，未挑选最快单次。所有矩阵抽样行相关系数 >0.999999 或更高，无模型语义近似。）

### 5.3 8 GiB 约束下的主机权重流式线性子图（实测，非完整 B1）

为在 8 GB 硬件上避免 10.6 GB BF16（或 8.9 GB 常驻线性子集）超出显存，实现主机权重池 → device-local 单权重槽（最大单矩阵约 84 MiB）→ cooperative GEMM 的 Vulkan 命令流。显式选择**非 device-local 的 heap1** 存放 host-visible 源权重缓冲，避免把主机权重池计入 7.70 GiB 显存 heap。实测流式测试把 8 组真实层权重（共 2,315,255,808 B）循环映射到 30 个逻辑层（各层形状相同）；source buffer 循环与同步 barrier 防止槽覆盖。

测试覆盖 **6 次 DiT step（prefix M=7200，5×body M=2400）×30 层×6 个线性算子 = 1080 次 GEMM**（QKV、self out、cross Q、cross out、FFN1、FFN2）。为了避免 Windows TDR 单提交超时，按每次提交 5 个逻辑层切分为小命令缓冲并逐个提交计时。每轮累计 CPU wall 是这 36 个提交的 `queueSubmit + queueWaitIdle` 总和。**它不包含 LQ 卷积、attention、LayerNorm/RMSNorm、残差、noise 或 FlashDecoder，因此不是完整 B1 推理。**

| 子图模式（同一 RX 9060 XT，1 warm + 3 timed） | 中位耗时（原始范围） | 有效 TFLOPS | 额外数据/说明 |
| --- | ---: | ---: | --- |
| Compute-only（合成权重驻留/复用，无 DMA） | **10.7578 s**（10.7517–10.7605 s） | 15.50 TFLOPS | 仅 DiT 线性层就占掉 TRT 全模型 13.5718 s 预算的 **79.2%** |
| 主机权重池流式（52.093 GB H2D 拷贝） | **18.5464 s**（17.4089–18.6012 s） | 8.99 TFLOPS | 聚合有效 DMA 仅 **2.81 GB/s**（同步拷贝+barrier 串行；主机源缓冲在系统 RAM heap）；比 compute-only 多 7.79 s |

内存与依赖：
- 显式 Vulkan device-local 分配当前/峰值均为 **707,395,584 B（0.659 GiB）**；heap1 系统 RAM 权重缓冲当前 2,315,255,808 B。
- 外部 Windows PDH 计数器 `\GPU Adapter Memory(*)\Dedicated Usage`（适配器 `luid` 实例）在 1 warm + 3 timed 期间最大值为 **7,543,291,904 B（7.02 GiB）**，进程退出后回落到约 16.8 MB。PDH 峰值包含驱动侧记账/保留，高于显式 device-local buffer 分配，但**两种口径都低于 8 GiB（8,589,934,592 B）**。未在 8 GiB 以上溢出。
- 静态导入：只有 `KERNEL32.dll`。干净 PATH 实跑期间监控到 38 个已加载模块，属于 OS 系统库、`vulkan-1.dll`、AMD ICD `amdvlk64.dll` 及驱动目录内的 `amdihk64/amdenc64` 组件；没有 Python、PyTorch、ORT、TensorRT、DirectML。远端 EXE 与本地构建哈希一致（`d565f852...`），SPIR-V 哈希为 `ff42a2a8...`。

### 5.4 Vulkan 未达标项与 Pareto 结论

**明确未交付/未通过项：**
1. 未实现完整端到端 Vulkan DiT 30 层 + FlashDecoder 的流式状态图（注意力窗口/滚动 RoPE/KV router、LQ 因果 Conv3D、norm/pointwise 融合和完整调度未移植到 Vulkan）。因此 **没有在 Vulkan 上产出 61 帧 B1 序列**，也没有 Vulkan B1 的 PSNR/SSIM 或 3 次 SHA-256 结果；本报告不把子算子精度包装成整模型质量通过。
2. 速度门槛未达到。子图证据已经给出直接瓶颈上界/下界解释：即便权重完全复用、不传输任何层权重，当前 cooperative GEMM 实现跑完 6 步 DiT 线性投影就要 **10.758 s**；再加上真实主机流式的同步拷贝开销，仅线性层就到 **18.546 s**（已超过 13.572 s），还没算 LQ 卷积（CUDA 上约占 0.6–0.8 s）和注意力及 FlashDecoder。因此在当前内核与 DMA 结构下，8 GB 流式、≥13.57 s 和完整 B1 无法同时达到；本报告没有用放宽质量、减帧或替换口径来掩盖这一点。

后续要闭合 Vulkan 目标的明确路线（未伪造为已完成）：
1. **GEMM 吞吐提升 2.5–4×**：当前 16×16×16 subgroup coopmat + 标量 LDS 装载在大矩阵只有 ~13–15 TFLOPS；需针对 RDNA4 wave32/wave64 原生 WMMA 探针、更大的 N 方向寄存器复用、向量 `f16vec4` 装载和减少 barrier，目标 DiT 线性部分有效 >30–40 TFLOPS（否则 compute-only 本身超过预算一半以上）。
2. **异步 DMA 与计算重叠**：使用支持 async transfer 的队列/专用 queue family 或双槽环形传输，把 52 GB/step-loop 的权重传输隐藏在 GEMM 计算下；当前单 queue 同步 copy+barrier 的边际带宽仅约 6.7 GB/s（增量时间 7.79 s 对应 52 GB）。
3. **量化质量/速度/显存 spike**：INT8/INT4 权重可将流式字节减半或再减半，但用户门禁 42.99/0.9940 对 1-step 扩散敏感，必须先做 per-channel/group 量化逐层误差账本（例如 DiT 每层量化后 latent MAE、首 1 层→全 30 层放大曲线）再决定是否可用；不能默认 INT4 达标。
4. 完成算子移植后先在注入冻结 noise 下对齐 6 步 latents（MAE/相关系数），再跑完整 61 帧 RGB 的未修改指标与 3 次 SHA-256。

---

## 6. 失败实验与工程踩坑汇总

除 §3.6 和 Vulkan README 中的细节外，记录本轮真实发生的失败与回退（都有保留价值）：

1. **页锁主机元数据 H2D 生命周期 bug**：在循环中复用同一个 pinned `h_meta` 并用 `cudaMemcpyAsync` 拷贝，CPU 下一层覆盖数据早于 GPU 拷贝读取，导致 CUDA 结果轮间非确定、latent 崩坏；加 `cudaDeviceSynchronize` 能掩盖。最终修复不是保留同步，而是把整个视频 6×30 层的 KV router 元数据离线算好、一次性上传，既消除竞争又提速。
2. **WMMA 注意力多轮数值定位**：使用 `compute-sanitizer --tool racecheck` 和独立单算子 Python 对照发现 `sScore` 跨 warp 读错、BN=64 只算 32 列 PV/score；修复后单算子 MAE 降至 `~1e-6–3e-5`，racecheck 0 hazards。
3. **FlashDecoder 初期 RMSNorm/表索引错误**：Q RoPE 把 512 维内的全局列号当成 64 维 RoPE 表下标，导致 head≥1 错位；同时初版手工频率表与模型 float32 `inv_freq` 有细微差别。改为导出模型自身 `_RotaryEmbedding3D.frequencies` 结果后，Flash 输出稳定为 PSNR-Y 46.5254。
4. **异步双缓冲主机权重流式不稳定**：copy stream 事件复用/跨流同步版本虽快（~9.8 s 级）但 3 次输出 FNV/SHA 不一致，未用于任何交付配置；改用同步 pinned-host 流式，性能略慢但 5 次 SHA-256 与常驻完全相同。
5. **部分常驻初版漏拷贝常驻矩阵权重到紧凑 arena**：初次 33% 部分常驻测试用了未初始化区域；修正为拷贝所有在 `offsets` 中有紧凑映射的 entry 后，输出 SHA-256 立即与全常驻逐字节一致。
6. **CUTLASS tile 搜索反例**：128×128×64 与 128×256×32 在 RTX 5060 Ti 的 B1 混合形状上均比 128×128×32 stage3 慢约 1.2–1.4%，未采用。
7. **Vulkan 主机调试中的未结束 command buffer**：早期 C++ 命令录制函数漏写 `vkEndCommandBuffer` 便提交，导致 AMD 返回 `VK_ERROR_UNKNOWN`/设备异常、NVIDIA timestamp query 不完整；补齐结束录制后才隔离出真正的 Vulkan 子图问题。此过程是基准工具本身的 bug，不是 ReCaVSR 模型问题。
8. **Vulkan 内核数学/同步修正与 TDR**：64×64 tile K64 版本曾出现临时 `sc` 复用 barrier 不足与行内局部索引映射错误，修正后本地与 AMD 抽样 MAE 均约 `2e-7`；1080 次 GEMM 单命令缓冲提交在 Windows 触发超时/device lost，改为 5 层小 chunk 逐个提交后完整 6 步线性子图稳定跑完（1 warm + 3 timed）。
9. **远端主机/权重传输与存储约束**：局域网 `scp` 实测约 11.6 MB/s，完整 8.09 GiB FP16 线性权重文件约需 12 分钟；为控制时间改用前 8 层真实权重 2.156 GiB 子集并在文档中明确循环映射方式，没有用假随机权重冒充真实权重子图流式。远端 C 盘仍有 >170 GB 空闲。本地 E 盘曾只剩 25 GiB，限制了完整 TRT/ONNX 引擎本地重建。

---

## 7. 证据索引与最终复现清单

证据目录：`benchmarks/evidence/20261223_opt/`

| 文件 | 内容 |
| --- | --- |
| `baseline_verification.json` | 输入/参考/原始 checkpoint SHA-256、五份 dcafe7c 基线 JSON 哈希和摘要、PyTorch 新复测说明与磁盘受限原因 |
| `repro_pytorch_B1.json` | 新跑的未修改 `bench_pytorch.py` 完整输出（含逐帧质量与显存） |
| `cuda_fastest_resident.json` / `cuda_balanced_partial65.json` / `cuda_lowmem_full_stream.json` / `cuda_sim8g_partial33.json` | 同一最终 EXE 的四个档位 5 次原始耗时、质量、显存三种口径、SHA-256、命令和环境快照 |
| `cuda_optimization_history.json` | 优化前后对照、失败 tile 实验和根因记录 |
| `cuda_runtime_audit.json`、`cuda_dumpbin_*`、`cuda_cuobjdump_*` | 静态/动态依赖、PTX/cubin、干净 PATH + `CUDA_DISABLE_PTX_JIT=1` 完整 B1 运行证据 |
| `pack_summary.json`、`pack_manifest.txt`、`input_manifest.json` | 权重 pack 条目/大小、原始权重哈希、预处理输入与 noise 哈希 |
| `vulkan_*.json`、`vulkan_dumpbin_dependents.txt` | AMD 能力探针、coopmat 组合、12 个 GEMM 精度/吞吐、6 步线性流式子图与 heap/PDH 数据、AMD 依赖审计 |
| `manifest.json` | 所有证据文件与源码/二进制/SPV/pack/参考哈希汇总（含 memcheck 最终状态） |

预编译交付二进制：
- `native_cuda/prebuilt/recavsr_native_cuda_sm120.exe` — `c3ed88850b76346fb5953a03821087334d7461b16d28fd7da564592ca3345a26`
- `vulkan_executor/prebuilt/vk_gemm_bench.exe` — `d565f8527b7245ab2be6e7af0b44104dfa9b59743713104d11ea2ff056da4cb9`
- `vulkan_executor/prebuilt/vk_probe.exe` — `ba166eb4e43e14a5afbeb93da03efc6c8d364ad97177b15608d4f444462a0226`
- `vulkan_executor/spv/gemm_fp16.spv` — `ff42a2a8ffcad14d9d7db4423bc394a36547487fff38dbd1b23e65fc2dbb1cdd`
