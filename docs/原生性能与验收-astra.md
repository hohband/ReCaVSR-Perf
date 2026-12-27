# B1 原生执行器实测与验收

2026-12-27，分支 `astra-perf-opt`，独立工作树起点 `dcafe7c0259bb4f830d01fb688003b3d772b7a53`。只使用这个基线及本分支新产物。远端以归档文件部署，未复制 .git，所以原始报告 git 字段为空。复现见[原生操作说明](../native/README.md)及文末基线命令。[小型证据目录](../benchmarks/evidence/astra/)保留逐轮时间、质量、哈希、进程信息和采样摘要。日志、权重、EXE、SPIR-V 和视频均未入库。

## 验收结论

**RX 9060 XT 8 GB 的 [Vulkan vk31](Vulkan-B1-vk31.md) 在完整 B1 的六轮稳态中位数为 6.47138 秒**，外部显存峰值 4248.9 MiB。相比 [CUDA cu16](CUDA-B1-cu16.md) 的 full16 中位数 6.65584 秒少 2.77%。向量版 two31 为 6.51471 秒、3707.9 MiB，one31 为 6.62502 秒、3166.9 MiB，最低显存 low31 为 8.01272 秒、1342.4 MiB。vk31 各档通过相同的质量、确定性与依赖检查，向量版 PSNR-Y 和 SSIM-Y 均值比 vk26 分别下降 0.02690 dB 和 0.00000885。

**推荐标量归一化 scalarTwo31**。中位数 6.57259 秒，外部峰值 3707.9 MiB。三项质量均值均高于 vk26，最低 PSNR-Y 低 0.00640 dB。与同一标量着色器的 scalar31 共六份 RGB 逐位相同。

RTX 5060 Ti 16 GB 的 full16 外部峰值 11099 MiB，均衡 pair16 为 6.923 秒、3893 MiB，最低显存 low16 为 8.995 秒、1475 MiB。两卡采样方法不同。前次共享头文件更新后，RX 9060 XT 的 vk27 复测为 7.099 秒、4248.9 MiB。

[AMD vk26](Vulkan-B1-vk26.md) 的六轮对照为 7.13468 秒，均衡 fast26 为 7.313 秒、2617.9 MiB，最低显存 low26 为 8.477 秒、1492.4 MiB。本任务按 GPU 串行运行，系统级独占未获证明。[前一阶段与 CUDA 紧凑版复测](RX9060XT-B1.md)保留早期记录。

## 早期 CUDA 对照

下表为 RTX 5060 Ti 16 GB 的 cu10–cu13 阶段结果。

| 推荐用途 | 证据标签与构建 | 设置 | 稳态中位数 | 对本次 TRT FP16 加速 | 外部显存峰值 |
|---|---|---|---:|---:|---:|
| 最快实测 | warp11 / cu11 | resident 32，ASTRA_GEMM=1 | 7.341 s | 1.59× | 11092 MiB |
| 均衡默认 | dual10 / cu10 | resident 0，ASTRA_PREFETCH=1 | 7.810 s | 1.50× | 2729 MiB |
| 最低设备分配量 | cuLow13 / cu13 | 同均衡，再设 ASTRA_HOST_KV=1 和 ASTRA_COMPACT=1 | 9.624 s | 1.22× | 1633 MiB |

三者使用相同 61 帧，九份 RGB 输出逐位一致。均衡版比最快版多 0.469 秒，外部峰值少 8363 MiB，适合主机可提供约 8.79 GiB 页锁定内存的场景。旧版 offload10 测到外部峰值 1801 MiB，比 offload11 慢 1.415 秒，两者推理增量和设备分配完全相同。较历史 TRT FP16，三项加速分别为 1.85×、1.74×、1.41×。

## 口径和环境

- 仅 B1，`assets/bench/demo_2.mp4` 起始连续 61 帧，RGB8 320×240 → 1280×960，25 fps，seed 42，window 22×40，单步扩散、固定 prompt、FlashDecoder、无色彩修正。前缀 21 帧，接五组各 8 帧。未验证其他几何。输入、参考、噪声和原始权重摘要见 [reference.json](../benchmarks/evidence/astra/reference.json)。原始三个 safetensors 只读复制，哈希与基线证据相同。重建参考后验证了 RGB 字节哈希。
- 主机 win-home / LLWIN，Windows 11 build 26200，i5-13400，64 GB 级主存，RTX 5060 Ti，SM 120，驱动 595.97，CUDA 报告 16310.5625 MiB。专用目录 `E:\ReCaVSR_astra_01`，导出及引擎在 `C:\recavsr_astra_01`。VS 2022 17.6.4，MSVC 19.36.32535，nvcc 12.8.61，CUDART 12080 静态链接，CUTLASS 3.8.0.0 仅编译期。无运行时 JIT。
- 基线和离线打包复用原项目 .venv。按实际 import，Python 3.11.14、PyTorch 2.10.0 / CUDA 13.0（来自 video 环境）、Triton 3.6.0、OpenCV 5.1.0、NumPy 2.2.6、PyAV 18.1.1、ORT GPU 1.25.1、ONNX 1.22.0、TensorRT 11.1.0.106（base）。该混合环境的部分发行包元数据与实际导入不一致，例如 torch 元数据带 cu128。原生进程单独设置系统 PATH。
- win-6800xt / WIN9600XT，Windows 10 build 19045，Xeon E5-2630 v4，64 GB 级主存，实卡 RX 9060 XT 8 GB，驱动 32.0.32029.2010，加载器 1.4.357.0，Vulkan 1.4.359。独立目录 `C:\recavsr_astra_01`。同一套 MSVC 编译，Vulkan-Headers v1.4.321，本地 glslangValidator 16.6.0 编译并经 spirv-val 对 Vulkan 1.3 验证。
- 测试按 GPU 串行执行，SSH Session 0。NVIDIA 空闲基线约 63–64 MiB，存在系统和桌面应用上下文。未强制关闭用户进程或启用硬件排他模式，无法证明系统层面完全独占。独立时钟和功耗会带来波动，多次原生测量都报告实测范围。NVIDIA 只有 16 GB 实卡，另列占位实验属于模拟。
- 计时单位秒，显存 1 MiB = 2²⁰ B，主存 GiB = 2³⁰ B。原生 loop 包括上传 LR、GPU 双线性放大、归一化、六轮完整推理、权重流式、回读 RGB 和同步。编码、写文件、离线打包单列。阶段数值各自取中位数，无须相加等于总中位数。所有质量均在编码前用原始 compare_videos 对原始参考评分。最差帧从 0 起。

## 基线复测

先说明两处会改变判读的问题。[原表](性能基线-20261217.md)的 TRT 质量展示值经过舍入，FP16 的实际均值小于两项硬门槛，FP32 也没有达到 SSIM 门槛。速度参照仍使用 TRT FP16。本次复测 11.697373 秒，比历史 13.571757 秒更快。以下均用复测中位数判断。基线脚本按原定义执行，没有修改门槛或计时。

| 配置 | 首次加载 | 首次预热 | 3 次稳态原值 | 中位数 [范围] | 外部峰值 / 最低空闲 MiB |
|---|---|---|---|---|---|
| PyTorch BF16 混合 | 7.006 | 12.403 | 10.6441、10.4113、10.0570 | 10.4113 [10.0570,10.6441] | 15284 / 1026 |
| ORT FP16 | 29.939 / 23.868 / 1.055 | 67.631 / 11.946 | 13.7040、14.0997、13.4181 | 13.7040 [13.4181,14.0997] | 15598 / 712 |
| ORT FP32 流式 | 21.469 | 83.605 | 76.7802、76.9839、75.0447 | 76.7802 [75.0447,76.9839] | 15636 / 674 |
| TRT FP16 | 7.273 / 5.017 / 0.100 | 3.939 / 8.475 | 11.6974、11.2709、11.6994 | 11.6974 [11.2709,11.6994] | 15714 / 596 |
| TRT FP32 流式 | 22.074 / 21.383 / 0.341 | 7.753 / 14.273 | 21.1243、20.6824、20.6882 | 20.6882 [20.6824,21.1243] | 15344 / 966 |

PyTorch 和 ORT FP32 按完整循环实测，PyTorch 两轮预热，其余一轮。另三行加载按 prefix / body / decoder 列出，首次按 prefix / body 含全部 decoder 列出。它们串行加载两张 DiT 图，prefix 独立重复，后续复用 prefix 状态，原始脚本以 prefix 中位数加每轮 body 墙钟（扣除恢复状态）合成三轮估计。计时轮不导出 RGB，单独再运行 capture。为验证确定性，复用本次构建的图与引擎，另起两个进程各执行一次原脚本，参数只换新输出目录及 `--warmups 1 --runs 1`。三条路径各自的三份独立 capture 哈希相同，均为 61 帧 RGB8。[补测摘要](../benchmarks/evidence/astra/capture_repeat.json)中的耗时不并入原三轮。PyTorch 与 ORT FP32 各自三轮输出哈希相同。

- PyTorch 的 DiT / decoder 为 8.589 / 1.414。PyTorch 和 ORT FP32 的 torch 分配 / 保留峰值分别为 12.538 / 13.771 和 6.195 / 6.436 GiB。基线外部采样来自脚本的 mem_get_info，包含框架以外占用。其他三条脚本没有暴露独立的后端分配器峰值，未用外部峰值代替。
- ORT FP16 前缀 4.075，body 合计 9.629，其中 5 步 DiT 5.419、16 次 decoder 3.925。ORT FP32 严格禁用 TF32，注意力 FP32，图输入流式。主机权重约 19 GiB，加载 14.587，conditioning 3.164，session 3.298。预处理 0.463，front 3.776，层 56.448（含权重复制 13.529），back 0.009，decoder 16.026。
- TRT FP16 前缀 3.824，body 合计 7.874，其中 DiT 5.692、decoder 1.889。TRT FP32 前缀 6.928，body 合计 13.760，其中 DiT 10.384、decoder 3.065。 FP32 的 DiT 和 decoder 权重为 FP32，注意力内部 FP16，DiT 开启 4096 MiB 权重预算，传输时间包含在引擎中。两套引擎的 prefix / body / decoder 构建耗时分别为 176.569 / 130.482 / 50.776 和 178.898 / 143.519 / 18.700，见 [trt_builds.json](../benchmarks/evidence/astra/trt_builds.json)。
- 首次构建时浅目录使原脚本第 18 行 `parents[4]` 抛出 IndexError，相应引擎缺失导致测试失败。将同一脚本复制到更深的自有目录再重跑，SHA-256 为 `3dde9be8dcd3a5a105101db287c8b13df62546670e6fcb14f4a6e6318492b055`。没有复用旧 engine。

## 61 帧质量

每格为均值 / 最小值（最差帧）。门槛直接比较未舍入均值 PSNR-Y ≥ 42.99、SSIM-Y ≥ 0.9940。参考自比时所有帧完全相同。

| 配置 | PSNR-Y dB | SSIM-Y | RGB-PSNR dB | 质量 |
|---|---|---|---|---|
| PyTorch BF16 | ∞ / ∞（全部） | 1 / 1（全部） | ∞ / ∞（全部） | 通过 |
| ORT FP16 | 45.237852 / 38.419309 (14) | 0.99673138 / 0.98836718 (26) | 44.832331 / 38.203007 (14) | 通过 |
| ORT FP32 | 45.430137 / 38.503463 (14) | 0.99682198 / 0.98858316 (26) | 45.011492 / 38.287986 (14) | 通过 |
| TRT FP16 | 42.987710 / 37.195361 (14) | 0.99354225 / 0.98225674 (26) | 42.580008 / 36.972063 (14) | 两项未过 |
| TRT FP32 | 43.216426 / 37.332102 (14) | 0.99370827 / 0.98264464 (26) | 42.817444 / 37.109549 (14) | SSIM 未过 |
| CUDA 入选配置 | 45.562142 / 38.489626 (14) | 0.99688844 / 0.98832813 (26) | 45.125999 / 38.273170 (14) | 通过 |
| [RX 9060 XT vk31s](../benchmarks/evidence/astra/vk31_scalar_per_frame.json) | 45.584312 / 38.437008 (14) | 0.99689959 / 0.98844375 (26) | 45.144977 / 38.221223 (14) | 通过 |
| [RX 9060 XT vk31](../benchmarks/evidence/astra/vk31_per_frame.json) | 45.533574 / 38.446962 (14) | 0.99687707 / 0.98841223 (26) | 45.099882 / 38.231956 (14) | 通过 |
| [RX 9060 XT vk26](../benchmarks/evidence/astra/vk26_per_frame.json) | 45.560475 / 38.443411 (14) | 0.99688592 / 0.98837240 (26) | 45.123081 / 38.229976 (14) | 通过 |
| [RX 9060 XT vk22](../benchmarks/evidence/astra/rx9060_per_frame.json) | 45.560225 / 38.445509 (14) | 0.99688514 / 0.98838702 (26) | 45.122968 / 38.232737 (14) | 通过 |

[CUDA 逐帧结果](../benchmarks/evidence/astra/cuda_per_frame.json)按相同 RGB 哈希共享。相对 BF16，转换到 FP16 后 RGB 平均绝对偏差为 0.8492 个灰度级。原始 checkpoint 完整保留。[独立重新打包](../benchmarks/evidence/astra/repack.json)耗时 57.456 秒，含 CPU 加载、固定条件计算、格式转换和写盘，不计入推理。最初的测试包先导出了放大输入，另从原片解码 LR 并独立记录哈希。最终脚本一起导出两者。重新打包的模型、索引、解码 LR 和放大 RGB 四项哈希全部复现，磁盘回读模型哈希一致。打包使用 CPU 固化固定条件下的 cross K/V 和 modulation，矩阵与向量按 FP16 保存，RoPE 和冻结噪声保留 FP32，点积和 softmax 用 FP32 累加。没有输出 latent 或参考图像参与原生推理。固定 4 倍插值的整数公式与 OpenCV 在本片 61 帧的逐字节检查无差异，30 层 × 6 轮的缓存索引按 baseline_state.py 对齐。

## CUDA 性能与显存

warp11 为 resident=32、ASTRA_GEMM=1，fast 为 resident=32，mixed 为 resident=10 双缓冲，low 为 resident=0 单缓冲，dual 为 resident=0 双缓冲，offload 在 dual 上将 DiT KV 放进页锁定主存。标签尾数表示构建轮次。8 对应 `c0e5955`，10 对应 `0601a66`，11 对应 `d787dcb`。下列各行在同一进程内预热 2 次、正式 3 次，逐份评分或用 SHA-256 确认与已评分内容完全一致。每轮都重新执行前缀和全部后续步骤。各列的精确值和两次预热在链接 JSON 中。

| 标签 | 三轮原值 s | 中位数 [范围] s | fps | 分配 / 外部峰值 / 轮末最少可用 MiB | 页锁定 / 峰值工作集 / 提交峰值 GiB |
|---|---|---|---|---|---|
| [fast10](../benchmarks/evidence/astra/cuda_fast10.json) | 6.8040、7.4200、7.3841 | **7.3841** [6.8040,7.4200] | 8.26 | 10853 / 11075 / 4254 | 0.00 / 9.09 / 19.89 |
| [warp11](../benchmarks/evidence/astra/cuda_warp11.json) | 6.7936、7.3412、7.3513 | **7.3412** [6.7936,7.3513] | 8.31 | 10853 / 11092 / 4254 | 0.00 / 9.09 / 19.89 |
| [dual10](../benchmarks/evidence/astra/cuda_dual10.json) | 7.2698、7.8098、7.8685 | **7.8098** [7.2698,7.8685] | 7.81 | 2563 / 2729 / 12600 | 8.79 / 9.31 / 11.95 |
| [offload10](../benchmarks/evidence/astra/cuda_offload10.json) | 10.3115、10.9296、10.9467 | **10.9296** [10.3115,10.9467] | 5.58 | 1635 / 1801 / 13528 | 9.70 / 10.22 / 11.95 |
| [offload11](../benchmarks/evidence/astra/cuda_offload11.json) | 9.0248、9.7459、9.5143 | **9.5143** [9.0248,9.7459] | 6.41 | 1635 / 1818 / 13528 | 9.70 / 10.22 / 11.95 |
| [fast8](../benchmarks/evidence/astra/cuda_fast8.json) | 6.7919、7.3881、7.3822 | **7.3822** [6.7919,7.3881] | 8.26 | 10853 / 11094 / 4254 | 0.00 / 9.09 / 19.89 |
| [mixed8](../benchmarks/evidence/astra/cuda_mixed8.json) | 7.3244、7.9083、8.1884 | **7.9083** [7.3244,8.1884] | 7.71 | 5210 / 5414 / 9934 | 6.06 / 9.31 / 14.56 |
| [dual8](../benchmarks/evidence/astra/cuda_dual8.json) | 7.3745、8.3451、8.0131 | **8.0131** [7.3745,8.3451] | 7.61 | 2713 / 2898 / 12450 | 8.79 / 9.31 / 12.10 |
| [low8](../benchmarks/evidence/astra/cuda_low8.json) | 11.3594、11.8572、11.9057 | **11.8572** [11.3594,11.9057] | 5.14 | 2281 / 2464 / 12884 | 8.79 / 9.31 / 11.67 |

| 标签 | 初始化 / 加载 / 首次 | 预处理 | LQ 与 patch | DiT 块及输出 | Decoder | 流式等待 | 复制流总时长 | 回读 | 其中 KV 传输 |
|---|---|---|---|---|---|---|---|---|---|
| fast10 | 0.107 / 9.972 / 7.384 | 0.008 | 0.868 | 5.562 | 0.920 | 0.000 | 0.000 | 0.026 | 0.000 |
| warp11 | 0.096 / 10.239 / 7.329 | 0.008 | 0.860 | 5.531 | 0.919 | 0.000 | 0.000 | 0.024 | 0.000 |
| dual10 | 0.109 / 8.078 / 8.174 | 0.008 | 0.859 | 5.593 | 0.919 | 0.402 | 4.457 | 0.028 | 0.000 |
| offload10 | 0.113 / 21.853 / 10.908 | 0.009 | 0.889 | 8.755 | 0.942 | 0.265 | 4.520 | 0.028 | 2.941 |
| offload11 | 0.098 / 9.254 / 9.808 | 0.008 | 0.863 | 7.302 | 0.919 | 0.395 | 4.614 | 0.028 | 1.764 |
| fast8 | 0.087 / 23.730 / 7.369 | 0.008 | 0.868 | 5.554 | 0.920 | 0.000 | 0.000 | 0.026 | 0.000 |
| mixed8 | 0.103 / 9.481 / 8.059 | 0.008 | 0.871 | 5.624 | 0.919 | 0.458 | 3.210 | 0.028 | 0.000 |
| dual8 | 0.097 / 8.856 / 8.292 | 0.009 | 0.872 | 5.646 | 0.918 | 0.518 | 4.616 | 0.028 | 0.000 |
| low8 | 0.105 / 8.814 / 12.138 | 0.007 | 0.847 | 5.420 | 0.916 | 4.639 | 0.000 | 0.027 | 0.000 |

分配是显式 cudaMalloc 的最高总量，未使用设备内存池，循环内没有新增大块分配。外部峰值由单独的 nvidia-smi 进程约 100 ms 一次采样整卡，可能漏掉短暂峰值。余量取 cudaMemGetInfo 在每轮结束时报告的可用量最小值，和 WDDM 整卡采样的统计口径不同。页锁定栏包含显式注册的权重和主机 KV，不含驱动内部暂存。主机工作集和提交峰值来自 GetProcessMemoryInfo，包括加载期。

预处理含 GPU 输入和像素转换。表中 stream 是主流可见等待，双缓冲复制流计时与计算重叠。单缓冲所有复制都在主流中。KV 计时在 DiT 之内，也可能包括排队时间。初始化含设备上下文，加载包括读包、布局、上传及注册内存，受 OS 文件缓存影响。每轮稳态不含写盘，JSON 的 process_wall_s 还包含预热和写盘。

**端到端。** [均衡版单次新进程](../benchmarks/evidence/astra/cuda_e2e.json)从打开 B1 到关闭 H.264 输出为 18.465 秒。其中解码并写 LR 0.046，原生子进程 17.234，读 RGB、编码和封装 1.185。与稳态分开测量，没有清空 OS 文件缓存。重读 MP4 确认 61 帧、25 fps。压缩文件 SHA-256 为 `b11fab31c6c408ca7d3ea4c197247f0c794d98a2dabaee1f05f30abb5422e664`。

### CUDA 消融与剩余瓶颈

1. base6 首轮 7.345 秒。另用 prof7 单轮事件插桩定位，普通 GEMM 3.873 秒、卷积 GEMM 0.689、im2col 0.156、自注意力 1.472、交叉注意力 0.169、解码器 GQA 0.494、点运算 0.337、归一化 0.114、缓存拷贝 0.045。逐算子计时会分割阶段事件，这两轮仅作诊断。初版 PowerShell 未可靠取得退出码，核实输出后改用 Start-Process -Wait，后续保留成功退出及哈希检查。
2. 根据输入、卷积中间值和注意力缓冲区的存活区间复用地址。临时区从 2044723200 B 降至 1749734400 B，减少约 281 MiB，fast8 与 base6 的输出一致。未用不同测量口径推断速度提升。
3. 单槽低显存 low8 的权重复制 4.639 秒，质量通过但比复测 TRT FP16 慢，排除。dual8 每片仍传输 56648232960 B，复制流总时间 4.616 秒，可见等待仅 0.518。mixed8 每片传输减少，但占用更多显存。dual10 利用两槽奇偶组的尺寸差缩小 157153280 B，同时省去末步 KV 回写，外部峰值从 2898 降至 2729 MiB。
4. offload10 另将 973209600 B 历史 KV 移入页锁定内存，实测每片多传输 8051097600 B。先提交下一层预取可能令当前层 KV 读在相同 H2D 引擎上排队。cu11 把预取挪到本层 KV 读后、首个投影前，保持其余路径不变。KV 区间从 2.941 降至 1.764 秒，整片从 10.930 降至 9.514 秒，设备分配相同。两次外部采样的起始背景分别为 44、61 MiB，峰值分别为 1801、1818 MiB，扣掉各自起始值后均为 1757 MiB。这轮选择 offload11。后续 cuLow13 进一步压低了分配量。
5. cu10 固定整个成片测试不同 CUTLASS 分块。三项筛选各预热 1 次、正式 2 次，均与正式输出同哈希，未计作独立通过三轮的配置。64×32 warp 的两次为 6.797 / 7.363 秒。改成 N=64、4 级流水为 7.989 / 8.250，回退。只在 N≤2048 启用后为 6.797 / 7.883，未见稳定收益。将第一项放入 cu11 重跑 2+3，得到 warp11 的 7.341 秒，相对 fast10 的 7.384 秒差距小于波动，不能据此断言稳定提升。 GEMM 和 self attention 仍是主耗时。在紧张的带宽预算下还应重点检查主机 KV 和权重争用。此处只比较已测点，无法证明全局最优。

### NVIDIA 8 GiB 占位模拟

[sim8g](../benchmarks/evidence/astra/cuda_sim8g.json) 使用真实 16 GB RTX 5060 Ti。独立进程先 cudaMalloc 8589934592 B，以 cudaMemset(0x55) 全写并同步，不再计算，保持分配直至 cu10 的 dual10 测试和显存监测结束才释放。可按上述三步在另一 CUDA 进程复现，进程之间用文件信号同步。占位进程报告起止各剩 6980 MiB。nvidia-smi 起始 8366、合计峰值 11051 MiB，显存总量按 16311 MiB 计，外部余量约 5260 MiB。推理端仍报告轮末 12600 MiB 空闲，说明 WDDM 进程视图不同。未锁定驻留或禁止驱动换页，无法把这个数字解释为硬预算。三轮 7.26184 / 7.84290 / 7.80595 秒，中位 7.80595 [7.26184,7.84290]，均与正式 CUDA 输出逐位一致。这里只验证占位压力，不代表真实 8 GB NVIDIA 硬件。

## RX 9060 XT 早期探针和合成压力测试

后续已在 RX 9060 XT 上完成[真实 B1 验收](RX9060XT-B1.md)。本节仅保留前期调优记录，合成测试不参与正式性能比较。

[早期探针](../benchmarks/evidence/astra/vulkan_probe.json)和[后续探针、全图调度及显存](../benchmarks/evidence/astra/vulkan_synthetic.json)记录原始值和摘要。探针 FFN 为 M=7200、K=3072、N=14336，self 为 7200 query、6 帧 K/V，refine 为 19200 query、8 帧 K/V。微测 4 次去掉首次取中位数。另用可复现的正负一输入验证不整齐的 144×48 乘 48×192 矩阵加偏置，结果逐项等于 CPU。注意力 self / cross / GQA 抽样对照 CPU 双精度 softmax 的最大绝对误差分别为 0.00006421、0.00014955、0.00008513。自检覆盖逻辑和数值，无法替代实片。

全图压力测试在 AMD 本地按同一模型维度创建全零矩阵、向量、噪声和输入，执行同一调度。合成数据内容会影响缓存和访存效率。首个版本 VK_ERROR_DEVICE_LOST，未放宽 Windows 超时。逐算子提交定位，完成 10021 次调度，单轮 20.519 秒，随后每批最多 64 个操作，并在流式及回读处同步。最终构建还省略了没有后继的 KV 写回。

| 合成试验 | 假设与结果 | 决策 |
|---|---|---|
| vk3 → vk4 | 加入共享内存复用，FFN 89.713 → 41.547 ms | 保留 |
| vk4 → vk5 | 在线 softmax 的 FP32 缩放系数改为矩阵广播，refine 30.202 → 24.847 ms | 保留 |
| vk5 → vk6 | uvec4 连续读取代替标量搬运，FFN 42.410 → 30.039 ms | 保留 |
| vk7、vk12–13 | K 分块增至 64 回退到 46.600 ms。手工预取初版在 K=16 首块越界读取导致探针失败，补尾部掩码后仍为 46.416 ms | 均回退 |
| vk14–15 | 转置注意力的 refine 约 19 ms，self 无稳定收益，直接依赖寄存器次序的 self 约 47 ms | 留下可移植的共享内存路径 |
| vk17–18 | 分组遍历矩阵块以复用权重，组长 4/8/16/32 的 FFN 中位约 21.61/21.33/23.12/24.15 ms。另裁去 GQA 窗口外整块，不改掩码 | 取 8，最终探针 FFN 21.91 ms |
| batch9 → readback11 | resident=12，HOST_CACHED 回读令 download 0.712 → 0.050 秒，单次总时长 16.658 → 15.959 秒 | 保留 |
| readback11 → dma11 | 独立 DMA 队列与信号量，双槽预取，流式等待 2.702 → 0.164 秒，总时长中位 13.469 秒 | 用额外一槽换取重叠 |
| stress11 → stress18 | resident=0，分组、边界裁剪和缩小奇数组槽一起验证，13.4925 → 11.0161 秒，分配减少约 150 MiB | 保留，无法单独归因 |

最终实卡物理堆 7888 MiB，VK_EXT_memory_budget 7060.9 MiB，初始使用 5.75 MiB。下面均为合成测试，两次预热后测三次。分配为所有设备本地 VkDeviceMemory 请求之和。每次提交完成查询 heapUsage，结束指最后一次回读完成、尚未释放资源。另由独立 PowerShell 作业约每 500 ms 读取 Windows GPUAdapterMemory，全适配器峰值含背景开销。

| 预取配置 | 三轮秒数 | 中位 [范围] | 分配 / 堆峰值及结束 / 预算余量 MiB | 外部专用峰值 MiB | 主机可见 / 工作集峰值 MiB |
|---|---|---|---|---|---|
| resident=0 | 11.0161、11.0159、11.0318 | 11.0161 [11.0159,11.0318] | 2563 / 2570 / 4491 | 2618 | 9437 / 18662 |
| resident=12 | 11.0949、11.0869、11.1007 | 11.0949 [11.0869,11.1007] | 5774 / 5783 / 1278 | 5831 | 6076 / 15295 |

resident=0 时初始化 0.152、加载 15.124、首次 11.056。稳态 prep 0.011、LQ 和 patch 1.489、DiT 块及输出 7.821、FlashDecoder 1.545、流式等待 0.101、回读 0.053。提高常驻量降低主机需求，未观察到提速。由此选定 resident=0 作为首组真实视频测试配置。

### 额外交叉验证，仅限 NVIDIA 驱动

实片验收前，另在 LLWIN 设置 `$env:ASTRA_NV_VULKAN='1'` 和 `$env:ASTRA_PREFETCH='1'`，使用 vk18 同一 EXE 与相同哈希的六份 SPIR-V，resident=0。以 `run.ps1 -Warmups 1 -Runs 3` 运行（省略 -Vulkan 开关以启用 nvidia-smi 监测，执行后端由 EXE 决定）。[真实 B1 结果](../benchmarks/evidence/astra/nv_vk18.json)和[逐帧评分](../benchmarks/evidence/astra/nv_vk18_per_frame.json)只证明这个后端在 **RTX 5060 Ti** 上的行为。

三轮 30.8211 / 31.2363 / 31.2242 秒，中位 31.2242 [30.8211,31.2363]，**未达到速度目标**。初始化 0.163，加载 14.952，预热 31.280。稳态预处理 0.005，LQ 3.673，DiT 块和输出 24.063，decoder 3.340，流式等待 0.094，回读 0.036。设备分配 2563 MiB，heap 峰值和结束均为 2601 MiB，预算 15282 MiB，余量 12681 MiB，外部峰值 2669 MiB。主机可见 9437 MiB，峰值工作集 18.25 GiB。三个 RGB 哈希均为 `96776e1348df4bd46ce4062adf4c524359aa849f7ff723a31721f4faeae9ecc4`。PSNR-Y 均值 45.571076、最低 38.441753（14），SSIM-Y 均值 0.99689483、最低 0.98841184（26），RGB-PSNR 均值 45.133336、最低 38.228500（14），质量通过。

## 构建、审计和校验

首版交付包 `build/astra-b1-win64.zip` 含 cu10、cu11、vk18、六份 SPIR-V、run.ps1、使用示例和 SHA256SUMS，SHA-256 为 `e35805aa112ae4faf22388c5eaf9b1dc9c8d7bb7e77557f10a486e18171818e3`。交付包在 Git 忽略的构建目录，未含权重和视频。二进制摘要用于核对实测文件，不要求不同编译环境的 PE 时间戳和哈希相同。

- 原生构建、打包、还原原精度、运行、评分、端到端命令见 [native/README.md](../native/README.md)。每次用新目录。cu10、cu11、vk18 是证据标签，实际二进制均命名为 b1.exe。LLWIN 的 cu10 和 cu11，WIN9600XT 的 spv18。vk18 的六个 SPIR-V 哈希见 vulkan_synthetic.json。
- `dumpbin /dependents` 检查两份 MSVC /MT 构建均仅直接导入 KERNEL32.dll。程序退出前通过 Toolhelp 枚举自身模块，完整列表随每项证据保留。CUDA 加载 Windows、nvcuda.dll、nvcuda64.dll、nvapi64.dll 及驱动组件，AMD Vulkan 加载系统 vulkan-1.dll、amdvlk64.dll 及 AMD 驱动组件。NVIDIA 交叉验证的 Vulkan 进程还映射了 Intel 核显相关 DLL 和 nvspcap64.dll，详见 nv_vk18.json。检查未发现 cuBLAS、cuDNN、动态 cudart、ORT、TensorRT、PyTorch 或 Triton。快照无法证明已卸载的瞬态模块从未加载。CUDA 用 `--cudart static` 和仅 sm_120 的机器码，Vulkan 通过系统目录加载。视频适配器、离线打包及外部评分的依赖不进入 EXE。
- 基线 JSON 保留原始字段、逐帧数据和原报告文件哈希。重复权重列表归并至 reference.json，补记 capture 的 RGB 字节哈希。原生每轮都有独立 .rgb，比较相同哈希后仅对每种内容评分一次。输出哈希按 61×960×1280×3 连续 RGB8 计算，排除容器与 NPY 头。

| SHA-256 对象 | 摘要 |
|---|---|
| MP4 输入 | `18ec399da9018ef5072975660ba888fd723b67ffd0d87b607a8c4ed8edf00319` |
| 解码 LR | `c130dc554f44cb4210b9656dc00108d2056d2761923ee42c371acd9c5e7a5753` |
| 参考 / PyTorch | `09519f2a47a5b808fc805deda8f5b31a9c07a9696f522783fb96a9b1a456a2c1` |
| ORT FP16 | `f0fbfea14424a63c917c9e749d8a4a5cf6d14a00c2513ae81eb71abe2608d678` |
| ORT FP32 | `e112530b450c2dce3bb8c011e3f3552285297fb2ad9bf739734b8ab1f96e96ea` |
| TRT FP16 | `c27851f2fc7fbb0637eb6db6aacc1638062557cd8af4a1baeafdb4c87b603dcc` |
| TRT FP32 | `8174ba1a4fbd7a0e1af2e1000e5e2a3f57863c901f8743efb652013c4b84b29b` |
| model.bin，9630279424 B | `434215fcf0dd72664edb377f338e56414a3a3d81487ec487d1648060daa21aaa` |
| index.txt | `7a04cb08302a73375fd0d3bb3c7fb0eb27065608265877eca2a37211d5e382d0` |
| CUDA cu10 | `3c536da285c8df7b03b90ba3258fecbec3809b0ad25cf4f0736474b7e6b88103` |
| CUDA cu11 | `0ea391a95beef8f339683ed0190f57d21c6a3add3f9f1bba12cc61c4503ac517` |
| CUDA RGB | `4f717b100c3bb4aeaaa77469f29a733ec0dd6cc08f523cae1ccc3501f4e14f67` |
| Vulkan vk18 | `1f87a97d62760876891c1b743070063b127ffccab3c035f43e86d329ed34678c` |

## 基线复现命令

在另一个全新隔离目录中准备基线的同名文件和原始 checkpoint。下面的 PowerShell 用独立新路径，参数等价于本次运行。先按[原环境说明](本地环境与性能基线-20261217.md)准备可用 Python。冻结步骤仅在没有参考时执行。每次复跑换新目录以保留前一次的所有产物。

```powershell
$py = 'E:\PycharmProjects\SR_Deblur_DeNoise\ReCaVSR\.venv\Scripts\python.exe'
$builder = 'C:\Users\hohba\anaconda3\python.exe'
$env:PATH = 'C:\Users\hohba\anaconda3\envs\video;C:\Users\hohba\anaconda3\envs\video\Library\bin;C:\Users\hohba\anaconda3\envs\video\Scripts;C:\Windows\system32;C:\Windows'
$env:TRITON_CACHE_DIR = "$pwd\triton"
$env:PYTHONUTF8 = '1'
$ErrorActionPreference = 'Stop'
$s = 'benchmarks\scripts'
$o = (New-Item -ItemType Directory 'C:\recavsr_astra_repro').FullName
$r = (New-Item -ItemType Directory 'results_repro').FullName
if (!(Test-Path benchmarks\reference\B1)) { & $py "$s\freeze_reference.py" --case B1 }
& $py "$s\bench_pytorch.py" --case B1 --warmups 2 --runs 3 --json-out "$r\pytorch_B1.json"
foreach ($p in 16,32) {
    & $py "$s\export_onnx.py" --kind dit --case B1 --prefix --dtype "float$p" --out "$o\dit_prefix_fp$p.onnx"
    & $py "$s\export_onnx.py" --kind dit --case B1 --body --dtype "float$p" --out "$o\dit_body_fp$p.onnx"
    & $py "$s\export_onnx.py" --kind flash --case B1 --dtype "float$p" --out "$o\flashdecoder_fp$p.onnx"
}
& $py "$s\bench_onnx.py" --case B1 --dtype float16 --manifest-dir $o --warmups 1 --runs 3 --json-out "$r\onnx_fp16_B1.json" --save-dir "$r\onnx16"
& $py "$s\export_onnx_fp32_stream.py" --case B1 --out-dir "$o\ws"
& $py "$s\bench_onnx_fp32.py" --case B1 --export-dir "$o\ws" --use-tf32 0 --warmups 1 --runs 3 --json-out "$r\onnx_fp32_B1.json" --save-dir "$r\onnx32"
$b = (New-Item -ItemType Directory isolated\builder\scripts).FullName
Copy-Item "$s\build_trt_engine.py" $b
foreach ($p in 16,32) {
    foreach ($part in 'dit_prefix','dit_body','flashdecoder') {
        $f = $part + '_fp' + $p
        $flags = @('--workspace-mib','2048','--opt-level','0','--max-tactics','1')
        if ($f -eq 'flashdecoder_fp16') { $flags = @('--workspace-mib','1024') }
        if ($p -eq 32 -and $part -ne 'flashdecoder') { $flags += '--weight-streaming' }
        & $builder "$b\build_trt_engine.py" --onnx "$o\$f.onnx" --out "$o\$f.engine" @flags
        if ($LASTEXITCODE) { throw $f }
    }
    $ws = @()
    if ($p -eq 32) { $ws = @('--weight-streaming-budget-mib','4096') }
    & $py "$s\bench_trt.py" --case B1 --manifest-dir $o --dtype "float$p" --warmups 1 --runs 3 --json-out "$r\trt_fp${p}_B1.json" --save-dir "$r\trt$p" @ws
}
```
