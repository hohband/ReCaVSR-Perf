# ReCaVSR Native CUDA Executor (B1, BF16, driver-only runtime)

本目录实现一个不依赖 PyTorch / TensorRT / ONNX Runtime / Triton / cuBLAS / cuDNN 的原生 C++/CUDA 推理程序。编译期只使用 CUDA Toolkit 12.8 与随仓库提供的 CUTLASS 4.3.4 头文件；运行时静态链接 CUDA Runtime 与 MSVC Runtime，动态导入表只有 `KERNEL32.dll`（推理中由驱动加载 `nvcuda.dll`/`nvcuda64.dll`/`nvml.dll`）。

> 当前静态图几何为 **B1：320×240 → 1280×960，61 帧，window=22×40，FlashDecoder，seed=42，color-fix=none**。不声明支持 B0/B2/B3 或其它几何；小网格 SDPA fallback 未实现。

## 交付产物

- 预编译可执行文件：`native_cuda/prebuilt/recavsr_native_cuda_sm120.exe`
  - 大小：1,384,448 B；SHA-256：`c3ed88850b76346fb5953a03821087334d7461b16d28fd7da564592ca3345a26`
  - 目标：RTX 5060 Ti（CC 12.0，`sm_120`），包含 sm_120 cubin 和 PTX（默认命中预编译 cubin；已在 `CUDA_DISABLE_PTX_JIT=1` 下通过完整 B1）。
- 源码：`src/executor.cu`（主机状态、流式权重、CUTLASS GEMM、执行计划）和 `src/kernels.cu`（WMMA 局部/交叉注意力、LQ 因果卷积 im2col、LayerNorm/RMSNorm/RoPE、FlashDecoder 等）。
- 离线打包器：`tools/export_pack.py`；它只生成二进制权重包和预处理输入，**不会修改原始 checkpoint**。

## 构建

依赖：Visual Studio 2022（MSVC 14.36）、CUDA Toolkit 12.8、CMake 不需要；CUTLASS 4.3.4 头文件已放在 `third_party/cutlass`（许可证见 `third_party/cutlass/LICENSE.txt`）。

在项目根目录 CMD 或 Git Bash（通过 `cmd //c`）执行：

```bat
native_cuda\build.cmd
```

可用环境变量覆盖 `CUDA_HOME`、`VS_VCVARS`、`CUTLASS_INCLUDE`。构建产物为 `native_cuda/build/recavsr_native_cuda.exe`。不同次链接的 PE 时间戳会改变 EXE 哈希，但已验证不同编译批次产出的完整 B1 输出逐字节一致。

## 生成权重包与输入（一次性离线步骤）

原始 `checkpoints/`、冻结参考 `benchmarks/reference/B1` 和 Python 环境来自基线文档。用 clean PATH 调用 Python 以避免 torch DLL 问题：

```powershell
$env:PATH = "C:\Users\hohba\anaconda3\envs\video;C:\Users\hohba\anaconda3\envs\video\Library\bin;C:\Users\hohba\anaconda3\envs\video\Scripts;C:\Windows\system32;C:\Windows"
E:\PycharmProjects\SR_Deblur_DeNoise\ReCaVSR\.venv\Scripts\python.exe native_cuda\tools\export_pack.py --case B1 --out-dir native_cuda\pack
```

生成 `native_cuda/pack/dit_bf16.pack`（9,620,585,984 B；本次交付实例 SHA-256 `8a39d8e6f2117d70f6c548974ab7e8dff7b51dd998a672098b9236968e4a305f`）、`pack_manifest.txt`、`input_manifest.json`、`lq_video_bf16.bin`、`noise_fp32.bin`。`pack_manifest.txt` 本身 SHA-256 为 `e95f16fef86994160a15101b6414f23bc98920ee6cce340792e0030b9bdf6f65`。打包器先写 `.tmp` 再原子替换，避免中断损坏上一份 pack。BF16 原始权重恢复路径无需任何转换（不量化）；BF16 权重默认直接常驻或原值流式传输。

## 运行与评测

原生 EXE 不需要 Python。`tools/run_and_eval.py` 与 `tools/run_profiles.py` 只是评测包装器：它们以干净运行 PATH（`C:\Windows\system32;C:\Windows`）启动原生 EXE，用未修改的 `benchmarks/scripts/common.py` 对比冻结参考 PNG 帧并计算 SHA-256。原生 `model loop` 从 DiT/LQ 开始计时到 FlashDecoder、RGB uint8 后处理和 D2H 拷贝完成为止；权重加载、打包、输入上传和写盘不计入 loop。视频解码和 OpenCV resize/归一化在离线输入准备阶段完成（详见总报告的口径说明和保守补偿比较）。

命名档位（`run_profiles.py` 默认用预编译 EXE；可用 `--exe` 指定新构建）：

| profile | 附加参数 | 用途 |
| --- | --- | --- |
| `fastest` | （无） | 全部 BF16 权重常驻；最快、无 9.2 GiB 主机权重 pinned 内存 |
| `balanced` | `--partial-resident-pct 65 --budget-mib 12288` | 65% 权重槽位常驻、其余同步 pinned-host 流式；低一档 VRAM 且仍快于 TRT FP16 |
| `lowest-memory` | `--stream-weights --budget-mib 8192` | 全部矩阵权重流式，显存最低；速度换显存 |
| `sim8g` | `--partial-resident-pct 33 --budget-mib 8192` | **在 16 GB N 卡上模拟 8 GiB 显存预算**，非 8 GB N 卡实机验证 |

运行（Python 环境需有 numpy/cv2，原生 EXE 本身不需要）：

```powershell
python native_cuda\tools\run_profiles.py fastest --runs 5
python native_cuda\tools\run_profiles.py balanced --runs 5 --delete-raw
python native_cuda\tools\run_profiles.py lowest-memory --runs 5 --delete-raw
python native_cuda\tools\run_profiles.py sim8g --runs 5 --delete-raw
```

原始直接运行示例：

```bat
native_cuda\prebuilt\recavsr_native_cuda_sm120.exe --pack-dir native_cuda\pack --warmups 2 --runs 3 --output-prefix native_cuda\outputs\manual\out --json native_cuda\outputs\manual\report.json
```

审计：

```bash
python native_cuda/tools/audit_binary.py   # 需要 base Python 的 psutil/numpy/cv2，或在 venv 中安装 psutil
```

证据见 `benchmarks/evidence/20261223_opt/` 和总报告 `docs/性能优化报告-20261223-other-model-opt.md`。主机流式档位要求至少约 10–12 GiB 空闲主机内存用于 pinned 权重池与 pinned I/O；建议 32 GiB+（本机 64 GiB）系统内存。同步流式通过 slot 复用与事件队列保持确定性，所有档位 5 次输出 SHA-256 均为 `2928c41c2d0e7733944bd362f852f2347513ae9db5b457cce66ab7b876a04e9b`。

---

## 2026-12-23 v2 更新（缓存受限档位 + 快速 attention）

新增预编译可执行文件：`prebuilt/recavsr_native_cuda_opt2_sm120.exe`（sm_120，静态 CUDA runtime、静态 MSVC runtime，`dumpbin /dependents` 仅 `KERNEL32.dll`）。
所有正式评测通过 `tools/run_and_eval.py` 对比冻结 PyTorch BF16 参考，基准脚本 `benchmarks/scripts/` 与参考未修改。

### 新增参数
- `--defer-save`：稳态循环内只做 D2H 到预分配主机页锁定缓冲区，循环结束后再统一写盘。
  原因：每轮循环后同步写 ~225 MB 文件会让 GPU 空闲约 0.5s 并掉频，使后续稳态循环从 ~7.07s 变慢到 ~7.6s。
- `--layer-stream --layer-slots N`（N∈[2,8]）：将每层 6 个权重矩阵（共 276 MiB/层）放在主机页锁定内存，经 `ls_stream` 预取到 N 个循环槽位。
- `--layer-cache-layers R`：前 R 层额外常驻设备显存（这 R 层不再占用主机 pinned 内存），其余 `30-R` 层继续通过 N 个槽位流式加载。
- `--weight-cache-budget-mib M`：限制设备常驻权重缓存字节数（紧凑非流式权重 + (R+N)×单层字节），并计入 `budget_ok`。
- `--budget-mib M`：限制 CUDA 分配器显存预算；JSON 中同时报告 NVML 进程峰值与外部 `nvidia-smi` 监测值（外部轮询建议 `--smi-interval 1.0`）。
- `--l2-persist-mib M`：设置 CUDA persisting L2 cache 上限（本次限缓存评测设为 0）。

### 正式构建与运行
```bat
native_cuda\build.cmd
```
评测示例（工作目录为本仓库根目录，使用可读取 cv2/numpy 的 Python 环境）：
```bat
native_cuda\prebuilt\recavsr_native_cuda_opt2_sm120.exe --pack-dir native_cuda\pack --layer-stream --layer-slots 4 --budget-mib 8192 --weight-cache-budget-mib 2048 --l2-persist-mib 0 --defer-save --warmups 2 --runs 9 --output-prefix out --json out.json
```
完整复现脚本与证据见 `benchmarks/evidence/20261223_opt_v2/` 和 `docs/性能优化报告-20261223-v2-other-model-opt.md`。

补充诊断参数：`--sim-int8-group G`（及 `--sim-int8-lq`）仅用于在 CUDA 上将权重 INT8 量化后反量化回 BF16 做精度模拟实验，官方正式评测档位均未开启这些参数，输出均为未量化 BF16 权重推理结果。
