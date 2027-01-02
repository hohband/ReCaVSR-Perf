# ReCaVSR kimi31 原生 Windows 执行器

## 文件

- `recavsr_cuda.exe`：NVIDIA 原生 CUDA，静态 CUDA Runtime。
- `recavsr_vulkan.exe`：AMD 原生 Vulkan，动态加载 `vulkan-1.dll`。
- `shaders/`：自写 SPIR-V compute shaders。
- `run_cuda_fast.ps1`、`run_cuda_stream.ps1`、`run_vulkan.ps1`：示例命令。

直接依赖审计：两个 EXE 均仅列出 `KERNEL32.dll`。推理不需要 Python、ONNX Runtime、TensorRT、PyTorch、cuBLAS、cuDNN、DirectML 或 ROCm。

## 输入

ZIP 不包含权重。需要从原始 checkpoint 用 `native/pack_model.py` 重新生成 `model_bf16.rcv`，用 `native/prepare_input.py` 生成 `input_B1.rci`。冻结参考仅用于评分，不得作为推理输入。

## 运行

```powershell
.\run_cuda_fast.ps1 -Pack E:\path\model_bf16.rcv -Input E:\path\input_B1.rci -Output E:\path\out_fast
.\run_cuda_stream.ps1 -Pack E:\path\model_bf16.rcv -Input E:\path\input_B1.rci -Output E:\path\out_stream
.\run_vulkan.ps1 -Pack C:\path\model_bf16.rcv -Input C:\path\input_B1.rci -Shaders C:\path\shaders -Output C:\path\out_vulkan
```

输出目录必须不存在。每次运行写出原始 HWC uint8 RGB 和 JSON 计时/显存记录。

## 当前验收状态

- NVIDIA：61 帧质量与跨进程确定性通过，最快约 40 秒；仍慢于 TensorRT FP16 的 11.4097 秒。
- AMD：61 帧和 8 GB 显存内运行通过，但 body 数值误差未达到 42.99/0.9940 门禁，不能视为合格完成。
