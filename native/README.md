# ReCaVSR B1 原生推理

本目录仅支持 B1、FlashDecoder、seed 42、固定 prompt、timestep 1000、无颜色校正。尺寸固定为 RGB 320×240、61 帧、25 fps，输出 RGB 1280×960。运行前核对包哈希。索引和着色器属于可信构建产物，不应加载来历不明的包。

## 构建

从项目根目录执行。Windows x64 使用 VS 2022 Community、CUDA Toolkit 12.8 和 Python 3.11 项目环境。仅 CUDA 编译需要 CUTLASS 头文件。Vulkan 使用系统加载器，离线编译 SPIR-V。在不同机器生成的六份 SPIR-V 需放到 Vulkan EXE 同目录。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install --target deps --no-deps nvidia-cutlass==3.8.0.0
git clone --depth 1 --branch v1.4.321 https://github.com/KhronosGroup/Vulkan-Headers.git
native\build.cmd cuda out_cuda
native\build.cmd vk out_vk
```

```sh
# macOS, glslangValidator 16.6.0, spirv-val
mkdir -p build
sh native/shaders.sh ../build/spv
```

## 输入和权重

将原始三个 safetensors 复制到独立项目的 checkpoints，保留仓库自带的 JSON。按基线文档设置 clean PATH。仅在缺失时重建参考，使用新目录生成每一份包。

```powershell
if (!(Test-Path benchmarks\reference\B1)) {
    & $py benchmarks\scripts\freeze_reference.py --case B1
}
Get-Content benchmarks\reference\B1\frames\frames.sha256
& $py native\pack.py pack1
```

参考 RGB SHA-256 必须为 `09519f2a47a5b808fc805deda8f5b31a9c07a9696f522783fb96a9b1a456a2c1`。打包在 CPU 上加载原始 BF16 DiT 和 FP32 FlashDecoder，按基线 TransformerSession 计算固定调制量及交叉注意力 K/V，再将运行时矩阵和向量转为 FP16。模型包中还包含 FP32 RoPE 表和六步冻结噪声。没有从参考载入 latent 或 RGB 作为推理数据。回退原精度可用未变更的 `benchmarks/scripts/bench_pytorch.py`，本原生执行器没有 BF16 模式。

`lr.rgb` 是基线视频解码出的逐帧 RGB8。两端在 GPU 内做完整 4× 双线性放大、归一化和像素重排。打包另存的 `input.rgb` 用于检查 OpenCV 放大结果，执行器不读取它。部署需要 `model.bin`、`index.txt`、`lr.rgb` 和核验用的 `manifest.json`。每个输出目录必须不存在。

## 调度和运行

```powershell
powershell -NoProfile -File native\run.ps1 -Exe out_cuda\b1.exe -Pack pack1 -Output run_a -Resident 32
& $py native\verify.py run_a\raw
# Vulkan 先在有 SPIR-V 的可执行文件目录运行 b1.exe probe
powershell -NoProfile -File native\run.ps1 -Exe out_vk\b1.exe -Pack pack1 -Output run_b -Resident 0 -Vulkan
& $py native\verify.py run_b\raw
```

`run.ps1` 默认两次预热、三次正式运行，清理进程 PATH，禁用 PTX JIT，保留逐轮原始输出、进程模块和采样结果。若使用 Windows PowerShell，脚本命令行需要允许本地脚本执行。原生 CLI 为 `b1.exe PACK NEW_RAW_DIR RESIDENT WARMUPS RUNS`，从 EXE 所在目录调用。评分与编码可在独立机器进行。评分调用原始 common.py 的 compare_videos，按帧均值判定，最差帧编号从零开始。三份输出一致且通过质量门禁后用基线 write_video 编码。

组 0 常驻，包含 FlashDecoder、固定表、小投影和噪声。第 1、2 组是两级因果卷积，第 3–32 组各含一个 DiT 块。`-Resident N` 将 0 至 N 组常驻，其余从主机分组传输。CUDA 可在新进程启动前设置 `$env:ASTRA_PREFETCH='1'` 启用双缓冲，或 `$env:ASTRA_PROFILE='1'` 记录逐算子事件。删除对应环境变量即可恢复。预取开启时 stream 是可见等待，overlapped_copy 是复制流总时长，二者不可相加。逐算子模式带插桩成本，只用于定位。

B1 依次处理 21+5×8 个 RGB 帧，共 6+5×2 个 latent。两级因果卷积首次复制左端点，后续分别使用前两帧输入和前两帧中间特征。按 1280 行分批展开卷积，复用 FFN 空间。每个时间步先计算全部当前帧 KV，再更新 recent 和 anchor。时间原点为零时可存储已旋转的 DiT 键。Decoder 缓存未旋转键，下一步重新以相对时刻旋转，首个 latent 仅取四帧中的最后一帧。模型循环从输入上传至最后一次 RGB 回读，包含权重流式、设备同步和预处理，不含读盘、压缩视频解码、写盘和编码。

CUDA 使用编译期 CUTLASS GEMM、手写 PTX MMA 在线注意力、FP32 归约。Vulkan 用 32 线程子组、16×16×16 cooperative matrix、设备地址和按组主机可见缓冲。预算根据 VK_EXT_memory_budget 查询。两端均以 FP32 累积点积和 softmax。
