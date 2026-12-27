# ReCaVSR B1 原生推理

[测试结果、证据与验收边界](../docs/原生性能与验收-astra.md)。[CUDA cu16 最新实片与复现](../docs/CUDA-B1-cu16.md)、[RX 9060 XT vk31 实测与复现](../docs/Vulkan-B1-vk31.md)和[早期实片与紧凑模式](../docs/RX9060XT-B1.md)。本目录仅支持 B1、FlashDecoder、seed 42、固定 prompt、timestep 1000、无颜色校正。尺寸固定为 RGB 320×240、61 帧、25 fps，输出 RGB 1280×960。运行前核对包哈希。索引和着色器属于可信构建产物，不应加载来历不明的包。

## 构建

从项目根目录执行。Windows x64 使用 VS 2022 Community、CUDA Toolkit 12.8 和 Python 3.11 项目环境。仅 CUDA 编译需要 CUTLASS 头文件。Vulkan 使用系统加载器，离线编译 SPIR-V。将离线生成的六份 SPIR-V 放到 Vulkan EXE 同目录。build.cmd 的输出名用项目根目录下尚不存在的一级目录。实际编译机器为 LLWIN，Vulkan 程序也在此交叉部署到 WIN9600XT。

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
# 可选，标量归一化版本，需独立部署到另一个 EXE 目录
sh native/shaders.sh ../build/spv_scalar scalar
```

默认向量版优先速度。推荐的 scalarTwo31 使用标量归一化和 ASTRA_HOT=2。若要保留 vk29 的质量均值，用同一个 vk31 EXE 和 spv_scalar 下的六个文件，按下文设置 ASTRA_PREFETCH=1 与 ASTRA_HOT=2 或 3。标量归一化在编译时选择，两个版本的 1.spv 不同，分别运行 probe 和评分。

## 输入和权重

交付包 `astra-b1-win64-vk31s.zip` 包含 CUDA 和 Vulkan 程序、着色器、运行脚本及校验清单。模型包按需生成，两台测试机在验收后均已清理打包目录。已有交付包时可以跳过编译，按以下步骤恢复推理环境。

1. 在 win-home 的项目根目录使用项目 Python。打包需要 `checkpoints/` 下的原始权重和配置、`assets/bench/demo_2.mp4` 以及 `benchmarks/reference/B1/noise/` 中的六份冻结噪声。保留完整冻结参考供复评使用。
2. 执行下方打包和校验命令。CUDA 与 Vulkan 共用同一份包，只需打包一次。
3. 在 win-home 上运行 CUDA 时指定 `-Pack pack1`。运行 Vulkan 时，将下文列出的四个部署文件复制到 win-6800xt 的独立目录，在目标机复核哈希并将 `-Pack` 指向该目录。两端各需约 9 GiB 存放部署文件。

首次部署时将三个原始 safetensors 复制到独立项目的 checkpoints，保留仓库自带的 JSON。按基线文档设置 clean PATH。仅在缺失时重建参考，使用新目录生成每一份包。若项目虚拟环境位于其他目录，将下方 `$py` 改为对应解释器路径。

```powershell
$py = '.\.venv\Scripts\python.exe'
if (!(Test-Path benchmarks\reference\B1)) {
    & $py benchmarks\scripts\freeze_reference.py --case B1
}
Get-Content benchmarks\reference\B1\frames\frames.sha256
& $py native\pack.py pack1
```

参考 RGB SHA-256 必须为 `09519f2a47a5b808fc805deda8f5b31a9c07a9696f522783fb96a9b1a456a2c1`。打包在 CPU 上加载原始 BF16 DiT 和 FP32 FlashDecoder，按基线 TransformerSession 计算固定调制量及交叉注意力 K/V，再将运行时矩阵和向量转为 FP16。模型包中还包含 FP32 RoPE 表和六步冻结噪声。没有从参考载入 latent 或 RGB 作为推理数据。回退原精度可用未变更的 `benchmarks/scripts/bench_pytorch.py`，本原生执行器没有 BF16 模式。

`lr.rgb` 是基线视频解码出的逐帧 RGB8。两端在 GPU 内做完整 4× 双线性放大、归一化和像素重排。打包另存的 `input.rgb` 用于检查 OpenCV 放大结果，执行器不读取它。部署需要 `model.bin`、`index.txt`、`lr.rgb` 和核验用的 `manifest.json`。每个输出目录必须不存在。

核对打包结果的 SHA-256。在目标机复核时，从本分支取 `benchmarks/evidence/astra/reference.json`，并将 `$packDir` 设为实际部署目录。打包环境或换行约定变化会影响哈希，需先查明原因再做比较。

```powershell
$packDir = 'pack1'
$gold = (Get-Content -Raw benchmarks\evidence\astra\reference.json | ConvertFrom-Json).pack
foreach ($entry in @{'model.bin'=$gold.model_sha256; 'index.txt'=$gold.index_sha256; 'lr.rgb'=$gold.lr_sha256}.GetEnumerator()) {
    if ((Get-FileHash (Join-Path $packDir $entry.Key)).Hash -ne $entry.Value) {throw $entry.Key}
}
```

## 调度和运行

下例从无 ASTRA 开关的 PowerShell 开始。精确复测 CUDA 的 dual10、warp11 请分别使用交付包的 cu10、cu11。当前源码构建为 cu16、vk31。从 cu11 起，CUDA 将主机 KV 模式改为延后权重预取，未用主机 KV 时沿用原调度。

```powershell
# CUDA 全常驻 full16
$env:ASTRA_GEMM='4'
powershell -NoProfile -File native\run.ps1 -Exe out_cuda\b1.exe -Pack pack1 -Output run_a -Resident 32
& $py native\verify.py run_a\raw
# CUDA 投影常驻 fast16 和低显存 low16
$env:ASTRA_PREFETCH='1'
$env:ASTRA_HOT='3'
powershell -NoProfile -File native\run.ps1 -Exe out_cuda\b1.exe -Pack pack1 -Output balanced -Resident 0
& $py native\verify.py balanced\raw
& $py native\video.py out_cuda\b1.exe pack1 cold_video 0
Remove-Item Env:ASTRA_HOT
$env:ASTRA_COMPACT='1'
$env:ASTRA_HOST_KV='1'
powershell -NoProfile -File native\run.ps1 -Exe out_cuda\b1.exe -Pack pack1 -Output compact -Resident 0
& $py native\verify.py compact\raw
Remove-Item Env:ASTRA_HOST_KV,Env:ASTRA_COMPACT,Env:ASTRA_PREFETCH,Env:ASTRA_GEMM
# 在 Vulkan 目标机的新 PowerShell 中运行全流式版 fast31。
$env:ASTRA_PREFETCH='1'
Push-Location out_vk
.\b1.exe probe
$probeExit = $LASTEXITCODE
Pop-Location
if ($probeExit -ne 0) { throw "Vulkan probe failed" }
powershell -NoProfile -File native\run.ps1 -Exe out_vk\b1.exe -Pack pack1 -Output run_b -Resident 0 -Vulkan
# 将 run_b 的三份 RGB 复制到评分机后运行
& $py native\verify.py run_b\raw
```

`run.ps1` 默认两次预热、三次正式运行，清理进程 PATH，禁用 PTX JIT，保留逐轮原始输出、进程模块和采样结果。若使用 Windows PowerShell，脚本命令行需要允许本地脚本执行。原生 CLI 为 `b1.exe PACK NEW_RAW_DIR RESIDENT WARMUPS RUNS`，从 EXE 所在目录调用。评分与编码可在独立机器进行。评分调用原始 common.py 的 compare_videos，按帧均值判定，最差帧编号从零开始。三份输出一致且通过质量门禁后用基线 write_video 编码。

组 0 常驻，包含 FlashDecoder、固定表、小投影和噪声。第 1、2 组是两级因果卷积，第 3–32 组各含一个 DiT 块。`-Resident N` 将 0 至 N 组常驻，其余从主机分组传输。CUDA 和 Vulkan 都可在新进程启动前设置 `$env:ASTRA_PREFETCH='1'` 启用双缓冲。两端均支持 `$env:ASTRA_PROFILE='1'` 记录逐算子事件。删除对应环境变量即可恢复。预取开启时 stream 是可见等待，CUDA 的 overlapped_copy 是复制流总时长，二者不可相加。逐算子模式带插桩成本，只用于定位。

B1 依次处理 21+5×8 个 RGB 帧，共 6+5×2 个 latent。两级因果卷积首次复制左端点，后续分别使用前两帧输入和前两帧中间特征。默认按 1280 行分批展开卷积，复用 FFN 空间。每个时间步先计算全部当前帧 KV，再更新 recent 和 anchor。时间原点为零时可存储已旋转的 DiT 键。Decoder 缓存未旋转键，下一步重新以相对时刻旋转，首个 latent 仅取四帧中的最后一帧。模型循环从输入上传至最后一次 RGB 回读，包含权重流式、设备同步和预处理，不含读盘、压缩视频解码、写盘和编码。

CUDA 使用编译期 CUTLASS GEMM、手写 PTX MMA 在线注意力、FP32 归约。Vulkan 用 32 线程子组、16×16×16 cooperative matrix、设备地址和按组主机可见缓冲。预算根据 VK_EXT_memory_budget 查询。两端均以 FP32 累积点积和 softmax。

## 运行选项与边界

启用开关靠设置环境变量，关闭须用 `Remove-Item Env:变量名`。若从上述示例重新开始，先移除所有 ASTRA 开关。CUDA 和 Vulkan 都按奇偶组轮换。全部 32 组都流式时，第二个大卷积只到偶数槽，因此另一槽只须容纳一个 Transformer 层。只常驻第 1 组时流式组数为奇数，两槽均按最大组分配。

- 两端的 `ASTRA_COMPACT=1` 用 Q 的起始地址存放 FFN 临时值，重新计算每层所需历史容量。卷积展开复用 hidden，前后两级每批最多 768 和 256 行。移除开关恢复原布局。此选项需配套本轮 EXE。
- 两端的 `ASTRA_HOST_KV=1` 默认卸载所有层的跨步 DiT 历史。可附加 `ASTRA_KV_FROM=15` 将第 15 到 29 层历史放在主机，层号从 0 起。可选起点为 0 到 27，最后两层无跨步历史。移除 HOST_KV 后起点无效。
- Vulkan 的主机 KV 使用非本地堆的可映射一致内存，通过计算队列显式复制。kv_copy 与 dit_blocks_out 分列。默认直接把流式权重读入映射区，设置 `ASTRA_BUFFERED_LOAD=1` 恢复中间副本。全部流式时，在最后一层与解码阶段提前预取下一步第一组权重。vk31 在长归约与部分 3072 维投影中使用 128 列分块，自注意力与交叉注意力使用转置 V。必须部署同一构建的 EXE 和六份着色器。与 vk26、vk27 混搭会产生错误结果。
- CUDA 和 Vulkan 在预取时可设置 `ASTRA_HOT=1`、`2` 或 `3`，让每个流式 DiT 块的 Q、Q/K 或 Q/K/V 权重和偏置常驻。resident=0 时每档增加约 540.2 MiB 分配。Vulkan 的 three31、two31、one31 分别使用 3、2、1。向量版均衡配置为 two31，若优先节省约 541 MiB 显存可选 one31。fast31 省略该变量。Vulkan 的紧凑版在所有组流式时让大卷积复用两块 DiT 缓冲区，等待卷积完成后再传输首个 DiT 块。两端最低显存版均先移除该变量，再设置 `ASTRA_COMPACT=1` 和 `ASTRA_HOST_KV=1`。
- CUDA 的 `ASTRA_HOST_KV=1` 将跨步 DiT 键值放在额外的页锁定内存里，精度不变。历史读取与更新在主流中顺序执行。先读当前层 KV，再发起下一层大权重预取。设置 `ASTRA_EARLY_WEIGHTS=1` 可复现较早的传输顺序。kv_copy_in_dit 已计入 DiT，kv_bytes 不含权重。最后一轮没有后续读者，省略下一轮缓存写入。Decoder 的状态一直留在显存。
- CUDA 的 `ASTRA_GEMM` 默认为 0，使用 128×128×32 分块、64×64 warp、3 级流水。1 使用 64×32 warp，2 使用 128×64×32、64×32 warp、4 级流水，3 仅在 N≤2048 时使用方案 2。cu16 实测设为 4，按形状选择 64×64 或 128×128 工作组分块和遍历顺序。
- cu16 将八个 token 的 V 分组重排，DiT 只打包新帧，交叉注意力复用临时区。CUDA 在 resident=0 且启用预取时提前复制下一步的第 1 组。此时额外开启 COMPACT 会让两级卷积与两个 DiT 权重槽共用分配，每步在第二级卷积之后延迟第 3 组的复制，少分配约 150 MiB。
- Vulkan 需要支持 shuffle 的 32 线程子组、FP16 输入、FP32 累加且支持收窄到 FP16 输出的 16×16×16 cooperative matrix、设备地址、8/16 位存储、可见且一致的主机内存和显存预算扩展。预取另需独立传输队列。默认选择 AMD 独显。vk31 直接访问 cooperative matrix 片段，依赖 RX 9060 XT 上实测的 wave32 元素排列。换设备、驱动或编译器后必须先跑 probe 并重新验证 B1。可设置 `ASTRA_NV_VULKAN=1` 诊断 NVIDIA 驱动兼容性。每批至多 64 个操作，流式、回读处另有同步。开启 `ASTRA_TRACE` 会逐算子提交，`ASTRA_UNCACHED` 取消对回读缓存的要求。
- `b1.exe probe` 是 Vulkan 自检。它检查 16×16 全一矩阵、边缘分块带偏置 GEMM、FFN 上下投影与 3072 维投影的分块布局和三种注意力的非均匀输入。CPU 对照按行步长 13 抽样，允许二进制半精度舍入的绝对误差小于 0.0005。随后用大尺寸零 Q/K 和常值 V 检查输出。这些检查不能替代 61 帧质量验证。
- `video.py` 是独立的 MP4 I/O 适配器，仅需 PyAV 和 NumPy。与包在同一卷上新建目标目录，以硬链接复用只读模型与索引。计时从打开源视频到封装结束，包括原生进程启动、加载、一次推理和 RGB 落盘。输入哈希检查、建目录、最后的帧数和哈希检查不计时。原生程序可完全脱离 Python 运行。各项质量只对编码前输出评分。
