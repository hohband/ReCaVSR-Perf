**口径**：B1 用例（`assets/bench/demo_2.mp4`，61 帧，320×240 → 1280×960），与
`benchmarks/evidence/20261217_baseline` 完全一致：warmup 1 次、steady 3 次取中位数，
质量对同一份冻结参考（`benchmarks/reference/B1`）逐帧计算。
外部显存峰值由 `nvidia-smi` 独立线程按秒采样（同一口径覆盖全部后端）。

**读表要点**

1. **四个基线后端的质量全部回到 2026-12-17 基线值**：ORT FP16 45.238 dB（基线 45.24）、
   ORT FP32-WS 45.43 dB（基线 45.43）、TensorRT FP16 43.016 dB（基线 42.99）、
   TensorRT FP32-WS 43.216 dB（基线 43.22）。之前复测得到的 40.2 dB 是**下载损坏的权重**
   造成的，不是后端回归（见 8.8）。
2. **速度普遍快于基线**：ORT FP16 15.828 → **13.469 s**、ORT FP32-WS 91.655 → **76.704 s**、
   TensorRT FP16 13.572 → **11.832 s**、TensorRT FP32-WS 21.863 → **20.913 s**。
   同一台机器、同一套脚本、同一批权重，差值来自驱动与运行库的版本。
3. **原生 CUDA 执行器仍是 12.10 dB**：它与冻结参考的差异来自 DiT latent 的
   1.5–2.8% 相对误差（见 8.8.3），而其它后端因为复用 cuDNN 的 `Conv3d` 而与参考逐位一致。
   12.659 s / 4.819 fps 的速度是最好的（除 TensorRT FP16 外）。
   本轮按参考实现修正了 FlashDecoder 的缓存窗口、时间维 RoPE 的越界查表与 K/V cache
   的错位拷贝（见 8.8.4），PSNR-Y 为 **12.0971 dB**，端到端 12.659 s。
4. **原生 Vulkan 执行器**（本轮新增，见第 5 节）在结构上与原生 CUDA 一致，但它是另一份
   独立实现：GEMM 用 FP32 FMA 而非张量核，所以慢一个量级；其输出与冻结参考的 PSNR-Y
   **12.066 dB**（BF16 67.479 s）/ **12.064 dB**（INT8 + FFN 流式 77.276 s），
   两份输出质量几乎相同。
5. **AMD（RX 9060 XT 8 GB）上的 Vulkan 执行器已端到端跑通**：INT8 权重 + FFN 流式，
   设备侧只占 **4.86 GiB / 7.70 GiB**，没有触发显存不足；
   **429.151 s / 0.142 fps**，输出 PSNR-Y 12.0641 dB，与本机同模式（12.0642 dB）一致。
   瓶颈是 FP32 FMA 的 GEMM —— RDNA4 支持 `VK_KHR_cooperative_matrix`（已实测确认），
   换成矩阵核是下一步。
6. **Vulkan 后端此前的 `VK_ERROR_DEVICE_LOST` 已定位并修复**：Windows 事件日志里的
   `nvlddmkm` Event 153（GPU 错误）指向"单次提交里塞进上千个 dispatch"这一批量提交方式；
   改成每个 dispatch 单独提交并等待后，本机与 AMD 机都不再复现（见 5.6）。
