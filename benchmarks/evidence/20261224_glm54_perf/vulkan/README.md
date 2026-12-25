# Self-written Vulkan executor — B1 evidence (2026-12-25/26)

Environment: AMD Radeon RX 9060 XT 8 GB (RDNA4, wave64, cooperative matrices 16x16x16 f16), driver
32.0.32029.2010, Vulkan 1.4.359; Windows; exe built by `native/vulkan/build.cmd` (`recavsr_vk.exe`, MSVC 2022 +
glslang 16.7). Runtime dependency: the Vulkan loader/driver only — the exe imports KERNEL32.dll only and loads `vulkan-1.dll`
(the GPU driver) dynamically (`recavsr_vk.dependents.txt`).

Memory plan on the 8 GB card (measured allocatable device memory 5.75–7.0 GiB depending on desktop usage):
all DiT activations are FP16, DiT weights are streamed from pinned host memory through a 2-slot device ring
(276 MiB per layer) on a transfer queue; `--resident-layers` / `VK_RESIDENT` selects how many DiT layers stay
resident. All three Pareto points produce **bit-identical output** (sha256 `e7c08283a2cc275e…`).

| file | content |
|---|---|
| `vulkan_B1.eval.json` | quality vs `benchmarks/reference/B1` (per-frame PSNR-Y / SSIM-Y), gate result, Pareto table, stage comparison vs PyTorch references |
| `vulkan_res0.native.json`, `vulkan_resauto.native.json`, `vulkan_res10.native.json` | executor reports (3 steady runs + 1 warmup, per-phase timings, output sha256 per run) |
| `vulkan_res0.stdout.log` | executor stdout/stderr (fastest / lowest-VRAM configuration) |

| configuration | resident / streamed DiT layers | device memory | pinned host weights | steady loop median (3 runs) | output |
|---|---|---|---|---|---|
| lowest-VRAM = fastest (`--resident-layers 0`) | 0 / 30 | **4.21 GiB** | 8.09 GiB | **12.76 s** (4.78 fps) | identical |
| balanced (auto-fit) | 7 / 23 | 6.10 GiB | 6.20 GiB | 13.06 s | identical |
| max resident | 10 / 20 | 6.91 GiB | 5.39 GiB | 13.06 s | identical |

Headline (B1, 61 frames 320x240 -> 1280x960): **12.76 s** vs TensorRT FP16 13.572 s on the RTX 5060 Ti
(6% faster, on a card with roughly half the memory bandwidth); quality PSNR-Y 45.63 (min 38.49) / SSIM-Y 0.99692
(min 0.98836) vs the frozen PyTorch reference -> quality gate passed (>= 42.99 / >= 0.9940).
Package load 18.1 s (blob -> pinned FP16 weights + device upload), deterministic across runs (identical sha256 for all three configurations).

Numerical validation: every stage matches the PyTorch references within FP16 accumulation noise
(`stage_compare_vs_pytorch` in `vulkan_B1.eval.json`: DiT block 0 stages <= 1.2 %, block 29 output 2.4 %,
FlashDecoder backbone/refinement blocks <= 8 %, decoder LR path 0.3 %). Attention kernels are additionally
self-tested against a CPU reference (`--attntest`, `--attntest64`): self-attention max|d| 2e-5, cross 6e-5.

Driver findings (RX 9060 XT, 32.0.32029.2010), all worked around in `recavsr_vk.cpp` / shaders:
* void-form `coopMatMulAdd` yields zero accumulators; accumulators must be initialised (constructor copy, or
  `coopMatLoad` from zeroed LDS); constructing an accumulator inside a loop crashes the driver compiler;
  accumulator -> A-fragment chaining is broken (P round-trips through LDS);
* cross-queue timeline-semaphore hand-off (transfer -> compute, compute -> transfer) is not honoured; weight
  streaming is ordered with binary semaphores per ring slot (VK_SYNC=bin) or host fences (default);
* the Windows TDR trips on command buffers that mix host-visible reads with heavy compute and on device-lost
  from unbound descriptor sets (Event 4101); f32 package tensors are uploaded with 4-byte elements, bf16
  constants are converted to f32;
* measured GEMM throughput on model shapes with device-local buffers: 20–38 TFLOPS FP16.
