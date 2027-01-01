# ReCaVSR native Vulkan executor

A Vulkan compute backend for the ReCaVSR pipeline, aimed at the AMD
RX 9060 XT 8 GB target where neither TensorRT (NVIDIA only) nor ONNX Runtime
ROCm (Linux only) is an option.  The executor reads the same `RCVSPK01` weight
package as the CUDA backend (`tools/pack_weights.py`), so both backends run on
one artefact.

## Status

| Item | State |
| --- | --- |
| Host layer (device, buffers, pipelines, per dispatch submission) | done |
| Shader toolchain (glslang -> SPIR-V -> embedded header) | done |
| All 39 kernels (GEMM BF16/INT8, norms, attention, LQ, misc) | done |
| RMSNorm kernel, bit exact against a CPU reference | done |
| Self test (`vk_selftest.exe`) | done |
| 8 GB budget (INT8 weights + host streaming of the FFN) | done |
| AMD RDNA tuning (matrix cores via `VK_KHR_cooperative_matrix`) | not started |

The executor runs end to end on an NVIDIA RTX 5060 Ti (development machine) and
on the AMD RX 9060 XT 8 GB target (`ssh win-6800xt`).

## Build

The Vulkan SDK is not installed, so three pieces are fetched into
`%RCSR_VULKAN_SDK%` (default `E:\ReCaVSR_minimax_01\vulkan_sdk`):

| Piece | Source |
| --- | --- |
| `glslang/bin/glslang.exe` | Khronos glslang `main-tot` release |
| `vkheaders/Vulkan-Headers-main/include` | Khronos Vulkan-Headers |
| `lib/vulkan-1.lib` | generated from `%SystemRoot%\System32\vulkan-1.dll` with `dumpbin /exports` + `lib /def` |

```powershell
powershell -File native\vulkan\build.ps1 -Target recavsr_vulkan
```

`build.ps1` compiles every `shaders/*.comp` with glslang, embeds the SPIR-V
into `build/spv/spirv.h` and compiles the C++ sources with MSVC.  The script is
pure ASCII because PowerShell 5.1 reads a UTF-8 file without a BOM as ANSI.

## Command line

```
recavsr_vulkan --pack <pack> --input <raw rgb> --output <raw rgb>
               [--frames N] [--width W] [--height H] [--warmup N] [--runs N]
               [--json <file>] [--int8-weights] [--stream-weights]
               [--no-sync-dispatch]
```

| Flag | Effect |
| --- | --- |
| `--int8-weights` | The 291 weight matrices of the GEMMs are quantised to INT8 with one scale per output channel on the host; only the INT8 copy reaches the device. |
| `--stream-weights` | The 60 feed forward matrices of the DiT (2520 MiB as INT8) stay in the host memory and are uploaded into a 42 MiB staging buffer right before the GEMM that needs them.  Implies `--sync-dispatch`. |
| `--no-sync-dispatch` | Batches the dispatches into one submission per stage instead of submitting every dispatch on its own.  Faster, but the NVIDIA driver loses the device with `VK_ERROR_DEVICE_LOST` when a single submission holds thousands of dispatches (see the report, section 5.6). |

The environment variable `RCSR_VK_PROBE=1` prints the name and the group count
of every dispatch, which is how the fault above was localised.

## Shader ABI

Every kernel is one `shaders/*.comp` file and follows these rules.

1. **Compute entry point** is `main()`; the local size is declared in the
   shader with `layout(local_size_x = ...) in;`.
2. **Bindings** are storage buffers in descriptor set 0, numbered from 0 in
   the order the host binds them.  BF16 payloads are declared as
   `uint16_t x[]`, FP32 payloads as `float x[]`, and integer payloads as
   `uint x[]` or `int x[]`.
3. **Parameters** go into a single push constant block.  The host mirrors the
   block with an identical C++ struct; the field order and the field types are
   part of the contract.
4. **Arithmetic** is FP32.  BF16 inputs are widened with
   `rcsr_bf16_to_f32()`, which is exact, and outputs are narrowed with
   `rcsr_f32_to_bf16()` (round to nearest even), which is the same rounding
   the CUDA backend uses.
5. **Reduction order** must not depend on the subgroup size: AMD RDNA uses 64
   wide subgroups, NVIDIA uses 32.  The kernels use an explicit workgroup tree
   reduction instead of `subgroupAdd`.
6. **Barrier**: Vulkan has no implicit dependency between dispatches, so the
   host inserts a compute to compute memory barrier after every dispatch.

`shaders/rcsr_common.glsl` holds the shared helpers (BF16 conversion, GELU
tanh, SiLU).

## Memory budget for the 8 GB AMD target

The BF16 weights are 10.6 GB, which does not fit into 8 GB of video memory.
The plan that is implemented and measured:

| Part | Size | Where |
| --- | ---: | --- |
| GEMM weights, INT8 with a scale per output channel | 4.38 GiB | device |
| of which the DiT feed forward matrices | 2.46 GiB | **host**, uploaded on demand |
| Non GEMM weights (modulation, RoPE, normalisation tables) | 195 MiB | device |
| Activations (QKV, FFN, im2col, LQ, FlashDecoder, KV cache) | 2879 MiB | device |
| Streaming staging buffer (the largest FFN matrix, INT8) | 42 MiB | device |
| **Total on the device** | **5.07 GiB** | |

`--stream-weights` keeps the feed forward matrices in the host memory.  The
upload happens right before the GEMM that needs them and is a submission of its
own, so the executor submits every dispatch separately (which is also what
removes the driver fault of the batched submission).

The streaming path was verified to produce **bit identical** output to the
resident INT8 path, so it only changes how the weights are moved.

The Vulkan executor keeps the weights in a host visible, device local memory
type where the driver offers one (ReBAR), so the resident footprint is real
video memory and not system RAM.  The executor prints its own memory
breakdown per buffer at start up (`[vk] device memory by buffer`), and
`tools/pack_weight_budget.py` reports how much each weight category needs.
