# ReCaVSR native Vulkan executor

A Vulkan compute backend for the ReCaVSR pipeline, aimed at the AMD
RX 9060 XT 8 GB target where neither TensorRT (NVIDIA only) nor ONNX Runtime
ROCm (Linux only) is an option.  The executor reads the same `RCVSPK01` weight
package as the CUDA backend (`tools/pack_weights.py`), so both backends run on
one artefact.

## Status

| Item | State |
| --- | --- |
| Host layer (device, buffers, pipelines, one submission per frame) | done |
| Shader toolchain (glslang -> SPIR-V -> embedded header) | done |
| RMSNorm kernel, bit exact against a CPU reference | done |
| Remaining kernels | in progress |
| AMD RDNA tuning | not started |

The machine this was developed on has an NVIDIA RTX 5060 Ti and an Intel UHD
770, **no AMD GPU**, so the numbers below are not AMD numbers.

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
The resident plan for the AMD card is therefore:

| Buffer | Size |
| --- | --- |
| DiT weights (BF16) | 10.11 GB |
| FlashDecoder weights (BF16) | 0.22 GB |
| DiT activations and KV cache | < 0.2 GB |
| **Total** | **> 10.5 GB** |

Two ways out, both to be measured before the AMD claim is made:

* **FP8 (E4M3) weights with per output channel scales**: 5.06 GB + 0.22 GB,
  which leaves room inside 8 GB.  E4M3 has three mantissa bits, so the
  quantisation error has to be measured against the quality gate.
* **Host streaming**: keep the BF16 weights in host RAM and upload one layer
  per step.  The DiT runs six steps per frame, so this moves 63.6 GB per frame
  over PCIe and is not competitive.

The Vulkan executor keeps the weights in a host visible, device local memory
type where the driver offers one (ReBAR), so the resident footprint is real
video memory and not system RAM.
