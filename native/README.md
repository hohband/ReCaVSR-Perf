# ReCaVSR native runtimes (kimi)

## Directory map

- `common/pack_weights.py`: read-only checkpoint conversion, fixed-conditioning generation and B1 RGB decode.
- `common/score_output.py`: unmodified baseline quality functions and output-hash checks.
- `common/bench_process.py`: independent NVIDIA memory and process-RSS sampling.
- `cuda/`: complete B1 native C++/CUDA executor and unit/micro benchmarks.
- `vulkan/`: complete B1 native Vulkan executor, layered weight streaming, compute shaders, probes and unit tests.

See `docs/原生性能与验收-kimi.md` for semantics, measured results, current Vulkan coverage and limitations. Microbenchmarks are not full-model results.

## CUDA build

Tested with Visual Studio 2022 17.6 and CUDA 12.8 on sm_120:

```powershell
powershell -ExecutionPolicy Bypass -File native\cuda\build.ps1 -SelfTestOnly
build\native-cuda\recavsr_cuda_selftest.exe
powershell -ExecutionPolicy Bypass -File native\cuda\build_release.ps1
```

The release executable statically links cudart and the MSVC runtime. It does not load a framework or vendor GEMM/attention library.

## Main configurations

```powershell
# Fast, resident BF16 DiT weights
build\native-cuda\recavsr_cuda.exe --pack <PACK> --output <NEW.rgb> --warmups 2 --runs 3 --warp-attention --report <NEW.json>

# Lower device memory, layer-streamed BF16 DiT weights
build\native-cuda\recavsr_cuda.exe --pack <PACK> --output <NEW.rgb> --warmups 2 --runs 3 --stream-weights --warp-attention --report <NEW.json>

# Quality-first decoder attention path
build\native-cuda\recavsr_cuda.exe --pack <PACK> --output <NEW.rgb> --warmups 2 --runs 3 --no-decoder-prerope --warp-attention --report <NEW.json>
```

Every steady run writes `<output>.runN.rgb`; the base output is the final steady frame set. Existing names are rejected. Use new paths for every experiment.

The native plan currently targets only B1 (61 frames, 1280×960 output) and the released checkpoint. Do not pass other geometry.

## Full Vulkan build and run

```powershell
powershell -ExecutionPolicy Bypass -File native\vulkan\build_release.ps1
recavsr_vulkan.exe --pack <PACK> --shaders <SHADERS_FULL> --output <NEW.rgb> --warmups 2 --runs 3 --report <NEW.json>
```

The RX 9060 XT full B1 implementation passes the 8 GB budget, 61-frame quality and three-run determinism gates. Its measured 26.468700 s median remains slower than the 13.868122 s speed target; see the main report for the remaining GEMM/FlashDecoder bottleneck.

## Vulkan tools

```powershell
powershell -ExecutionPolicy Bypass -File native\vulkan\build_probe.ps1
powershell -ExecutionPolicy Bypass -File native\vulkan\build_selftest.ps1
```

Deploy `recavsr_vulkan_probe.exe`, `recavsr_vulkan_gemm_selftest.exe`, and `gemm_selftest.spv` to the target, then run:

```powershell
recavsr_vulkan_probe.exe > device.json
recavsr_vulkan_gemm_selftest.exe gemm_selftest.spv
```

`gemm_fp32.comp` is the 64×128/K=64 production-matrix candidate for the 32 KiB LDS target. Full-model Vulkan completion and validation must be established by B1 evidence, not inferred from these unit tests.
