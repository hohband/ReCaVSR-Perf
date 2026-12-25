# Native CUDA executor — B1 evidence (2026-12-24)

Environment: NVIDIA GeForce RTX 5060 Ti 16 GB (CC 12.0, 36 SMs), driver API 13.0 / CUDA 12.8 static runtime,
Windows, exe built by `native/cuda/build.cmd` (`recavsr_native.exe`, MSVC 2022 + nvcc, sm_120).

Input: frozen B1 LQ blocks (`b1_lq_blocks.f32`, sha256 `b5f31ba2…`), frozen package `recavsr_b1.blob`
(sha256 `99a8a8df…`, see `native/tools/pack_model.py`), noise taken from the frozen reference dumps.

| file | content |
|---|---|
| `cuda_bf16_B1.eval.json` | `native/tools/eval_native.py` report: 3 steady runs + 1 warmup, quality vs `benchmarks/reference/B1`, nvidia-smi peak, hashes |
| `cuda_bf16_B1.native.json` | raw executor report (per-run loop times, per-phase / per-decoder-step timings, output sha256 per run) |
| `cuda_bf16_B1.stdout.log` | executor stdout/stderr |
| `cuda_stage_compare.json` | per-stage comparison of `--validate` dumps against the PyTorch stage references (`native/tools/dump_stage_refs.py`) |

Headline (B1, 61 frames 320x240 -> 1280x960): steady loop median **8.720 s** (TRT FP16 13.572 s -> 1.56x faster),
bit-identical output across the 3 steady runs and the cold run (sha256 `1d9acd20a7c2acde…`),
PSNR-Y 46.59 (min 38.04) / SSIM-Y 0.99718 (min 0.98682) vs the frozen PyTorch reference -> quality gate passed
(>= 42.99 / >= 0.9940). Peak device memory 12.7 GiB (nvidia-smi).

Numerical validation: every stage matches PyTorch within BF16 accumulation noise (`cuda_stage_compare.json`,
relative RMS <= ~0.05 except tensors whose reference dump has different semantics, see `native/tools/compare_dumps.py`).
The largest residual is the refinement attention (logit span ~1.5e3, near-argmax softmax) where accumulated BF16
input differences of ~0.1 % flip competing keys; a numpy re-computation from the executor's own q/k/v reproduces the
executor's output, so this is precision sensitivity rather than a kernel defect (TRT FP16 deviates more: 42.99 dB).

## Pareto configurations (2026-12-26)

DiT layer weights can be streamed from pinned host memory through a 2-slot device ring (copy stream + events;
modulation and cross-attention K/V stay resident). `--config fastest|balanced|lowmem` (or `--resident-layers N`).
All three produce bit-identical output (sha256 `1d9acd20a7c2acde…`); quality identical to the table above.

| configuration | resident DiT layers | device weights (+ring) | pinned host weights | peak device memory (nvidia-smi) | steady loop median (3 runs) |
|---|---|---|---|---|---|
| fastest (`fastest`) | 30 | 8.95 GiB | 0 | 12.7 GiB | **8.720 s** |
| balanced (`balanced`) | 12 | 4.64 GiB | 4.85 GiB | 8.3 GiB | 8.811 s |
| lowmem (`lowmem`) | 0 | 1.40 GiB | 8.09 GiB | **5.0 GiB** | 8.856 s |

Files: `cuda_lowmem_B1.{eval,native}.json`, `cuda_balanced_B1.{eval,native}.json` (+ stdout logs).
