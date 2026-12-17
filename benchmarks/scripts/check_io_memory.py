"""Measure input/output tensor sizes and standalone VRAM peaks for B0..B3.

This does not load the ReCaVSR model. It reports:
- host uint8 input/output frame tensors (exact)
- equivalent FP32/BF16 full-tensor sizes (reference only)
- actual CUDA allocation peak while calling prepare_block() on every schedule block
- actual CUDA allocation peak for FlashDecoder output chunk + rgb_uint8 conversion
  (using a synthetic BF16 tensor of the real padded chunk shape)

Run on a CUDA machine:
  .venv/Scripts/python.exe benchmarks/scripts/check_io_memory.py --json-out benchmarks/evidence/20261218_io_memory/io_memory.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from recavsr_infer.runtime.constants import SPATIAL_TOKEN_STRIDE
from recavsr_infer.video import block_schedule, prepare_block, read_video, rgb_uint8, scaled_size

from common import CASES, env_info, git_info, nvidia_smi_info, write_json


def _gib(n: int | float) -> float:
    return float(n) / 2**30


def measure_case(case: str, spec: dict, device: torch.device) -> dict:
    frames, _ = read_video(spec["input"], limit=spec["frames"])
    in_n, in_h, in_w, in_c = frames.shape
    out_h, out_w = scaled_size(in_h, in_w, 4.0)
    padded_h = out_h + (-out_h) % SPATIAL_TOKEN_STRIDE
    padded_w = out_w + (-out_w) % SPATIAL_TOKEN_STRIDE
    latent_h, latent_w = padded_h // 16, padded_w // 16
    token_h, token_w = padded_h // SPATIAL_TOKEN_STRIDE, padded_w // SPATIAL_TOKEN_STRIDE

    in_u8 = int(frames.nbytes)
    out_u8 = int(in_n * out_h * out_w * 3)

    blocks = []
    max_prep_alloc = 0
    max_prep_reserved = 0
    for start, valid, block in block_schedule(len(frames)):
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        lq = prepare_block(frames, start, valid, block, device=device, scale=4.0)
        torch.cuda.synchronize(device)
        prep_s = time.perf_counter() - t0
        alloc = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.max_memory_reserved(device)
        rec = {
            "start": start,
            "valid_frames": valid,
            "padded_frames": block,
            "lq_shape": list(lq.shape),
            "lq_dtype": str(lq.dtype),
            "lq_bytes": int(lq.numel() * lq.element_size()),
            "lq_bytes_gib": _gib(lq.numel() * lq.element_size()),
            "prepare_peak_allocated_bytes": int(alloc),
            "prepare_peak_allocated_gib": _gib(alloc),
            "prepare_peak_reserved_bytes": int(reserved),
            "prepare_peak_reserved_gib": _gib(reserved),
            "prepare_wall_s": prep_s,
        }
        blocks.append(rec)
        max_prep_alloc = max(max_prep_alloc, alloc)
        max_prep_reserved = max(max_prep_reserved, reserved)
        del lq
        torch.cuda.empty_cache()

    # Output path: FlashDecoder yields [1,3,take,padded_h,padded_w] bf16 chunks
    # (take=1 on first latent, 4 on every later latent). Every case has a
    # prefix block (6 latents -> 21 RGB frames), so the largest chunk is 4.
    # rgb_uint8 crops to out_h x out_w and converts to uint8 NHWC on host.
    take = 4
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    decoded = torch.zeros(
        (1, 3, take, padded_h, padded_w), dtype=torch.bfloat16, device=device
    )
    base_alloc = torch.cuda.memory_allocated(device)
    decoded_bytes = int(decoded.numel() * decoded.element_size())
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    out = rgb_uint8(decoded, out_h, out_w)
    torch.cuda.synchronize(device)
    convert_s = time.perf_counter() - t0
    out_peak_alloc = torch.cuda.max_memory_allocated(device)
    out_peak_reserved = torch.cuda.max_memory_reserved(device)
    assert out.shape == (take, out_h, out_w, 3) and out.dtype == np.uint8
    out_rec = {
        "take_frames": take,
        "decoded_padded_shape": [1, 3, take, padded_h, padded_w],
        "decoded_dtype": "bfloat16",
        "decoded_bytes": decoded_bytes,
        "decoded_bytes_gib": _gib(decoded_bytes),
        "baseline_allocated_bytes": int(base_alloc),
        "rgb_uint8_peak_allocated_bytes": int(out_peak_alloc),
        "rgb_uint8_peak_allocated_gib": _gib(out_peak_alloc),
        "rgb_uint8_peak_reserved_bytes": int(out_peak_reserved),
        "rgb_uint8_peak_reserved_gib": _gib(out_peak_reserved),
        "rgb_uint8_conversion_extra_gib": _gib(out_peak_alloc - base_alloc),
        "rgb_uint8_wall_s": convert_s,
        "host_out_uint8_bytes": int(out.nbytes),
    }
    del decoded, out
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    return {
        "input_path": str(spec["input"].relative_to(ROOT)).replace("\\", "/"),
        "frames": int(in_n),
        "input_shape_nhwc": [int(in_n), int(in_h), int(in_w), int(in_c)],
        "output_shape_nhwc": [int(in_n), int(out_h), int(out_w), 3],
        "padded_output_hw": [int(padded_h), int(padded_w)],
        "latent_hw": [int(latent_h), int(latent_w)],
        "token_grid_hw": [int(token_h), int(token_w)],
        "host_tensors": {
            "input_uint8_bytes": in_u8,
            "input_uint8_mib": in_u8 / 2**20,
            "input_float32_bytes": int(in_u8 * 4),
            "input_float32_mib": in_u8 * 4 / 2**20,
            "input_bfloat16_bytes": int(in_u8 * 2),
            "input_bfloat16_mib": in_u8 * 2 / 2**20,
            "output_uint8_bytes": out_u8,
            "output_uint8_mib": out_u8 / 2**20,
            "output_float32_bytes": int(out_u8 * 4),
            "output_float32_mib": out_u8 * 4 / 2**20,
            "output_bfloat16_bytes": int(out_u8 * 2),
            "output_bfloat16_mib": out_u8 * 2 / 2**20,
        },
        "gpu_input_prepare_blocks": blocks,
        "gpu_input_prepare_peak_allocated_bytes": int(max_prep_alloc),
        "gpu_input_prepare_peak_allocated_gib": _gib(max_prep_alloc),
        "gpu_input_prepare_peak_reserved_bytes": int(max_prep_reserved),
        "gpu_input_prepare_peak_reserved_gib": _gib(max_prep_reserved),
        "gpu_output_conversion": out_rec,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=sorted(CASES))
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for GPU allocation measurements")
    device = torch.device("cuda:0")
    cases = {}
    for case in args.cases:
        if case not in CASES:
            raise SystemExit(f"unknown case {case}; choose from {sorted(CASES)}")
        print(f"[io-mem] measuring {case}", flush=True)
        cases[case] = measure_case(case, CASES[case], device)
        rec = cases[case]
        print(
            f"[io-mem] {case}: input {rec['host_tensors']['input_uint8_mib']:.2f} MiB, "
            f"output {rec['host_tensors']['output_uint8_mib']:.2f} MiB, "
            f"prep_peak {rec['gpu_input_prepare_peak_allocated_gib']:.3f} GiB, "
            f"out_peak {rec['gpu_output_conversion']['rgb_uint8_peak_allocated_gib']:.3f} GiB",
            flush=True,
        )
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "env": env_info(),
        "nvidia_smi": nvidia_smi_info(),
        "git": git_info(),
        "note": (
            "Standalone GPU numbers exclude ReCaVSR model weights and decoder/DiT activations. "
            "prepare_block runs on actual video frames; output conversion uses a synthetic BF16 "
            "chunk of the real padded shape. CUDA allocator numbers are per-device process peaks."
        ),
        "cases": cases,
    }
    if args.json_out is not None:
        write_json(args.json_out, report)
        print(f"[io-mem] wrote {args.json_out}", flush=True)
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
