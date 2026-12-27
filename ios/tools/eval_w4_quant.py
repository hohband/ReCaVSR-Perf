#!/usr/bin/env python3
"""Offline W4A16 / W8A16 fake-quantization quality evaluation for ReCaVSR iOS.

Runs on Apple Silicon (MPS), CUDA, or CPU using the pure PyTorch runtime.
Compares quantized DiT weights against an unquantized BF16 reference using
the same Y-channel PSNR / SSIM metrics as the repository benchmarks.

Examples:
  # 1. Freeze BF16 reference (B0 is fast smoke, B1 is the 61-frame quality gate)
  .venv-macos/bin/python ios/tools/eval_w4_quant.py --case B1 --mode bf16 --save-ref ios/work/ref_B1.npy

  # 2. Evaluate W4A16 candidates against the frozen reference
  .venv-macos/bin/python ios/tools/eval_w4_quant.py --case B1 --mode w4a16_g128 --ref ios/work/ref_B1.npy
  .venv-macos/bin/python ios/tools/eval_w4_quant.py --case B1 --mode w4a16_g64 --ref ios/work/ref_B1.npy
  .venv-macos/bin/python ios/tools/eval_w4_quant.py --case B1 --mode w4a16_mix_g64 --ref ios/work/ref_B1.npy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recavsr_infer.runtime.constants import (
    BODY_LATENT_FRAMES,
    PREFIX_LATENT_FRAMES,
    SPATIAL_TOKEN_STRIDE,
    VAE_SPATIAL_STRIDE,
)
from recavsr_infer.runtime.decoder import create_decoder_session, load_decoder
from recavsr_infer.runtime.flashdecoder import decode_block
from recavsr_infer.runtime.transformer import TransformerSession
from recavsr_infer.video import (
    block_schedule,
    prepare_block,
    read_video,
    rgb_uint8,
    scaled_size,
)
from recavsr_infer.weights import load_model

CASES = {
    "B0": {"input": ROOT / "assets/bench/smoke_160x120_9f.mp4", "frames": 9},
    "B1": {"input": ROOT / "assets/bench/demo_2.mp4", "frames": 61},
    "B2": {"input": ROOT / "assets/bench/video_0007.3gp", "frames": 61},
}

GATE_PSNR_Y = 42.99
GATE_SSIM_Y = 0.994


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def symmetric_fake_quant(
    weight: torch.Tensor, bits: int, group_size: int
) -> tuple[torch.Tensor, int]:
    """Per-row, per-group symmetric fake quantization along input dim K (dim=-1).

    Returns (dequantized_weight_same_dtype, estimated_packed_bytes).
    """
    orig_dtype = weight.dtype
    w = weight.detach().float()
    out_features, in_features = w.shape
    qmax = (1 << (bits - 1)) - 1  # 7 for int4, 127 for int8

    pad = (-in_features) % group_size
    if pad:
        w = torch.nn.functional.pad(w, (0, pad))
    k_pad = w.shape[1]
    ng = k_pad // group_size
    w_g = w.view(out_features, ng, group_size)
    max_abs = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = max_abs / float(qmax)
    q = torch.round(w_g / scale).clamp(-qmax, qmax)
    dq = (q * scale).view(out_features, k_pad)[:, :in_features].to(orig_dtype)

    # Packed bytes: weights (bits/8 per elem) + FP16 scale (2B per group per row)
    weight_bytes = (out_features * in_features * bits) // 8
    scale_bytes = out_features * ng * 2
    return dq, weight_bytes + scale_bytes


def quantize_dit_inplace(
    model: torch.nn.Module, mode: str, edge_layers: int = 2
) -> dict:
    """Apply fake quantization to DiT blocks.* linear weights in-place."""
    num_layers = len(model.blocks)
    edge_set = set(range(edge_layers)) | set(
        range(max(0, num_layers - edge_layers), num_layers)
    )

    stats = {
        "mode": mode,
        "num_layers": num_layers,
        "w4_tensors": 0,
        "w8_tensors": 0,
        "bf16_tensors": 0,
        "dit_linear_bytes_est": 0,
        "dit_linear_bytes_bf16": 0,
        "other_bytes_est": 0,
    }

    with torch.no_grad():
        for name, param in model.named_parameters():
            if not name.startswith("blocks."):
                # Skip condition_embedder in mobile footprint (precomputed offline)
                if name.startswith("condition_embedder."):
                    continue
                stats["other_bytes_est"] += param.numel() * 2
                continue

            if param.ndim != 2 or not name.endswith(".weight"):
                stats["other_bytes_est"] += param.numel() * 2
                continue

            layer_idx = int(name.split(".")[1])
            stats["dit_linear_bytes_bf16"] += param.numel() * 2

            bits = 16
            group_size = 128
            if mode == "bf16":
                bits = 16
            elif mode == "w8a16_g128":
                bits, group_size = 8, 128
            elif mode == "w4a16_g128":
                bits, group_size = 4, 128
            elif mode == "w4a16_g64":
                bits, group_size = 4, 64
            elif mode == "w4a16_ffn_g128":
                # Keep all attention projections at W8, quantize FFN to W4-G128
                if ".ffn." in name:
                    bits, group_size = 4, 128
                else:
                    bits, group_size = 8, 128
            elif mode == "w4a16_ffn_g64":
                if ".ffn." in name:
                    bits, group_size = 4, 64
                else:
                    bits, group_size = 8, 64
            elif mode == "w4a16_mix_g64":
                # Keep edge blocks & attention at W8, interior FFN at W4-G64
                if ".ffn." in name and layer_idx not in edge_set:
                    bits, group_size = 4, 64
                else:
                    bits, group_size = 8, 128
            elif mode == "w4a16_mix_g128":
                if ".ffn." in name and layer_idx not in edge_set:
                    bits, group_size = 4, 128
                else:
                    bits, group_size = 8, 128
            else:
                raise ValueError(f"Unknown mode: {mode}")

            if bits == 16:
                stats["bf16_tensors"] += 1
                stats["dit_linear_bytes_est"] += param.numel() * 2
            else:
                dq, est_bytes = symmetric_fake_quant(param.data, bits, group_size)
                param.data.copy_(dq)
                if bits == 4:
                    stats["w4_tensors"] += 1
                else:
                    stats["w8_tensors"] += 1
                stats["dit_linear_bytes_est"] += est_bytes

    total_est = stats["dit_linear_bytes_est"] + stats["other_bytes_est"]
    stats["total_dit_est_gb"] = round(total_est / (1024**3), 3)
    stats["dit_linear_ratio"] = round(
        stats["dit_linear_bytes_est"] / max(1, stats["dit_linear_bytes_bf16"]), 4
    )
    return stats


def rgb_to_y(img: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 Y channel in [0, 255] float64."""
    f = img.astype(np.float64)
    return 16.0 + (65.481 * f[..., 0] + 128.553 * f[..., 1] + 24.966 * f[..., 2]) / 255.0


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * np.log10((255.0**2) / mse)


def ssim_2d(a: np.ndarray, b: np.ndarray) -> float:
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = kernel @ kernel.T
    mu1 = cv2.filter2D(a, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(b, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(a * a, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(b * b, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(a * b, -1, window)[5:-5, 5:-5] - mu1_mu2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return float(np.mean(num / den))


def compare_frames(ref: np.ndarray, test: np.ndarray) -> dict:
    assert ref.shape == test.shape, (ref.shape, test.shape)
    psnr_y, ssim_y, psnr_rgb = [], [], []
    for i in range(ref.shape[0]):
        ry = rgb_to_y(ref[i])
        ty = rgb_to_y(test[i])
        psnr_y.append(psnr(ry, ty))
        ssim_y.append(ssim_2d(ry, ty))
        psnr_rgb.append(psnr(ref[i], test[i]))
    diff = np.abs(ref.astype(np.float64) - test.astype(np.float64))
    min_idx = int(np.argmin(psnr_y))
    return {
        "frames": int(ref.shape[0]),
        "psnr_y_mean": round(float(np.mean(psnr_y)), 4),
        "psnr_y_std": round(float(np.std(psnr_y)), 4),
        "psnr_y_min": round(float(psnr_y[min_idx]), 4),
        "psnr_y_min_frame": min_idx,
        "ssim_y_mean": round(float(np.mean(ssim_y)), 6),
        "ssim_y_min": round(float(np.min(ssim_y)), 6),
        "psnr_rgb_mean": round(float(np.mean(psnr_rgb)), 4),
        "mean_abs": round(float(np.mean(diff)), 4),
        "max_abs": int(np.max(diff)),
        "gate_pass": bool(
            float(np.mean(psnr_y)) >= GATE_PSNR_Y
            and float(np.mean(ssim_y)) >= GATE_SSIM_Y
        ),
    }


def run_case(
    model_dir: Path,
    case: str,
    mode: str,
    device: torch.device,
    seed: int = 42,
    window: tuple[int, int] = (22, 40),
    frames_limit: int | None = None,
) -> tuple[np.ndarray, dict, dict]:
    spec = CASES[case]
    limit = frames_limit if frames_limit is not None else spec["frames"]
    frames, _rate = read_video(spec["input"], limit=limit)
    height, width = scaled_size(*frames.shape[1:3], 4.0)
    padded_h = height + (-height) % SPATIAL_TOKEN_STRIDE
    padded_w = width + (-width) % SPATIAL_TOKEN_STRIDE

    t_load = time.perf_counter()
    model = load_model(model_dir, device=device)
    qstats = quantize_dit_inplace(model, mode)
    vae = load_decoder(
        model_dir,
        device=device,
        channels_last=False,
        decoder="flashdecoder",
        checkpoint_path=model_dir / "flashdecoder.safetensors",
    )
    prompt = load_file(model_dir / "prompt.safetensors")["positive"]
    transformer = TransformerSession(
        model,
        prompt,
        padded_h,
        padded_w,
        seed=seed,
        window=window,
        compile_blocks=False,
    )
    decoder = create_decoder_session(vae, compile_decoder=False)
    sync_device(device)
    load_s = time.perf_counter() - t_load

    schedule = list(block_schedule(frames.shape[0]))
    out_frames = np.empty((frames.shape[0], height, width, 3), dtype=np.uint8)

    t_loop = time.perf_counter()
    with torch.inference_mode():
        for start, valid, block in schedule:
            lq = prepare_block(
                frames,
                start,
                valid,
                block,
                device=device,
                scale=4.0,
            )
            latents = transformer.step(lq)
            remaining, offset = valid, start
            for decoded in decode_block(decoder, latents, lq):
                take = min(remaining, decoded.shape[2])
                if take:
                    rgb = decoded[:, :, :take, :height, :width]
                    out_frames[offset : offset + take] = rgb_uint8(rgb, height, width)
                    offset += take
                    remaining -= take
            if remaining:
                raise RuntimeError("Decoder returned too few frames.")
    sync_device(device)
    loop_s = time.perf_counter() - t_loop

    sha = hashlib.sha256(np.ascontiguousarray(out_frames).tobytes()).hexdigest()
    timing = {
        "device": str(device),
        "load_s": round(load_s, 3),
        "loop_s": round(loop_s, 3),
        "fps": round(frames.shape[0] / max(1e-6, loop_s), 3),
        "output_sha256": sha,
    }
    return out_frames, qstats, timing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=sorted(CASES), default="B1")
    ap.add_argument(
        "--mode",
        choices=[
            "bf16",
            "w8a16_g128",
            "w4a16_g128",
            "w4a16_g64",
            "w4a16_ffn_g128",
            "w4a16_ffn_g64",
            "w4a16_mix_g128",
            "w4a16_mix_g64",
        ],
        default="bf16",
    )
    ap.add_argument("--model-dir", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--save-ref", type=Path, default=None)
    ap.add_argument("--ref", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    device = pick_device(args.device)
    print(f"[eval] case={args.case} mode={args.mode} device={device}", flush=True)

    frames, qstats, timing = run_case(
        args.model_dir,
        args.case,
        args.mode,
        device=device,
        seed=args.seed,
        frames_limit=args.frames,
    )
    result = {"case": args.case, "quant": qstats, "timing": timing}

    if args.save_ref is not None:
        args.save_ref.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_ref, frames)
        print(f"[eval] saved reference: {args.save_ref}", flush=True)

    if args.ref is not None:
        ref = np.load(args.ref)
        metrics = compare_frames(ref, frames)
        result["metrics"] = metrics
        status = "PASS" if metrics["gate_pass"] else "FAIL"
        print(
            f"[eval] {status} | est_dit={qstats['total_dit_est_gb']} GiB | "
            f"PSNR-Y={metrics['psnr_y_mean']} (min {metrics['psnr_y_min']} @f{metrics['psnr_y_min_frame']}) | "
            f"SSIM-Y={metrics['ssim_y_mean']} | RGB={metrics['psnr_rgb_mean']} | "
            f"loop={timing['loop_s']}s",
            flush=True,
        )
    else:
        print(
            f"[eval] est_dit={qstats['total_dit_est_gb']} GiB | "
            f"loop={timing['loop_s']}s | sha={timing['output_sha256'][:16]}",
            flush=True,
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")
        print(f"[eval] wrote {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
