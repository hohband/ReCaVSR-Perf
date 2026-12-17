"""Freeze deterministic PyTorch reference outputs, latents, and DiT noise dumps."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from safetensors.torch import load_file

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

from common import (
    CASES,
    GPUMemorySampler,
    array_sha256,
    env_info,
    git_info,
    nvidia_smi_info,
    save_png_sequence,
    sha256_file,
    weights_manifest,
    write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=sorted(CASES), default="B0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--window", nargs=2, type=int, default=(22, 40))
    args = parser.parse_args()

    spec = CASES[args.case]
    frames_limit = args.frames if args.frames is not None else spec["frames"]
    out_dir = (
        args.output_dir
        if args.output_dir is not None
        else ROOT / "benchmarks" / "reference" / args.case
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "noise").mkdir(exist_ok=True)
    (out_dir / "latents").mkdir(exist_ok=True)

    script_start = time.perf_counter()
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    sampler = GPUMemorySampler(interval=0.05).start()
    frames, rate = read_video(spec["input"], limit=frames_limit)
    height, width = scaled_size(*frames.shape[1:3], 4.0)
    padded_h = height + (-height) % SPATIAL_TOKEN_STRIDE
    padded_w = width + (-width) % SPATIAL_TOKEN_STRIDE
    if (padded_h, padded_w) != (height, width):
        raise SystemExit(
            f"Reference script assumes no spatial padding, got {(height, width)}"
        )

    with torch.inference_mode(), torch.cuda.device(device):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        model = load_model(args.model_dir, device=device)
        torch.cuda.synchronize(device)
        load_model_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        vae = load_decoder(
            args.model_dir,
            device=device,
            channels_last=False,
            decoder="flashdecoder",
            checkpoint_path=args.model_dir / "flashdecoder.safetensors",
        )
        torch.cuda.synchronize(device)
        load_decoder_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        prompt = load_file(args.model_dir / "prompt.safetensors")["positive"]
        transformer = TransformerSession(
            model,
            prompt,
            padded_h,
            padded_w,
            seed=args.seed,
            window=tuple(args.window),
            compile_blocks=False,
        )
        decoder = create_decoder_session(vae, compile_decoder=False)
        torch.cuda.synchronize(device)
        session_init_s = time.perf_counter() - t0

        output = np.empty((len(frames), height, width, 3), dtype=np.uint8)
        latents_out = []
        noise_meta = []
        block_meta = []
        events = []
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        loop_start = time.perf_counter()
        dit_step = 0
        schedule = list(block_schedule(len(frames)))
        for start, valid, block in schedule:
            lq = prepare_block(
                frames, start, valid, block, device=device, scale=4.0
            )
            frames_this = (
                PREFIX_LATENT_FRAMES
                if transformer.latent_offset == 0
                else BODY_LATENT_FRAMES
            )
            noise_shape = (
                1,
                model.config.in_channels,
                frames_this,
                padded_h // VAE_SPATIAL_STRIDE,
                padded_w // VAE_SPATIAL_STRIDE,
            )
            noise = torch.randn(
                noise_shape,
                generator=transformer.generator,
                device=device,
                dtype=torch.float32,
            )
            noise_cpu = noise.detach().cpu().numpy()
            np.save(out_dir / "noise" / f"noise_{dit_step:02d}.npy", noise_cpu)
            noise_meta.append(
                {
                    "step": dit_step,
                    "shape": list(noise_shape),
                    "sha256": array_sha256(noise_cpu),
                }
            )

            dit_start, dit_end, decode_end = [
                torch.cuda.Event(enable_timing=True) for _ in range(3)
            ]
            dit_start.record()
            latent = transformer.step(lq, noise=noise)
            dit_end.record()
            latent_cpu = latent.detach().float().cpu().numpy()
            latents_out.append(latent_cpu)
            np.save(out_dir / "latents" / f"latent_{dit_step:02d}.npy", latent_cpu)

            remaining, offset = valid, start
            for decoded in decode_block(decoder, latent, lq):
                take = min(remaining, decoded.shape[2])
                if take:
                    rgb = decoded[:, :, :take, :height, :width]
                    output[offset : offset + take] = rgb_uint8(rgb, height, width)
                    offset += take
                    remaining -= take
            decode_end.record()
            events.append((dit_start, dit_end, decode_end))
            block_meta.append(
                {"step": dit_step, "start": start, "valid": valid, "padded": block}
            )
            dit_step += 1
            if remaining:
                raise RuntimeError("Decoder returned too few frames.")
            print(
                f"[freeze {args.case}] block {dit_step}/{len(schedule)} "
                f"frames={start + valid}/{len(frames)}",
                flush=True,
            )
        torch.cuda.synchronize(device)
        loop_s = time.perf_counter() - loop_start
        dit_ms = [a.elapsed_time(b) for a, b, _ in events]
        dec_ms = [b.elapsed_time(c) for _, b, c in events]
        peak_alloc = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)

    gpu_mem = sampler.stop()
    save_png_sequence(out_dir / "frames", output)
    np.save(out_dir / "frames.npy", output)

    report = {
        "case": args.case,
        "script": "freeze_reference.py",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "env": {**env_info(), **nvidia_smi_info()},
        "git": git_info(),
        "input": {
            "path": str(spec["input"].relative_to(ROOT)),
            "sha256": sha256_file(spec["input"]),
            "frames_read": int(len(frames)),
            "frames_used": int(len(frames)),
            "input_shape": list(frames.shape),
            "fps": str(rate),
        },
        "geometry": {
            "height": int(height),
            "width": int(width),
            "padded_height": int(padded_h),
            "padded_width": int(padded_w),
            "scale": 4.0,
            "latent_h": padded_h // VAE_SPATIAL_STRIDE,
            "latent_w": padded_w // VAE_SPATIAL_STRIDE,
            "token_grid_h": padded_h // SPATIAL_TOKEN_STRIDE,
            "token_grid_w": padded_w // SPATIAL_TOKEN_STRIDE,
        },
        "settings": {
            "seed": args.seed,
            "window": list(args.window),
            "decoder": "flashdecoder",
            "color_fix": "none",
            "compile_blocks": False,
            "compile_decoder": False,
        },
        "timings": {
            "process_until_cuda_ready_s": None,
            "load_model_s": load_model_s,
            "load_decoder_s": load_decoder_s,
            "session_init_s": session_init_s,
            "loop_s": loop_s,
            "dit_event_ms": dit_ms,
            "dit_event_sum_ms": float(sum(dit_ms)),
            "decoder_event_ms": dec_ms,
            "decoder_event_sum_ms": float(sum(dec_ms)),
            "wall_to_loop_end_s": time.perf_counter() - script_start,
        },
        "memory": {
            "peak_allocated_gib": peak_alloc / 2**30,
            "peak_reserved_gib": peak_reserved / 2**30,
            "external_sampler": gpu_mem,
        },
        "blocks": block_meta,
        "noise": noise_meta,
        "latents": [
            {"step": i, "shape": list(a.shape), "sha256": array_sha256(a)}
            for i, a in enumerate(latents_out)
        ],
        "output": {
            "frames_shape": list(output.shape),
            "frames_sha256": array_sha256(output),
            "png_dir": str((out_dir / "frames").relative_to(ROOT)),
        },
        "weights": weights_manifest(args.model_dir),
    }
    write_json(out_dir / "report.json", report)
    print(json.dumps({k: report[k] for k in ("case", "timings", "memory")}, indent=2))


if __name__ == "__main__":
    main()
