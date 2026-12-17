"""Unified PyTorch baseline benchmark for ReCaVSR (B0/B1/B2/B3)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from safetensors.torch import load_file

from recavsr_infer.runtime.constants import SPATIAL_TOKEN_STRIDE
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
    compare_videos,
    env_info,
    git_info,
    load_png_sequence,
    nvidia_smi_info,
    percentile,
    save_png_sequence,
    sha256_file,
    weights_manifest,
    write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=sorted(CASES), default="B1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--window", nargs=2, type=int, default=(22, 40))
    parser.add_argument("--compile-blocks", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--compile-decoder", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--compile-mode", default="default")
    parser.add_argument("--reference-dir", type=Path, default=None)
    parser.add_argument("--save-output-dir", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    script_start = time.perf_counter()
    spec = CASES[args.case]
    frames_limit = args.frames if args.frames is not None else spec["frames"]
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    frames, rate = read_video(spec["input"], limit=frames_limit)
    height, width = scaled_size(*frames.shape[1:3], 4.0)
    padded_h = height + (-height) % SPATIAL_TOKEN_STRIDE
    padded_w = width + (-width) % SPATIAL_TOKEN_STRIDE

    load_start = time.perf_counter()
    torch.cuda.synchronize(device)
    model = load_model(args.model_dir, device=device)
    torch.cuda.synchronize(device)
    load_model_s = time.perf_counter() - load_start

    t0 = time.perf_counter()
    vae = load_decoder(
        args.model_dir,
        device=device,
        channels_last=False,
        decoder="flashdecoder",
        checkpoint_path=args.model_dir / "flashdecoder.safetensors",
    )
    prompt = load_file(args.model_dir / "prompt.safetensors")["positive"]
    torch.cuda.synchronize(device)
    load_decoder_s = time.perf_counter() - t0
    load_s = time.perf_counter() - load_start
    print(
        f"[bench] loaded model={load_model_s:.2f}s decoder+prompt={load_decoder_s:.2f}s",
        flush=True,
    )

    def make_sessions():
        t = time.perf_counter()
        transformer = TransformerSession(
            model,
            prompt,
            padded_h,
            padded_w,
            seed=args.seed,
            window=tuple(args.window),
            compile_blocks=args.compile_blocks,
            compile_mode=args.compile_mode,
        )
        decoder = create_decoder_session(
            vae, compile_decoder=args.compile_decoder, compile_mode=args.compile_mode
        )
        torch.cuda.synchronize(device)
        return transformer, decoder, time.perf_counter() - t

    def run_once(transformer, decoder, save_frames: bool = False):
        output = np.empty((len(frames), height, width, 3), dtype=np.uint8)
        events = []
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        sampler = GPUMemorySampler(interval=0.05).start()
        loop_start = time.perf_counter()
        for start, valid, block in block_schedule(len(frames)):
            lq = prepare_block(
                frames, start, valid, block, device=device, scale=4.0
            )
            dit_start, dit_end, decode_end = [
                torch.cuda.Event(enable_timing=True) for _ in range(3)
            ]
            dit_start.record()
            latent = transformer.step(lq)
            dit_end.record()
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
            if remaining:
                raise RuntimeError("Decoder returned too few frames.")
        torch.cuda.synchronize(device)
        loop_s = time.perf_counter() - loop_start
        external = sampler.stop()
        torch.cuda.synchronize(device)
        peak_alloc = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        dit_ms = [a.elapsed_time(b) for a, b, _ in events]
        dec_ms = [b.elapsed_time(c) for _, b, c in events]
        result = {
            "loop_s": loop_s,
            "dit_ms": dit_ms,
            "dit_sum_ms": float(sum(dit_ms)),
            "decoder_ms": dec_ms,
            "decoder_sum_ms": float(sum(dec_ms)),
            "peak_allocated_gib": peak_alloc / 2**30,
            "peak_reserved_gib": peak_reserved / 2**30,
            "external_memory": external,
            "output_sha256": array_sha256(output),
            "output": output if save_frames else None,
        }
        return result

    warmup_results = []
    for i in range(args.warmups):
        transformer, decoder, init_s = make_sessions()
        print(f"[bench] warmup {i + 1}/{args.warmups} session_init={init_s:.2f}s", flush=True)
        res = run_once(transformer, decoder)
        res["session_init_s"] = init_s
        warmup_results.append(res)
        print(
            f"[bench] warmup {i + 1}: loop={res['loop_s']:.2f}s "
            f"dit={res['dit_sum_ms'] / 1000:.2f}s dec={res['decoder_sum_ms'] / 1000:.2f}s "
            f"peak_alloc={res['peak_allocated_gib']:.2f}GiB "
            f"peak_res={res['peak_reserved_gib']:.2f}GiB",
            flush=True,
        )
        del transformer, decoder
        gc.collect()
        torch.cuda.empty_cache()

    reference = None
    if args.reference_dir is not None:
        reference = load_png_sequence(args.reference_dir / "frames")
        if reference.shape[0] != len(frames):
            reference = None
            print("[bench] reference frame count mismatch; skipping quality", flush=True)

    steady_results = []
    last_output = None
    for i in range(args.runs):
        transformer, decoder, init_s = make_sessions()
        print(f"[bench] steady run {i + 1}/{args.runs} session_init={init_s:.2f}s", flush=True)
        res = run_once(transformer, decoder, save_frames=True)
        last_output = res.pop("output")
        res["session_init_s"] = init_s
        if reference is not None:
            res["quality_vs_reference"] = compare_videos(last_output, reference)
        steady_results.append(res)
        print(
            f"[bench] run {i + 1}: loop={res['loop_s']:.2f}s "
            f"dit={res['dit_sum_ms'] / 1000:.2f}s dec={res['decoder_sum_ms'] / 1000:.2f}s "
            f"peak_alloc={res['peak_allocated_gib']:.2f}GiB "
            f"peak_res={res['peak_reserved_gib']:.2f}GiB",
            flush=True,
        )
        del transformer, decoder
        gc.collect()
        torch.cuda.empty_cache()

    if args.save_output_dir is not None and last_output is not None:
        save_png_sequence(args.save_output_dir, last_output)

    def summarize(results):
        loops = [r["loop_s"] for r in results]
        dits = [r["dit_sum_ms"] / 1000 for r in results]
        decs = [r["decoder_sum_ms"] / 1000 for r in results]
        pa = [r["peak_allocated_gib"] for r in results]
        pr = [r["peak_reserved_gib"] for r in results]
        ext = [r["external_memory"].get("peak_total_used_mib", 0) for r in results]
        ext_delta = [r["external_memory"].get("peak_used_delta_mib", 0) for r in results]
        return {
            "runs": len(results),
            "loop_s": {
                "median": statistics.median(loops),
                "min": min(loops),
                "max": max(loops),
                "mean": statistics.mean(loops),
                "values": loops,
            },
            "dit_sum_s": {
                "median": statistics.median(dits),
                "min": min(dits),
                "max": max(dits),
                "values": dits,
            },
            "decoder_sum_s": {
                "median": statistics.median(decs),
                "min": min(decs),
                "max": max(decs),
                "values": decs,
            },
            "fps": 61.0 / statistics.median(loops) if loops else None,
            "peak_allocated_gib": {
                "median": statistics.median(pa),
                "max": max(pa),
                "values": pa,
            },
            "peak_reserved_gib": {
                "median": statistics.median(pr),
                "max": max(pr),
                "values": pr,
            },
            "external_peak_total_mib": {
                "median": statistics.median(ext),
                "max": max(ext),
            },
            "external_peak_delta_mib": {
                "median": statistics.median(ext_delta),
                "max": max(ext_delta),
            },
        }

    report = {
        "case": args.case,
        "script": "bench_pytorch.py",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "env": {**env_info(), **nvidia_smi_info()},
        "git": git_info(),
        "input": {
            "path": str(spec["input"].relative_to(ROOT)),
            "sha256": sha256_file(spec["input"]),
            "frames": len(frames),
            "height": height,
            "width": width,
            "padded_height": padded_h,
            "padded_width": padded_w,
        },
        "settings": {
            "seed": args.seed,
            "window": list(args.window),
            "decoder": "flashdecoder",
            "color_fix": "none",
            "compile_blocks": args.compile_blocks,
            "compile_decoder": args.compile_decoder,
            "compile_mode": args.compile_mode,
            "warmups": args.warmups,
            "runs": args.runs,
            "torch_threads": torch.get_num_threads(),
        },
        "load": {
            "process_to_loaded_s": load_s,
            "load_model_s": load_model_s,
            "load_decoder_and_prompt_s": load_decoder_s,
        },
        "warmup": warmup_results,
        "steady": steady_results,
        "summary": summarize(steady_results),
        "warmup_summary": summarize(warmup_results),
        "weights": weights_manifest(args.model_dir),
    }
    if args.json_out is not None:
        write_json(args.json_out, report)
        print(f"[bench] wrote {args.json_out}")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
