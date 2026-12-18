"""B1 quality simulation for weight quantization options on the local RTX 5060 Ti.

Replicates the frozen B1 model loop from benchmarks/scripts/bench_pytorch.py
without modifying model code, but fake-quantizes selected DiT weights in place
before running. Outputs per-frame quality vs benchmarks/reference/B1/frames.npy.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))

import numpy as np
import torch
from safetensors.torch import load_file

from common import CASES, array_sha256, compare_videos
from recavsr_infer.runtime.constants import SPATIAL_TOKEN_STRIDE
from recavsr_infer.runtime.decoder import create_decoder_session, load_decoder
from recavsr_infer.runtime.flashdecoder import decode_block
from recavsr_infer.runtime.transformer import TransformerSession
from recavsr_infer.video import block_schedule, prepare_block, read_video, rgb_uint8, scaled_size
from recavsr_infer.weights import load_model


def quantize_tensor(w: torch.Tensor, mode: str, group: int = 128):
    """Return fake-quantized weight (same dtype as input)."""
    wf = w.detach().float()
    orig_shape = wf.shape
    if mode == "int8_per_out":
        # per output-channel scale; output channel is dim 0 for linear/conv weights
        flat = wf.reshape(orig_shape[0], -1)
        amax = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        scale = amax / 127.0
        q = torch.round(flat / scale).clamp(-127, 127)
        dq = (q * scale).reshape(orig_shape)
        return dq.to(w.dtype)
    if mode.startswith("int8_g"):
        g = int(mode.split("_g")[1])
        flat = wf.reshape(orig_shape[0], -1)
        n = flat.shape[1]
        pad = (-n) % g
        flat_p = torch.nn.functional.pad(flat, (0, pad)) if pad else flat
        blocks = flat_p.reshape(orig_shape[0], -1, g)
        amax = blocks.abs().amax(dim=2, keepdim=True).clamp_min(1e-12)
        scale = amax / 127.0
        q = torch.round(blocks / scale).clamp(-127, 127)
        dq = (q * scale).reshape(orig_shape[0], -1)
        if pad:
            dq = dq[:, :n]
        return dq.reshape(orig_shape).to(w.dtype)
    if mode == "fp8_e4m3_per_out":
        flat = wf.reshape(orig_shape[0], -1)
        amax = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        scale = amax / 448.0
        q = (flat / scale).to(torch.float8_e4m3fn).float()
        dq = (q * scale).reshape(orig_shape)
        return dq.to(w.dtype)
    if mode.startswith("int4_g"):
        g = int(mode.split("_g")[1])
        flat = wf.reshape(orig_shape[0], -1)
        n = flat.shape[1]
        if n % g != 0:
            # pad to group multiple
            pad = g - (n % g)
            flat_p = torch.nn.functional.pad(flat, (0, pad))
        else:
            pad = 0
            flat_p = flat
        blocks = flat_p.reshape(orig_shape[0], -1, g)
        amax = blocks.abs().amax(dim=2, keepdim=True).clamp_min(1e-12)
        scale = amax / 7.0
        q = torch.round(blocks / scale).clamp(-7, 7)
        dq = (q * scale).reshape(orig_shape[0], -1)
        if pad:
            dq = dq[:, :n]
        return dq.reshape(orig_shape).to(w.dtype)
    raise ValueError(f"unknown mode {mode}")


def apply_w8a8(model, scope: str, min_numel: int = 1_000_000):
    """Fake W8A8: per-output-channel weight int8 + per-token dynamic activation int8.
    Simulates exact int32 accumulation then FP32 rescale + bias -> BF16.
    Patches nn.Linear modules and frees the original BF16 weight storage to save VRAM."""
    import types
    n_tensors = 0
    total = 0
    with torch.no_grad():
        for mname, mod in list(model.named_modules()):
            if not isinstance(mod, torch.nn.Linear):
                continue
            if mod.weight.numel() < min_numel or mod.weight.ndim != 2:
                continue
            if scope == "blocks":
                if not mname.startswith("blocks."):
                    continue
            elif scope == "blocks_lq":
                if not (mname.startswith("blocks.") or mname.startswith("lq_proj.")):
                    continue
            elif scope == "attn":
                if not (mname.startswith("blocks.") and (".attn1." in mname or ".attn2." in mname)):
                    continue
            elif scope == "ffn":
                if not (mname.startswith("blocks.") and ".ffn." in mname):
                    continue
            elif scope == "ffn_down":
                if not (mname.startswith("blocks.") and ".ffn.net.2." in mname):
                    continue
            elif scope == "ffn_up":
                if not (mname.startswith("blocks.") and ".ffn.net.0." in mname):
                    continue
            elif scope == "attn_qkv_out":
                if not (mname.startswith("blocks.") and ("attn1.to_q" in mname or "attn1.to_k" in mname or "attn1.to_v" in mname or "attn1.to_out" in mname)):
                    continue
            elif scope != "all":
                raise ValueError(scope)
            p = mod.weight
            wf = p.detach().float()
            amax = wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
            ws = (amax / 127.0).squeeze(1).contiguous()
            wq = torch.round(wf / amax * 127.0).clamp(-127, 127).to(torch.int8).t().contiguous()
            bf = mod.bias.detach().float().contiguous() if mod.bias is not None else None

            def fwd(self, inp, _wq=wq, _ws=ws, _bf=bf):
                shp = inp.shape
                x = inp.reshape(-1, shp[-1]).float()
                amax = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
                xs = amax / 127.0
                xq = torch.round(x * (127.0 / amax)).clamp(-127, 127).to(torch.int8).contiguous()
                acc = torch._int_mm(xq, _wq).float()
                out = acc * xs * _ws.unsqueeze(0)
                if _bf is not None:
                    out = out + _bf
                return out.to(inp.dtype).reshape(*shp[:-1], _wq.shape[1])

            mod.forward = types.MethodType(fwd, mod)
            # free original BF16 weight storage (only used by the overridden forward)
            mod.weight.data = torch.empty(0, dtype=mod.weight.dtype, device=mod.weight.device)
            n_tensors += 1
            total += int(wq.numel())
    torch.cuda.empty_cache()
    return n_tensors, total


def apply_quant(model, mode: str, scope: str):
    targets = []
    for name, p in model.named_parameters():
        if not p.requires_grad and False:
            pass
        n = p.numel()
        if p.ndim < 2 or n < 1_000_000:
            continue
        if scope == "blocks":
            if not name.startswith("blocks."):
                continue
        elif scope == "blocks_lq":
            if not (name.startswith("blocks.") or name.startswith("lq_proj.")):
                continue
        elif scope != "all":
            raise ValueError(scope)
        targets.append((name, p))
    total = 0
    with torch.no_grad():
        for name, p in targets:
            m = mode
            if mode.startswith("mixed_"):
                if name.startswith("blocks.") and (".attn1." in name or ".attn2." in name):
                    m = mode.split("_")[1]  # e.g. mixed_int8_int4g128
                    m = "int8_per_out" if mode == "mixed_attn_int8_ffn_int4g128" else "int4_g128"
                elif name.startswith("blocks.") and ".ffn." in name:
                    m = "int4_g128" if mode == "mixed_attn_int8_ffn_int4g128" else "int8_per_out"
                elif name.startswith("lq_proj."):
                    m = "int8_per_out"
                elif name.startswith("condition_embedder."):
                    continue  # keep condition embedder BF16
                else:
                    m = "int8_per_out"
            p.copy_(quantize_tensor(p, m))
            total += p.numel()
    return len(targets), total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--mode", default="none")
    ap.add_argument("--scope", default="blocks")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    spec = CASES["B1"]
    frames, _rate = read_video(spec["input"], limit=spec["frames"])
    height, width = scaled_size(*frames.shape[1:3], 4.0)
    padded_h = height + (-height) % SPATIAL_TOKEN_STRIDE
    padded_w = width + (-width) % SPATIAL_TOKEN_STRIDE

    load_start = time.perf_counter()
    torch.cuda.synchronize(device)
    model = load_model(ROOT / "checkpoints", device=device)
    torch.cuda.synchronize(device)
    load_model_s = time.perf_counter() - load_start

    t0 = time.perf_counter()
    vae = load_decoder(
        ROOT / "checkpoints",
        device=device,
        channels_last=False,
        decoder="flashdecoder",
        checkpoint_path=ROOT / "checkpoints" / "flashdecoder.safetensors",
    )
    prompt = load_file(ROOT / "checkpoints" / "prompt.safetensors")["positive"]
    torch.cuda.synchronize(device)
    load_decoder_s = time.perf_counter() - t0

    n_tensors, n_params = (0, 0)
    if args.mode.startswith("w8a8"):
        n_tensors, n_params = apply_w8a8(model, args.scope)
    elif args.mode != "none":
        n_tensors, n_params = apply_quant(model, args.mode, args.scope)
    torch.cuda.synchronize(device)

    def make_sessions():
        transformer = TransformerSession(
            model, prompt, padded_h, padded_w, seed=args.seed, window=(22, 40),
            compile_blocks=False, compile_mode="default",
        )
        decoder = create_decoder_session(vae, compile_decoder=False, compile_mode="default")
        torch.cuda.synchronize(device)
        return transformer, decoder

    def run_once(transformer, decoder):
        output = np.empty((len(frames), height, width, 3), dtype=np.uint8)
        torch.cuda.synchronize(device)
        loop_start = time.perf_counter()
        for start, valid, block in block_schedule(len(frames)):
            lq = prepare_block(frames, start, valid, block, device=device, scale=4.0)
            latent = transformer.step(lq)
            remaining, offset = valid, start
            for decoded in decode_block(decoder, latent, lq):
                take = min(remaining, decoded.shape[2])
                if take:
                    rgb = decoded[:, :, :take, :height, :width]
                    output[offset:offset + take] = rgb_uint8(rgb, height, width)
                    offset += take
                    remaining -= take
            if remaining:
                raise RuntimeError("Decoder returned too few frames.")
        torch.cuda.synchronize(device)
        return time.perf_counter() - loop_start, output

    runs = []
    for i in range(args.warmup + args.runs):
        torch.cuda.empty_cache()
        transformer, decoder = make_sessions()
        t = time.perf_counter()
        loop_s, output = run_once(transformer, decoder)
        runs.append({"phase": "warmup" if i < args.warmup else "run", "loop_s": loop_s,
                     "sha256": array_sha256(output)})
        del transformer, decoder
        torch.cuda.empty_cache()

    ref = np.load(ROOT / "benchmarks" / "reference" / "B1" / "frames.npy")
    quality = compare_videos(output, ref)
    result = {
        "variant": args.variant,
        "mode": args.mode,
        "scope": args.scope,
        "quant_tensors": n_tensors,
        "quant_params": n_params,
        "load_model_s": load_model_s,
        "load_decoder_s": load_decoder_s,
        "runs": runs,
        "output_sha256": array_sha256(output),
        "reference_sha256": array_sha256(ref),
        "quality_vs_reference": quality,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    s = quality["summary"]
    print(json.dumps({
        "variant": args.variant, "mode": args.mode, "scope": args.scope,
        "load_model_s": round(load_model_s, 2),
        "loop_s": [round(r["loop_s"], 2) for r in runs],
        "psnr_y_mean": s["psnr_y"]["mean"], "psnr_y_min": s["psnr_y"]["min"],
        "ssim_y_mean": s["ssim_y"]["mean"], "ssim_y_min": s["ssim_y"]["min"],
        "psnr_rgb_mean": s["psnr_rgb"]["mean"],
        "mean_abs": s["mean_abs"]["mean"], "max_abs": s["max_abs"]["max"],
        "worst_psnr_frame": s["psnr_y"]["worst_frame"],
    }, indent=2))


if __name__ == "__main__":
    main()
