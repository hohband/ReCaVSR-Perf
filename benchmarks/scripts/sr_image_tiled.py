"""Tiled single-image ReCaVSR test (2x or 4x) using the PyTorch runtime.

Runs fixed 1152x1152 output tiles (36x36 DiT tokens, matching baseline memory
class) over a linearly pre-scaled, stride-32 padded source image. For a single
still image only the first RGB frame of each tile is decoded (the 21-frame
prefix is the repeated input frame). Overlapping tiles are blended with a
96-pixel feather.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from recavsr_infer.runtime.decoder import create_decoder_session, load_decoder
from recavsr_infer.runtime.flashdecoder import decode_block
from recavsr_infer.runtime.transformer import TransformerSession
from recavsr_infer.video import rgb_uint8, scaled_size
from recavsr_infer.weights import load_model


def tile_starts(pad: int, tile: int, min_overlap: int) -> list[int]:
    """32-aligned overlapping tile starts covering [0, pad] exactly."""
    assert tile % 32 == 0 and pad % 32 == 0
    if pad <= tile:
        return [0]
    max_step = tile - min_overlap
    n = max(math.ceil(pad / tile), math.ceil((pad - tile) / max_step) + 1)
    span = pad - tile
    starts = [0]
    for k in range(1, n - 1):
        s = int(round((k * span / (n - 1)) / 32.0)) * 32
        if s <= starts[-1] or s >= pad - tile:
            raise ValueError((pad, tile, n, starts[-1], s))
        starts.append(s)
    starts.append(span)
    return starts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--scale", type=float, default=4.0)
    ap.add_argument("--tile", type=int, default=1152)
    ap.add_argument("--min-overlap", type=int, default=160)
    ap.add_argument("--feather", type=int, default=96)
    ap.add_argument("--only", type=str, default="", help="row,col single tile")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-dir", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--save-prefix", type=str, default="recavsr")
    args = ap.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = torch.device("cuda:0")
    assert torch.cuda.is_available()

    t0 = time.perf_counter()
    src = np.array(Image.open(args.input).convert("RGB"))
    h, w = src.shape[:2]
    out_h, out_w = scaled_size(h, w, args.scale)
    scaled_raw = cv2.resize(src, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    ph, pw = (-out_h) % 32, (-out_w) % 32
    pad_h, pad_w = out_h + ph, out_w + pw
    padded = scaled_raw
    if pw:
        padded = np.pad(
            padded, ((0, 0), (0, pw), (0, 0)),
            mode="reflect" if pw < out_w else "edge",
        )
    if ph:
        padded = np.pad(
            padded, ((0, ph), (0, 0), (0, 0)),
            mode="reflect" if ph < out_h else "edge",
        )
    assert padded.shape == (pad_h, pad_w, 3), padded.shape
    print(
        f"[tile] scale {args.scale}: input {w}x{h} -> output {out_w}x{out_h}, "
        f"padded {pad_w}x{pad_h}, prep {time.perf_counter()-t0:.2f}s",
        flush=True,
    )

    tile = args.tile
    if tile % 32:
        raise SystemExit("--tile must be a multiple of 32")
    x_starts = tile_starts(pad_w, tile, args.min_overlap)
    y_starts = tile_starts(pad_h, tile, args.min_overlap)
    tile_jobs = [
        (ri, y0, ci, x0)
        for ri, y0 in enumerate(y_starts)
        for ci, x0 in enumerate(x_starts)
    ]
    print(
        f"tile grid x={x_starts} ({len(x_starts)}) y={y_starts} ({len(y_starts)}) "
        f"=> {len(tile_jobs)} tile(s)",
        flush=True,
    )

    if args.only:
        r, c = [int(v) for v in args.only.split(",")]
        tile_jobs = [j for j in tile_jobs if j[0] == r and j[2] == c]
        if not tile_jobs:
            raise SystemExit(f"tile r{r}c{c} not in grid")

    load_t = time.perf_counter()
    model = load_model(args.model_dir, device=device)
    vae = load_decoder(
        args.model_dir,
        device=device,
        channels_last=False,
        decoder="flashdecoder",
        checkpoint_path=args.model_dir / "flashdecoder.safetensors",
    )
    prompt = load_file(args.model_dir / "prompt.safetensors")["positive"]
    torch.cuda.synchronize(device)
    print(f"[tile] model load {time.perf_counter()-load_t:.2f}s", flush=True)

    if args.only:
        only_job = tile_jobs[0]
        tile_jobs = [only_job]
        acc = wacc = None
    else:
        acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
        wacc = np.zeros((out_h, out_w, 1), dtype=np.float32)

    tile_records = []
    for job_idx, (ri, y0, ci, x0) in enumerate(tile_jobs):
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        ts = time.perf_counter()
        crop = np.ascontiguousarray(padded[y0 : y0 + tile, x0 : x0 + tile])
        frame = (
            torch.from_numpy(crop)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .unsqueeze(2)
            .to(device=device, dtype=torch.float32)
            / 127.5
            - 1.0
        )
        lq = frame.expand(-1, -1, 21, -1, -1).contiguous()
        transformer = TransformerSession(
            model, prompt, tile, tile, seed=args.seed, window=(22, 40),
            compile_blocks=False,
        )
        torch.cuda.synchronize(device)
        dit0 = time.perf_counter()
        latent = transformer.step(lq)
        torch.cuda.synchronize(device)
        dit_s = time.perf_counter() - dit0
        dec = create_decoder_session(vae, compile_decoder=False)
        dec0 = time.perf_counter()
        gen = decode_block(dec, latent, lq)
        rgb = next(gen)
        gen.close()
        torch.cuda.synchronize(device)
        dec_s = time.perf_counter() - dec0
        arr = rgb_uint8(rgb, tile, tile)[0]
        peak = torch.cuda.max_memory_allocated(device) / 2**30
        total_s = time.perf_counter() - ts
        tile_records.append(
            {
                "index": job_idx, "row": ri, "col": ci,
                "y0": y0, "x0": x0, "tile": tile,
                "dit_s": dit_s, "dec_s": dec_s, "total_s": total_s,
                "peak_alloc_gib": peak,
            }
        )
        print(
            f"[tile] {job_idx+1}/{len(tile_jobs)} r{ri}c{ci} y{y0} x{x0}: "
            f"dit {dit_s:.2f}s dec {dec_s:.2f}s total {total_s:.2f}s peak {peak:.2f}GiB",
            flush=True,
        )
        if args.only:
            out_path = out_dir / f"{args.save_prefix}_tile_r{ri}c{ci}.png"
            Image.fromarray(arr).save(out_path)
            (out_dir / f"{args.save_prefix}_tile_r{ri}c{ci}.json").write_text(
                json.dumps(tile_records[-1], indent=2), encoding="utf-8"
            )
            print(f"[tile] wrote {out_path}", flush=True)
            return

        ox0, oy0 = max(x0, 0), max(y0, 0)
        ox1, oy1 = min(x0 + tile, out_w), min(y0 + tile, out_h)
        if ox1 <= ox0 or oy1 <= oy0:
            continue
        tx0, ty0 = ox0 - x0, oy0 - y0
        tx1, ty1 = tx0 + (ox1 - ox0), ty0 + (oy1 - oy0)
        patch = arr[ty0:ty1, tx0:tx1].astype(np.float32)
        ww = np.ones((ty1 - ty0, tx1 - tx0), dtype=np.float32)
        feather = args.feather
        if x0 > 0:
            n = min(feather, ww.shape[1])
            ww[:, :n] *= ((np.arange(n, dtype=np.float32) + 0.5) / n)[None, :]
        if x0 + tile < pad_w:
            n = min(feather, ww.shape[1])
            ww[:, -n:] *= ((np.arange(n, dtype=np.float32) + 0.5) / n)[::-1][None, :]
        if y0 > 0:
            n = min(feather, ww.shape[0])
            ww[:n, :] *= ((np.arange(n, dtype=np.float32) + 0.5) / n)[:, None]
        if y0 + tile < pad_h:
            n = min(feather, ww.shape[0])
            ww[-n:, :] *= ((np.arange(n, dtype=np.float32) + 0.5) / n)[::-1][:, None]
        acc[oy0:oy1, ox0:ox1] += patch * ww[:, :, None]
        wacc[oy0:oy1, ox0:ox1, 0] += ww
        del lq, latent, rgb, transformer, dec, gen, frame
        torch.cuda.empty_cache()

    if np.any(wacc <= 0):
        raise RuntimeError(f"uncovered pixels: {int((wacc <= 0).sum())}")
    result = np.clip(acc / wacc, 0, 255).round().astype(np.uint8)
    out_path = out_dir / f"{args.save_prefix}_x{args.scale:g}.png"
    Image.fromarray(result).save(out_path)
    wall = time.perf_counter() - t0
    loop_s = sum(r["total_s"] for r in tile_records)
    info = {
        "input": str(args.input),
        "input_size": [w, h],
        "output": str(out_path),
        "output_size": [out_w, out_h],
        "padded_size": [pad_w, pad_h],
        "scale": args.scale,
        "tile": tile,
        "tile_grid": {"x_starts": x_starts, "y_starts": y_starts},
        "tile_count": len(tile_records),
        "feather": args.feather,
        "wall_s": wall,
        "loop_s": loop_s,
        "peak_alloc_gib": max(r["peak_alloc_gib"] for r in tile_records),
        "tiles": tile_records,
        "method": (
            "PyTorch BF16 ReCaVSR + FlashDecoder, tiled 1152x1152 output, "
            "seed=42, window 22x40, no compile; 21-frame repeated prefix; "
            "only first RGB frame decoded per tile"
        ),
    }
    (out_dir / f"{args.save_prefix}_x{args.scale:g}_info.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    print(
        f"[tile] wrote {out_path} {out_w}x{out_h} tiles={len(tile_records)} "
        f"loop={loop_s:.1f}s wall={wall:.1f}s peak={info['peak_alloc_gib']:.2f}GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
