#!/usr/bin/env python3
"""Prepare raw B1 inputs/noise and evaluate raw executor outputs against reference/B1."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_prepare(args):
    sys.path.insert(0, str(args.repo_root))
    from benchmarks.scripts.common import CASES
    from recavsr_infer.video import read_video

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    case = CASES[args.case]
    frames, rate = read_video(case["input"], limit=case["frames"])
    # Save raw uint8 RGB [T, H, W, 3]
    in_bin = out / f"{args.case}_in_rgb.bin"
    np.ascontiguousarray(frames, dtype=np.uint8).tofile(in_bin)
    print(f"[prepare] wrote {in_bin} shape={frames.shape} sha256={sha256_file(in_bin)}")

    # Also save resized LR frames using exact cv2.INTER_LINEAR (to isolate video/resize math)
    import cv2
    oh, ow = case["out_h"], case["out_w"]
    enlarged = np.stack([cv2.resize(f, (ow, oh), interpolation=cv2.INTER_LINEAR) for f in frames])
    enlarged_bin = out / f"{args.case}_lr_up_rgb.bin"
    np.ascontiguousarray(enlarged, dtype=np.uint8).tofile(enlarged_bin)
    print(f"[prepare] wrote {enlarged_bin} shape={enlarged.shape} sha256={sha256_file(enlarged_bin)}")

    # Export noise dumps from frozen reference if present
    ref_noise = args.repo_root / "benchmarks" / "reference" / args.case / "noise"
    if ref_noise.exists():
        import torch
        for step in range(6):
            p = ref_noise / f"step_{step:02d}.pt"
            if not p.exists():
                p = ref_noise / f"noise_step_{step:02d}.pt"
            if not p.exists():
                p = ref_noise / f"step_{step}.pt"
            if p.exists():
                t = torch.load(p, map_location="cpu").float().contiguous()
                out_p = out / f"{args.case}_noise_{step}.bin"
                t.numpy().tofile(out_p)
                print(f"[prepare] wrote {out_p} shape={tuple(t.shape)} sha256={sha256_file(out_p)}")
        # Also list whatever files are in ref_noise
        for p in sorted(ref_noise.iterdir()):
            if p.suffix == ".npy":
                arr = np.load(p).astype(np.float32)
                out_p = out / f"{args.case}_{p.stem}.bin"
                np.ascontiguousarray(arr).tofile(out_p)
                print(f"[prepare] wrote {out_p} shape={arr.shape} sha256={sha256_file(out_p)}")


def cmd_eval(args):
    sys.path.insert(0, str(args.repo_root))
    from benchmarks.scripts.common import CASES, compare_videos, load_png_sequence

    case = CASES[args.case]
    t, h, w = case["frames"], case["out_h"], case["out_w"]
    ref_dir = args.repo_root / "benchmarks" / "reference" / args.case / "frames"
    ref = load_png_sequence(ref_dir)
    raw = np.fromfile(args.out_bin, dtype=np.uint8)
    expected = t * h * w * 3
    if raw.size != expected:
        raise ValueError(f"Size mismatch: got {raw.size}, expected {expected}")
    cand = raw.reshape(t, h, w, 3)
    res = compare_videos(cand, ref)
    res["candidate_bin"] = str(args.out_bin)
    res["candidate_sha256"] = sha256_file(args.out_bin)
    res["reference_dir"] = str(ref_dir)

    s = res["summary"]
    psnr_y_mean = s["psnr_y"]["mean"]
    ssim_y_mean = s["ssim_y"]["mean"]
    gate_pass = (psnr_y_mean >= 42.99) and (ssim_y_mean >= 0.9940)
    res["gate"] = {
        "psnr_y_min_req": 42.99,
        "ssim_y_min_req": 0.9940,
        "passed": gate_pass,
    }
    print(f"=== Quality vs {args.case} reference ({t} frames, {w}x{h}) ===")
    print(f"  PSNR-Y : mean={psnr_y_mean:.4f} dB, min={s['psnr_y']['min']:.4f} dB (worst frame {s['psnr_y']['worst_frame']})")
    print(f"  SSIM-Y : mean={ssim_y_mean:.6f}, min={s['ssim_y']['min']:.6f} (worst frame {s['ssim_y']['worst_frame']})")
    print(f"  PSNR-RGB: mean={s['psnr_rgb']['mean']:.4f} dB, min={s['psnr_rgb']['min']:.4f} dB")
    print(f"  mean_abs={s['mean_abs']['mean']:.4f}, max_abs={s['max_abs']['max']:.1f}")
    print(f"  SHA-256 : {res['candidate_sha256']}")
    print(f"  GATE    : {'PASS' if gate_pass else 'FAIL'}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prepare")
    p1.add_argument("--repo-root", type=Path, required=True)
    p1.add_argument("--case", default="B1")
    p1.add_argument("--out-dir", type=Path, required=True)
    p2 = sub.add_parser("eval")
    p2.add_argument("--repo-root", type=Path, required=True)
    p2.add_argument("--case", default="B1")
    p2.add_argument("--out-bin", type=Path, required=True)
    p2.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    else:
        cmd_eval(args)


if __name__ == "__main__":
    main()
