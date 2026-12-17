"""Validate raw RGB frame output of the Vulkan executor against the frozen PyTorch B1 reference.

Usage:
  python benchmarks/vulkan_executor/scripts/validate_output.py \
      --candidate benchmarks/vulkan_executor/_work/out/out61.bin \
      --reference benchmarks/reference/B1/frames.npy \
      --report benchmarks/evidence/20261217_vulkan/quality_B1.json \
      --samples-dir benchmarks/evidence/20261217_vulkan/samples
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))
from common import compare_videos, metrics_pair  # noqa: E402

H, W = 960, 1280


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--samples-dir", default="")
    args = ap.parse_args()

    cand_path = Path(args.candidate).resolve()
    ref = np.load(args.reference)
    raw = np.fromfile(cand_path, dtype=np.uint8)
    if raw.size % (H * W * 3) != 0:
        raise SystemExit(f"candidate size {raw.size} not a multiple of {H * W * 3}")
    cand = raw.reshape(-1, H, W, 3)
    if cand.shape != ref.shape:
        raise SystemExit(f"shape mismatch candidate={cand.shape} reference={ref.shape}")

    cmp = compare_videos(cand, ref)
    out = {
        "candidate": str(cand_path.relative_to(ROOT)).replace("\\", "/"),
        "candidate_bytes": int(cand_path.stat().st_size),
        "candidate_sha256": sha256_file(cand_path),
        "candidate_u8_sha256": hashlib.sha256(np.ascontiguousarray(cand).tobytes()).hexdigest(),
        "reference": str(Path(args.reference).resolve().relative_to(ROOT)).replace("\\", "/"),
        "reference_sha256": sha256_file(Path(args.reference)),
        "reference_shape": list(ref.shape),
        "metrics": cmp,
    }
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Per-frame CSV for convenient inspection.
    csv_path = report.with_suffix(".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "psnr_y", "ssim_y", "psnr_rgb", "mean_abs", "max_abs"])
        for i, row in enumerate(cmp["per_frame"]):
            w.writerow([i, row["psnr_y"], row["ssim_y"], row["psnr_rgb"], row["mean_abs"], row["max_abs"]])

    if args.samples_dir:
        sdir = Path(args.samples_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        worst = cmp["summary"]["psnr_y"]["worst_frame"]
        for idx in (0, 30, 60):
            cv2.imwrite(str(sdir / f"frame_{idx:03d}_candidate.png"),
                        cv2.cvtColor(cand[idx], cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(sdir / f"frame_{idx:03d}_reference.png"),
                        cv2.cvtColor(ref[idx], cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(sdir / f"frame_{worst:03d}_candidate.png"),
                    cv2.cvtColor(cand[worst], cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(sdir / f"frame_{worst:03d}_reference.png"),
                    cv2.cvtColor(ref[worst], cv2.COLOR_RGB2BGR))
        diff = np.abs(cand[worst].astype(np.int16) - ref[worst].astype(np.int16))
        diffvis = np.clip(diff * 8, 0, 255).astype(np.uint8)
        panel = np.concatenate([cand[worst], ref[worst], diffvis], axis=1)
        cv2.imwrite(str(sdir / f"frame_{worst:03d}_compare_cand_ref_diffx8.png"),
                    cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    s = cmp["summary"]
    print(json.dumps({
        "frames": cmp["frame_count"],
        "psnr_y_mean": s["psnr_y"]["mean"], "psnr_y_std": s["psnr_y"]["std"],
        "psnr_y_min": s["psnr_y"]["min"], "psnr_y_worst_frame": s["psnr_y"]["worst_frame"],
        "ssim_y_mean": s["ssim_y"]["mean"], "ssim_y_min": s["ssim_y"]["min"],
        "psnr_rgb_mean": s["psnr_rgb"]["mean"],
        "mean_abs_mean": s["mean_abs"]["mean"], "max_abs_max": s["max_abs"]["max"],
        "candidate_sha256": out["candidate_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
