"""Compare native B1 raw frames against the frozen PyTorch reference (metrics via common.py)."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

sys.path.insert(0, str(ROOT / "benchmarks/scripts"))
from common import compare_videos  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--native-frames", required=True)
    ap.add_argument("--ref-frames", default=str(ROOT / "benchmarks/reference/B1/frames.npy"))
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--sample-dir", default=None)
    ap.add_argument("--sample-frames", default="0,14,30,60")
    args = ap.parse_args()
    raw_path = Path(args.native_frames)
    raw = np.fromfile(raw_path, dtype=np.uint8)
    if raw.size != 61 * 3 * 960 * 1280:
        raise SystemExit(f"unexpected native frames size: {raw.size}")
    cand = raw.reshape(61, 3, 960, 1280).transpose(0, 2, 3, 1).copy()
    ref = np.load(args.ref_frames)
    res = compare_videos(cand, ref)
    report = {
        "case": "B1",
        "backend": "native_cuda",
        "native_frames_sha256": sha256_file(raw_path),
        "ref_sha256": sha256_file(Path(args.ref_frames)),
        "metrics": res,
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    s = res["summary"]
    print(json.dumps({
        "psnr_y_mean": s["psnr_y"]["mean"],
        "psnr_y_min": s["psnr_y"]["min"],
        "psnr_y_worst_frame": s["psnr_y"]["worst_frame"],
        "ssim_y_mean": s["ssim_y"]["mean"],
        "psnr_rgb_mean": s["psnr_rgb"]["mean"],
        "mean_abs": s["mean_abs"]["mean"],
        "max_abs": s["max_abs"]["max"],
    }, indent=2))
    if args.sample_dir:
        import cv2
        sd = Path(args.sample_dir)
        sd.mkdir(parents=True, exist_ok=True)
        for idx in [int(x) for x in args.sample_frames.split(",") if x.strip()]:
            pair = np.concatenate([cand[idx], np.full((960, 8, 3), 255, dtype=np.uint8), ref[idx]], axis=1)
            cv2.imwrite(str(sd / f"compare_frame_{idx:02d}.png"),
                        cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
