"""Build-time helper: export raw B1 frames, frozen noise, and DiT RoPE tables.

The native executable consumes these raw binary inputs; Python is not a runtime dependency.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from recavsr_infer.runtime.rope import RollingRoPE
from recavsr_infer.video import read_video, scaled_size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="B1")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "work")
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "noise").mkdir(exist_ok=True)
    case = args.case
    if case == "B1":
        video = ROOT / "assets/bench/demo_2.mp4"
        frames_n, out_h, out_w = 61, 960, 1280
    else:
        raise SystemExit("only B1 supported by prepare_assets.py")
    frames, rate = read_video(video, limit=frames_n)
    assert frames.shape[0] == frames_n and frames.shape[1:] == (240, 320, 3), frames.shape
    frames.astype(np.uint8).tofile(out / "frames_b1.bin")
    # Reference noise dumps are saved by freeze_reference.py as [1,48,T,60,80] FP32.
    noise_meta = []
    for step in range(6):
        src = ROOT / f"benchmarks/reference/B1/noise/noise_{step:02d}.npy"
        arr = np.load(src)
        assert arr.dtype == np.float32 and arr.shape[0] == 1
        # Native layout is frame-major [T,48,60,80].
        arr_t = np.ascontiguousarray(arr[0].transpose(1, 0, 2, 3))
        arr_t.tofile(out / "noise" / f"noise_{step:02d}.bin")
        noise_meta.append({"step": step, "shape": list(arr_t.shape)})
    # DiT spatial/temporal RoPE tables (exact float32 values used by PreparedBlock).
    rope = RollingRoPE(128, 30, 40, device="cpu")
    spatial_cos_pair = np.ascontiguousarray(rope.spatial_cos[..., 0::2].reshape(1200, 64).numpy())
    spatial_sin_pair = np.ascontiguousarray(rope.spatial_sin[..., 0::2].reshape(1200, 64).numpy())
    temporal_cos = np.ascontiguousarray(rope.temporal_cos.numpy())  # [22,22]
    temporal_sin = np.ascontiguousarray(rope.temporal_sin.numpy())
    with open(out / "rope_dit.bin", "wb") as f:
        f.write(spatial_cos_pair.tobytes())
        f.write(spatial_sin_pair.tobytes())
        f.write(temporal_cos.tobytes())
        f.write(temporal_sin.tobytes())
    meta = {
        "case": case,
        "frames": frames_n,
        "in_h": int(frames.shape[1]),
        "in_w": int(frames.shape[2]),
        "out_h": out_h,
        "out_w": out_w,
        "latent_h": out_h // 16,
        "latent_w": out_w // 16,
        "token_h": out_h // 32,
        "token_w": out_w // 32,
        "noise": noise_meta,
        "rope_dit": {
            "spatial_cos_pair": [1200, 64],
            "spatial_sin_pair": [1200, 64],
            "temporal_cos": [22, 22],
            "temporal_sin": [22, 22],
        },
    }
    (out / "assets_meta.json").write_text(json.dumps(meta, indent=2))
    print("wrote", out / "frames_b1.bin", frames.nbytes, "bytes")


if __name__ == "__main__":
    main()
