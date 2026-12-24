"""Prepare the B1 native-executor input: PyTorch-equivalent `prepare_block` blocks as raw float32.

Output: <out>/b1_lq_blocks.f32  (6 blocks, each [3, T, 960, 1280] float32, channel-major, T = 21,8,8,8,8,8)
        <out>/b1_lq_blocks.json (shapes, hashes, CPU preprocessing time)
This reproduces exactly the preprocessing the PyTorch loop performs inside its timed loop
(cv2 INTER_LINEAR resize to the SR size, /127.5-1, last-frame padding) so the native executor's
model loop starts from identical LQ tensors.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from recavsr_infer.video import block_schedule, prepare_block, read_video, scaled_size


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "native" / "out" / "b1_input"
    out.mkdir(parents=True, exist_ok=True)
    frames, rate = read_video(ROOT / "assets/bench/demo_2.mp4", limit=61)
    height, width = scaled_size(*frames.shape[1:3], 4.0)
    device = torch.device("cpu")
    blocks = []
    t_prep = 0.0
    for start, valid, block in block_schedule(len(frames)):
        t0 = time.perf_counter()
        lq = prepare_block(frames, start, valid, block, device=device, scale=4.0)
        torch.cuda.synchronize() if device.type == "cuda" else None
        t_prep += time.perf_counter() - t0
        blocks.append(lq.numpy().astype(np.float32))
    flat = np.concatenate([b.reshape(-1) for b in blocks])
    raw = np.ascontiguousarray(flat).tobytes()
    path = out / "b1_lq_blocks.f32"
    path.write_bytes(raw)
    meta = {
        "input": "assets/bench/demo_2.mp4",
        "frames": int(len(frames)),
        "height": int(height),
        "width": int(width),
        "blocks": [list(b.shape) for b in blocks],
        "values": int(flat.size),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "cpu_prepare_seconds": t_prep,
        "layout": "block-major, each block [3, T, H, W] float32 contiguous (torch prepare_block order)",
    }
    (out / "b1_lq_blocks.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
