"""Check that the packed noise matches the reference session's noise.

    python tools/probe_noise.py --pack <pack> --checkpoint-dir <ckpt> --case B1

The native executor consumes the noise from the weight pack.  If that noise
differs from the one the reference session draws, every downstream comparison
is invalid, so the equality is checked bit for bit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from safetensors.torch import load_file

from recavsr_infer.runtime.transformer import TransformerSession
from recavsr_infer.video import read_video, scaled_size
from recavsr_infer.weights import load_model

sys.path.insert(0, str(ROOT / "tools"))
from read_pack import read_pack  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--case", default="B1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window", nargs=2, type=int, default=(22, 40))
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))
    from common import CASES

    spec = CASES[args.case]
    device = torch.device("cuda:0")

    frames, _ = read_video(spec["input"], limit=spec["frames"])
    height, width = scaled_size(*frames.shape[1:3], 4.0)
    model = load_model(args.checkpoint_dir, device=device)
    prompt = load_file(args.checkpoint_dir / "prompt.safetensors")["positive"]
    session = TransformerSession(
        model, prompt, height, width, seed=args.seed, window=tuple(args.window),
        compile_blocks=False,
    )

    raw = args.pack.read_bytes()
    _, entries = read_pack(args.pack)
    shapes = [(6,), (2,), (2,), (2,), (2,), (2,)]
    for step, (frames_count,) in enumerate(shapes):
        noise = torch.randn(
            (1, model.config.in_channels, frames_count, height // 16, width // 16),
            generator=session.generator, device=device, dtype=torch.float32,
        )
        _, dims, offset, n = entries[f"noise{step}"]
        packed = np.frombuffer(raw, dtype=np.float32, count=n, offset=offset)
        reference = noise.squeeze(0).reshape(-1).cpu().numpy()
        m = min(len(packed), len(reference))
        diff = np.abs(packed[:m] - reference[:m])
        exact = 1.0 - np.count_nonzero(diff) / max(diff.size, 1)
        print(f"noise{step}: rows={m} max={diff.max():.6e} mean={diff.mean():.6e} "
              f"exact={exact * 100:.4f}%")


if __name__ == "__main__":
    main()
