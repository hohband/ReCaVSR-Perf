"""Dump the reference KV cache contents after the prefix and the first body block.

    python tools/probe_kv_cache.py --checkpoint-dir <ckpt> --case B1 --out <dir>

The native executor keeps the same per-layer KV planes in `d_kv`; comparing the
two shows whether the routing, the slot assignment or the cached tensors
themselves diverge.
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
from recavsr_infer.video import prepare_block, read_video, scaled_size
from recavsr_infer.weights import load_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--case", default="B1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window", nargs=2, type=int, default=(22, 40))
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))
    from common import CASES

    spec = CASES[args.case]
    device = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)

    frames, _ = read_video(spec["input"], limit=spec["frames"])
    height, width = scaled_size(*frames.shape[1:3], 4.0)

    model = load_model(args.checkpoint_dir, device=device)
    prompt = load_file(args.checkpoint_dir / "prompt.safetensors")["positive"]
    session = TransformerSession(
        model, prompt, height, width, seed=args.seed, window=tuple(args.window),
        compile_blocks=False,
    )

    blocks = [(0, 21, 21), (21, 8, 8)]
    for index, (start, valid, block) in enumerate(blocks):
        lq = prepare_block(frames, start, valid, block, device=device, scale=4.0)
        session.step(lq.to(torch.bfloat16))
        for layer in (2, 4, 7, 9):
            cache = session.caches[layer]
            if cache.key is None:
                continue
            tag = f"step{index}_layer{layer}"
            key = cache.key[0].detach().to(torch.bfloat16).contiguous().view(torch.uint16)
            value = cache.value[0].detach().to(torch.bfloat16).contiguous().view(torch.uint16)
            (args.out / f"kv_key_{tag}.bin").write_bytes(key.cpu().numpy().tobytes())
            (args.out / f"kv_value_{tag}.bin").write_bytes(value.cpu().numpy().tobytes())
            print(
                f"[ref] {tag} frames={cache.frame_indices} slots={cache.frame_to_slot} "
                f"key={tuple(cache.key.shape)}"
            )


if __name__ == "__main__":
    main()
