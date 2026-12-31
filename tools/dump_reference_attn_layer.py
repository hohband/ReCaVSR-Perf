"""Dump the reference attention output of one DiT block.

    python tools/dump_reference_attn_layer.py --checkpoint-dir <ckpt> --case B1 \
        --out <dir> --layer 11

The native executor exposes ``--dump-detail-layer``; both sides write the
attention result before the output projection, so the two can be compared
element by element.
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


def raw_bits(tensor: torch.Tensor) -> np.ndarray:
    flat = tensor.detach().reshape(-1, tensor.shape[-1]).contiguous()
    return flat.view(torch.uint16).cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--case", default="B1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=11)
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

    captured: dict[str, np.ndarray] = {}

    def hook(_module, inp):  # type: ignore[no-untyped-def]
        captured["attn"] = raw_bits(inp[0].detach().reshape(-1, inp[0].shape[-1]))

    handle = model.blocks[args.layer].attn1.to_out[0].register_forward_pre_hook(hook)
    with torch.inference_mode():
        lq = prepare_block(frames, 0, 21, 21, device=device, scale=4.0)
        session.step(lq.to(torch.bfloat16))
    handle.remove()

    path = args.out / f"ref_attn_layer{args.layer}_step0.bin"
    path.write_bytes(captured["attn"].tobytes())
    print(f"[ref] wrote {path.name} {captured['attn'].shape}")


if __name__ == "__main__":
    main()
