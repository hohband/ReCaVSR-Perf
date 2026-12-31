"""Measure how sensitive the reference DiT is to a tiny input perturbation.

    python tools/probe_dit_sensitivity.py --checkpoint-dir <ckpt> --case B1 \
        --layer 10 --epsilon 1e-4

The hidden state is perturbed with a relative epsilon right after the given
layer and the final hidden state is compared with the unperturbed run.  A large
difference means the transformer amplifies rounding differences, so a native
executor can only match the reference bit-for-bit.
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

from recavsr_infer.runtime.transformer import PreparedBlock, TransformerSession
from recavsr_infer.video import prepare_block, read_video, scaled_size
from recavsr_infer.weights import load_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--case", default="B1")
    parser.add_argument("--layer", type=int, default=10)
    parser.add_argument("--epsilon", type=float, default=1e-4)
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

    original = PreparedBlock.forward
    runs: list[torch.Tensor] = []

    def run(perturb: bool) -> None:
        session = TransformerSession(
            model, prompt, height, width, seed=args.seed, window=tuple(args.window),
            compile_blocks=False,
        )
        captured: list[torch.Tensor] = []

        def patched(self, hidden, *call_args, **call_kwargs):  # type: ignore[no-untyped-def]
            result = original(self, hidden, *call_args, **call_kwargs)
            if perturb and captured and len(captured) == args.layer:
                hidden = hidden + hidden * args.epsilon
                result = original(self, hidden, *call_args, **call_kwargs)
            captured.append(result[0])
            return result

        PreparedBlock.forward = patched  # type: ignore[method-assign]
        try:
            with torch.inference_mode():
                lq = prepare_block(frames, 0, 21, 21, device=device, scale=4.0)
                session.step(lq.to(torch.bfloat16))
        finally:
            PreparedBlock.forward = original  # type: ignore[method-assign]
        runs.append(captured[-1].detach().float().cpu())

    run(False)
    run(True)
    a = runs[0].reshape(-1)
    b = runs[1].reshape(-1)
    diff = (a - b).abs()
    scale = float(a.abs().max())
    print(f"epsilon={args.epsilon:.1e} layer={args.layer}")
    print(f"final hidden: max_abs_diff={diff.max():.6e} mean_abs_diff={diff.mean():.6e} "
          f"ref_max={scale:.4f} rel={diff.max() / max(scale, 1e-9):.3e}")
    per_token = diff.reshape(-1, 3072).max(axis=1).values.numpy()
    print(f"tokens with diff > 1.0: {(per_token > 1.0).sum()} / {len(per_token)}")


if __name__ == "__main__":
    main()
