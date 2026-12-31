"""Dump every reference LQ streaming intermediate for the prefix and one body chunk.

    python tools/dump_reference_lq_full.py --checkpoint-dir <ckpt> --case B1 --out <dir>

The native executor exposes ``--dump-lq``; this script writes the matching
tensors for the prefix block (21 RGB frames) and the first body block (8 RGB
frames) so the streaming convolution history can be compared frame by frame.

Layouts (identical to the native dumps, channel axis last):
  lq_unsh_<tag>.bin    [T][60][80][768]   BF16
  lq_conv1_raw_<tag>   [T][60][80][2048]  BF16   convolution 1 before the norm
  lq_conv1_<tag>       [T][60][80][2048]  BF16   convolution 1 after norm + SiLU
  lq_conv2_raw_<tag>   [T][30][40][3072]  BF16   convolution 2 before the norm
  lq_conv2_<tag>       [T][30][40][3072]  BF16   convolution 2 after norm + SiLU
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
from einops import rearrange
from safetensors.torch import load_file

from recavsr_infer.video import prepare_block, read_video
from recavsr_infer.weights import load_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--case", default="B1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))
    from common import CASES

    spec = CASES[args.case]
    device = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)

    frames, _ = read_video(spec["input"], limit=spec["frames"])
    model = load_model(args.checkpoint_dir, device=device)

    captured: dict[str, torch.Tensor] = {}
    hooks = []

    def make_pre_hook(name: str):
        def hook(_module, inp):  # type: ignore[no-untyped-def]
            captured[name] = inp[0].detach().clone()

        return hook

    def make_hook(name: str):
        def hook(_module, _inp, output):  # type: ignore[no-untyped-def]
            captured[name] = output.detach().clone()

        return hook

    for name, module in (("conv1", model.lq_proj.norm1), ("conv2", model.lq_proj.norm2)):
        hooks.append(module.register_forward_pre_hook(make_pre_hook(name)))
    for name, module in (("act1", model.lq_proj.act1), ("act2", model.lq_proj.act2)):
        hooks.append(module.register_forward_hook(make_hook(name)))

    def write(name: str, tensor: torch.Tensor) -> None:
        array = tensor.detach().to(torch.bfloat16).reshape(-1, tensor.shape[-1])
        array = array.contiguous().view(torch.uint16)
        path = args.out / f"{name}.bin"
        path.write_bytes(array.cpu().numpy().tobytes())
        print(f"[ref] wrote {path.name} {tuple(tensor.shape)}")

    state = model.lq_proj.create_streaming_state()
    blocks = [("prefix", 0, 21, 21)]
    start = 21
    for index in range(5):
        blocks.append((f"body{index}", start, 8, 8))
        start += 8
    with torch.inference_mode():
        for tag, start, valid, block in blocks:
            captured.clear()
            lq = prepare_block(frames, start, valid, block, device=device, scale=4.0)
            lq = lq.to(torch.bfloat16)
            unsh = rearrange(
                lq,
                "b c t (h ph) (w pw) -> b (c ph pw) t h w",
                ph=model.lq_proj.pixel_unshuffle_factor,
                pw=model.lq_proj.pixel_unshuffle_factor,
            )
            model.lq_proj.forward_streaming(lq, state)
            write(f"lq_unsh_{tag}", unsh[0].permute(1, 2, 3, 0))
            write(f"lq_conv1_raw_{tag}", captured["conv1"][0].permute(1, 2, 3, 0))
            write(f"lq_conv1_{tag}", captured["act1"][0].permute(1, 2, 3, 0))
            write(f"lq_conv2_raw_{tag}", captured["conv2"][0].permute(1, 2, 3, 0))
            write(f"lq_conv2_{tag}", captured["act2"][0].permute(1, 2, 3, 0))
    for hook in hooks:
        hook.remove()


if __name__ == "__main__":
    main()
