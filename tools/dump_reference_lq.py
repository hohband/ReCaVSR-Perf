"""Dump the reference (PyTorch) LQ conditioning intermediates.

The native executor exposes ``--dump-lq``; this script writes the matching
tensors from the repository's own LQ projection so both sides can be compared
element by element.

    python tools/dump_reference_lq.py --checkpoint-dir <ckpt> --case B1 --out <dir>

Layouts (identical to the native dumps):
  lq_unsh_f0.bin   frame 0 of the 16x16 pixel unshuffle, [60][80][768] BF16
  lq_conv1_f0.bin  frame 0 of convolution 1,               [60][80][2048] BF16
  lq_conv2_f0.bin  frame 0 of convolution 2,               [30][40][3072] BF16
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

    # forward_streaming calls CausalConv3d.forward_streaming directly, so the
    # convolution modules never run their forward hook.  The pre-hooks on the
    # normalisation layers capture the convolution outputs instead.
    for name, module in (
        ("conv1", model.lq_proj.norm1),
        ("conv2", model.lq_proj.norm2),
    ):
        hooks.append(module.register_forward_pre_hook(make_pre_hook(name)))
    for name, module in (
        ("act1", model.lq_proj.act1),
        ("act2", model.lq_proj.act2),
    ):
        hooks.append(module.register_forward_hook(make_hook(name)))

    with torch.inference_mode():
        lq = prepare_block(frames, 0, 21, 21, device=device, scale=4.0).to(torch.bfloat16)
        unsh = rearrange(
            lq,
            "b c t (h ph) (w pw) -> b (c ph pw) t h w",
            ph=model.lq_proj.pixel_unshuffle_factor,
            pw=model.lq_proj.pixel_unshuffle_factor,
        )
        state = model.lq_proj.create_streaming_state()
        out = model.lq_proj.forward_streaming(lq, state)
    for hook in hooks:
        hook.remove()

    def write(name: str, tensor: torch.Tensor) -> None:
        array = tensor.detach().to(torch.bfloat16).reshape(-1, tensor.shape[-1])
        array = array.contiguous().view(torch.uint16)
        path = args.out / f"{name}.bin"
        path.write_bytes(array.cpu().numpy().tobytes())
        print(f"[ref] wrote {path.name} {tuple(tensor.shape)}")

    # The native stores the channel axis last: [frame][y][x][channel].
    write("lq_unsh_f0", unsh[0, :, 0].permute(1, 2, 0))
    write("lq_conv1_f0", captured["conv1"][0, :, 0].permute(1, 2, 0))
    write("lq_act1_f0", captured["act1"][0, :, 0].permute(1, 2, 0))
    write("lq_conv2_f0", captured["conv2"][0, :, 0].permute(1, 2, 0))
    write("lq_act2_f0", captured["act2"][0, :, 0].permute(1, 2, 0))
    print(f"[ref] lq output {tuple(out.shape)}")


if __name__ == "__main__":
    main()
