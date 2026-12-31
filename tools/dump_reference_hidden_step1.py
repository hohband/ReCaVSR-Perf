"""One-off: extend the reference hidden dump to the second DiT step.

    python tools/dump_reference_hidden_step1.py --checkpoint-dir <ckpt> --out <dir>

Runs the prefix block and the first body block of the reference session and
writes the step-1 hidden states with a ``_step1`` suffix, so the native
executor's body step can be compared layer by layer.
"""

from __future__ import annotations

import argparse
import sys
import time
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


def raw_bits(tensor: torch.Tensor) -> np.ndarray:
    flat = tensor.detach().reshape(-1, tensor.shape[-1]).contiguous()
    return flat.view(torch.uint16).cpu().numpy()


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
        model,
        prompt,
        height,
        width,
        seed=args.seed,
        window=tuple(args.window),
        compile_blocks=False,
    )

    captured: list[np.ndarray] = []
    block_inputs: list[np.ndarray] = []
    patch_outputs: list[torch.Tensor] = []
    lq_outputs: list[torch.Tensor] = []
    original = PreparedBlock.forward

    def patch_hook(module, args, output):  # type: ignore[no-untyped-def]
        patch_outputs.append(output.detach().clone())

    def stream_wrapper(*call_args, **call_kwargs):  # type: ignore[no-untyped-def]
        result = original_stream(*call_args, **call_kwargs)
        lq_outputs.append(result.detach().clone())
        return result

    original_stream = model.lq_proj.forward_streaming
    model.lq_proj.forward_streaming = stream_wrapper
    model.patch_embedding.register_forward_hook(patch_hook)

    conv1_outputs: list[torch.Tensor] = []
    conv2_outputs: list[torch.Tensor] = []

    def make_pre_hook(store: list[torch.Tensor]):
        def hook(_module, inp):  # type: ignore[no-untyped-def]
            store.append(inp[0].detach().clone())

        return hook

    model.lq_proj.norm1.register_forward_pre_hook(make_pre_hook(conv1_outputs))
    model.lq_proj.norm2.register_forward_pre_hook(make_pre_hook(conv2_outputs))

    def patched(self, hidden, *args, **kwargs):  # type: ignore[no-untyped-def]
        result = original(self, hidden, *args, **kwargs)
        captured.append(raw_bits(result[0]))
        if len(captured) == 31:
            block_inputs.append(raw_bits(hidden))
        return result

    PreparedBlock.forward = patched  # type: ignore[method-assign]
    try:
        with torch.inference_mode():
            lq0 = prepare_block(frames, 0, 21, 21, device=device, scale=4.0)
            session.step(lq0)
            torch.cuda.synchronize()
            start = time.perf_counter()
            lq1 = prepare_block(frames, 21, 8, 8, device=device, scale=4.0)
            latent1 = session.step(lq1)
            torch.cuda.synchronize()
            print(f"[ref] step1 took {time.perf_counter() - start:.2f}s")
    finally:
        PreparedBlock.forward = original  # type: ignore[method-assign]

    for index, array in enumerate(captured[30:]):
        path = args.out / f"hidden_out_{index:02d}_step1.bin"
        path.write_bytes(array.tobytes())
    if block_inputs:
        path = args.out / "hidden_in_step1.bin"
        path.write_bytes(block_inputs[0].tobytes())
        print(f"[ref] wrote {path.name}")
    for index, tensor in enumerate(patch_outputs):
        path = args.out / f"patch_hidden_step{index}.bin"
        path.write_bytes(raw_bits(tensor.flatten(2).transpose(1, 2)).tobytes())
    for index, tensor in enumerate(lq_outputs):
        path = args.out / f"lqcond_step{index}.bin"
        path.write_bytes(raw_bits(tensor.flatten(2)).tobytes())
    # The pixel-unshuffled LQ input of both chunks.
    from einops import rearrange

    for index, lq in enumerate((lq0, lq1)):
        unsh = rearrange(
            lq,
            "b c t (h ph) (w pw) -> b (t h w) (c ph pw)",
            ph=model.lq_proj.pixel_unshuffle_factor,
            pw=model.lq_proj.pixel_unshuffle_factor,
        )
        path = args.out / f"lq_unsh_ref{index}.bin"
        path.write_bytes(raw_bits(unsh[0].to(torch.bfloat16)).tobytes())
        print(f"[ref] wrote {path.name}")
    # conv1 is called twice per step (the prefix and the body chunk of the LQ
    # projection), so index 1 is the body chunk.
    for index, tensor in enumerate(conv1_outputs):
        path = args.out / f"lq_conv1_ref{index}.bin"
        path.write_bytes(raw_bits(tensor.permute(0, 2, 3, 4, 1).reshape(-1, tensor.shape[1])).tobytes())
    for index, tensor in enumerate(conv2_outputs):
        path = args.out / f"lq_conv2_ref{index}.bin"
        path.write_bytes(raw_bits(tensor.permute(0, 2, 3, 4, 1).reshape(-1, tensor.shape[1])).tobytes())
    print(f"[ref] wrote {len(captured) - 30} step-1 layers")
    np.save(args.out / "latent_step1.npy", latent1.detach().float().cpu().numpy())


if __name__ == "__main__":
    main()
