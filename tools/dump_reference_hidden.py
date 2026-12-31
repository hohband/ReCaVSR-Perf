"""Dump the reference (PyTorch) DiT hidden states layer by layer.

    python tools/dump_reference_hidden.py --checkpoint-dir <ckpt> --case B1 --out <dir>

The reference implementation is the repository's own TransformerSession; the
per-layer hidden states are captured by wrapping PreparedBlock.forward, so the
values are exactly what the frozen reference produces.  The files are raw
little-endian BF16 with shape [tokens, hidden], matching the native executor's
--dump-hidden output byte for byte.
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
    """BF16 tensor -> uint16 numpy view of the raw little-endian payload."""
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
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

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
    final_hidden: list[torch.Tensor] = []
    inputs: list[np.ndarray] = []
    original = PreparedBlock.forward
    qk_capture: dict[str, torch.Tensor] = {}
    qk_hooks = []

    def make_qk_hook(name: str):
        def hook(_module, _inp, output):  # type: ignore[no-untyped-def]
            if name not in qk_capture:
                qk_capture[name] = output.detach().clone()

        return hook

    qk_hooks.append(model.blocks[0].attn1.norm_q.register_forward_hook(make_qk_hook("norm_q")))
    qk_hooks.append(model.blocks[0].attn1.norm_k.register_forward_hook(make_qk_hook("norm_k")))
    attn_out: dict[str, torch.Tensor] = {}

    def make_attn_hook(name: str):
        def hook(_module, inp):  # type: ignore[no-untyped-def]
            if name not in attn_out:
                attn_out[name] = inp[0].detach().clone()

        return hook

    qk_hooks.append(model.blocks[0].attn1.to_out[0].register_forward_pre_hook(make_attn_hook("attn1")))

    def patched(self, hidden, *args, **kwargs):  # type: ignore[no-untyped-def]
        if not captured:
            inputs.append(raw_bits(hidden))
        result = original(self, hidden, *args, **kwargs)
        captured.append(raw_bits(result[0]))
        final_hidden.append(result[0].detach().clone())
        return result

    def write_raw(name: str, array: np.ndarray) -> None:
        path = out_dir / f"{name}_step0.bin"
        path.write_bytes(array.tobytes())
        print(f"[ref] wrote {path.name} {array.shape}")

    PreparedBlock.forward = patched  # type: ignore[method-assign]
    try:
        captured_noise: list[torch.Tensor] = []
        captured_patch: list[torch.Tensor] = []
        captured_lq: list[torch.Tensor] = []

        def patch_hook(module, args, output):  # type: ignore[no-untyped-def]
            captured_noise.append(args[0].detach().clone())
            captured_patch.append(output.detach().clone())

        # forward_streaming is a plain method, not the module forward, so it
        # has to be wrapped instead of hooked.
        original_stream = model.lq_proj.forward_streaming

        def stream_wrapper(*call_args, **call_kwargs):  # type: ignore[no-untyped-def]
            result = original_stream(*call_args, **call_kwargs)
            captured_lq.append(result.detach().clone())
            return result

        model.lq_proj.forward_streaming = stream_wrapper  # type: ignore[method-assign]
        model.patch_embedding.register_forward_hook(patch_hook)
        try:
            with torch.inference_mode():
                lq = prepare_block(frames, 0, 21, 21, device=device, scale=4.0)
                start = time.perf_counter()
                latent = session.step(lq)
                torch.cuda.synchronize()
                print(f"[ref] step took {time.perf_counter() - start:.2f}s")
        finally:
            pass

        noise = captured_noise[0]
        patch_hidden = captured_patch[0].flatten(2).transpose(1, 2)
        lq_cond = captured_lq[0].flatten(2)
        write_raw("noise", raw_bits(noise.reshape(noise.shape[0], -1)))
        write_raw("patch_hidden", raw_bits(patch_hidden))
        write_raw("lqcond", raw_bits(lq_cond))
        # The real block input also carries sr_proj(patch_embedding(recycle));
        # it is captured from the first PreparedBlock.forward call.
        write_raw("hidden_in", inputs[0] if inputs else raw_bits(patch_hidden + lq_cond))
    finally:
        PreparedBlock.forward = original  # type: ignore[method-assign]

    def write(name: str, array: np.ndarray) -> None:
        path = out_dir / f"{name}_step0.bin"
        path.write_bytes(array.tobytes())
        print(f"[ref] wrote {path.name} {array.shape}")

    for index, array in enumerate(captured):
        write(f"hidden_out_{index:02d}", array)

    # Block 0 query/key after the QK RMS norm and the spatial rotary.
    if qk_capture:
        from recavsr_infer.runtime.rope import apply_rotary

        for name in ("norm_q", "norm_k"):
            x = qk_capture[name].unflatten(2, (model.config.num_attention_heads, -1))
            write(f"ref_{name}_pre", raw_bits(qk_capture[name].reshape(qk_capture[name].shape[0], -1)))
            shape = x.shape
            framed = x.reshape(shape[0], -1, session.rope.height * session.rope.width,
                               shape[2], shape[3])
            rotated = apply_rotary(framed, session.rope.spatial_cos, session.rope.spatial_sin)
            rotated = rotated.reshape(shape)
            write(f"ref_{name}_rot", raw_bits(rotated.reshape(rotated.shape[0], -1)))
        np.save(out_dir / "ref_spatial_cos.npy", session.rope.spatial_cos.reshape(-1, 128).cpu().numpy())
        np.save(out_dir / "ref_spatial_sin.npy", session.rope.spatial_sin.reshape(-1, 128).cpu().numpy())

    if attn_out:
        write("ref_attn1_out", raw_bits(attn_out["attn1"].reshape(attn_out["attn1"].shape[0], -1)))

    np.save(out_dir / "latent_step0.npy", latent.detach().float().cpu().numpy())
    with torch.inference_mode():
        h = final_hidden[-1]
        shift_t, scale_t = (
            model.scale_shift_table.unsqueeze(0) + session.conditioning.temb.unsqueeze(2)
        ).chunk(2, 2)
        proj_ref = model.proj_out(
            (model.norm_out(h.float()) * (1 + scale_t.squeeze(2)) + shift_t.squeeze(2)).to(h.dtype)
        )
        np.save(out_dir / "ref_proj0.npy", proj_ref.detach().float().cpu().numpy())
    ss = (model.scale_shift_table.unsqueeze(0) + session.conditioning.temb.unsqueeze(2)).chunk(2, 2)
    np.save(
        out_dir / "ref_out_scale_shift.npy",
        torch.cat([ss[0].reshape(-1), ss[1].reshape(-1)]).float().cpu().numpy(),
    )
    print(f"[ref] dumped {len(captured)} layers to {out_dir}")

if __name__ == "__main__":
    main()
