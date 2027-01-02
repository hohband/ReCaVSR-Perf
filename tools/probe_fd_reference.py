"""Decode the native latents with the reference FlashDecoder.

    python tools/probe_fd_reference.py --checkpoint-dir <ckpt> --case B1 \
        --latents <dir> --out <dir> --native-rgb <file>

Feeds the latents produced by the native executor into the repository's own
FlashDecoder session, so the decoded RGB can be compared with the native one.
A match means the native FlashDecoder is correct and the remaining divergence
comes from the DiT latents; a mismatch points at the decoder.

With ``--stages <dir>`` the probe also writes the stage tensors of the decoder
(the residual stream of every block, the temporally projected frames and the
output of the spatial projection) in the same layout as
``recavsr_cuda --dump-fd``.  ``--native <dir>`` compares them stage by stage
and reports the first stage that leaves the reference path.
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

from recavsr_infer.runtime.flashdecoder import FlashDecoderSession, load_flashdecoder
from recavsr_infer.video import prepare_block, read_video, scaled_size
from recavsr_infer.weights import load_model


class StageRecorder:
    """Records the tensors that the native executor writes with --dump-fd."""

    def __init__(self, model):
        self.model = model
        self.records: list[tuple[str, torch.Tensor]] = []

    def install(self):
        from recavsr_infer.models.flashdecoder.flashdecoder_wan22 import (
            _StreamingTransformer,
            _StreamingTransformerBlock,
        )

        recorder = self
        original_block = _StreamingTransformerBlock.forward
        original_stack = _StreamingTransformer.forward

        def block_forward(self, hidden_states, **kwargs):
            out, cache = original_block(self, hidden_states, **kwargs)
            tag = getattr(self, "_stage_tag", None)
            if tag is not None:
                recorder.records.append((f"block:{tag}", out.detach()))
            return out, cache

        def stack_forward(self, hidden_states, **kwargs):
            tag = getattr(self, "_stage_tag", None)
            if tag is not None:
                recorder.records.append((f"stack_in:{tag}", hidden_states.detach()))
            out, caches = original_stack(self, hidden_states, **kwargs)
            if tag is not None:
                recorder.records.append((f"stack_out:{tag}", out.detach()))
            return out, caches

        _StreamingTransformerBlock.forward = block_forward
        _StreamingTransformer.forward = stack_forward
        for index, block in enumerate(self.model.backbone.blocks):
            block._stage_tag = f"bb{index}"
        for index, block in enumerate(self.model.temporal_refinement.blocks):
            block._stage_tag = f"rf{index}"
        self.model.backbone._stage_tag = "bb"
        self.model.temporal_refinement._stage_tag = "rf"
        self.model.spatial_projection.register_forward_hook(
            lambda module, inputs, output: recorder.records.append(
                ("spatial", output.detach())
            )
        )

        original_encode = type(self.model)._encode_lr
        original_latproj = self.model.latent_projection.forward

        def encode(model, latents, lr_up, *, first_chunk):
            early, late = original_encode(model, latents, lr_up, first_chunk=first_chunk)
            recorder.records.append(("lr_early", early.detach()))
            recorder.records.append(("lr_late", late.detach()))
            return early, late

        def latproj(x):
            out = original_latproj(x)
            recorder.records.append(("latproj", out.detach()))
            return out

        type(self.model)._encode_lr = encode
        self.model.latent_projection.forward = latproj

        # The normalised keys are the input of the attention; the native
        # executor keeps them in a [token][group][dim] layout.
        for stack, blocks in (("bb", self.model.backbone.blocks),
                              ("rf", self.model.temporal_refinement.blocks)):
            for index, block in enumerate(blocks):
                block.attention.key_norm.register_forward_hook(
                    lambda module, inputs, output, tag=f"{stack}{index}": recorder.records.append(
                        (f"keynorm:{tag}", output.detach())
                    )
                )
                block.attention.value_norm.register_forward_hook(
                    lambda module, inputs, output, tag=f"{stack}{index}": recorder.records.append(
                        (f"valuenorm:{tag}", output.detach())
                    )
                )
                block.attention.register_forward_hook(
                    lambda module, inputs, output, tag=f"{stack}{index}": recorder.records.append(
                        (f"attnout:{tag}",
                         (output[0] if isinstance(output, tuple) else output).detach())
                    )
                )

    def write(self, directory: Path, frame: int) -> None:
        for kind, tensor in self.records:
            value = tensor.detach().float().cpu().numpy()
            name = None
            if kind.startswith("keynorm:"):
                tag = kind.split(":", 1)[1]
                value = value.transpose(0, 2, 1, 3).reshape(-1)
                name = f"fd_key_{tag[:2]}_{frame:02d}_{int(tag[2:]):02d}.bin"
            elif kind.startswith("valuenorm:"):
                tag = kind.split(":", 1)[1]
                value = value.transpose(0, 2, 1, 3).reshape(-1)
                name = f"fd_val_{tag[:2]}_{frame:02d}_{int(tag[2:]):02d}.bin"
            else:
                if value.ndim >= 3:
                    value = value[0]
                if kind == "stack_in:bb":
                    name = f"fd_in_{frame:02d}.bin"
                elif kind == "stack_in:rf":
                    name = f"fd_tp_{frame:02d}.bin"
                elif kind == "spatial":
                    name = f"fd_sp_{frame:02d}.bin"
                elif kind.startswith("block:"):
                    tag = kind.split(":", 1)[1]
                    name = f"fd_{tag[:2]}_{frame:02d}_{int(tag[2:]):02d}.bin"
                elif kind == "latproj":
                    name = f"fd_latproj_{frame:02d}.bin"
                elif kind == "lr_early":
                    name = f"fd_early_{frame:02d}.bin"
                elif kind.startswith("attnout:"):
                    tag = kind.split(":", 1)[1]
                    name = f"fd_attnout_{tag[:2]}_{frame:02d}_{int(tag[2:]):02d}.bin"
            if name is None:
                continue
            with open(directory / name, "wb") as handle:
                handle.write(value.astype(np.float32).tobytes())


def compare(native: Path, reference: Path, frames: int) -> list[dict]:
    """Compares the stage tensors of the native and the reference decoder."""
    report = []
    for index in range(frames):
        for path in sorted(native.glob(f"fd_*_{index:02d}.bin")):
            ref_path = reference / path.name
            if not ref_path.exists():
                continue
            ref = np.fromfile(ref_path, dtype=np.float32)
            nat = np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16
            nat = nat.view(np.float32)
            if ref.size != nat.size:
                report.append({"file": path.name, "error": f"size {nat.size} != {ref.size}"})
                continue
            diff = np.abs(nat - ref)
            report.append(
                {
                    "file": path.name,
                    "count": int(ref.size),
                    "max_abs": float(diff.max()),
                    "mean_abs": float(diff.mean()),
                    "ref_rms": float(np.sqrt((ref**2).mean())),
                }
            )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--case", default="B1")
    parser.add_argument("--latents", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--native-rgb", type=Path)
    parser.add_argument("--stages", type=Path, default=None)
    parser.add_argument("--native", type=Path, default=None)
    parser.add_argument("--stage-frames", type=int, default=2)
    parser.add_argument("--epsilon", type=float, default=0.0,
                        help="relative perturbation of the latents, to measure the "
                             "decoder's sensitivity")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))
    from common import CASES

    spec = CASES[args.case]
    device = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stages is not None:
        args.stages.mkdir(parents=True, exist_ok=True)

    frames, _ = read_video(spec["input"], limit=spec["frames"])
    height, width = scaled_size(*frames.shape[1:3], 4.0)
    model = load_model(args.checkpoint_dir, device=device)
    import json

    vae_config = json.loads((args.checkpoint_dir / "vae_config.json").read_text())
    fd = load_flashdecoder(vae_config, args.checkpoint_dir / "flashdecoder.safetensors",
                           device=device)
    session = FlashDecoderSession(fd)
    recorder = StageRecorder(fd)
    if args.stages is not None:
        recorder.install()

    blocks = [(0, 21, 21, 6), (21, 8, 8, 2), (29, 8, 8, 2), (37, 8, 8, 2), (45, 8, 8, 2),
              (53, 8, 8, 2)]
    generator = torch.Generator(device="cpu").manual_seed(7)
    decoded: list[np.ndarray] = []
    frame_index = 0
    for index, (start, valid, block, latent_frames) in enumerate(blocks):
        raw = np.fromfile(args.latents / f"latent_{index:02d}.raw", dtype=np.float32)
        latents = raw.reshape(48, latent_frames, 60, 80)
        if args.epsilon:
            noise = torch.randn(latents.shape, generator=generator).numpy()
            latents = latents + latents * noise * args.epsilon
        print(f"latent {index}: rms={np.sqrt((latents ** 2).mean()):.5f}")
        tensor = torch.from_numpy(latents).unsqueeze(0).to(device)
        lq = prepare_block(frames, start, valid, block, device=device, scale=4.0)
        with torch.inference_mode():
            for chunk in session.step(tensor.to(torch.float32), lr_up=lq.to(torch.bfloat16)):
                rgb = (chunk.float().clamp(-1, 1) + 1.0) * 127.5
                decoded.append(rgb[0].permute(1, 2, 3, 0).to(torch.uint8).cpu().numpy())
                if args.stages is not None and frame_index < args.stage_frames:
                    recorder.write(args.stages, frame_index)
                    recorder.records.clear()
                frame_index += 1
    video = np.concatenate(decoded, axis=0)
    np.save(args.out / "frames.npy", video)
    print(f"[ref-fd] decoded {video.shape}")

    if args.native_rgb is not None:
        native = np.fromfile(args.native_rgb, dtype=np.uint8).reshape(video.shape)
        diff = np.abs(native.astype(np.int32) - video.astype(np.int32)).astype(np.float64)
        print(f"[ref-fd] vs native: mean_abs={diff.mean():.3f} max={diff.max():.0f}")
        for f in (0, 1, 10, 21, 44, 60):
            if f < video.shape[0]:
                mse = float(np.mean((native[f].astype(np.float64) -
                                     video[f].astype(np.float64)) ** 2))
                psnr = 10 * np.log10(255.0 * 255.0 / max(mse, 1e-9))
                print(f"  frame {f:2d}: PSNR-Y={psnr:6.2f}")

    if args.native is not None and args.stages is not None:
        for row in compare(args.native, args.stages, args.stage_frames):
            print(f"[ref-fd] {row}")


if __name__ == "__main__":
    main()
