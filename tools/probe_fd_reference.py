"""Decode the native latents with the reference FlashDecoder.

    python tools/probe_fd_reference.py --checkpoint-dir <ckpt> --case B1 \
        --latents <dir> --out <dir> --native-rgb <file>

Feeds the latents produced by the native executor into the repository's own
FlashDecoder session, so the decoded RGB can be compared with the native one.
A match means the native FlashDecoder is correct and the remaining divergence
comes from the DiT latents; a mismatch points at the decoder.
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--case", default="B1")
    parser.add_argument("--latents", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--native-rgb", type=Path)
    parser.add_argument("--epsilon", type=float, default=0.0,
                        help="relative perturbation of the latents, to measure the "
                             "decoder's sensitivity")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))
    from common import CASES

    spec = CASES[args.case]
    device = torch.device("cuda:0")
    args.out.mkdir(parents=True, exist_ok=True)

    frames, _ = read_video(spec["input"], limit=spec["frames"])
    height, width = scaled_size(*frames.shape[1:3], 4.0)
    model = load_model(args.checkpoint_dir, device=device)
    import json

    vae_config = json.loads((args.checkpoint_dir / "vae_config.json").read_text())
    fd = load_flashdecoder(vae_config, args.checkpoint_dir / "flashdecoder.safetensors",
                           device=device)
    session = FlashDecoderSession(fd)

    blocks = [(0, 21, 21, 6), (21, 8, 8, 2), (29, 8, 8, 2), (37, 8, 8, 2), (45, 8, 8, 2),
              (53, 8, 8, 2)]
    generator = torch.Generator(device="cpu").manual_seed(7)
    decoded: list[np.ndarray] = []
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


if __name__ == "__main__":
    main()
