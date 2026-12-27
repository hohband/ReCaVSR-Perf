#!/usr/bin/env python3
"""Dump exact 128x128 single-frame (T=1) golden reference stages from PyTorch ReCaVSR."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from recavsr_infer.runtime.constants import INFERENCE_TIMESTEP
from recavsr_infer.runtime.decoder import create_decoder_session, load_decoder
from recavsr_infer.runtime.flashdecoder import decode_block
from recavsr_infer.runtime.rope import RollingRoPE
from recavsr_infer.runtime.transformer import PreparedBlock
from recavsr_infer.weights import load_model

def main():
    out_dir = ROOT / "ios/work/ref_128"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Load smoke frame and resize to 128x128 using bilinear
    img = Image.open(ROOT / "ios/work/samples/smoke_160x120_f0.png").convert("RGB").resize((128, 128), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.uint8)
    arr.tofile(out_dir / "lr_128.u8")

    # Repeat 1 frame into 21-frame prefix for official model vs T=1 causal check
    x = torch.from_numpy(arr).float().permute(2, 0, 1).unsqueeze(0).unsqueeze(2) / 127.5 - 1.0  # [1,3,1,128,128]
    x = x.to(device=device, dtype=torch.bfloat16)

    model = load_model(ROOT / "checkpoints", device=device)
    prompt = load_file(ROOT / "checkpoints/prompt.safetensors")["positive"].to(device=device, dtype=torch.bfloat16)

    with torch.inference_mode():
        # Match T_lat=1 by passing T=1 through LQ4xProj (causal replicate padding)
        lq_state = model.lq_proj.create_streaming_state()
        lq_out = model.lq_proj.forward_streaming(x, lq_state)  # [1, 16, 3072]
        lq_out.float().cpu().numpy().tofile(out_dir / "lq_out.f32")
        print("lq_out:", tuple(lq_out.shape), float(lq_out.min()), float(lq_out.max()))

        # Deterministic zero noise or saved noise
        gen = torch.Generator(device=device).manual_seed(42)
        noise = torch.randn((1, 48, 1, 8, 8), generator=gen, device=device, dtype=torch.float32)
        noise.cpu().numpy().tofile(out_dir / "noise.f32")

        hidden = model.patch_embedding(noise.to(torch.bfloat16)).flatten(2).transpose(1, 2) + lq_out
        hidden.float().cpu().numpy().tofile(out_dir / "hidden_in.f32")
        print("hidden_in:", tuple(hidden.shape), float(hidden.min()), float(hidden.max()))

        rope = RollingRoPE(model.config.attention_head_dim, 4, 4, device=device)
        cond = model._cache_streaming_conditioning(torch.tensor([INFERENCE_TIMESTEP], device=device), prompt)
        origin, positions = rope.positions(0, 1)

        from recavsr_infer.runtime.cache import FixedKVCache
        router = model._static_kv_router
        for i, (blk, act) in enumerate(zip(model.blocks, router.layer_actions)):
            core = PreparedBlock(blk, cond, rope, window=(22, 40)).eval()
            cache = FixedKVCache(act, initial=router.anchor_initial_index, stride=router.anchor_stride_latents, anchors=router.anchor_capacity_latents)
            dummy = hidden.unflatten(2, (model.config.num_attention_heads, -1))
            hist = cache.history(dummy, origin=origin)
            hidden, k, v = core(hidden, *hist, positions)
            if i == 0:
                hidden.float().cpu().numpy().tofile(out_dir / "dit_L00.f32")
                print("dit_L00:", float(hidden.min()), float(hidden.max()))
            if i == 29:
                hidden.float().cpu().numpy().tofile(out_dir / "dit_L29.f32")
                print("dit_L29:", float(hidden.min()), float(hidden.max()))

        shift, scale = (model.scale_shift_table.unsqueeze(0) + cond.temb.unsqueeze(2)).chunk(2, 2)
        hidden = (model.norm_out(hidden.float()) * (1 + scale.squeeze(2)) + shift.squeeze(2)).to(torch.bfloat16)
        hidden = model.proj_out(hidden)
        pt, ph, pw = model.config.patch_size
        pred = hidden.reshape(1, 1, 4, 4, pt, ph, pw, -1).permute(0, 7, 1, 4, 2, 5, 3, 6).flatten(6, 7).flatten(4, 5).flatten(2, 3)
        lat = noise - pred.float()
        lat.cpu().numpy().tofile(out_dir / "latent_out.f32")
        print("latent_out:", tuple(lat.shape), float(lat.min()), float(lat.max()))

        # Decode with FlashDecoder
        vae = load_decoder(ROOT / "checkpoints", device=device, channels_last=False, decoder="flashdecoder", checkpoint_path=ROOT / "checkpoints/flashdecoder.safetensors")
        dec = create_decoder_session(vae, compile_decoder=False)
        for rgb in decode_block(dec, lat, x):
            u8 = ((rgb[0, :, 0].float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
            Image.fromarray(u8).save(out_dir / "pytorch_128_out.png")
            print("saved pytorch_128_out.png", u8.shape)
            break

if __name__ == "__main__":
    main()
