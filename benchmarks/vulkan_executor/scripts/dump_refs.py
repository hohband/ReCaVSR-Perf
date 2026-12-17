"""Dump PyTorch B1 reference intermediates for Vulkan executor validation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from safetensors.torch import load_file

from recavsr_infer.models.lq_proj import LQ4xProj
from recavsr_infer.runtime.constants import SPATIAL_TOKEN_STRIDE
from recavsr_infer.runtime.decoder import create_decoder_session, load_decoder
from recavsr_infer.runtime.flashdecoder import FlashDecoderSession
from recavsr_infer.runtime.transformer import TransformerSession
from recavsr_infer.video import block_schedule, prepare_block, read_video, rgb_uint8, scaled_size
from recavsr_infer.weights import load_model

REF = ROOT / "benchmarks" / "reference" / "B1"
OUT = ROOT / "benchmarks" / "vulkan_executor" / "_work" / "refs"
OUT.mkdir(parents=True, exist_ok=True)


def _meta(v):
    if isinstance(v, torch.Tensor):
        return {"shape": list(v.shape), "dtype": str(v.dtype)}
    if isinstance(v, (tuple, list)):
        return [_meta(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _meta(x) for k, x in v.items()}
    return v


def save_tensors(prefix: str, d: dict):
    meta = {k: _meta(v) for k, v in d.items() if v is not None}
    torch.save({k: v for k, v in d.items() if v is not None}, OUT / f"{prefix}.pt")
    json.dump(meta, open(OUT / f"{prefix}.json", "w"), indent=2)


def main():
    device = torch.device("cuda:0")
    torch.set_num_threads(min(8, __import__("os").cpu_count() or 1))
    frames, _ = read_video(ROOT / "assets" / "bench" / "demo_2.mp4", limit=61)
    height, width = scaled_size(*frames.shape[1:3], 4.0)
    padded_h = height + (-height) % SPATIAL_TOKEN_STRIDE
    padded_w = width + (-width) % SPATIAL_TOKEN_STRIDE

    model = load_model(ROOT / "checkpoints", device=device)
    vae = load_decoder(ROOT / "checkpoints", device=device, channels_last=False,
                       decoder="flashdecoder", checkpoint_path=ROOT / "checkpoints" / "flashdecoder.safetensors")
    prompt = load_file(ROOT / "checkpoints" / "prompt.safetensors")["positive"]
    session = TransformerSession(model, prompt, padded_h, padded_w, seed=42, window=(22, 40),
                                 compile_blocks=False, compile_mode="default")
    cond = session.conditioning
    save_tensors("cond", {
        "temb": cond.temb,
        "timestep_proj": cond.timestep_proj,
        "encoder_hidden_states": cond.encoder_hidden_states,
        "cross_k0": session.cores[0].cross_k,
        "cross_v0": session.cores[0].cross_v,
        "modulation0": session.cores[0].modulation,
        "modulation29": session.cores[29].modulation,
    })

    # ---------------- LQ4xProj manual streaming dumps ----------------------
    lq = model.lq_proj
    state = lq.create_streaming_state()
    lq_dump = {}
    for label, (start, valid, block) in list(zip([0, 1], list(block_schedule(len(frames)))[:2])):
        # use actual blocks: prefix then body0
        pass
    blocks = list(block_schedule(len(frames)))
    for bi in (0, 1):
        start, valid, block = blocks[bi]
        lq_in = prepare_block(frames, start, valid, block, device=device, scale=4.0).to(torch.bfloat16)
        # replicate forward_streaming saving intermediates
        st = state
        x_un = lq._pixel_unshuffle(lq_in)
        conv1 = lq.conv1.forward_streaming(x_un, st.conv1)
        norm1 = lq.norm1(conv1)
        act1 = lq.act1(norm1)
        conv2 = lq.conv2.forward_streaming(act1, st.conv2)
        norm2 = lq.norm2(conv2)
        act2 = lq.act2(norm2)
        out = lq._project_output(act2, expected_frames=int(act2.shape[2]),
                                 expected_height=height // lq.spatial_downsample_factor,
                                 expected_width=width // lq.spatial_downsample_factor)
        lq_dump[f"b{bi}_lq_in"] = lq_in
        lq_dump[f"b{bi}_unshuffle"] = x_un
        lq_dump[f"b{bi}_conv1_raw"] = conv1
        lq_dump[f"b{bi}_conv1_act"] = act1
        lq_dump[f"b{bi}_conv2_raw"] = conv2
        lq_dump[f"b{bi}_conv2_act"] = act2
        lq_dump[f"b{bi}_out"] = out
        if bi == 1:
            break
    # save separately to control size
    save_tensors("lq_prefix", {k: v for k, v in lq_dump.items() if k.startswith("b0_")})
    save_tensors("lq_body0", {k: v for k, v in lq_dump.items() if k.startswith("b1_")})
    del lq_dump

    # ---------------- DiT step with hooks ----------------------------------
    captured = {}
    handles = []

    def hook(name):
        def fn(_m, _inp, out):
            if name not in captured:
                captured[name] = out.detach().clone() if isinstance(out, torch.Tensor) else out
        return fn

    b0 = model.blocks[0]
    mods = {
        "patch_embedding": model.patch_embedding,
        "sr_proj": model.sr_proj,
        "b0_norm1": b0.norm1,
        "b0_attn1_q": b0.attn1.to_q,
        "b0_attn1_k": b0.attn1.to_k,
        "b0_attn1_v": b0.attn1.to_v,
        "b0_normq1": b0.attn1.norm_q,
        "b0_normk1": b0.attn1.norm_k,
        "b0_attn1_out": b0.attn1.to_out[0],
        "b0_norm2": b0.norm2,
        "b0_attn2_q": b0.attn2.to_q,
        "b0_attn2_out": b0.attn2.to_out[0],
        "b0_norm3": b0.norm3,
        "b0_ffn0": b0.ffn.net[0].proj,
        "b0_ffn2": b0.ffn.net[2],
        "b1_attn1_out": model.blocks[1].attn1.to_out[0],
    }
    for name, m in mods.items():
        handles.append(m.register_forward_hook(hook(name)))
    for idx in (0, 1, 29):
        handles.append(session.cores[idx].register_forward_hook(hook(f"core{idx}_out")))

    noise0 = np.load(REF / "noise" / "noise_00.npy")
    noise0_t = torch.from_numpy(noise0).to(device)
    noise1 = np.load(REF / "noise" / "noise_01.npy")
    noise1_t = torch.from_numpy(noise1).to(device)
    prefix_lq = prepare_block(frames, 0, 21, 21, device=device, scale=4.0)
    body0_lq = prepare_block(frames, 21, 8, 8, device=device, scale=4.0)

    # First call: prefix
    captured.clear()
    out0 = session.step(prefix_lq, noise=noise0_t)
    torch.cuda.synchronize(device)
    save_tensors("dit_prefix_b0", {k: v for k, v in captured.items()})
    # Second call: body0: want both b0 details and block outputs
    captured.clear()
    out1 = session.step(body0_lq, noise=noise1_t)
    torch.cuda.synchronize(device)
    save_tensors("dit_body0_b0", {k: v for k, v in captured.items()})
    # save final prediction/result? latent references exist; save result for checksum comparison
    save_tensors("dit_steps", {
        "prefix_result": out0,
        "body0_result": out1,
        "prefix_lq": prefix_lq.to(torch.bfloat16),
        "body0_lq": body0_lq.to(torch.bfloat16),
    })
    for h in handles:
        h.remove()

    # ---------------- FlashDecoder step0/step1 with hooks ------------------
    dec_session = FlashDecoderSession(vae, compile_decoder=False)
    dec = vae
    dec_captured = {}
    dhandles = []

    def dhook(name):
        def fn(_m, _inp, out):
            if name not in dec_captured:
                dec_captured[name] = out.detach().clone() if isinstance(out, torch.Tensor) else out
        return fn

    dmods = {
        "latent_projection": dec.latent_projection,
        "lr_stem": dec.lr_stem,
        "lr_early_projection": dec.lr_early_projection,
        "lr_late_projection": dec.lr_late_projection,
        "backbone_attn_norm0": dec.backbone.blocks[0].attention_norm,
        "backbone_q0": dec.backbone.blocks[0].attention.query,
        "backbone_k0": dec.backbone.blocks[0].attention.key,
        "backbone_v0": dec.backbone.blocks[0].attention.value,
        "backbone_knorm0": dec.backbone.blocks[0].attention.key_norm,
        "backbone_vnorm0": dec.backbone.blocks[0].attention.value_norm,
        "backbone_attn_out0": dec.backbone.blocks[0].attention.output,
        "backbone_ffn_norm0": dec.backbone.blocks[0].feed_forward_norm,
        "backbone_ffn_gate0": dec.backbone.blocks[0].feed_forward.gate,
        "backbone_ffn_up0": dec.backbone.blocks[0].feed_forward.up,
        "backbone_ffn_down0": dec.backbone.blocks[0].feed_forward.down,
        "temporal_projection": dec.temporal_projection,
        "refine_attn_norm0": dec.temporal_refinement.blocks[0].attention_norm,
        "refine_attn_out0": dec.temporal_refinement.blocks[0].attention.output,
        "refine_ffn_norm0": dec.temporal_refinement.blocks[0].feed_forward_norm,
        "refine_ffn_down0": dec.temporal_refinement.blocks[0].feed_forward.down,
        "spatial0": dec.spatial_projection[0],
        "spatial2": dec.spatial_projection[2],
    }
    for name, m in dmods.items():
        dhandles.append(m.register_forward_hook(dhook(name)))

    # normalize latents exactly like FlashDecoderSession.step
    latents_ref = torch.from_numpy(np.load(REF / "latents" / "latent_00.npy")).to(device)
    latents_bf = latents_ref.to(dec_session.mean.dtype)
    raw_frames = latents_bf * dec_session.std + dec_session.mean
    # prefix block lr_up frames: lq (prepare_block output FP32 -> .to(mean.dtype)? _encode_lr uses lr_up as FP32 then packed.to(BF16))
    lr_prefix = prefix_lq  # [1,3,21,960,1280] FP32
    # step0 takes lr_up[:,:,0:1]
    dstate = dec.init_state()
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        dec_captured.clear()
        rgb0, dstate1 = dec.decode_step(raw_frames[:, :, 0], dstate, lr_up=lr_prefix[:, :, 0:1])
        torch.cuda.synchronize(device)
        save_tensors("dec_step0", {**dec_captured, "rgb0": rgb0, "raw0": raw_frames[:, :, 0]})
        dec_captured.clear()
        rgb1, dstate2 = dec.decode_step(raw_frames[:, :, 1], dstate1, lr_up=lr_prefix[:, :, 1:5])
        torch.cuda.synchronize(device)
        save_tensors("dec_step1", {**dec_captured, "rgb1": rgb1, "raw1": raw_frames[:, :, 1]})
    for h in dhandles:
        h.remove()
    print("refs saved to", OUT)


if __name__ == "__main__":
    main()
