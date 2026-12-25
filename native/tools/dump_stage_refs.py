"""Dump PyTorch per-stage intermediates of the B1 pipeline for native-executor validation.

Runs exactly the baseline pipeline (`TransformerSession.step` + FlashDecoderSession) and
records intermediate tensors for selected steps/blocks. The instrumented forwards replicate
the baseline op sequence verbatim (only captures are added). Outputs are float32 .npy files
(BF16 values are exactly representable).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from recavsr_infer.kernels.local_attention import paired_attention, sdpa_attention
from recavsr_infer.models.flashdecoder import flashdecoder_wan22 as fdmod
from recavsr_infer.runtime.decoder import create_decoder_session, load_decoder
from recavsr_infer.runtime.flashdecoder import decode_block
from recavsr_infer.runtime import transformer as rt_transformer
from recavsr_infer.runtime.transformer import TransformerSession
from recavsr_infer.video import block_schedule, prepare_block, read_video, rgb_uint8, scaled_size
from recavsr_infer.weights import load_model

OUT: Path | None = None
STATE = {"dit_step": -1, "dec_step": -1, "block": -1, "stack": "bb"}
DIT_BLOCKS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 14, 29}
DIT_FULL = {0, 1, 9, 14}
DEC_BLOCKS = {("bb", 0), ("bb", 11), ("rf", 0), ("rf", 1)}
DEC_STEPS = {0, 1, 4}
DIT_STEPS = {0, 1}
DEC_STEPS = {0, 1, 4}


def save(name: str, t: torch.Tensor | None) -> None:
    if OUT is None or t is None:
        return
    arr = t.detach().float().cpu().numpy()
    np.save(OUT / f"{name}.npy", arr)


def patched_block_forward(self, hidden, past_key, past_value, slots, past_positions, query_positions):
    b = self.block
    step = STATE["dit_step"]
    idx = self._dump_index
    active = step in DIT_STEPS and idx in DIT_BLOCKS
    full = step in DIT_STEPS and idx in DIT_FULL
    if active:
        save(f"dit{step}_block{idx}_in_hidden", hidden)
        save(f"dit{step}_block{idx}_past_k", past_key)
        save(f"dit{step}_block{idx}_past_v", past_value)
        save(f"dit{step}_block{idx}_slots", slots.float() if slots.numel() else None)
        save(f"dit{step}_block{idx}_past_pos", past_positions.float() if past_positions.numel() else None)
        save(f"dit{step}_block{idx}_query_pos", query_positions)
    shift, scale, gate, cshift, cscale, cgate = [part.squeeze(2) for part in self.modulation.chunk(6, dim=2)]
    norm = (self.layer_norm(b.norm1, hidden.float()) * (1 + scale) + shift).to(hidden.dtype)
    if full:
        save(f"dit{step}_block{idx}_norm1", norm)
    a = b.attn1
    if a.fused_projections:
        qkv = a.to_qkv(norm)
        q, k, v = qkv.chunk(3, -1)
    else:
        qkv = None
        q, k, v = a.to_q(norm), a.to_k(norm), a.to_v(norm)
    if full:
        save(f"dit{step}_block{idx}_qkv", qkv if qkv is not None else torch.cat([q, k, v], -1))
    q = self.spatial(self.rms_norm(a.norm_q, q).unflatten(2, (a.heads, -1)))
    k = self.spatial(self.rms_norm(a.norm_k, k).unflatten(2, (a.heads, -1)))
    v = v.unflatten(2, (a.heads, -1))
    if full:
        save(f"dit{step}_block{idx}_q_rot", q)
        save(f"dit{step}_block{idx}_k_rot", k)
        save(f"dit{step}_block{idx}_v", v)
    attention = paired_attention if self.local else sdpa_attention
    out = attention(
        q, k, v, past_key, past_value, slots, past_positions, query_positions,
        self.temporal_cos, self.temporal_sin, self.height, self.width, *self.window,
    )
    if full:
        save(f"dit{step}_block{idx}_attn_out", out)
    out = a.to_out[1](a.to_out[0](out.flatten(2).to(q.dtype)))
    if full:
        save(f"dit{step}_block{idx}_attn_proj", out)
    hidden = (hidden.float() + out * gate).to(hidden.dtype)
    if full:
        save(f"dit{step}_block{idx}_h1", hidden)
    a = b.attn2
    norm = self.layer_norm(b.norm2, hidden.float()).to(hidden.dtype)
    if full:
        save(f"dit{step}_block{idx}_norm2", norm)
    q = self.rms_norm(a.norm_q, a.to_q(norm)).unflatten(2, (a.heads, -1))
    if full:
        save(f"dit{step}_block{idx}_cross_q", q)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), self.cross_k.transpose(1, 2), self.cross_v.transpose(1, 2), dropout_p=0.0
    ).transpose(1, 2)
    if full:
        save(f"dit{step}_block{idx}_cross_attn", out)
    out = a.to_out[1](a.to_out[0](out.flatten(2).to(q.dtype)))
    hidden = hidden + out
    if full:
        save(f"dit{step}_block{idx}_cross_proj", out)
        save(f"dit{step}_block{idx}_h2", hidden)
    norm = (self.layer_norm(b.norm3, hidden.float()) * (1 + cscale) + cshift).to(hidden.dtype)
    if full:
        save(f"dit{step}_block{idx}_norm3", norm)
        f1 = b.ffn.net[0].proj(norm)
        save(f"dit{step}_block{idx}_ffn1", f1)
        act = F.gelu(f1, approximate="tanh")
        save(f"dit{step}_block{idx}_ffn1_act", act)
        ff = b.ffn.net[2](act)
        save(f"dit{step}_block{idx}_ffn2", ff)
    else:
        ff = b.ffn(norm)
    hidden = (hidden.float() + ff.float() * cgate).to(hidden.dtype)
    if active:
        save(f"dit{step}_block{idx}_out_hidden", hidden)
        save(f"dit{step}_block{idx}_k", k)
        save(f"dit{step}_block{idx}_v", v)
    return hidden, k, v


def patched_gqa_forward(self, hidden_states, *, cache, query_rope, key_rope, local_spec):
    batch_size, num_tokens, _ = hidden_states.shape
    step, block, stack = STATE["dec_step"], STATE["block"], STATE["stack"]
    active = step in DEC_STEPS and (stack, block) in DEC_BLOCKS
    query = self.query(hidden_states)
    query = query.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
    key = self.key(hidden_states)
    key = key.view(batch_size, num_tokens, self.num_kv_groups, self.head_dim).transpose(1, 2)
    key = self.key_norm(key)
    value = self.value(hidden_states)
    value = value.view(batch_size, num_tokens, self.num_kv_groups, self.head_dim).transpose(1, 2)
    value = self.value_norm(value)
    if active:
        save(f"dec{step}_{stack}{block}_q", query)
        save(f"dec{step}_{stack}{block}_k_new", key)
        save(f"dec{step}_{stack}{block}_v_new", value)
        save(f"dec{step}_{stack}{block}_q_rope_cos", query_rope[0])
        save(f"dec{step}_{stack}{block}_k_rope_cos", key_rope[0])
    if cache is not None:
        key = torch.cat((cache.key, key), dim=2)
        value = torch.cat((cache.value, value), dim=2)
    raw_cache = fdmod._KVCache(key=key, value=value)
    query = fdmod._RotaryEmbedding3D.apply(query, *query_rope)
    rotated_key = fdmod._RotaryEmbedding3D.apply(key, *key_rope)
    if active:
        save(f"dec{step}_{stack}{block}_q_rot", query)
        save(f"dec{step}_{stack}{block}_k_rot", rotated_key)
        save(f"dec{step}_{stack}{block}_k_cache", key)
        save(f"dec{step}_{stack}{block}_v_cache", value)
    attended = fdmod._local_attention(
        query, rotated_key, value,
        height=local_spec["height"], width=local_spec["width"], window=local_spec["window"],
        group_size=local_spec["group_size"], temporal_window=local_spec["temporal_window"],
    )
    if active:
        save(f"dec{step}_{stack}{block}_attn", attended)
    attended = attended.transpose(1, 2).reshape(batch_size, num_tokens, self.dim)
    return self.output(attended), raw_cache


def patched_st_block_forward(self, hidden_states, *, cache=None, query_rope=None, key_rope=None, local_spec):
    step, block, stack = STATE["dec_step"], STATE["block"], STATE["stack"]
    active = step in DEC_STEPS and (stack, block) in DEC_BLOCKS
    if active:
        save(f"dec{step}_{stack}{block}_in", hidden_states)
    attended, cache = self.attention(
        self.attention_norm(hidden_states), cache=cache, query_rope=query_rope,
        key_rope=key_rope, local_spec=local_spec,
    )
    if active:
        save(f"dec{step}_{stack}{block}_attn_proj", attended)
    hidden_states = hidden_states + attended
    ff = self.feed_forward(self.feed_forward_norm(hidden_states))
    if active:
        save(f"dec{step}_{stack}{block}_ff", ff)
    hidden_states = hidden_states + ff
    if active:
        save(f"dec{step}_{stack}{block}_out", hidden_states)
    return hidden_states, cache


def patched_st_forward(self, hidden_states, *, caches, current_frames, height, width, spatial_window_size):
    if len(caches) != len(self.blocks):
        raise ValueError(f"Expected {len(self.blocks)} cache entries, got {len(caches)}.")
    if current_frames > self.max_frames:
        raise ValueError("Current chunk has too many frames for the cache window.")
    tokens_per_frame = height * width
    current_tokens = current_frames * tokens_per_frame
    if hidden_states.shape[1] != current_tokens:
        raise ValueError("Expected tokens mismatch.")
    keep_tokens = (self.max_frames - current_frames) * tokens_per_frame
    trimmed_caches = tuple(self._trim_cache(cache, keep_tokens) for cache in caches)
    previous_tokens = self._cache_length(trimmed_caches)
    previous_frames = previous_tokens // tokens_per_frame
    query_rope, key_rope = self._build_rope(
        previous_frames=previous_frames, current_frames=current_frames, height=height,
        width=width, device=hidden_states.device, dtype=hidden_states.dtype,
    )
    local_spec = dict(
        height=height, width=width, window=spatial_window_size, group_size=current_frames,
        temporal_window=self.max_frames // current_frames,
    )
    next_caches = []
    STATE["stack"] = "bb" if self.max_frames == 2 else "rf"
    for i, (block, cache) in enumerate(zip(self.blocks, trimmed_caches, strict=True)):
        STATE["block"] = i
        hidden_states, next_cache = block(
            hidden_states, cache=cache, query_rope=query_rope, key_rope=key_rope, local_spec=local_spec,
        )
        next_caches.append(next_cache)
    STATE["block"] = -1
    return hidden_states, tuple(next_caches)


def patched_encode_lr(self, latents, lr_up, *, first_chunk):
    step = STATE["dec_step"]
    batch, _, frames, height, width = lr_up.shape
    pixels = lr_up.transpose(1, 2).reshape(batch * frames, 3, height, width)
    packed = F.pixel_unshuffle(pixels, 16).permute(0, 2, 3, 1)
    features = self.lr_stem(packed.to(dtype=latents.dtype))
    height, width = height // 16, width // 16
    features = features.reshape(batch, frames, height, width, 48)
    if step in DEC_STEPS:
        save(f"dec{step}_lr_features", features)
    if first_chunk:
        features = torch.cat((features[:, :1].expand(-1, 3, -1, -1, -1), features), dim=1)
    groups = features.shape[1] // 4
    grouped = (
        features.reshape(batch, groups, 4, height, width, 48)
        .permute(0, 1, 3, 4, 2, 5)
        .reshape(batch, groups * height * width, 192)
    )
    early = self.lr_early_projection(grouped)
    late = self.lr_late_projection(features.reshape(batch, -1, 48))
    if step in DEC_STEPS:
        save(f"dec{step}_lr_early", early)
        save(f"dec{step}_lr_late", late)
    return early, late


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "benchmarks/reference/B1")
    parser.add_argument("--case", default="B1")
    args = parser.parse_args()
    OUT = args.out_dir
    OUT.mkdir(parents=True, exist_ok=True)
    frames, _ = read_video(ROOT / "assets/bench/demo_2.mp4", limit=61)
    height, width = scaled_size(*frames.shape[1:3], 4.0)
    device = torch.device("cuda:0")
    with torch.inference_mode(), torch.cuda.device(device):
        model = load_model(args.model_dir, device=device)
        vae = load_decoder(
            args.model_dir, device=device, channels_last=False, decoder="flashdecoder",
            checkpoint_path=args.model_dir / "flashdecoder.safetensors",
        )
        prompt = load_file(args.model_dir / "prompt.safetensors")["positive"]
        transformer = TransformerSession(model, prompt, height, width, seed=42, window=(22, 40), compile_blocks=False)
        decoder = create_decoder_session(vae, compile_decoder=False)
        for i, core in enumerate(transformer.cores):
            core._dump_index = i
        rt_transformer.PreparedBlock.forward = patched_block_forward
        fdmod._GroupedQueryAttention.forward = patched_gqa_forward
        fdmod._StreamingTransformerBlock.forward = patched_st_block_forward
        fdmod._StreamingTransformer.forward = patched_st_forward
        fdmod.FlashDecoder._encode_lr = patched_encode_lr
        # Capture the patch-embedding / lq-projection / final prediction boundaries of step().
        original_step = TransformerSession.step

        def patched_step(self, lq, *, noise=None):
            step = 0 if self.latent_offset == 0 else 1 + (self.latent_offset - 6) // 2
            STATE["dit_step"] = step
            if step not in DIT_STEPS:
                return original_step(self, lq, noise=noise)
            m = self.model
            frames_this = 6 if self.latent_offset == 0 else 2
            shape = (1, 48, frames_this, self.height // 16, self.width // 16)
            if noise is None:
                noise = torch.randn(shape, generator=self.generator, device=self.device, dtype=torch.float32)
            save(f"dit{step}_lq", lq)
            save(f"dit{step}_noise", noise)
            recycle = torch.zeros_like(noise, dtype=self.dtype) if self.previous_latents is None else self.previous_latents
            save(f"dit{step}_recycle", recycle)
            pe = m.patch_embedding(noise.to(self.dtype)).flatten(2).transpose(1, 2)
            lq_tok = m.lq_proj.forward_streaming(lq.to(self.device, self.dtype), self.lq_state)
            save(f"dit{step}_patch_emb", pe)
            save(f"dit{step}_lq_proj", lq_tok)
            hidden = pe + lq_tok
            sr = m.sr_proj(m.patch_embedding(recycle).flatten(2).transpose(1, 2))
            save(f"dit{step}_sr_proj", sr)
            hidden = hidden + sr
            save(f"dit{step}_hidden0", hidden)
            origin, positions = self.rope.positions(self.latent_offset, frames_this)
            dummy = hidden.unflatten(2, (m.config.num_attention_heads, -1))
            for core, cache in zip(self.cores, self.caches):
                history = cache.history(dummy, origin=origin)
                hidden, k, v = core(hidden, *history, positions)
                cache.commit(k, v, frames=frames_this, start=self.latent_offset)
            shift, scale = (m.scale_shift_table.unsqueeze(0) + self.conditioning.temb.unsqueeze(2)).chunk(2, 2)
            save(f"dit{step}_hidden_final", hidden)
            normed = m.norm_out(hidden.float())
            save(f"dit{step}_norm_out", normed)
            hidden = (normed * (1 + scale.squeeze(2)) + shift.squeeze(2)).to(self.dtype)
            hidden = m.proj_out(hidden)
            pt, ph, pw = m.config.patch_size
            prediction = hidden.reshape(
                1, frames_this, self.height // 32, self.width // 32, pt, ph, pw, -1
            )
            prediction = prediction.permute(0, 7, 1, 4, 2, 5, 3, 6).flatten(6, 7).flatten(4, 5).flatten(2, 3)
            save(f"dit{step}_prediction", prediction.float())
            result = noise - prediction.float()
            self.previous_latents = result[:, :, -2:].to(self.dtype).clone()
            self.latent_offset += frames_this
            STATE["dit_step"] = -1
            return result

        TransformerSession.step = patched_step
        original_decode_step = fdmod.FlashDecoder.decode_step

        def patched_decode_step(self, latent_frame, state, *, lr_up=None):
            STATE["dec_step"] = state.frame_index
            step = state.frame_index
            if step in DEC_STEPS:
                save(f"dec{step}_latent_in", latent_frame)
                save(f"dec{step}_lr_up", lr_up)
            out = original_decode_step(self, latent_frame, state, lr_up=lr_up)
            if step in DEC_STEPS:
                pixels = out[0]
                save(f"dec{step}_pixels_perm", pixels)
            return out

        fdmod.FlashDecoder.decode_step = patched_decode_step
        # Capture backbone/refinement outputs through the stack forward.
        output = np.empty((len(frames), height, width, 3), dtype=np.uint8)
        dit_step = 0
        for start, valid, block in block_schedule(len(frames)):
            lq = prepare_block(frames, start, valid, block, device=device, scale=4.0)
            latent = transformer.step(lq)
            save(f"dit{dit_step}_result", latent)
            remaining, offset = valid, start
            for decoded in decode_block(decoder, latent, lq):
                take = min(remaining, decoded.shape[2])
                if take:
                    rgb = decoded[:, :, :take, :height, :width]
                    output[offset : offset + take] = rgb_uint8(rgb, height, width)
                    offset += take
                    remaining -= take
            dit_step += 1
        ref = np.load(args.reference_dir / "frames.npy")
        diff = np.abs(output.astype(np.int32) - ref.astype(np.int32))
        summary = {
            "frames": int(len(output)),
            "max_abs_vs_reference_u8": int(diff.max()),
            "mean_abs_vs_reference_u8": float(diff.mean()),
            "frames_sha256": __import__("hashlib").sha256(output.tobytes()).hexdigest(),
        }
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
