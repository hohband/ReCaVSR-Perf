"""Export ReCaVSR DiT step and FlashDecoder step to ONNX (opset 23 Attention).

The exported graphs are static-shape step graphs for a fixed output geometry,
model precision (FP16 or FP32), and DiT block type (prefix T=6 or body T=2).
Host-side state is explicit: routed KV caches, recycled latents, LQ conv state,
and FlashDecoder caches.  The original model modules/weights are reused; only
the Triton attention/local-norm dispatch is replaced with exportable PyTorch
reference math (validated against the original kernels separately).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch import nn
from safetensors.torch import load_file

from recavsr_infer.models.transformer_wan import WanTransformer3DModel
from recavsr_infer.runtime.constants import (
    BODY_LATENT_FRAMES,
    INFERENCE_TIMESTEP,
    PREFIX_LATENT_FRAMES,
    ROPE_WINDOW_LATENTS,
    SPATIAL_TOKEN_STRIDE,
    VAE_SPATIAL_STRIDE,
)
from recavsr_infer.runtime.rope import RollingRoPE, apply_temporal, rotary_table
from recavsr_infer.weights import make_model

from common import CASES, env_info, nvidia_smi_info, sha256_file, write_json

DIT_ACTIONS = {
    "none": 0,
    "recent_1": 1,
    "recent_2": 2,
    "recent_4": 4,
    "anchor": 2,
    "recent_2_anchor": 4,
    "recent_4_anchor": 6,
}


def _rms_norm_fp32(
    x: torch.Tensor, weight: torch.Tensor, eps: float, dim: int
) -> torch.Tensor:
    # RMSNormalization op (stash_type=FP32 handles accumulation internally, so
    # no full-size FP32 cast tensors are materialized in the graph).
    return F.rms_norm(x, (dim,), weight.to(dtype=x.dtype), eps)


def _channel_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, channels: int
) -> torch.Tensor:
    # Move channels last and use RMSNormalization (opset 23); avoids ReduceMean
    # with dynamic axes that TensorRT cannot import and FP32 feature-map casts.
    xp = x.permute(0, 2, 3, 4, 1)
    out = F.rms_norm(
        xp, (channels,), weight.reshape(-1).to(dtype=x.dtype), eps
    )
    return out.permute(0, 4, 1, 2, 3)


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    even, odd = x[..., 0::2].float(), x[..., 1::2].float()
    c, s = cos[..., 0::2], sin[..., 0::2]
    return (
        torch.stack((even * c - odd * s, even * s + odd * c), dim=-1)
        .flatten(-2)
        .to(x.dtype)
    )


def _apply_rope_3d(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """FP16-friendly equivalent of _RotaryEmbedding3D.apply; cos/sin [tokens, D]."""
    even, odd = x[..., 0::2], x[..., 1::2]
    c = cos.view(1, 1, cos.shape[0], cos.shape[1])
    s = sin.view(1, 1, sin.shape[0], sin.shape[1])
    out_even = even * c[..., 0::2] - odd * s[..., 0::2]
    out_odd = even * s[..., 1::2] + odd * c[..., 1::2]
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2).to(x.dtype)


def dit_spatial_mask(
    height: int, width: int, window_h: int, window_w: int, device
) -> torch.Tensor:
    y = torch.arange(height, device=device)
    x = torch.arange(width, device=device)
    qy, qx = torch.meshgrid(y, x, indexing="ij")
    qy, qx = qy.reshape(-1), qx.reshape(-1)
    ky, kx = qy, qx
    wh, ww = min(height, window_h), min(width, window_w)
    top = (qy - wh // 2).clamp(min=0, max=height - wh)
    left = (qx - ww // 2).clamp(min=0, max=width - ww)
    return (
        (ky[None, :] >= top[:, None])
        & (ky[None, :] < top[:, None] + wh)
        & (kx[None, :] >= left[:, None])
        & (kx[None, :] < left[:, None] + ww)
    )


def flash_spatial_mask(
    height: int, width: int, window_h: int, window_w: int, device
) -> torch.Tensor:
    y = torch.arange(height, device=device)
    x = torch.arange(width, device=device)
    qy, qx = torch.meshgrid(y, x, indexing="ij")
    qy, qx = qy.reshape(-1), qx.reshape(-1)
    ky, kx = qy, qx
    return (
        (ky[None, :] >= qy[:, None] - window_h // 2)
        & (ky[None, :] < qy[:, None] + window_h // 2)
        & (kx[None, :] >= qx[:, None] - window_w // 2)
        & (kx[None, :] < qx[:, None] + window_w // 2)
    )


def _layer_norm(module, x, dim):
    if isinstance(module, nn.Identity):
        return x
    weight = getattr(module, "weight", None)
    bias = getattr(module, "bias", None)
    if weight is not None:
        weight = weight.to(dtype=x.dtype)
    if bias is not None:
        bias = bias.to(dtype=x.dtype)
    return F.layer_norm(x, (dim,), weight, bias, module.eps)


class ExportWanBlock(nn.Module):
    def __init__(
        self,
        core,
        height: int,
        width: int,
        t_frames: int,
        cap: int,
        heads: int,
        head_dim: int,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.block = core.block
        self.height, self.width = height, width
        self.span = height * width
        self.t_frames = t_frames
        self.cap = cap
        self.heads = heads
        self.head_dim = head_dim
        self.attn_dtype = torch.float16 if dtype == torch.float32 else dtype
        parts = [p.squeeze(2).to(dtype) for p in core.modulation.chunk(6, dim=2)]
        for name, part in zip(
            (
                "mod_shift",
                "mod_scale",
                "mod_gate",
                "mod_cshift",
                "mod_cscale",
                "mod_cgate",
            ),
            parts,
        ):
            self.register_buffer(name, part.detach().clone())
        self.register_buffer("cross_k", core.cross_k.detach().clone())
        self.register_buffer("cross_v", core.cross_v.detach().clone())
        self.register_buffer(
            "spatial_cos_pair",
            core.spatial_cos[..., 0::2].detach().to(dtype).contiguous().clone(),
        )
        self.register_buffer(
            "spatial_sin_pair",
            core.spatial_sin[..., 0::2].detach().to(dtype).contiguous().clone(),
        )
        pairs = core.temporal_cos.shape[1]
        total_pairs = head_dim // 2
        pad = total_pairs - pairs
        one = torch.ones(
            core.temporal_cos.shape[0],
            pad,
            device=core.temporal_cos.device,
            dtype=core.temporal_cos.dtype,
        )
        zero = torch.zeros(
            core.temporal_sin.shape[0],
            pad,
            device=core.temporal_sin.device,
            dtype=core.temporal_sin.dtype,
        )
        self.register_buffer(
            "temporal_cos_full",
            torch.cat((core.temporal_cos.detach(), one), dim=1).to(dtype).clone(),
        )
        self.register_buffer(
            "temporal_sin_full",
            torch.cat((core.temporal_sin.detach(), zero), dim=1).to(dtype).clone(),
        )

    def _spatial_rotary(self, x):
        xr = x.reshape(1, self.t_frames, self.span, self.heads, self.head_dim // 2, 2)
        even, odd = xr[..., 0], xr[..., 1]
        c = self.spatial_cos_pair.view(1, 1, self.span, 1, self.head_dim // 2)
        s = self.spatial_sin_pair.view(1, 1, self.span, 1, self.head_dim // 2)
        out = torch.stack((even * c - odd * s, even * s + odd * c), dim=-1)
        return out.reshape(
            1, self.t_frames * self.span, self.heads, self.head_dim
        ).to(x.dtype)

    def _temporal_rotary(self, x, positions, planes):
        xr = x.reshape(1, planes, self.span, self.heads, self.head_dim // 2, 2)
        even, odd = xr[..., 0], xr[..., 1]
        c = self.temporal_cos_full[positions].reshape(
            1, planes, 1, 1, self.head_dim // 2
        )
        s = self.temporal_sin_full[positions].reshape(
            1, planes, 1, 1, self.head_dim // 2
        )
        out = torch.stack((even * c - odd * s, even * s + odd * c), dim=-1)
        return out.reshape(
            1, planes * self.span, self.heads, self.head_dim
        ).to(x.dtype)

    def _cross_attention(self, q2):
        """Chunked cross-attention; avoids TRT's inaccurate fused cross-attn."""
        ad = self.attn_dtype
        scale = 1.0 / math.sqrt(self.head_dim)
        k_h = self.cross_k.to(ad).transpose(1, 2)  # [1, H, K, D]
        v_h = self.cross_v.to(ad).transpose(1, 2)
        k_t = k_h.transpose(-1, -2)
        qr = (q2.to(ad) * scale).reshape(
            1, self.t_frames, self.span, self.heads, self.head_dim
        )
        parts = []
        for t in range(self.t_frames):
            qt = qr[:, t].transpose(1, 2)  # [1, H, span, D]
            scores = torch.matmul(qt, k_t)  # [1, H, span, K]
            probs = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
            parts.append(torch.matmul(probs, v_h).transpose(1, 2))
        return torch.cat(parts, dim=1).to(q2.dtype)  # [1, Q, H, D]

    def forward(
        self,
        hidden,
        past_key,
        past_value,
        past_positions,
        query_positions,
        mask,
    ):
        b = self.block
        shift, scale, gate = self.mod_shift, self.mod_scale, self.mod_gate
        cshift, cscale, cgate = self.mod_cshift, self.mod_cscale, self.mod_cgate
        dim = self.heads * self.head_dim
        norm = _layer_norm(b.norm1, hidden, dim) * (1 + scale) + shift
        a = b.attn1
        if getattr(a, "fused_projections", False):
            q, k, v = a.to_qkv(norm).chunk(3, -1)
        else:
            q, k, v = a.to_q(norm), a.to_k(norm), a.to_v(norm)
        q = self._spatial_rotary(
            _rms_norm_fp32(
                q, a.norm_q.weight, a.norm_q.eps, dim=self.heads * self.head_dim
            ).reshape(1, self.t_frames * self.span, self.heads, self.head_dim)
        )
        k = self._spatial_rotary(
            _rms_norm_fp32(
                k, a.norm_k.weight, a.norm_k.eps, dim=self.heads * self.head_dim
            ).reshape(1, self.t_frames * self.span, self.heads, self.head_dim)
        )
        v = v.reshape(1, self.t_frames * self.span, self.heads, self.head_dim)
        q_rot = self._temporal_rotary(q, query_positions, self.t_frames)
        ck_rot = self._temporal_rotary(k, query_positions, self.t_frames)
        if past_key is not None:
            pk_rot = self._temporal_rotary(past_key, past_positions, self.cap)
            k_all = torch.cat((pk_rot, ck_rot), dim=1)
            v_all = torch.cat((past_value, v), dim=1)
        else:
            k_all, v_all = ck_rot, v
        ad = self.attn_dtype
        out = F.scaled_dot_product_attention(
            q_rot.transpose(1, 2).to(ad),
            k_all.transpose(1, 2).to(ad),
            v_all.transpose(1, 2).to(ad),
            attn_mask=mask.to(ad),
            dropout_p=0.0,
        ).to(q_rot.dtype).transpose(1, 2)
        out = a.to_out[0](
            out.reshape(1, self.t_frames * self.span, dim).to(q.dtype)
        )
        hidden = hidden + out * gate

        a = b.attn2
        norm = _layer_norm(b.norm2, hidden, dim)
        q2 = _rms_norm_fp32(
            a.to_q(norm),
            a.norm_q.weight,
            a.norm_q.eps,
            dim=self.heads * self.head_dim,
        ).reshape(1, self.t_frames * self.span, self.heads, self.head_dim)
        out = self._cross_attention(q2)
        hidden = hidden + a.to_out[0](
            out.reshape(1, self.t_frames * self.span, dim).to(q2.dtype)
        )
        norm = _layer_norm(b.norm3, hidden, dim) * (1 + cscale) + cshift
        hidden = hidden + b.ffn(norm) * cgate
        return hidden, k, v


class ExportDiTStep(nn.Module):
    def __init__(
        self,
        model: WanTransformer3DModel,
        session,
        *,
        prefix: bool,
        dtype: torch.dtype,
        window=(22, 40),
    ):
        super().__init__()
        self.config = model.config
        self.prefix = prefix
        self.t_frames = PREFIX_LATENT_FRAMES if prefix else BODY_LATENT_FRAMES
        self.dtype = dtype
        self.window = tuple(window)
        self.height = session.height
        self.width = session.width
        self.span = (self.height // SPATIAL_TOKEN_STRIDE) * (
            self.width // SPATIAL_TOKEN_STRIDE
        )
        self.latent_h = self.height // VAE_SPATIAL_STRIDE
        self.latent_w = self.width // VAE_SPATIAL_STRIDE
        self.token_h = self.height // SPATIAL_TOKEN_STRIDE
        self.token_w = self.width // SPATIAL_TOKEN_STRIDE
        self.heads = self.config.num_attention_heads
        self.head_dim = self.config.attention_head_dim
        self.actions = tuple(model._static_kv_router.layer_actions)
        self.capacities = tuple(DIT_ACTIONS[a] for a in self.actions)
        self.cap_actions = tuple(
            sorted({a for a, c in zip(self.actions, self.capacities) if c > 0})
        )
        self.inner_dim = self.heads * self.head_dim
        self.lq_c1_frames = 24 if prefix else 10
        self.lq_c1_out_frames = 11 if prefix else 4
        self.patch_embedding = model.patch_embedding
        self.sr_proj = model.sr_proj
        self.lq_proj = model.lq_proj
        self.proj_out = model.proj_out
        self.norm_out = model.norm_out

        spatial_mask_bool = dit_spatial_mask(
            self.token_h,
            self.token_w,
            window[0],
            window[1],
            next(model.parameters()).device,
        )
        spatial_bias = torch.where(
            spatial_mask_bool,
            torch.tensor(0.0, dtype=dtype, device=spatial_mask_bool.device),
            torch.tensor(-10000.0, dtype=dtype, device=spatial_mask_bool.device),
        )
        self.register_buffer("spatial_bias", spatial_bias)
        blocks = []
        for i, (block, core, cap) in enumerate(
            zip(model.blocks, session.cores, self.capacities)
        ):
            blocks.append(
                ExportWanBlock(
                    core,
                    self.token_h,
                    self.token_w,
                    self.t_frames,
                    cap,
                    self.heads,
                    self.head_dim,
                    self.dtype,
                )
            )
            del block
        self.blocks = nn.ModuleList(blocks)

        # Conditioning buffers from TransformerSession (identical arithmetic).
        cond = session.conditioning
        out_mod = (model.scale_shift_table.unsqueeze(0) + cond.temb.unsqueeze(2)).chunk(
            2, dim=2
        )
        self.register_buffer(
            "out_shift",
            out_mod[0].squeeze(2).detach().to(self.dtype).clone(),
        )
        self.register_buffer(
            "out_scale",
            out_mod[1].squeeze(2).detach().to(self.dtype).clone(),
        )

    def _make_mask(self, pvalid: torch.Tensor | None, cap: int):
        """Materialize one attention mask: [1, 1, T*span, (cap+T)*span]."""
        t = self.t_frames
        if pvalid is None:
            return self.spatial_bias.repeat(t, t).unsqueeze(0).unsqueeze(0)
        valid = torch.cat(
            (
                pvalid,
                torch.ones(t, dtype=torch.bool, device=pvalid.device),
            ),
            dim=0,
        )
        valid_bias = torch.where(
            valid,
            self.spatial_bias.new_zeros(()),
            self.spatial_bias.new_full((), -10000.0),
        )
        parts = [self.spatial_bias + valid_bias[p] for p in range(cap + t)]
        row = torch.cat(parts, dim=1)  # [span, (cap+T)*span]
        return row.repeat(t, 1).unsqueeze(0).unsqueeze(0)

    def _lq_tokens(self, lq_c1_in: torch.Tensor, conv2_prev2: torch.Tensor):
        lp = self.lq_proj
        # pixel_unshuffle 16 with channel order (c, ph, pw); static shapes.
        x = lq_c1_in.reshape(
            1,
            3,
            self.lq_c1_frames,
            self.latent_h,
            16,
            self.latent_w,
            16,
        )
        x = x.permute(0, 1, 4, 6, 2, 3, 5).reshape(
            1,
            3 * 256,
            self.lq_c1_frames,
            self.latent_h,
            self.latent_w,
        )
        c1 = F.conv3d(
            x, lp.conv1.weight, lp.conv1.bias, stride=(2, 1, 1), padding=(0, 1, 1)
        )
        c1 = F.silu(
            _channel_rms_norm(
                c1, lp.norm1.weight, lp.norm1.eps, lp.conv1.out_channels
            )
        )
        if self.prefix:
            first = c1[:, :, :1].expand(-1, -1, 3, -1, -1)
            c2_in = torch.cat((first, c1), dim=2)
        else:
            c2_in = torch.cat((conv2_prev2, c1), dim=2)
        c2 = F.conv3d(
            c2_in, lp.conv2.weight, lp.conv2.bias, stride=(2, 2, 2), padding=(0, 1, 1)
        )
        c2 = F.silu(
            _channel_rms_norm(
                c2, lp.norm2.weight, lp.norm2.eps, lp.conv2.out_channels
            )
        )
        c2_next = c1[:, :, -2:].contiguous()
        tokens = c2.permute(0, 2, 3, 4, 1).reshape(
            1, self.t_frames * self.span, self.inner_dim
        )
        tokens = F.linear(tokens, lp.out_proj.weight, lp.out_proj.bias)
        return tokens, c2_next

    def forward(self, inputs: list[torch.Tensor]):
        idx = 0
        lq_c1_in = inputs[idx]
        idx += 1
        conv2_prev2 = inputs[idx]
        idx += 1
        noise = inputs[idx]
        idx += 1
        recycle = inputs[idx]
        idx += 1
        query_positions = inputs[idx]
        idx += 1
        meta = {}
        for action in self.cap_actions:
            cap = DIT_ACTIONS[action]
            meta[action] = (
                inputs[idx],
                inputs[idx + 1],
                inputs[idx + 2],
            )
            idx += 3
        past = {}
        for layer, cap in enumerate(self.capacities):
            if cap > 0:
                past[layer] = (inputs[idx], inputs[idx + 1])
                idx += 2
        if idx != len(inputs):
            raise ValueError(f"DiT input count mismatch: used {idx}, got {len(inputs)}")

        lq_tokens, c2_next = self._lq_tokens(lq_c1_in, conv2_prev2)
        noise_d = noise.to(self.dtype)
        hidden = (
            self.patch_embedding(noise_d)
            .reshape(1, self.inner_dim, self.t_frames * self.span)
            .transpose(1, 2)
            + lq_tokens
        )
        hidden = hidden + self.sr_proj(
            self.patch_embedding(recycle.to(self.dtype))
            .reshape(1, self.inner_dim, self.t_frames * self.span)
            .transpose(1, 2)
        )
        new_caches = {}
        for layer, (core, action, cap) in enumerate(
            zip(self.blocks, self.actions, self.capacities)
        ):
            if cap > 0:
                pvalid, ppos, src = meta[action]
                pk, pv = past[layer]
                hidden, k, v = core(
                    hidden,
                    pk,
                    pv,
                    ppos,
                    query_positions,
                    self._make_mask(pvalid, cap),
                )
                # update physical KV slots
                k_planes = k.reshape(1, self.t_frames, self.span, self.heads, self.head_dim)
                v_planes = v.reshape(1, self.t_frames, self.span, self.heads, self.head_dim)
                sel = src.clamp(min=0)
                gathered_k = torch.index_select(k_planes, 1, sel)
                gathered_v = torch.index_select(v_planes, 1, sel)
                old_k = pk.reshape(1, cap, self.span, self.heads, self.head_dim)
                old_v = pv.reshape(1, cap, self.span, self.heads, self.head_dim)
                use_new = (src >= 0).view(1, cap, 1, 1, 1)
                # Force cache updates after the block (which reads pk/pv) so an
                # in-place aliased output buffer cannot overwrite live history.
                zdep = hidden[0, 0, 0].to(hidden.dtype) * 0.0
                new_k = torch.where(use_new, gathered_k, old_k).reshape(
                    1, cap * self.span, self.heads, self.head_dim
                ) + zdep
                new_v = torch.where(use_new, gathered_v, old_v).reshape(
                    1, cap * self.span, self.heads, self.head_dim
                ) + zdep
                new_caches[layer] = (new_k, new_v)
                # Keep cache updates ordered with the hidden stream so ORT does
                # not defer them all to the end (which pins every layer's k/v).
                dep = new_k[0, 0, 0, 0].to(hidden.dtype) * 0.0
                dep = dep + new_v[0, 0, 0, 0].to(hidden.dtype) * 0.0
                hidden = hidden + dep
            else:
                hidden, k, v = core(
                    hidden,
                    None,
                    None,
                    None,
                    query_positions,
                    self._make_mask(None, 0),
                )
        hidden = _layer_norm(self.norm_out, hidden, self.inner_dim)
        hidden = hidden * (1 + self.out_scale) + self.out_shift
        hidden = self.proj_out(hidden)
        pt, ph, pw = self.config.patch_size
        prediction = hidden.reshape(
            1,
            self.t_frames,
            self.token_h,
            self.token_w,
            pt,
            ph,
            pw,
            self.config.out_channels,
        )
        prediction = prediction.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(
            1,
            self.config.out_channels,
            self.t_frames * pt,
            self.token_h * ph,
            self.token_w * pw,
        )
        result = noise - prediction.float()

        outputs = [result, c2_next]
        for layer, cap in enumerate(self.capacities):
            if cap > 0:
                nk, nv = new_caches[layer]
                outputs.extend([nk, nv])
        return tuple(outputs)


class ExportFlashDecoderStep(nn.Module):
    def __init__(self, model, *, dtype: torch.dtype):
        super().__init__()
        self.dtype = dtype
        self.attn_dtype = torch.float16 if dtype == torch.float32 else dtype
        self.depth = model.depth
        self.refinement_depth = model.refinement_depth
        self.dim = model.dim
        self.num_heads = model.num_heads
        self.num_kv_groups = model.num_kv_groups
        self.head_dim = self.dim // self.num_heads
        self.spatial_window = tuple(model.spatial_window_size)
        self.temporal_factor = model.temporal_factor
        self.spatial_factor = model.spatial_factor
        self.out_channels = model.out_channels
        self.window_size = model.window_size

        self.latent_projection = model.latent_projection
        self.temporal_projection = model.temporal_projection
        self.spatial_projection = model.spatial_projection
        self.lr_stem = model.lr_stem
        self.lr_early_projection = model.lr_early_projection
        self.lr_late_projection = model.lr_late_projection
        self.backbone = model.backbone
        self.temporal_refinement = model.temporal_refinement

        rope = model.backbone.rope
        self.register_buffer(
            "temporal_inv_freq",
            rope.temporal_inv_freq.detach().float().clone(),
        )
        self.register_buffer(
            "height_inv_freq", rope.height_inv_freq.detach().float().clone()
        )
        self.register_buffer(
            "width_inv_freq", rope.width_inv_freq.detach().float().clone()
        )

    def _bind_geometry(self, height: int, width: int):
        self.latent_h, self.latent_w = height, width
        self.span = height * width
        self.out_h, self.out_w = height * self.spatial_factor, width * self.spatial_factor
        sm = flash_spatial_mask(
            height,
            width,
            self.spatial_window[0],
            self.spatial_window[1],
            next(self.parameters()).device,
        )
        spatial_bias = torch.where(
            sm,
            torch.tensor(0.0, dtype=self.dtype, device=sm.device),
            torch.tensor(-10000.0, dtype=self.dtype, device=sm.device),
        )
        self.register_buffer("spatial_bias", spatial_bias)
        hpos = torch.arange(height, device=sm.device).repeat_interleave(width)
        wpos = torch.arange(width, device=sm.device).repeat(height)
        cos_parts, sin_parts = [], []
        for pos, inv in (
            (hpos, self.height_inv_freq),
            (wpos, self.width_inv_freq),
        ):
            ang = pos.float().unsqueeze(-1) * inv.unsqueeze(0)
            cos_parts.append(torch.cos(ang).repeat_interleave(2, dim=-1))
            sin_parts.append(torch.sin(ang).repeat_interleave(2, dim=-1))
        self.register_buffer("spatial_cos", torch.cat(cos_parts, dim=-1))
        self.register_buffer("spatial_sin", torch.cat(sin_parts, dim=-1))

    def _tables(self, t_positions: torch.Tensor):
        # t_positions: float32 [frames]
        nf = t_positions.shape[0]
        ang = t_positions.view(-1).float().unsqueeze(-1) * self.temporal_inv_freq.unsqueeze(0)
        cos_t = torch.cos(ang).repeat_interleave(2, dim=-1)
        sin_t = torch.sin(ang).repeat_interleave(2, dim=-1)
        cos = torch.cat(
            (
                cos_t.view(nf, 1, -1).expand(nf, self.span, -1),
                self.spatial_cos.unsqueeze(0).expand(nf, -1, -1),
            ),
            dim=-1,
        ).reshape(nf * self.span, -1)
        sin = torch.cat(
            (
                sin_t.view(nf, 1, -1).expand(nf, self.span, -1),
                self.spatial_sin.unsqueeze(0).expand(nf, -1, -1),
            ),
            dim=-1,
        ).reshape(nf * self.span, -1)
        return cos.to(self.dtype), sin.to(self.dtype)

    def _attention(
        self,
        attn,
        hidden: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        key_cos: torch.Tensor,
        key_sin: torch.Tensor,
        query_cos: torch.Tensor,
        query_sin: torch.Tensor,
        current_frames: int,
        nf: int,
        mask: torch.Tensor,
    ):
        b = hidden.shape[0]
        tokens = hidden.shape[1]
        q = attn.query(hidden).view(
            b, tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)
        k = attn.key(hidden).view(
            b, tokens, self.num_kv_groups, self.head_dim
        ).transpose(1, 2)
        k = _rms_norm_fp32(
            k, attn.key_norm.weight, attn.key_norm.eps, dim=self.head_dim
        )
        v = attn.value(hidden).view(
            b, tokens, self.num_kv_groups, self.head_dim
        ).transpose(1, 2)
        v = _rms_norm_fp32(
            v, attn.value_norm.weight, attn.value_norm.eps, dim=self.head_dim
        )
        raw_k, raw_v = k, v

        ad = self.attn_dtype
        k_all = torch.cat((cache_k, k), dim=2)
        v_all = torch.cat((cache_v, v), dim=2)
        q_rot = _apply_rope_3d(q, query_cos, query_sin)
        k_rot = _apply_rope_3d(k_all, key_cos, key_sin)
        q_att, k_att, v_att, mask_att = (
            q_rot.to(ad),
            k_rot.to(ad),
            v_all.to(ad),
            mask.to(ad),
        )

        if ad == torch.float32:
            # ORT CUDA EP's Memory Efficient Attention rejects FP32 GQA; expand
            # KV groups explicitly so FP32 attention stays pure FP32 without GQA.
            repeat = self.num_heads // self.num_kv_groups
            k_att_eff = k_att.repeat_interleave(repeat, dim=1)
            v_att_eff = v_att.repeat_interleave(repeat, dim=1)
            enable_gqa = False
        else:
            k_att_eff, v_att_eff = k_att, v_att
            enable_gqa = True
        if current_frames > 1:
            qf = current_frames
            q_in = (
                q_att.view(b, self.num_heads, qf, self.span, self.head_dim)
                .permute(0, 2, 1, 3, 4)
                .reshape(b * qf, self.num_heads, self.span, self.head_dim)
            )
            kv_heads = k_att_eff.shape[1]
            k_in = (
                k_att_eff.unsqueeze(1)
                .expand(b, qf, kv_heads, nf * self.span, self.head_dim)
                .reshape(b * qf, kv_heads, nf * self.span, self.head_dim)
            )
            v_in = (
                v_att_eff.unsqueeze(1)
                .expand(b, qf, kv_heads, nf * self.span, self.head_dim)
                .reshape(b * qf, kv_heads, nf * self.span, self.head_dim)
            )
            attended = F.scaled_dot_product_attention(
                q_in,
                k_in,
                v_in,
                attn_mask=mask_att,
                dropout_p=0.0,
                enable_gqa=enable_gqa,
            )
            attended = (
                attended.view(b, qf, self.num_heads, self.span, self.head_dim)
                .permute(0, 2, 1, 3, 4)
                .reshape(b, self.num_heads, tokens, self.head_dim)
            )
        else:
            attended = F.scaled_dot_product_attention(
                q_att,
                k_att_eff,
                v_att_eff,
                attn_mask=mask_att,
                dropout_p=0.0,
                enable_gqa=enable_gqa,
            )
        attended = attended.to(q_rot.dtype).transpose(1, 2).reshape(b, tokens, self.dim)
        return attn.output(attended), raw_k, raw_v

    def forward(self, inputs: list[torch.Tensor]):
        idx = 0
        latent_norm = inputs[idx]
        idx += 1
        lr_up4 = inputs[idx]
        idx += 1
        cache_valid = inputs[idx]
        idx += 1
        bb_key_tpos = inputs[idx]
        idx += 1
        bb_query_tpos = inputs[idx]
        idx += 1
        rf_key_tpos = inputs[idx]
        idx += 1
        rf_query_tpos = inputs[idx]
        idx += 1

        bb_cache = []
        for _ in range(self.depth):
            bb_cache.append((inputs[idx], inputs[idx + 1]))
            idx += 2
        rf_cache = []
        for _ in range(self.refinement_depth):
            rf_cache.append((inputs[idx], inputs[idx + 1]))
            idx += 2
        if idx != len(inputs):
            raise ValueError(
                f"FlashDecoder input count mismatch: used {idx}, got {len(inputs)}"
            )

        # LR encode (lr_up4 already has 4 frames; first step is repeated host-side)
        b = latent_norm.shape[0]
        pixels = lr_up4.transpose(1, 2).reshape(b * 4, 3, self.out_h, self.out_w)
        packed = F.pixel_unshuffle(pixels, 16).permute(0, 2, 3, 1)
        features = self.lr_stem(packed)
        features = features.reshape(b, 4, self.latent_h, self.latent_w, 48)
        grouped = (
            features.reshape(b, 1, 4, self.latent_h, self.latent_w, 48)
            .permute(0, 1, 3, 4, 2, 5)
            .reshape(b, self.span, 4 * 48)
        )
        early = self.lr_early_projection(grouped)
        late = self.lr_late_projection(features.reshape(b, 4 * self.span, 48))

        hidden = latent_norm.permute(0, 2, 3, 1)
        hidden = self.latent_projection(hidden).reshape(b, self.span, self.dim)
        hidden = hidden + early

        bb_key_cos, bb_key_sin = self._tables(bb_key_tpos)
        bb_query_cos, bb_query_sin = self._tables(bb_query_tpos)
        zero = self.spatial_bias.new_zeros(())
        neg = self.spatial_bias.new_full((), -10000.0)
        bb_valid = torch.cat(
            (cache_valid, torch.ones(1, dtype=torch.bool, device=hidden.device)),
            dim=0,
        )
        bb_valid_bias = torch.where(bb_valid, zero, neg)
        bb_mask = (
            self.spatial_bias.view(self.span, 1, self.span)
            + bb_valid_bias.view(1, 2, 1)
        ).reshape(1, 1, self.span, 2 * self.span)
        bb_out_cache = []
        for block, (ck, cv) in zip(self.backbone.blocks, bb_cache):
            norm = _rms_norm_fp32(
                hidden,
                block.attention_norm.weight,
                block.attention_norm.eps,
                dim=self.dim,
            )
            attn_out, nk, nv = self._attention(
                block.attention,
                norm,
                ck,
                cv,
                bb_key_cos,
                bb_key_sin,
                bb_query_cos,
                bb_query_sin,
                current_frames=1,
                nf=2,
                mask=bb_mask,
            )
            hidden = hidden + attn_out
            hidden = hidden + block.feed_forward(
                _rms_norm_fp32(
                    hidden,
                    block.feed_forward_norm.weight,
                    block.feed_forward_norm.eps,
                    dim=self.dim,
                )
            )
            bb_out_cache.append((nk, nv))

        hidden = self.temporal_projection(hidden)
        hidden = hidden.view(b, self.latent_h, self.latent_w, 4, self.dim)
        hidden = hidden.permute(0, 3, 1, 2, 4).reshape(b, 4 * self.span, self.dim)
        hidden = hidden + late

        rf_key_cos, rf_key_sin = self._tables(rf_key_tpos)
        rf_query_cos, rf_query_sin = self._tables(rf_query_tpos)
        rf_valid = torch.cat(
            (
                cache_valid.expand(4),
                torch.ones(4, dtype=torch.bool, device=hidden.device),
            ),
            dim=0,
        )
        rf_valid_bias = torch.where(rf_valid, zero, neg)
        rf_mask = (
            self.spatial_bias.view(self.span, 1, self.span)
            + rf_valid_bias.view(1, 8, 1)
        ).reshape(1, 1, self.span, 8 * self.span)
        rf_out_cache = []
        for block, (ck, cv) in zip(self.temporal_refinement.blocks, rf_cache):
            norm = _rms_norm_fp32(
                hidden,
                block.attention_norm.weight,
                block.attention_norm.eps,
                dim=self.dim,
            )
            attn_out, nk, nv = self._attention(
                block.attention,
                norm,
                ck,
                cv,
                rf_key_cos,
                rf_key_sin,
                rf_query_cos,
                rf_query_sin,
                current_frames=4,
                nf=8,
                mask=rf_mask,
            )
            hidden = hidden + attn_out
            hidden = hidden + block.feed_forward(
                _rms_norm_fp32(
                    hidden,
                    block.feed_forward_norm.weight,
                    block.feed_forward_norm.eps,
                    dim=self.dim,
                )
            )
            rf_out_cache.append((nk, nv))

        pixels = self.spatial_projection(hidden)
        pixels = pixels.view(b, 4, self.latent_h, self.latent_w, self.out_channels * 256)
        pixels = pixels.permute(0, 1, 4, 2, 3).reshape(
            b * 4, self.out_channels * 256, self.latent_h, self.latent_w
        )
        pixels = F.pixel_shuffle(pixels, self.spatial_factor)
        pixels = pixels.view(
            b, 4, self.out_channels, self.out_h, self.out_w
        ).permute(0, 2, 1, 3, 4)
        outputs = [pixels]
        for nk, nv in bb_out_cache:
            outputs.extend([nk, nv])
        for nk, nv in rf_out_cache:
            outputs.extend([nk, nv])
        return tuple(outputs)


# ---------------------------------------------------------------------------
# Input/output specs shared with the runtime benchmark scripts.
# ---------------------------------------------------------------------------

def _dtype_torch(name: str) -> torch.dtype:
    return {"float16": torch.float16, "float32": torch.float32}[name]


def dit_input_spec(model, height: int, width: int, prefix: bool, dtype_name: str):
    dtype = _dtype_torch(dtype_name)
    cfg = model.config
    token_h = height // SPATIAL_TOKEN_STRIDE
    token_w = width // SPATIAL_TOKEN_STRIDE
    span = token_h * token_w
    latent_h = height // VAE_SPATIAL_STRIDE
    latent_w = width // VAE_SPATIAL_STRIDE
    t = PREFIX_LATENT_FRAMES if prefix else BODY_LATENT_FRAMES
    actions = tuple(model._static_kv_router.layer_actions)
    caps = tuple(DIT_ACTIONS[a] for a in actions)
    cap_actions = tuple(sorted({a for a, c in zip(actions, caps) if c > 0}))
    lq_l = PREFIX_LATENT_FRAMES * 4 if prefix else BODY_LATENT_FRAMES * 4 + 2
    # prefix: 24 = 3 replicas + 21 frames; body: 10 = 2 history + 8 frames
    lq_l = 24 if prefix else 10
    hidden1 = model.lq_proj.conv2.in_channels
    inputs = [
        {"name": "lq_c1_in", "shape": [1, 3, lq_l, height, width], "dtype": dtype_name},
        {
            "name": "conv2_prev2",
            "shape": [1, hidden1, 2, latent_h, latent_w],
            "dtype": dtype_name,
        },
        {
            "name": "noise",
            "shape": [1, cfg.in_channels, t, latent_h, latent_w],
            "dtype": "float32",
        },
        {
            "name": "recycle",
            "shape": [1, cfg.in_channels, t, latent_h, latent_w],
            "dtype": dtype_name,
        },
        {"name": "query_positions", "shape": [t], "dtype": "int64"},
    ]
    for action in cap_actions:
        c = DIT_ACTIONS[action]
        inputs += [
            {"name": f"meta_{action}_valid", "shape": [c], "dtype": "bool"},
            {"name": f"meta_{action}_positions", "shape": [c], "dtype": "int64"},
            {"name": f"meta_{action}_src", "shape": [c], "dtype": "int64"},
        ]
    for layer, cap in enumerate(caps):
        if cap > 0:
            shape = [1, cap * span, cfg.num_attention_heads, cfg.attention_head_dim]
            inputs += [
                {"name": f"layer{layer:02d}_key", "shape": shape, "dtype": dtype_name},
                {"name": f"layer{layer:02d}_value", "shape": shape, "dtype": dtype_name},
            ]
    outputs = [
        {
            "name": "result",
            "shape": [1, cfg.in_channels, t, latent_h, latent_w],
            "dtype": "float32",
        },
        {
            "name": "conv2_prev2_next",
            "shape": [1, hidden1, 2, latent_h, latent_w],
            "dtype": dtype_name,
        },
    ]
    for layer, cap in enumerate(caps):
        if cap > 0:
            shape = [1, cap * span, cfg.num_attention_heads, cfg.attention_head_dim]
            outputs += [
                {
                    "name": f"layer{layer:02d}_key_out",
                    "shape": shape,
                    "dtype": dtype_name,
                },
                {
                    "name": f"layer{layer:02d}_value_out",
                    "shape": shape,
                    "dtype": dtype_name,
                },
            ]
    return inputs, outputs


def flash_input_spec(model, latent_h: int, latent_w: int, dtype_name: str):
    span = latent_h * latent_w
    out_h = latent_h * model.spatial_factor
    out_w = latent_w * model.spatial_factor
    head_dim = model.dim // model.num_heads
    inputs = [
        {
            "name": "latent_norm",
            "shape": [1, 48, latent_h, latent_w],
            "dtype": dtype_name,
        },
        {"name": "lr_up4", "shape": [1, 3, 4, out_h, out_w], "dtype": dtype_name},
        {"name": "cache_valid", "shape": [1], "dtype": "bool"},
        {"name": "bb_key_tpos", "shape": [2], "dtype": "float32"},
        {"name": "bb_query_tpos", "shape": [1], "dtype": "float32"},
        {"name": "rf_key_tpos", "shape": [8], "dtype": "float32"},
        {"name": "rf_query_tpos", "shape": [4], "dtype": "float32"},
    ]
    for i in range(model.depth):
        shape = [1, model.num_kv_groups, span, head_dim]
        inputs += [
            {"name": f"bb{i:02d}_key", "shape": shape, "dtype": dtype_name},
            {"name": f"bb{i:02d}_value", "shape": shape, "dtype": dtype_name},
        ]
    for i in range(model.refinement_depth):
        shape = [1, model.num_kv_groups, 4 * span, head_dim]
        inputs += [
            {"name": f"rf{i:02d}_key", "shape": shape, "dtype": dtype_name},
            {"name": f"rf{i:02d}_value", "shape": shape, "dtype": dtype_name},
        ]
    outputs = [
        {
            "name": "rgb",
            "shape": [1, model.out_channels, 4, out_h, out_w],
            "dtype": dtype_name,
        }
    ]
    for i in range(model.depth):
        shape = [1, model.num_kv_groups, span, head_dim]
        outputs += [
            {"name": f"bb{i:02d}_key_out", "shape": shape, "dtype": dtype_name},
            {"name": f"bb{i:02d}_value_out", "shape": shape, "dtype": dtype_name},
        ]
    for i in range(model.refinement_depth):
        shape = [1, model.num_kv_groups, 4 * span, head_dim]
        outputs += [
            {"name": f"rf{i:02d}_key_out", "shape": shape, "dtype": dtype_name},
            {"name": f"rf{i:02d}_value_out", "shape": shape, "dtype": dtype_name},
        ]
    return inputs, outputs


def _make_inputs(spec, device):
    torch_dtypes = {
        "float16": torch.float16,
        "float32": torch.float32,
        "bool": torch.bool,
        "int64": torch.int64,
    }
    tensors = []
    for item in spec:
        dt = torch_dtypes[item["dtype"]]
        if dt in (torch.float16, torch.float32):
            tensors.append(torch.zeros(item["shape"], dtype=dt, device=device))
        elif dt == torch.bool:
            tensors.append(torch.ones(item["shape"], dtype=dt, device=device))
        else:
            tensors.append(torch.zeros(item["shape"], dtype=dt, device=device))
    return tensors


def load_dit_typed(model_dir: Path, dtype: torch.dtype, device="cuda:0"):
    config = json.loads((model_dir / "model_config.json").read_text())
    model = make_model(config, meta=True)
    state = load_file(model_dir / "transformer.safetensors")
    for key in list(state.keys()):
        if state[key].is_floating_point():
            state[key] = state[key].to(dtype)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    gc.collect()
    model = model.to(device=device).eval().requires_grad_(False)
    return model


def load_flash_typed(model_dir: Path, dtype: torch.dtype, device="cuda:0"):
    from recavsr_infer.runtime.flashdecoder import load_flashdecoder

    vae_config = json.loads((model_dir / "vae_config.json").read_text())
    model = load_flashdecoder(
        vae_config, model_dir / "flashdecoder.safetensors", device=device
    )
    if dtype != torch.float32:
        for module in model.modules():
            if isinstance(module, nn.Linear):
                module.to(dtype=dtype)
            elif isinstance(module, nn.RMSNorm):
                # Keep master RMSNorm weights FP32 (autocast precision boundary).
                module.weight.data = module.weight.data.float()
            elif hasattr(module, "weight") and isinstance(module, nn.Parameter):
                module.weight.data = module.weight.data.to(dtype)
        for name, buf in model.named_buffers():
            if "inv_freq" in name:
                buf.data = buf.data.float()
    return model.eval().requires_grad_(False)


def export_dit_step(
    model_dir: Path,
    case: str,
    prefix: bool,
    dtype_name: str,
    out_path: Path,
    *,
    tiny_config: dict | None = None,
    window=(22, 40),
):
    from recavsr_infer.runtime.transformer import TransformerSession

    spec = CASES[case]
    height, width = spec["out_h"], spec["out_w"]
    dtype = _dtype_torch(dtype_name)
    device = torch.device("cuda:0")
    if tiny_config is None:
        model = load_dit_typed(model_dir, dtype, device=device)
        prompt = (
            load_file(model_dir / "prompt.safetensors")["positive"]
            .to(device=device, dtype=dtype)
        )
    else:
        config = dict(tiny_config)
        torch.manual_seed(0)
        model = make_model(config, meta=False).to(device=device, dtype=dtype)
        model.eval().requires_grad_(False)
        prompt = torch.randn(
            (1, 8, config["text_dim"]), device=device, dtype=dtype
        )
    session = TransformerSession(
        model,
        prompt,
        height,
        width,
        seed=42,
        window=tuple(window),
        compile_blocks=False,
    )
    wrapper = ExportDiTStep(
        model, session, prefix=prefix, dtype=dtype, window=tuple(window)
    ).eval()
    del session
    inputs_spec, outputs_spec = dit_input_spec(
        model, height, width, prefix, dtype_name
    )
    dummy = _make_inputs(inputs_spec, device)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(out_path),
            opset_version=23,
            dynamo=True,
            input_names=[x["name"] for x in inputs_spec],
            output_names=[x["name"] for x in outputs_spec],
            external_data=True,
            optimize=False,
            verbose=True,
        )
    export_s = time.perf_counter() - t0
    manifest = {
        "kind": "dit_step",
        "case": case,
        "prefix": prefix,
        "dtype": dtype_name,
        "height": height,
        "width": width,
        "token_grid": [height // 32, width // 32],
        "latent_grid": [height // 16, width // 16],
        "t_latent": 6 if prefix else 2,
        "window": list(window),
        "actions": list(model._static_kv_router.layer_actions),
        "inputs": inputs_spec,
        "outputs": outputs_spec,
        "onnx_path": str(out_path),
        "export_s": export_s,
    }
    write_json(out_path.with_suffix(out_path.suffix + ".manifest.json"), manifest)
    print(
        f"[export diT] wrote {out_path} ({out_path.stat().st_size} B) in {export_s:.1f}s"
    )
    return manifest


def export_flash_step(
    model_dir: Path,
    case: str,
    dtype_name: str,
    out_path: Path,
):
    spec = CASES[case]
    height, width = spec["out_h"], spec["out_w"]
    latent_h, latent_w = height // 16, width // 16
    dtype = _dtype_torch(dtype_name)
    device = torch.device("cuda:0")
    model = load_flash_typed(model_dir, dtype, device=device)
    wrapper = ExportFlashDecoderStep(model, dtype=dtype).eval()
    wrapper._bind_geometry(latent_h, latent_w)
    inputs_spec, outputs_spec = flash_input_spec(model, latent_h, latent_w, dtype_name)
    dummy = _make_inputs(inputs_spec, device)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(out_path),
            opset_version=23,
            dynamo=True,
            input_names=[x["name"] for x in inputs_spec],
            output_names=[x["name"] for x in outputs_spec],
            external_data=True,
            optimize=False,
            verbose=True,
        )
    export_s = time.perf_counter() - t0
    manifest = {
        "kind": "flashdecoder_step",
        "case": case,
        "dtype": dtype_name,
        "height": height,
        "width": width,
        "latent_grid": [latent_h, latent_w],
        "inputs": inputs_spec,
        "outputs": outputs_spec,
        "onnx_path": str(out_path),
        "export_s": export_s,
    }
    write_json(out_path.with_suffix(out_path.suffix + ".manifest.json"), manifest)
    print(
        f"[export flash] wrote {out_path} ({out_path.stat().st_size} B) in {export_s:.1f}s"
    )
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["dit", "flash"], required=True)
    parser.add_argument("--case", choices=sorted(CASES), default="B1")
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--prefix", action="store_true")
    parser.add_argument("--body", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tiny-config", type=Path, default=None)
    args = parser.parse_args()
    if args.kind == "dit":
        if args.prefix == args.body:
            raise SystemExit("Pass exactly one of --prefix / --body for dit export.")
        tiny = json.loads(args.tiny_config.read_text()) if args.tiny_config else None
        export_dit_step(
            args.model_dir,
            args.case,
            args.prefix,
            args.dtype,
            args.out,
            tiny_config=tiny,
        )
    else:
        export_flash_step(args.model_dir, args.case, args.dtype, args.out)


if __name__ == "__main__":
    main()
