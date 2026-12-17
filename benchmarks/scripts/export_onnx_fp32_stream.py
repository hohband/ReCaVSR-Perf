"""Export FP32 weight-streaming ONNX step graphs for ORT CUDA EP baseline.

The DiT weights (~17.4 GiB FP32) cannot fit in a 16 GB GPU as initializers.
Here every DiT block / front / back weight is an explicit FP32 graph input; the
host streams one layer's weights per call into a reusable device buffer.  All
math stays FP32 (including attention), unlike the TensorRT FP32 engine path
which casts attention to FP16 because TRT 11 has no FP32 Attention kernel.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import torch
import torch.nn.functional as F
from torch import nn

from export_onnx import (
    ExportFlashDecoderStep,
    _channel_rms_norm,
    _make_inputs,
    _rms_norm_fp32,
    dit_spatial_mask,
    flash_input_spec,
    load_flash_typed,
)
from recavsr_infer.runtime.constants import (
    BODY_LATENT_FRAMES,
    PREFIX_LATENT_FRAMES,
    SPATIAL_TOKEN_STRIDE,
    VAE_SPATIAL_STRIDE,
)
from recavsr_infer.runtime.rope import RollingRoPE

from baseline_state import action_capacity
from common import CASES, write_json

DTYPES = {"float32": torch.float32, "int64": torch.int64, "bool": torch.bool}

MOD_NAMES = (
    "mod_shift",
    "mod_scale",
    "mod_gate",
    "mod_cshift",
    "mod_cscale",
    "mod_cgate",
)


def _cfg(model_dir: Path) -> dict:
    return json.loads((model_dir / "model_config.json").read_text())


def layer_weight_specs(cfg: dict) -> list[tuple[str, list[int]]]:
    dim = int(cfg["num_attention_heads"]) * int(cfg["attention_head_dim"])
    ffn = int(cfg["ffn_dim"])
    return [
        ("norm2_w", [dim]),
        ("norm2_b", [dim]),
        ("a1_norm_q_w", [dim]),
        ("a1_norm_k_w", [dim]),
        ("a1_q_w", [dim, dim]),
        ("a1_q_b", [dim]),
        ("a1_k_w", [dim, dim]),
        ("a1_k_b", [dim]),
        ("a1_v_w", [dim, dim]),
        ("a1_v_b", [dim]),
        ("a1_out_w", [dim, dim]),
        ("a1_out_b", [dim]),
        ("a2_norm_q_w", [dim]),
        ("a2_q_w", [dim, dim]),
        ("a2_q_b", [dim]),
        ("a2_out_w", [dim, dim]),
        ("a2_out_b", [dim]),
        ("ffn_w1", [ffn, dim]),
        ("ffn_b1", [ffn]),
        ("ffn_w2", [dim, ffn]),
        ("ffn_b2", [dim]),
    ]


def front_weight_specs(cfg: dict) -> list[tuple[str, list[int]]]:
    dim = int(cfg["num_attention_heads"]) * int(cfg["attention_head_dim"])
    patch = tuple(int(v) for v in cfg["patch_size"])
    in_ch = int(cfg["in_channels"])
    patch_elems = in_ch * math.prod(patch)
    h1 = int(cfg["lq_proj_hidden_dim1"])
    h2 = int(cfg["lq_proj_hidden_dim2"])
    return [
        ("lq_conv1_w", [h1, 3 * 256, 4, 3, 3]),
        ("lq_conv1_b", [h1]),
        ("lq_norm1_w", [h1]),
        ("lq_conv2_w", [h2, h1, 4, 3, 3]),
        ("lq_conv2_b", [h2]),
        ("lq_norm2_w", [h2]),
        ("lq_out_w", [dim, dim]),
        ("lq_out_b", [dim]),
        ("patch_w", [dim, patch_elems]),
        ("patch_b", [dim]),
        ("sr_w", [dim, dim]),
        ("sr_b", [dim]),
    ]


def back_weight_specs(cfg: dict) -> list[tuple[str, list[int]]]:
    dim = int(cfg["num_attention_heads"]) * int(cfg["attention_head_dim"])
    out_dim = int(cfg["out_channels"]) * math.prod(int(v) for v in cfg["patch_size"])
    return [
        ("out_shift", [1, 1, dim]),
        ("out_scale", [1, 1, dim]),
        ("proj_out_w", [out_dim, dim]),
        ("proj_out_b", [out_dim]),
    ]


def _spec(name: str, shape: list[int], dtype: str) -> dict:
    return {"name": name, "shape": list(shape), "dtype": dtype}


def front_specs(cfg: dict, case: str, prefix: bool, dtype: str = "float32"):
    spec = CASES[case]
    height, width = int(spec["out_h"]), int(spec["out_w"])
    t_frames = PREFIX_LATENT_FRAMES if prefix else BODY_LATENT_FRAMES
    latent_h, latent_w = height // VAE_SPATIAL_STRIDE, width // VAE_SPATIAL_STRIDE
    lq_l = 24 if prefix else 10
    dim = int(cfg["num_attention_heads"]) * int(cfg["attention_head_dim"])
    span = (height // SPATIAL_TOKEN_STRIDE) * (width // SPATIAL_TOKEN_STRIDE)
    inputs = [
        _spec("lq_c1_in", [1, 3, lq_l, height, width], dtype),
        _spec("conv2_prev2", [1, int(cfg["lq_proj_hidden_dim1"]), 2, latent_h, latent_w], dtype),
        _spec("noise", [1, int(cfg["in_channels"]), t_frames, latent_h, latent_w], dtype),
        _spec("recycle", [1, int(cfg["in_channels"]), t_frames, latent_h, latent_w], dtype),
    ]
    inputs += [_spec(n, s, dtype) for n, s in front_weight_specs(cfg)]
    outputs = [
        _spec("hidden", [1, t_frames * span, dim], dtype),
        _spec("conv2_next", [1, int(cfg["lq_proj_hidden_dim1"]), 2, latent_h, latent_w], dtype),
    ]
    return inputs, outputs


def layer_specs(cfg: dict, case: str, t_frames: int, cap: int, dtype: str = "float32"):
    spec = CASES[case]
    height, width = int(spec["out_h"]), int(spec["out_w"])
    token_h, token_w = height // SPATIAL_TOKEN_STRIDE, width // SPATIAL_TOKEN_STRIDE
    span = token_h * token_w
    heads = int(cfg["num_attention_heads"])
    head_dim = int(cfg["attention_head_dim"])
    dim = heads * head_dim
    inputs = [
        _spec("hidden", [1, t_frames * span, dim], dtype),
        _spec("query_positions", [t_frames], "int64"),
    ]
    inputs += [_spec(name, [1, 1, dim], dtype) for name in MOD_NAMES]
    inputs += [
        _spec("cross_k", [1, 512, heads, head_dim], dtype),
        _spec("cross_v", [1, 512, heads, head_dim], dtype),
    ]
    if cap > 0:
        inputs += [
            _spec("past_key", [1, cap * span, heads, head_dim], dtype),
            _spec("past_value", [1, cap * span, heads, head_dim], dtype),
            _spec("pvalid", [cap], "bool"),
            _spec("past_positions", [cap], "int64"),
            _spec("src", [cap], "int64"),
        ]
    inputs += [_spec(n, s, dtype) for n, s in layer_weight_specs(cfg)]
    outputs = [_spec("hidden_out", [1, t_frames * span, dim], dtype)]
    if cap > 0:
        outputs += [
            _spec("key_out", [1, cap * span, heads, head_dim], dtype),
            _spec("value_out", [1, cap * span, heads, head_dim], dtype),
        ]
    return inputs, outputs


def back_specs(cfg: dict, case: str, t_frames: int, dtype: str = "float32"):
    spec = CASES[case]
    height, width = int(spec["out_h"]), int(spec["out_w"])
    latent_h, latent_w = height // VAE_SPATIAL_STRIDE, width // VAE_SPATIAL_STRIDE
    token_h, token_w = height // SPATIAL_TOKEN_STRIDE, width // SPATIAL_TOKEN_STRIDE
    span = token_h * token_w
    dim = int(cfg["num_attention_heads"]) * int(cfg["attention_head_dim"])
    inputs = [
        _spec("hidden", [1, t_frames * span, dim], dtype),
        _spec("noise", [1, int(cfg["out_channels"]), t_frames, latent_h, latent_w], dtype),
    ]
    inputs += [_spec(n, s, dtype) for n, s in back_weight_specs(cfg)]
    outputs = [
        _spec(
            "result",
            [1, int(cfg["out_channels"]), t_frames, latent_h, latent_w],
            dtype,
        )
    ]
    return inputs, outputs


class FrontGraph(nn.Module):
    def __init__(self, cfg: dict, case: str, prefix: bool):
        super().__init__()
        self.cfg = cfg
        self.prefix = prefix
        spec = CASES[case]
        self.height, self.width = int(spec["out_h"]), int(spec["out_w"])
        self.t_frames = PREFIX_LATENT_FRAMES if prefix else BODY_LATENT_FRAMES
        self.latent_h = self.height // VAE_SPATIAL_STRIDE
        self.latent_w = self.width // VAE_SPATIAL_STRIDE
        self.token_h = self.height // SPATIAL_TOKEN_STRIDE
        self.token_w = self.width // SPATIAL_TOKEN_STRIDE
        self.span = self.token_h * self.token_w
        self.dim = int(cfg["num_attention_heads"]) * int(cfg["attention_head_dim"])
        self.eps = float(cfg["eps"])
        self.patch = tuple(int(v) for v in cfg["patch_size"])
        self.front_weights = front_weight_specs(cfg)

    def forward(self, inputs: list[torch.Tensor]):
        i = 0
        lq_c1_in = inputs[i]; i += 1
        conv2_prev2 = inputs[i]; i += 1
        noise = inputs[i]; i += 1
        recycle = inputs[i]; i += 1
        w = {}
        for name, _ in self.front_weights:
            w[name] = inputs[i]; i += 1
        if i != len(inputs):
            raise ValueError(f"front input mismatch {i} != {len(inputs)}")
        b = int(lq_c1_in.shape[0])
        lq_frames = int(lq_c1_in.shape[2])
        x = lq_c1_in.reshape(
            b, 3, lq_frames, self.latent_h, 16, self.latent_w, 16
        )
        x = x.permute(0, 1, 4, 6, 2, 3, 5).reshape(
            b, 3 * 256, lq_frames, self.latent_h, self.latent_w
        )
        c1 = F.conv3d(
            x, w["lq_conv1_w"], w["lq_conv1_b"], stride=(2, 1, 1), padding=(0, 1, 1)
        )
        c1 = F.silu(_channel_rms_norm(c1, w["lq_norm1_w"], self.eps, 2048))
        if self.prefix:
            first = c1[:, :, :1].expand(-1, -1, 3, -1, -1)
            c2_in = torch.cat((first, c1), dim=2)
        else:
            c2_in = torch.cat((conv2_prev2, c1), dim=2)
        c2 = F.conv3d(
            c2_in,
            w["lq_conv2_w"],
            w["lq_conv2_b"],
            stride=(2, 2, 2),
            padding=(0, 1, 1),
        )
        c2 = F.silu(_channel_rms_norm(c2, w["lq_norm2_w"], self.eps, 3072))
        c2_next = c1[:, :, -2:].contiguous()
        tokens = c2.permute(0, 2, 3, 4, 1).reshape(
            b, self.t_frames * self.span, self.dim
        )
        tokens = F.linear(tokens, w["lq_out_w"], w["lq_out_b"])
        patch_w = w["patch_w"].reshape(self.dim, self.cfg["in_channels"], *self.patch)
        patch_b = w["patch_b"]
        hidden = F.conv3d(
            noise, patch_w, patch_b, stride=(1, self.patch[1], self.patch[2])
        )
        hidden = hidden.reshape(b, self.dim, self.t_frames * self.span).transpose(1, 2)
        hidden = hidden + tokens
        rec = F.conv3d(
            recycle, patch_w, patch_b, stride=(1, self.patch[1], self.patch[2])
        )
        rec = rec.reshape(b, self.dim, self.t_frames * self.span).transpose(1, 2)
        hidden = hidden + F.linear(rec, w["sr_w"], w["sr_b"])
        return (hidden, c2_next)


class LayerGraph(nn.Module):
    def __init__(self, cfg: dict, case: str, t_frames: int, cap: int):
        super().__init__()
        self.cfg = cfg
        self.t_frames = t_frames
        self.cap = cap
        self.heads = int(cfg["num_attention_heads"])
        self.head_dim = int(cfg["attention_head_dim"])
        self.dim = self.heads * self.head_dim
        self.ffn_dim = int(cfg["ffn_dim"])
        self.eps = float(cfg["eps"])
        spec = CASES[case]
        self.height, self.width = int(spec["out_h"]), int(spec["out_w"])
        self.token_h = self.height // SPATIAL_TOKEN_STRIDE
        self.token_w = self.width // SPATIAL_TOKEN_STRIDE
        self.span = self.token_h * self.token_w
        rope = RollingRoPE(
            self.head_dim, self.token_h, self.token_w, device=torch.device("cpu")
        )
        self.register_buffer(
            "spatial_cos_pair",
            rope.spatial_cos[..., 0::2].float().contiguous().clone(),
        )
        self.register_buffer(
            "spatial_sin_pair",
            rope.spatial_sin[..., 0::2].float().contiguous().clone(),
        )
        pairs = rope.temporal_cos.shape[1]
        total_pairs = self.head_dim // 2
        pad = total_pairs - pairs
        one = torch.ones(rope.temporal_cos.shape[0], pad)
        zero = torch.zeros(rope.temporal_sin.shape[0], pad)
        self.register_buffer(
            "temporal_cos_full",
            torch.cat((rope.temporal_cos, one), dim=1).float().clone(),
        )
        self.register_buffer(
            "temporal_sin_full",
            torch.cat((rope.temporal_sin, zero), dim=1).float().clone(),
        )
        sm = dit_spatial_mask(self.token_h, self.token_w, 22, 40, torch.device("cpu"))
        spatial_bias = torch.where(
            sm,
            torch.tensor(0.0, dtype=torch.float32),
            torch.tensor(-10000.0, dtype=torch.float32),
        )
        self.register_buffer("spatial_bias", spatial_bias)
        self.layer_weights = layer_weight_specs(cfg)

    def _spatial_rotary(self, x: torch.Tensor) -> torch.Tensor:
        xr = x.reshape(
            1, self.t_frames, self.span, self.heads, self.head_dim // 2, 2
        )
        even, odd = xr[..., 0], xr[..., 1]
        c = self.spatial_cos_pair.view(1, 1, self.span, 1, self.head_dim // 2)
        s = self.spatial_sin_pair.view(1, 1, self.span, 1, self.head_dim // 2)
        out = torch.stack((even * c - odd * s, even * s + odd * c), dim=-1)
        return out.reshape(
            1, self.t_frames * self.span, self.heads, self.head_dim
        ).to(x.dtype)

    def _temporal_rotary(
        self, x: torch.Tensor, positions: torch.Tensor, planes: int
    ) -> torch.Tensor:
        xr = x.reshape(
            1, planes, self.span, self.heads, self.head_dim // 2, 2
        )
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

    def _make_mask(self, pvalid: torch.Tensor | None) -> torch.Tensor:
        t, cap, span = self.t_frames, self.cap, self.span
        if cap == 0:
            return self.spatial_bias.repeat(t, t).unsqueeze(0).unsqueeze(0)
        valid = torch.cat(
            (pvalid, torch.ones(t, dtype=torch.bool, device=pvalid.device)), dim=0
        )
        valid_bias = torch.where(
            valid,
            torch.zeros((), dtype=torch.float32, device=valid.device),
            torch.full((), -10000.0, dtype=torch.float32, device=valid.device),
        )
        parts = [self.spatial_bias + valid_bias[p] for p in range(cap + t)]
        row = torch.cat(parts, dim=1)
        return row.repeat(t, 1).unsqueeze(0).unsqueeze(1)

    def _cross_attention(
        self, q2: torch.Tensor, cross_k: torch.Tensor, cross_v: torch.Tensor
    ) -> torch.Tensor:
        scale = 1.0 / math.sqrt(self.head_dim)
        k_h = cross_k.transpose(1, 2)  # [1, H, K, D]
        v_h = cross_v.transpose(1, 2)
        k_t = k_h.transpose(-1, -2)
        qr = (q2 * scale).reshape(
            1, self.t_frames, self.span, self.heads, self.head_dim
        )
        parts = []
        for t in range(self.t_frames):
            qt = qr[:, t].transpose(1, 2)  # [1, H, span, D]
            scores = torch.matmul(qt, k_t)
            probs = torch.softmax(scores.float(), dim=-1)
            parts.append(torch.matmul(probs, v_h).transpose(1, 2))
        return torch.cat(parts, dim=1)

    def forward(self, inputs: list[torch.Tensor]):
        i = 0
        hidden = inputs[i]; i += 1
        query_positions = inputs[i]; i += 1
        mod_shift = inputs[i]; i += 1
        mod_scale = inputs[i]; i += 1
        mod_gate = inputs[i]; i += 1
        mod_cshift = inputs[i]; i += 1
        mod_cscale = inputs[i]; i += 1
        mod_cgate = inputs[i]; i += 1
        cross_k = inputs[i]; i += 1
        cross_v = inputs[i]; i += 1
        past_key = past_value = pvalid = past_positions = src = None
        if self.cap > 0:
            past_key = inputs[i]; i += 1
            past_value = inputs[i]; i += 1
            pvalid = inputs[i]; i += 1
            past_positions = inputs[i]; i += 1
            src = inputs[i]; i += 1
        w = {}
        for name, _ in self.layer_weights:
            w[name] = inputs[i]; i += 1
        if i != len(inputs):
            raise ValueError(f"layer input mismatch {i} != {len(inputs)}")

        shift, scale, gate = mod_shift, mod_scale, mod_gate
        cshift, cscale, cgate = mod_cshift, mod_cscale, mod_cgate
        t = self.t_frames
        span = self.span
        tokens = t * span
        dim = self.dim
        norm = F.layer_norm(hidden, (dim,), None, None, self.eps) * (
            1 + scale
        ) + shift
        q = F.linear(norm, w["a1_q_w"], w["a1_q_b"])
        k = F.linear(norm, w["a1_k_w"], w["a1_k_b"])
        v = F.linear(norm, w["a1_v_w"], w["a1_v_b"])
        q = self._spatial_rotary(
            _rms_norm_fp32(q, w["a1_norm_q_w"], self.eps, dim).reshape(
                1, tokens, self.heads, self.head_dim
            )
        )
        k = self._spatial_rotary(
            _rms_norm_fp32(k, w["a1_norm_k_w"], self.eps, dim).reshape(
                1, tokens, self.heads, self.head_dim
            )
        )
        v = v.reshape(1, tokens, self.heads, self.head_dim)
        q_rot = self._temporal_rotary(q, query_positions, t)
        ck_rot = self._temporal_rotary(k, query_positions, t)
        if self.cap > 0:
            pk_rot = self._temporal_rotary(past_key, past_positions, self.cap)
            k_all = torch.cat((pk_rot, ck_rot), dim=1)
            v_all = torch.cat((past_value, v), dim=1)
        else:
            k_all, v_all = ck_rot, v
        mask = self._make_mask(pvalid)
        out = F.scaled_dot_product_attention(
            q_rot.transpose(1, 2),
            k_all.transpose(1, 2),
            v_all.transpose(1, 2),
            attn_mask=mask,
            dropout_p=0.0,
        ).transpose(1, 2)
        out = F.linear(
            out.reshape(1, tokens, dim).to(q.dtype), w["a1_out_w"], w["a1_out_b"]
        )
        hidden = hidden + out * gate

        norm = F.layer_norm(hidden, (dim,), w["norm2_w"], w["norm2_b"], self.eps)
        q2 = _rms_norm_fp32(
            F.linear(norm, w["a2_q_w"], w["a2_q_b"]),
            w["a2_norm_q_w"],
            self.eps,
            dim,
        ).reshape(1, tokens, self.heads, self.head_dim)
        out = self._cross_attention(q2, cross_k, cross_v)
        out = F.linear(
            out.reshape(1, tokens, dim).to(q2.dtype),
            w["a2_out_w"],
            w["a2_out_b"],
        )
        hidden = hidden + out

        norm = F.layer_norm(hidden, (dim,), None, None, self.eps) * (
            1 + cscale
        ) + cshift
        ff = F.linear(norm, w["ffn_w1"], w["ffn_b1"])
        ff = F.gelu(ff, approximate="tanh")
        ff = F.linear(ff, w["ffn_w2"], w["ffn_b2"])
        hidden = hidden + ff * cgate

        if self.cap == 0:
            return (hidden,)
        k_planes = k.reshape(1, t, span, self.heads, self.head_dim)
        v_planes = v.reshape(1, t, span, self.heads, self.head_dim)
        sel = src.clamp(min=0)
        gathered_k = torch.index_select(k_planes, 1, sel)
        gathered_v = torch.index_select(v_planes, 1, sel)
        old_k = past_key.reshape(1, self.cap, span, self.heads, self.head_dim)
        old_v = past_value.reshape(1, self.cap, span, self.heads, self.head_dim)
        use_new = (src >= 0).view(1, self.cap, 1, 1, 1)
        new_k = torch.where(use_new, gathered_k, old_k).reshape(
            1, self.cap * span, self.heads, self.head_dim
        )
        new_v = torch.where(use_new, gathered_v, old_v).reshape(
            1, self.cap * span, self.heads, self.head_dim
        )
        return (hidden, new_k, new_v)


class BackGraph(nn.Module):
    def __init__(self, cfg: dict, case: str, t_frames: int):
        super().__init__()
        self.cfg = cfg
        self.t_frames = t_frames
        self.eps = float(cfg["eps"])
        self.heads = int(cfg["num_attention_heads"])
        self.head_dim = int(cfg["attention_head_dim"])
        self.dim = self.heads * self.head_dim
        spec = CASES[case]
        self.height, self.width = int(spec["out_h"]), int(spec["out_w"])
        self.latent_h = self.height // VAE_SPATIAL_STRIDE
        self.latent_w = self.width // VAE_SPATIAL_STRIDE
        self.token_h = self.height // SPATIAL_TOKEN_STRIDE
        self.token_w = self.width // SPATIAL_TOKEN_STRIDE
        self.patch = tuple(int(v) for v in cfg["patch_size"])
        self.out_channels = int(cfg["out_channels"])
        self.back_weights = back_weight_specs(cfg)

    def forward(self, inputs: list[torch.Tensor]):
        i = 0
        hidden = inputs[i]; i += 1
        noise = inputs[i]; i += 1
        w = {}
        for name, _ in self.back_weights:
            w[name] = inputs[i]; i += 1
        if i != len(inputs):
            raise ValueError(f"back input mismatch {i} != {len(inputs)}")
        hidden = F.layer_norm(hidden, (self.dim,), None, None, self.eps)
        hidden = hidden * (1 + w["out_scale"]) + w["out_shift"]
        hidden = F.linear(hidden, w["proj_out_w"], w["proj_out_b"])
        pt, ph, pw = self.patch
        prediction = hidden.reshape(
            1,
            self.t_frames,
            self.token_h,
            self.token_w,
            pt,
            ph,
            pw,
            self.out_channels,
        )
        prediction = prediction.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(
            1,
            self.out_channels,
            self.t_frames * pt,
            self.token_h * ph,
            self.token_w * pw,
        )
        result = noise - prediction.float()
        return (result,)


def _export_graph(wrapper, inputs_spec, outputs_spec, out_path: Path, device):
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
            external_data=False,
            optimize=False,
            verbose=False,
        )
    dt = time.perf_counter() - t0
    manifest = {
        "kind": wrapper.__class__.__name__,
        "case": CASE,
        "dtype": "float32",
        "inputs": inputs_spec,
        "outputs": outputs_spec,
        "onnx_path": str(out_path),
        "export_s": dt,
    }
    write_json(out_path.with_suffix(out_path.suffix + ".manifest.json"), manifest)
    print(f"[export-fp32] {out_path.name} {out_path.stat().st_size} B in {dt:.1f}s", flush=True)
    return manifest


CASE = "B1"


def main():
    global CASE
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="B1")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--only-decoder", action="store_true")
    parser.add_argument("--only-layers", action="store_true")
    args = parser.parse_args()
    CASE = args.case
    out_dir = args.out_dir or (ROOT / "benchmarks" / "export" / "fp32_stream" / args.case)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _cfg(args.model_dir)
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for export")
    # Export front/back for prefix and body, layer graphs for all used (T, cap),
    # and an FP32-attention FlashDecoder.
    for prefix in () if (args.only_decoder or args.only_layers) else (True, False):
        tag = "prefix" if prefix else "body"
        ins, outs = front_specs(cfg, CASE, prefix)
        wrapper = FrontGraph(cfg, CASE, prefix).to(device).eval()
        _export_graph(wrapper, ins, outs, out_dir / f"front_{tag}_fp32.onnx", device)
        del wrapper
        gc.collect(); torch.cuda.empty_cache()
        t_frames = PREFIX_LATENT_FRAMES if prefix else BODY_LATENT_FRAMES
        ins, outs = back_specs(cfg, CASE, t_frames)
        wrapper = BackGraph(cfg, CASE, t_frames).to(device).eval()
        _export_graph(wrapper, ins, outs, out_dir / f"back_{tag}_fp32.onnx", device)
        del wrapper
        gc.collect(); torch.cuda.empty_cache()

    router = cfg["static_kv_router"]
    caps = sorted({action_capacity(a) for a in router["layer_actions"]})
    t_list = () if args.only_decoder else (PREFIX_LATENT_FRAMES, BODY_LATENT_FRAMES)
    for t_frames in t_list:
        for cap in caps:
            ins, outs = layer_specs(cfg, CASE, t_frames, cap)
            wrapper = LayerGraph(cfg, CASE, t_frames, cap).to(device).eval()
            name = f"layer_t{t_frames}_cap{cap}_fp32.onnx"
            _export_graph(wrapper, ins, outs, out_dir / name, device)
            del wrapper
            gc.collect(); torch.cuda.empty_cache()
    if args.only_layers:
        return

    # FlashDecoder with true FP32 attention (no FP16 cast).
    height, width = int(CASES[CASE]["out_h"]), int(CASES[CASE]["out_w"])
    latent_h, latent_w = height // VAE_SPATIAL_STRIDE, width // VAE_SPATIAL_STRIDE
    model = load_flash_typed(args.model_dir, torch.float32, device=device)
    wrapper = ExportFlashDecoderStep(model, dtype=torch.float32).eval()
    wrapper.attn_dtype = torch.float32
    wrapper._bind_geometry(latent_h, latent_w)
    ins, outs = flash_input_spec(model, latent_h, latent_w, "float32")
    path = out_dir / "flashdecoder_fp32.onnx"
    dummy = _make_inputs(ins, device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(path),
            opset_version=23,
            dynamo=True,
            input_names=[x["name"] for x in ins],
            output_names=[x["name"] for x in outs],
            external_data=True,
            optimize=False,
            verbose=False,
        )
    dt = time.perf_counter() - t0
    manifest = {
        "kind": "flashdecoder_step_fp32",
        "case": CASE,
        "dtype": "float32",
        "height": height,
        "width": width,
        "latent_grid": [latent_h, latent_w],
        "inputs": ins,
        "outputs": outs,
        "onnx_path": str(path),
        "export_s": dt,
    }
    write_json(path.with_suffix(path.suffix + ".manifest.json"), manifest)
    print(f"[export-fp32] {path.name} {path.stat().st_size} B in {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
