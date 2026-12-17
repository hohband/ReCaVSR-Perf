"""ONNX Runtime CUDA EP FP32 baseline with host-streamed DiT layer weights.

DiT FP32 weights are ~17.4 GiB (>16 GB GPU), so ORT cannot keep them as
initializers.  This runs the full B1 model loop on ORT CUDA EP FP32 by passing
each block's FP32 weights as graph inputs and copying one layer at a time into
a reusable device buffer.  Attention math is FP32 (no FP16 cast).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import torch
import torch.nn.functional as F
import onnxruntime as ort
from safetensors import safe_open
from safetensors.torch import load_file

from export_onnx_fp32_stream import (
    MOD_NAMES,
    back_weight_specs,
    front_weight_specs,
    layer_weight_specs,
)
from baseline_state import action_capacity, make_planners, rope_positions
from common import (
    CASES,
    GPUMemorySampler,
    array_sha256,
    compare_videos,
    env_info,
    git_info,
    load_png_sequence,
    nvidia_smi_info,
    save_png_sequence,
    sha256_file,
    write_json,
)
from recavsr_infer.models.transformer_wan import WanTimeTextImageEmbedding
from recavsr_infer.runtime.constants import (
    BODY_LATENT_FRAMES,
    INFERENCE_TIMESTEP,
    PREFIX_LATENT_FRAMES,
    SPATIAL_TOKEN_STRIDE,
    VAE_SPATIAL_STRIDE,
)
from recavsr_infer.video import (
    block_schedule,
    prepare_block,
    read_video,
    scaled_size,
)

TORCH_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bool": torch.bool,
    "int64": torch.int64,
}
NP_DTYPES = {
    "float32": np.float32,
    "float16": np.float16,
    "bool": np.bool_,
    "int64": np.int64,
}

# checkpoint keys mapped to the explicit weight-input names
LAYER_KEY_MAP = {
    "norm2_w": "norm2.weight",
    "norm2_b": "norm2.bias",
    "a1_norm_q_w": "attn1.norm_q.weight",
    "a1_norm_k_w": "attn1.norm_k.weight",
    "a1_q_w": "attn1.to_q.weight",
    "a1_q_b": "attn1.to_q.bias",
    "a1_k_w": "attn1.to_k.weight",
    "a1_k_b": "attn1.to_k.bias",
    "a1_v_w": "attn1.to_v.weight",
    "a1_v_b": "attn1.to_v.bias",
    "a1_out_w": "attn1.to_out.0.weight",
    "a1_out_b": "attn1.to_out.0.bias",
    "a2_norm_q_w": "attn2.norm_q.weight",
    "a2_q_w": "attn2.to_q.weight",
    "a2_q_b": "attn2.to_q.bias",
    "a2_out_w": "attn2.to_out.0.weight",
    "a2_out_b": "attn2.to_out.0.bias",
    "ffn_w1": "ffn.net.0.proj.weight",
    "ffn_b1": "ffn.net.0.proj.bias",
    "ffn_w2": "ffn.net.2.weight",
    "ffn_b2": "ffn.net.2.bias",
}
FRONT_KEY_MAP = {
    "lq_conv1_w": "lq_proj.conv1.weight",
    "lq_conv1_b": "lq_proj.conv1.bias",
    "lq_norm1_w": "lq_proj.norm1.weight",
    "lq_conv2_w": "lq_proj.conv2.weight",
    "lq_conv2_b": "lq_proj.conv2.bias",
    "lq_norm2_w": "lq_proj.norm2.weight",
    "lq_out_w": "lq_proj.out_proj.weight",
    "lq_out_b": "lq_proj.out_proj.bias",
    "patch_w": "patch_embedding.weight",
    "patch_b": "patch_embedding.bias",
    "sr_w": "sr_proj.weight",
    "sr_b": "sr_proj.bias",
}
BACK_KEY_MAP = {
    "proj_out_w": "proj_out.weight",
    "proj_out_b": "proj_out.bias",
}


def flat_layout(specs: list[tuple[str, list[int]]]):
    offsets = {}
    cur = 0
    for name, shape in specs:
        numel = math.prod(shape)
        offsets[name] = (cur, numel, shape)
        cur += numel
    return offsets, cur


def make_session(path: Path, use_tf32: str) -> tuple[ort.InferenceSession, float]:
    so = ort.SessionOptions()
    so.log_severity_level = 2
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_mem_pattern = False
    so.enable_mem_reuse = False
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    provider_options = {
        "arena_extend_strategy": "kSameAsRequested",
        "cudnn_conv_algo_search": "HEURISTIC",
        "do_copy_in_default_stream": "1",
        "enable_cuda_graph": "0",
        "use_tf32": use_tf32,
    }
    providers = [("CUDAExecutionProvider", provider_options), "CPUExecutionProvider"]
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(path), so, providers=providers)
    load_s = time.perf_counter() - t0
    return sess, load_s


def bind_manifest(
    sess: ort.InferenceSession,
    manifest: dict,
    buffers: dict[str, torch.Tensor],
    pointer_overrides: dict[str, int] | None = None,
):
    io = sess.io_binding()
    pointer_overrides = pointer_overrides or {}
    for item in manifest["inputs"]:
        name = item["name"]
        if name in pointer_overrides:
            ptr = pointer_overrides[name]
        else:
            ptr = buffers[name].data_ptr()
        io.bind_input(
            name,
            device_type="cuda",
            device_id=0,
            element_type=NP_DTYPES[item["dtype"]],
            shape=list(item["shape"]),
            buffer_ptr=ptr,
        )
    for item in manifest["outputs"]:
        name = item["name"]
        io.bind_output(
            name,
            device_type="cuda",
            device_id=0,
            element_type=NP_DTYPES[item["dtype"]],
            shape=list(item["shape"]),
            buffer_ptr=buffers[name].data_ptr(),
        )
    return io


class FP32StreamingRunner:
    def __init__(self, args):
        self.args = args
        self.case = args.case
        self.spec = CASES[args.case]
        self.export_dir = args.export_dir
        self.model_dir = args.model_dir
        self.device = torch.device("cuda:0")
        self.cfg = json.loads((self.model_dir / "model_config.json").read_text())
        self.heads = int(self.cfg["num_attention_heads"])
        self.head_dim = int(self.cfg["attention_head_dim"])
        self.dim = self.heads * self.head_dim
        self.ffn = int(self.cfg["ffn_dim"])
        self.eps = float(self.cfg["eps"])
        self.actions = list(self.cfg["static_kv_router"]["layer_actions"])
        self.caps = [action_capacity(a) for a in self.actions]
        self.router_cfg = self.cfg["static_kv_router"]
        self.height, self.width = int(self.spec["out_h"]), int(self.spec["out_w"])
        self.token_h = self.height // SPATIAL_TOKEN_STRIDE
        self.token_w = self.width // SPATIAL_TOKEN_STRIDE
        self.span = self.token_h * self.token_w
        self.latent_h = self.height // VAE_SPATIAL_STRIDE
        self.latent_w = self.width // VAE_SPATIAL_STRIDE
        self.frames, self.rate = read_video(self.spec["input"], limit=self.spec["frames"])
        if (self.frames.shape[1], self.frames.shape[2]) == (144, 176):
            pass

        t0 = time.perf_counter()
        self.noise = []
        for i in range(6):
            path = ROOT / "benchmarks" / "reference" / self.case / "noise" / f"noise_{i:02d}.npy"
            self.noise.append(np.load(path).astype(np.float32, copy=False))
        self.noise_load_s = time.perf_counter() - t0
        self.max_blocks = getattr(args, "max_blocks", None)

    def load_weights(self):
        """Load FP32 weights into host flat tensors and compute conditioning."""
        t0 = time.perf_counter()
        layer_specs = layer_weight_specs(self.cfg)
        self.layer_offsets, self.layer_numel = flat_layout(layer_specs)
        self.front_specs = front_weight_specs(self.cfg)
        self.front_offsets, self.front_numel = flat_layout(self.front_specs)
        self.back_specs = back_weight_specs(self.cfg)
        self.back_offsets, self.back_numel = flat_layout(self.back_specs)

        self.host_layer_flat = []
        with safe_open(self.model_dir / "transformer.safetensors", framework="pt", device="cpu") as sf:
            for layer in range(len(self.actions)):
                flat = torch.empty(self.layer_numel, dtype=torch.float32)
                for name, (off, numel, shape) in self.layer_offsets.items():
                    key = f"blocks.{layer}.{LAYER_KEY_MAP[name]}"
                    t = sf.get_tensor(key).to(torch.float32).reshape(shape)
                    flat[off : off + numel].copy_(t.reshape(-1))
                    del t
                self.host_layer_flat.append(flat)
                if layer % 5 == 0 or layer == len(self.actions) - 1:
                    print(
                        f"[fp32] loaded layer {layer + 1}/{len(self.actions)} "
                        f"({(layer + 1) * self.layer_numel * 4 / 2**30:.1f} GiB host)",
                        flush=True,
                    )
        self.host_front_flat = torch.empty(self.front_numel, dtype=torch.float32)
        with safe_open(self.model_dir / "transformer.safetensors", framework="pt", device="cpu") as sf:
            for name, (off, numel, shape) in self.front_offsets.items():
                t = sf.get_tensor(FRONT_KEY_MAP[name]).to(torch.float32).reshape(shape)
                self.host_front_flat[off : off + numel].copy_(t.reshape(-1))
                del t
            self.host_back_flat = torch.empty(self.back_numel, dtype=torch.float32)
            for name, (off, numel, shape) in self.back_offsets.items():
                key = BACK_KEY_MAP.get(name)
                if key is not None:
                    t = sf.get_tensor(key).to(torch.float32).reshape(shape)
                    self.host_back_flat[off : off + numel].copy_(t.reshape(-1))
                    del t

        self.weight_load_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        # Conditioning (FP32) on GPU, matching load_dit_typed(fp32) semantics.
        with safe_open(self.model_dir / "transformer.safetensors", framework="pt", device="cpu") as sf:
            sd = {
                k[len("condition_embedder.") :]: sf.get_tensor(k).to(torch.float32)
                for k in sf.keys()
                if k.startswith("condition_embedder.")
            }
        cond = WanTimeTextImageEmbedding(
            dim=self.dim,
            time_freq_dim=int(self.cfg["freq_dim"]),
            time_proj_dim=self.dim * 6,
            text_embed_dim=int(self.cfg["text_dim"]),
        )
        cond.load_state_dict(sd, strict=True)
        cond = cond.to(self.device, dtype=torch.float32).eval()
        prompt = load_file(self.model_dir / "prompt.safetensors")["positive"].to(
            self.device, dtype=torch.float32
        )
        ts = torch.tensor([INFERENCE_TIMESTEP], device=self.device, dtype=torch.float32)
        with torch.inference_mode():
            temb, tp, enc = cond(ts.flatten(), prompt, timestep_seq_len=1)
            tp = tp.unflatten(2, (6, -1))
            with safe_open(
                self.model_dir / "transformer.safetensors", framework="pt", device="cpu"
            ) as sf:
                out_table = sf.get_tensor("scale_shift_table").to(self.device, torch.float32)
            out_mod = (out_table.unsqueeze(0) + temb.unsqueeze(2)).chunk(2, dim=2)
            self.out_shift = out_mod[0].squeeze(2).contiguous().cpu()
            self.out_scale = out_mod[1].squeeze(2).contiguous().cpu()
            for name, value in (
                ("out_shift", self.out_shift),
                ("out_scale", self.out_scale),
            ):
                off, numel, _ = self.back_offsets[name]
                self.host_back_flat[off : off + numel].copy_(value.reshape(-1))
            self.mods = []
            self.cross_ks = []
            self.cross_vs = []
            for layer in range(len(self.actions)):
                with safe_open(
                    self.model_dir / "transformer.safetensors", framework="pt", device="cpu"
                ) as sf:
                    sst = sf.get_tensor(f"blocks.{layer}.scale_shift_table").to(
                        self.device, torch.float32
                    )
                    mod = (sst.unsqueeze(0) + tp.float()).contiguous().cpu()
                    mod = [
                        mod[:, :, i, :].contiguous() for i in range(len(MOD_NAMES))
                    ]
                    wk = sf.get_tensor(f"blocks.{layer}.attn2.to_k.weight").to(
                        self.device, torch.float32
                    )
                    bk = sf.get_tensor(f"blocks.{layer}.attn2.to_k.bias").to(
                        self.device, torch.float32
                    )
                    wv = sf.get_tensor(f"blocks.{layer}.attn2.to_v.weight").to(
                        self.device, torch.float32
                    )
                    bv = sf.get_tensor(f"blocks.{layer}.attn2.to_v.bias").to(
                        self.device, torch.float32
                    )
                    nk = sf.get_tensor(f"blocks.{layer}.attn2.norm_k.weight").to(
                        self.device, torch.float32
                    )
                    k = F.rms_norm(F.linear(enc, wk, bk), (self.dim,), nk, self.eps)
                    v = F.linear(enc, wv, bv)
                    self.mods.append(mod)
                    self.cross_ks.append(
                        k.unflatten(2, (self.heads, self.head_dim)).cpu()
                    )
                    self.cross_vs.append(
                        v.unflatten(2, (self.heads, self.head_dim)).cpu()
                    )
        del cond, prompt, enc, temb, tp
        self.cond_s = time.perf_counter() - t0
        print(
            f"[fp32] weights host load {self.weight_load_s:.1f}s, "
            f"conditioning {self.cond_s:.1f}s, layer_flat={self.layer_numel * 4 / 2**30:.2f} GiB",
            flush=True,
        )

    def setup_sessions(self):
        t0 = time.perf_counter()
        self.sessions = {}
        self.loads = {}
        # One max-capacity (6) layer graph per T; smaller-cap layers pad the
        # unused KV slots with pvalid=false/src=-1 so only 2 layer sessions
        # hold CUDA arenas instead of 10.
        self.max_cap = max(self.caps)
        caps = [self.max_cap]
        for t_frames in (PREFIX_LATENT_FRAMES, BODY_LATENT_FRAMES):
            for cap in caps:
                name = f"layer_t{t_frames}_cap{cap}_fp32.onnx"
                path = self.export_dir / name
                manifest = json.loads(Path(str(path) + ".manifest.json").read_text())
                sess, load_s = make_session(path, self.args.use_tf32)
                self.sessions[(t_frames, cap)] = (sess, manifest)
                self.loads[name] = load_s
                print(
                    f"[fp32] loaded {name} in {load_s:.2f}s providers={sess.get_providers()}",
                    flush=True,
                )
        for tag, t_frames in (("prefix", PREFIX_LATENT_FRAMES), ("body", BODY_LATENT_FRAMES)):
            for kind in ("front", "back"):
                name = f"{kind}_{tag}_fp32.onnx"
                path = self.export_dir / name
                manifest = json.loads(Path(str(path) + ".manifest.json").read_text())
                sess, load_s = make_session(path, self.args.use_tf32)
                self.sessions[(kind, t_frames)] = (sess, manifest)
                self.loads[name] = load_s
                print(f"[fp32] loaded {name} in {load_s:.2f}s", flush=True)
        dec_path = self.export_dir / "flashdecoder_fp32.onnx"
        dec_manifest = json.loads(
            Path(str(dec_path) + ".manifest.json").read_text()
        )
        dec_sess, dec_load = make_session(dec_path, self.args.use_tf32)
        self.sessions["decoder"] = (dec_sess, dec_manifest)
        self.loads["flashdecoder_fp32.onnx"] = dec_load
        print(
            f"[fp32] loaded flashdecoder_fp32.onnx in {dec_load:.2f}s "
            f"providers={dec_sess.get_providers()}",
            flush=True,
        )
        self.sessions_load_s = time.perf_counter() - t0

    def allocate_buffers(self):
        dev = self.device
        # Persistent host-streamed weights device buffers
        self.gpu_layer_flat = torch.empty(self.layer_numel, dtype=torch.float32, device=dev)
        self.gpu_front_flat = torch.empty(self.front_numel, dtype=torch.float32, device=dev)
        self.gpu_front_flat.copy_(self.host_front_flat)
        self.gpu_back_flat = torch.empty(self.back_numel, dtype=torch.float32, device=dev)
        self.gpu_back_flat.copy_(self.host_back_flat)
        self.buffers = {}
        b = self.buffers
        for mod_name in MOD_NAMES:
            b[mod_name] = torch.empty((1, 1, self.dim), dtype=torch.float32, device=dev)
        b["cross_k"] = torch.empty((1, 512, self.heads, self.head_dim), dtype=torch.float32, device=dev)
        b["cross_v"] = torch.empty((1, 512, self.heads, self.head_dim), dtype=torch.float32, device=dev)
        # Hidden / query position / front / back / noise buffers per T
        self.hidden_in = {}
        self.hidden_out = {}
        self.output_result = {}
        self.front_out = {}
        self.qpos = {}
        for t_frames in (PREFIX_LATENT_FRAMES, BODY_LATENT_FRAMES):
            tokens = t_frames * self.span
            self.hidden_in[t_frames] = torch.empty((1, tokens, self.dim), dtype=torch.float32, device=dev)
            self.hidden_out[t_frames] = torch.empty((1, tokens, self.dim), dtype=torch.float32, device=dev)
            self.qpos[t_frames] = torch.empty((t_frames,), dtype=torch.int64, device=dev)
            b[f"hidden_in_{t_frames}"] = self.hidden_in[t_frames]
            b[f"hidden_out_{t_frames}"] = self.hidden_out[t_frames]
            b[f"query_positions_{t_frames}"] = self.qpos[t_frames]
            prefix = t_frames == PREFIX_LATENT_FRAMES
            lq_l = 24 if prefix else 10
            tag = "prefix" if prefix else "body"
            lq_buf = torch.empty((1, 3, lq_l, self.height, self.width), dtype=torch.float32, device=dev)
            conv_buf = torch.empty((1, 2048, 2, self.latent_h, self.latent_w), dtype=torch.float32, device=dev)
            noise_buf = torch.empty((1, 48, t_frames, self.latent_h, self.latent_w), dtype=torch.float32, device=dev)
            recycle_buf = torch.empty((1, 48, t_frames, self.latent_h, self.latent_w), dtype=torch.float32, device=dev)
            conv_out = torch.empty((1, 2048, 2, self.latent_h, self.latent_w), dtype=torch.float32, device=dev)
            back_noise = torch.empty((1, 48, t_frames, self.latent_h, self.latent_w), dtype=torch.float32, device=dev)
            result = torch.empty((1, 48, t_frames, self.latent_h, self.latent_w), dtype=torch.float32, device=dev)
            self.front_out[t_frames] = {
                "lq_c1_in": lq_buf,
                "conv2_prev2": conv_buf,
                "conv2_next": conv_out,
                "recycle": recycle_buf,
                "noise": noise_buf,
            }
            self.output_result[t_frames] = result
            b[f"lq_c1_in_{t_frames}"] = lq_buf
            b[f"conv2_prev2_{t_frames}"] = conv_buf
            b[f"conv2_next_{t_frames}"] = conv_out
            b[f"recycle_{t_frames}"] = recycle_buf
            b[f"noise_front_{t_frames}"] = noise_buf
            b[f"noise_back_{t_frames}"] = back_noise
            b[f"result_{t_frames}"] = result
        # Cap-specific KV buffers + metadata
        self.past_k_in = {}
        self.past_v_in = {}
        self.k_out = {}
        self.v_out = {}
        self.pvalid = {}
        self.ppos = {}
        self.psrc = {}
        for cap in (self.max_cap,):
            shape = (1, cap * self.span, self.heads, self.head_dim)
            self.past_k_in[cap] = torch.zeros(shape, dtype=torch.float32, device=dev)
            self.past_v_in[cap] = torch.zeros(shape, dtype=torch.float32, device=dev)
            self.k_out[cap] = torch.empty(shape, dtype=torch.float32, device=dev)
            self.v_out[cap] = torch.empty(shape, dtype=torch.float32, device=dev)
            self.pvalid[cap] = torch.empty((cap,), dtype=torch.bool, device=dev)
            self.ppos[cap] = torch.empty((cap,), dtype=torch.int64, device=dev)
            self.psrc[cap] = torch.empty((cap,), dtype=torch.int64, device=dev)
            b[f"past_key_{cap}"] = self.past_k_in[cap]
            b[f"past_value_{cap}"] = self.past_v_in[cap]
            b[f"key_out_{cap}"] = self.k_out[cap]
            b[f"value_out_{cap}"] = self.v_out[cap]
            b[f"pvalid_{cap}"] = self.pvalid[cap]
            b[f"past_positions_{cap}"] = self.ppos[cap]
            b[f"src_{cap}"] = self.psrc[cap]
        # Persistent per-layer KV caches
        self.cache_k = []
        self.cache_v = []
        for cap in self.caps:
            if cap > 0:
                shape = (1, cap * self.span, self.heads, self.head_dim)
                self.cache_k.append(torch.empty(shape, dtype=torch.float32, device=dev))
                self.cache_v.append(torch.empty(shape, dtype=torch.float32, device=dev))
            else:
                self.cache_k.append(None)
                self.cache_v.append(None)

        # Bind layer sessions (only the max-capacity graph per T)
        self.layer_ios = {}
        for t_frames in (PREFIX_LATENT_FRAMES, BODY_LATENT_FRAMES):
            for cap in (self.max_cap,):
                sess, manifest = self.sessions[(t_frames, cap)]
                buffers = {}
                overrides = {}
                for item in manifest["inputs"]:
                    name = item["name"]
                    if name == "hidden":
                        buffers[name] = self.hidden_in[t_frames]
                    elif name == "query_positions":
                        buffers[name] = self.qpos[t_frames]
                    elif name in MOD_NAMES or name in ("cross_k", "cross_v"):
                        buffers[name] = b[name]
                    elif name == "past_key":
                        buffers[name] = self.past_k_in[cap]
                    elif name == "past_value":
                        buffers[name] = self.past_v_in[cap]
                    elif name == "pvalid":
                        buffers[name] = self.pvalid[cap]
                    elif name == "past_positions":
                        buffers[name] = self.ppos[cap]
                    elif name == "src":
                        buffers[name] = self.psrc[cap]
                    elif name in self.layer_offsets:
                        off, numel, _ = self.layer_offsets[name]
                        overrides[name] = self.gpu_layer_flat.data_ptr() + off * 4
                    else:
                        raise KeyError(f"unbound layer input {name}")
                for item in manifest["outputs"]:
                    name = item["name"]
                    if name == "hidden_out":
                        buffers[name] = self.hidden_out[t_frames]
                    elif name == "key_out":
                        buffers[name] = self.k_out[cap]
                    elif name == "value_out":
                        buffers[name] = self.v_out[cap]
                    else:
                        raise KeyError(f"unbound layer output {name}")
                self.layer_ios[(t_frames, cap)] = bind_manifest(sess, manifest, buffers, overrides)

        # Bind front / back sessions
        self.front_ios = {}
        self.back_ios = {}
        for t_frames in (PREFIX_LATENT_FRAMES, BODY_LATENT_FRAMES):
            prefix = t_frames == PREFIX_LATENT_FRAMES
            tag = "prefix" if prefix else "body"
            front_sess, front_man = self.sessions[("front", t_frames)]
            fb = {}
            fover = {}
            for item in front_man["inputs"]:
                name = item["name"]
                if name == "lq_c1_in":
                    fb[name] = self.front_out[t_frames]["lq_c1_in"]
                elif name == "conv2_prev2":
                    fb[name] = self.front_out[t_frames]["conv2_prev2"]
                elif name == "noise":
                    fb[name] = self.front_out[t_frames]["noise"]
                elif name == "recycle":
                    fb[name] = self.front_out[t_frames]["recycle"]
                elif name in self.front_offsets:
                    off, numel, _ = self.front_offsets[name]
                    fover[name] = self.gpu_front_flat.data_ptr() + off * 4
                else:
                    raise KeyError(f"unbound front input {name}")
            for item in front_man["outputs"]:
                name = item["name"]
                if name == "hidden":
                    fb[name] = self.hidden_in[t_frames]
                elif name == "conv2_next":
                    fb[name] = self.front_out[t_frames]["conv2_next"]
                else:
                    raise KeyError(f"unbound front output {name}")
            self.front_ios[t_frames] = bind_manifest(front_sess, front_man, fb, fover)

            back_sess, back_man = self.sessions[("back", t_frames)]
            bb = {}
            bover = {}
            for item in back_man["inputs"]:
                name = item["name"]
                if name == "hidden":
                    bb[name] = self.hidden_in[t_frames]
                elif name == "noise":
                    bb[name] = b[f"noise_back_{t_frames}"]
                elif name in self.back_offsets:
                    off, numel, _ = self.back_offsets[name]
                    bover[name] = self.gpu_back_flat.data_ptr() + off * 4
                else:
                    raise KeyError(f"unbound back input {name}")
            for item in back_man["outputs"]:
                name = item["name"]
                if name == "result":
                    bb[name] = self.output_result[t_frames]
                else:
                    raise KeyError(f"unbound back output {name}")
            self.back_ios[t_frames] = bind_manifest(back_sess, back_man, bb, bover)

        # Decoder buffers / bind
        dec_sess, dec_man = self.sessions["decoder"]
        self.dec_buffers = {}
        for item in dec_man["inputs"]:
            self.dec_buffers[item["name"]] = torch.empty(
                item["shape"], dtype=TORCH_DTYPES[item["dtype"]], device=dev
            )
        for item in dec_man["outputs"]:
            self.dec_buffers[item["name"]] = torch.empty(
                item["shape"], dtype=TORCH_DTYPES[item["dtype"]], device=dev
            )
        self.dec_io = bind_manifest(dec_sess, dec_man, self.dec_buffers)
        self.dec_manifest = dec_man
        self.dec_cache_pairs = []
        for item in dec_man["outputs"]:
            name = item["name"]
            if name.endswith("_key_out"):
                self.dec_cache_pairs.append((name, name[: -len("key_out")] + "key"))
            elif name.endswith("_value_out"):
                self.dec_cache_pairs.append((name, name[: -len("value_out")] + "value"))
        self.dec_input_cache_names = [
            item["name"]
            for item in dec_man["inputs"]
            if item["name"].endswith("_key") or item["name"].endswith("_value")
        ]
        self.mean = (
            torch.tensor(
                json.loads((self.model_dir / "vae_config.json").read_text())["latents_mean"],
                dtype=torch.float32,
                device=dev,
            )
            .view(1, 48, 1, 1, 1)
        )
        self.std = (
            torch.tensor(
                json.loads((self.model_dir / "vae_config.json").read_text())["latents_std"],
                dtype=torch.float32,
                device=dev,
            )
            .view(1, 48, 1, 1, 1)
        )
        # copy static weights to device upfront
        torch.cuda.synchronize(dev)
        self.buffers_alloc_s = time.perf_counter()

    def run_once(self, capture: bool = True) -> dict:
        dev = self.device
        # reset state
        for k, v in zip(self.cache_k, self.cache_v):
            if k is not None:
                k.zero_()
                v.zero_()
        for t_frames in (PREFIX_LATENT_FRAMES, BODY_LATENT_FRAMES):
            self.front_out[t_frames]["conv2_prev2"].zero_()
            self.front_out[t_frames]["recycle"].zero_()
            self.front_out[t_frames]["noise"].zero_()
            self.buffers[f"noise_back_{t_frames}"].zero_()
        for name in self.dec_input_cache_names:
            self.dec_buffers[name].zero_()
        self.dec_buffers["cache_valid"].fill_(True)
        self.dec_buffers["lr_up4"].zero_()
        self.dec_buffers["latent_norm"].zero_()
        for name in ("bb_key_tpos", "bb_query_tpos", "rf_key_tpos", "rf_query_tpos"):
            self.dec_buffers[name].zero_()
        torch.cuda.synchronize(dev)

        planners = make_planners(self.actions, self.router_cfg)
        latent_offset = 0
        prev_conv2 = None
        prev_tail = None
        first_decoder = True
        decoder_frame = 0
        out_frames = []
        latents_cap = []
        schedule = list(block_schedule(len(self.frames)))
        if self.max_blocks is not None:
            schedule = schedule[: self.max_blocks]
        timers = {
            "prep_s": 0.0,
            "front_s": 0.0,
            "layers_s": 0.0,
            "back_s": 0.0,
            "decoder_s": 0.0,
            "post_s": 0.0,
            "weight_copy_s": 0.0,
            "layer_cache_copy_s": 0.0,
        }
        step_timers = []
        torch.cuda.synchronize(dev)
        loop_start = time.perf_counter()
        for step_idx, (start, valid, block) in enumerate(schedule):
            t_prep = time.perf_counter()
            prefix = step_idx == 0
            t_frames = PREFIX_LATENT_FRAMES if prefix else BODY_LATENT_FRAMES
            prefix_tag = "prefix" if prefix else "body"
            lq = prepare_block(
                self.frames, start, valid, block, device=dev, scale=4.0
            ).to(torch.float32)
            if prefix:
                lq_c1_in = torch.cat(
                    (lq[:, :, :1].expand(-1, -1, 3, -1, -1), lq), dim=2
                ).contiguous()
                self.front_out[t_frames]["conv2_prev2"].zero_()
                self.front_out[t_frames]["recycle"].zero_()
            else:
                lq_c1_in = torch.cat((prev_lq_tail, lq), dim=2).contiguous()
                self.front_out[t_frames]["conv2_prev2"].copy_(prev_conv2)
                self.front_out[t_frames]["recycle"].copy_(prev_tail)
            prev_lq_tail = lq[:, :, -2:].clone()
            self.front_out[t_frames]["lq_c1_in"].copy_(lq_c1_in)
            noise_np = self.noise[step_idx]
            self.front_out[t_frames]["noise"].copy_(
                torch.from_numpy(noise_np).to(dev, non_blocking=False)
            )
            self.buffers[f"noise_back_{t_frames}"].copy_(self.front_out[t_frames]["noise"])
            origin, qpos_list = rope_positions(latent_offset, t_frames)
            self.qpos[t_frames].copy_(
                torch.tensor(qpos_list, dtype=torch.int64, device=dev)
            )
            # planners metadata then commit
            meta = {}
            for action in sorted(planners):
                valid_m, pos_m = planners[action].metadata(origin)
                src_m = planners[action].commit_plan(latent_offset, t_frames)
                meta[action] = (valid_m, pos_m, src_m)
            torch.cuda.synchronize(dev)
            timers["prep_s"] += time.perf_counter() - t_prep

            t_front = time.perf_counter()
            self.sessions[("front", t_frames)][0].run_with_iobinding(
                self.front_ios[t_frames]
            )
            torch.cuda.synchronize(dev)
            timers["front_s"] += time.perf_counter() - t_front
            prev_conv2 = self.front_out[t_frames]["conv2_next"].clone()

            # 30 DiT blocks, streaming one layer's FP32 weights per call
            t_layers = time.perf_counter()
            wcopy = 0.0
            mcap = self.max_cap
            for layer, (action, cap) in enumerate(zip(self.actions, self.caps)):
                t_w = time.perf_counter()
                self.gpu_layer_flat.copy_(self.host_layer_flat[layer])
                for mod_name, mod_val in zip(MOD_NAMES, self.mods[layer]):
                    self.buffers[mod_name].copy_(mod_val)
                self.buffers["cross_k"].copy_(self.cross_ks[layer])
                self.buffers["cross_v"].copy_(self.cross_vs[layer])
                if cap > 0:
                    avalid, apos, asrc = meta[action]
                    valid6 = list(avalid) + [False] * (mcap - cap)
                    pos6 = list(apos) + [0] * (mcap - cap)
                    src6 = list(asrc) + [-1] * (mcap - cap)
                    self.past_k_in[mcap][:, : cap * self.span].copy_(
                        self.cache_k[layer]
                    )
                    self.past_v_in[mcap][:, : cap * self.span].copy_(
                        self.cache_v[layer]
                    )
                else:
                    valid6 = [False] * mcap
                    pos6 = [0] * mcap
                    src6 = [-1] * mcap
                self.pvalid[mcap].copy_(
                    torch.tensor(valid6, dtype=torch.bool, device=dev)
                )
                self.ppos[mcap].copy_(
                    torch.tensor(pos6, dtype=torch.int64, device=dev)
                )
                self.psrc[mcap].copy_(
                    torch.tensor(src6, dtype=torch.int64, device=dev)
                )
                torch.cuda.synchronize(dev)
                wcopy += time.perf_counter() - t_w
                sess, manifest = self.sessions[(t_frames, mcap)]
                sess.run_with_iobinding(self.layer_ios[(t_frames, mcap)])
                torch.cuda.synchronize(dev)
                if cap > 0:
                    self.cache_k[layer].copy_(
                        self.k_out[mcap][:, : cap * self.span]
                    )
                    self.cache_v[layer].copy_(
                        self.v_out[mcap][:, : cap * self.span]
                    )
                self.hidden_in[t_frames].copy_(self.hidden_out[t_frames])
                torch.cuda.synchronize(dev)
            torch.cuda.synchronize(dev)
            timers["layers_s"] += time.perf_counter() - t_layers
            timers["weight_copy_s"] += wcopy

            t_back = time.perf_counter()
            self.sessions[("back", t_frames)][0].run_with_iobinding(
                self.back_ios[t_frames]
            )
            torch.cuda.synchronize(dev)
            timers["back_s"] += time.perf_counter() - t_back
            result = self.output_result[t_frames]
            if capture:
                latents_cap.append(result.detach().cpu().numpy().copy())
            prev_tail = result[:, :, -2:].clone()

            t_dec = time.perf_counter()
            prefix_cursor = 0
            for li in range(t_frames):
                if prefix and li == 0:
                    lr4 = lq[:, :, :1].expand(-1, -1, 4, -1, -1)
                elif prefix:
                    cur = 1 + (li - 1) * 4
                    lr4 = lq[:, :, cur : cur + 4]
                else:
                    lr4 = lq[:, :, li * 4 : li * 4 + 4]
                self.dec_buffers["lr_up4"].copy_(lr4)
                raw = (result[:, :, li : li + 1] * self.std + self.mean).squeeze(2)
                self.dec_buffers["latent_norm"].copy_(raw)
                first = decoder_frame == 0
                self.dec_buffers["cache_valid"].fill_(not first)
                if first:
                    bbk = [0.0, 0.0]
                    bbq = [0.0]
                    rfk = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0]
                    rfq = [0.0, 1.0, 2.0, 3.0]
                else:
                    bbk = [0.0, 1.0]
                    bbq = [1.0]
                    rfk = [float(i) for i in range(8)]
                    rfq = [4.0, 5.0, 6.0, 7.0]
                self.dec_buffers["bb_key_tpos"].copy_(
                    torch.tensor(bbk, dtype=torch.float32, device=dev)
                )
                self.dec_buffers["bb_query_tpos"].copy_(
                    torch.tensor(bbq, dtype=torch.float32, device=dev)
                )
                self.dec_buffers["rf_key_tpos"].copy_(
                    torch.tensor(rfk, dtype=torch.float32, device=dev)
                )
                self.dec_buffers["rf_query_tpos"].copy_(
                    torch.tensor(rfq, dtype=torch.float32, device=dev)
                )
                torch.cuda.synchronize(dev)
                self.sessions["decoder"][0].run_with_iobinding(self.dec_io)
                torch.cuda.synchronize(dev)
                rgb = self.dec_buffers["rgb"]
                if first:
                    rgb = rgb[:, :, 3:4]
                u8 = (
                    ((rgb.clamp(-1.0, 1.0) + 1.0) * 127.5)
                    .round()
                    .to(torch.uint8)
                    .permute(0, 2, 3, 4, 1)[0]
                    .cpu()
                    .numpy()
                )
                if capture:
                    out_frames.append(u8.copy())
                for out_name, in_name in self.dec_cache_pairs:
                    self.dec_buffers[in_name].copy_(self.dec_buffers[out_name])
                decoder_frame += 1
            torch.cuda.synchronize(dev)
            timers["decoder_s"] += time.perf_counter() - t_dec
            latent_offset += t_frames
            if capture:
                print(
                    f"[fp32] block {step_idx + 1}/{len(schedule)} "
                    f"chunks={len(out_frames)}",
                    flush=True,
                )
        torch.cuda.synchronize(dev)
        loop_s = time.perf_counter() - loop_start
        if capture:
            output = np.concatenate(out_frames, axis=0) if out_frames else np.empty((0,), dtype=np.uint8)
        else:
            output = None
        return {
            "loop_s": loop_s,
            "timers": timers,
            "output": output,
            "latents": latents_cap,
            "frame_count": sum(len(x) for x in out_frames) if out_frames else 0,
        }

    def zeros_extra(self):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="B1")
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=ROOT / "benchmarks" / "export" / "fp32_stream" / "B1",
    )
    parser.add_argument("--model-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--use-tf32", choices=["0", "1"], default="0")
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--reference-dir", type=Path, default=None)
    parser.add_argument("--max-blocks", type=int, default=None)
    args = parser.parse_args()

    script_start = time.perf_counter()
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    runner = FP32StreamingRunner(args)
    runner.load_weights()
    runner.setup_sessions()
    runner.allocate_buffers()
    setup_s = time.perf_counter() - script_start
    print(f"[fp32] setup complete in {setup_s:.1f}s", flush=True)

    # Warmup and steady runs
    warmup_results = []
    for i in range(args.warmups):
        sampler = GPUMemorySampler(interval=0.05).start()
        res = runner.run_once(capture=False)
        sampler.stop()
        res["memory"] = sampler.report()
        warmup_results.append(res)
        print(
            f"[fp32] warmup {i + 1}: loop={res['loop_s']:.2f}s "
            f"front={res['timers']['front_s']:.2f} layers={res['timers']['layers_s']:.2f} "
            f"back={res['timers']['back_s']:.2f} decoder={res['timers']['decoder_s']:.2f} "
            f"copy={res['timers']['weight_copy_s']:.2f} prep={res['timers']['prep_s']:.2f}",
            flush=True,
        )

    steady_results = []
    last_output = None
    for i in range(args.runs):
        torch.cuda.reset_peak_memory_stats(runner.device)
        sampler = GPUMemorySampler(interval=0.05).start()
        res = runner.run_once(capture=True)
        gpu_mem = sampler.stop()
        torch.cuda.synchronize(runner.device)
        peak_alloc = torch.cuda.max_memory_allocated(runner.device)
        peak_reserved = torch.cuda.max_memory_reserved(runner.device)
        out = res.pop("output")
        latents_cap = res.pop("latents")
        res["memory"] = gpu_mem
        res["peak_allocated_gib"] = peak_alloc / 2**30
        res["peak_reserved_gib"] = peak_reserved / 2**30
        res["output_sha256"] = array_sha256(out)
        res["frames"] = int(out.shape[0])
        steady_results.append(res)
        print(
            f"[fp32] run {i + 1}: loop={res['loop_s']:.2f}s "
            f"front={res['timers']['front_s']:.2f} layers={res['timers']['layers_s']:.2f} "
            f"back={res['timers']['back_s']:.2f} decoder={res['timers']['decoder_s']:.2f} "
            f"copy={res['timers']['weight_copy_s']:.2f} prep={res['timers']['prep_s']:.2f} "
            f"frames={res['frames']} peak_alloc={res['peak_allocated_gib']:.2f}GiB "
            f"ext_peak={gpu_mem.get('peak_total_used_mib', 0):.1f}MiB",
            flush=True,
        )
        last_output = out

    reference = load_png_sequence(ROOT / "benchmarks" / "reference" / args.case / "frames")
    if last_output is not None and last_output.shape[0] == len(runner.frames):
        quality = compare_videos(last_output, reference)
    else:
        quality = {"skipped": "max_blocks debug run"}
    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        if last_output is not None:
            save_png_sequence(args.save_dir, last_output)
            np.save(args.save_dir / f"onnx_fp32_{args.case}_frames.npy", last_output)
        for i, lat in enumerate(latents_cap):
            np.save(args.save_dir / f"onnx_fp32_latent_{i:02d}.npy", lat)
            ref_path = (
                ROOT / "benchmarks" / "reference" / args.case / "latents" / f"latent_{i:02d}.npy"
            )
            if ref_path.exists():
                ref_lat = np.load(ref_path)
                if lat.shape == ref_lat.shape:
                    print(
                        f"[fp32] latent {i}: max_abs={np.abs(lat - ref_lat).max():.5f} "
                        f"mean_abs={np.abs(lat - ref_lat).mean():.6f}",
                        flush=True,
                    )

    def summarize(results):
        loops = [r["loop_s"] for r in results]
        def stat(vals):
            return {
                "median": statistics.median(vals),
                "min": min(vals),
                "max": max(vals),
                "mean": statistics.mean(vals),
                "values": vals,
            }
        out = {
            "runs": len(results),
            "loop_s": stat(loops),
            "fps": len(runner.frames) / statistics.median(loops) if loops else None,
        }
        for key in (
            "prep_s",
            "front_s",
            "layers_s",
            "back_s",
            "decoder_s",
            "weight_copy_s",
        ):
            out[key] = stat([r["timers"][key] for r in results])
        out["peak_allocated_gib"] = stat([r["peak_allocated_gib"] for r in results])
        out["peak_reserved_gib"] = stat([r["peak_reserved_gib"] for r in results])
        out["external_peak_total_mib"] = stat(
            [r["memory"].get("peak_total_used_mib", 0.0) for r in results]
        )
        out["min_free_mib"] = min(
            r["memory"].get("min_free_mib", 1e9) for r in results
        )
        return out

    report = {
        "backend": "onnxruntime-fp32-weight-streaming",
        "provider": "CUDAExecutionProvider",
        "case": args.case,
        "dtype": "float32",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "env": {**env_info(), "ort": ort.__version__, **nvidia_smi_info()},
        "git": git_info(),
        "input": {
            "path": str(runner.spec["input"].relative_to(ROOT)),
            "sha256": sha256_file(runner.spec["input"]),
            "frames": len(runner.frames),
            "height": runner.height,
            "width": runner.width,
        },
        "settings": {
            "warmups": args.warmups,
            "runs": args.runs,
            "use_tf32": args.use_tf32,
            "disable_cpu_ep_fallback": False,
            "attention_dtype": "float32",
            "weights_streaming": "layer_weight_graph_inputs_flat_gpu_buffer",
            "enable_mem_pattern": False,
            "enable_mem_reuse": False,
        },
        "load": {
            "noise_s": runner.noise_load_s,
            "host_weights_s": runner.weight_load_s,
            "conditioning_s": runner.cond_s,
            "sessions_s": runner.sessions_load_s,
            "setup_wall_s": setup_s,
            "sessions": runner.loads,
            "layer_flat_bytes": runner.layer_numel * 4,
            "front_flat_bytes": runner.front_numel * 4,
        },
        "warmup": warmup_results,
        "steady": steady_results,
        "summary": summarize(steady_results),
        "quality_vs_reference": quality,
        "files": {
            p.name: sha256_file(p)
            for p in sorted(args.export_dir.glob("*.onnx"))
            if not p.name.endswith(".onnx.data")
        },
    }
    write_json(args.json_out, report)
    print(json.dumps(report["summary"], indent=2))
    print(f"[fp32] wrote {args.json_out}")
    if "summary" in quality:
        print(
            "[fp32] quality PSNR-Y mean %.2f min %.2f SSIM-Y mean %.4f"
            % (
                quality["summary"]["psnr_y"]["mean"],
                quality["summary"]["psnr_y"]["min"],
                quality["summary"]["ssim_y"]["mean"],
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
