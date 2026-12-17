"""Unified PyTorch-ORT CUDA EP baseline for ReCaVSR (static step graphs).

Runs on the exported FP16 ONNX graphs (DiT prefix/body static step graphs +
FlashDecoder step graph), with explicit routed KV cache / LQ / decoder state
and CUDA IOBinding.  Reports session load, steady step timings, GPU memory
(NVML-free: torch.cuda.mem_get_info sampler), and quality vs frozen reference.
"""

from __future__ import annotations

import argparse
import gc
import json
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
import onnxruntime as ort

from baseline_state import make_planners, rope_positions
from common import (
    CASES,
    GPUMemorySampler,
    compare_videos,
    env_info,
    git_info,
    load_png_sequence,
    nvidia_smi_info,
    sha256_file,
    write_json,
)
from recavsr_infer.video import (
    block_schedule,
    prepare_block,
    read_video,
    scaled_size,
)

TORCH_DTYPES = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bool": torch.bool,
    "int64": torch.int64,
}
NP_DTYPES = {
    "float16": np.float16,
    "float32": np.float32,
    "bool": np.bool_,
    "int64": np.int64,
}


def make_session(path: Path, provider: str = "CUDAExecutionProvider"):
    so = ort.SessionOptions()
    so.log_severity_level = 2
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # ORT's mem pattern double-buffers ~4GB of activations on this graph;
    # disabling pattern/reuse keeps steady scratch ~3.2GB and avoids WDDM paging.
    so.enable_mem_pattern = False
    so.enable_mem_reuse = False
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    provider_options = {
        "arena_extend_strategy": "kSameAsRequested",
        "cudnn_conv_algo_search": "HEURISTIC",
        "do_copy_in_default_stream": "1",
        "enable_cuda_graph": "0",
    }
    providers = [(provider, provider_options), "CPUExecutionProvider"]
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(path), so, providers=providers)
    load_s = time.perf_counter() - t0
    return sess, load_s


def alloc_buffers(spec, device="cuda:0"):
    buffers = {}
    for item in spec:
        dt = TORCH_DTYPES[item["dtype"]]
        buffers[item["name"]] = torch.zeros(
            item["shape"], dtype=dt, device=device
        )
    return buffers


def alloc_io_buffers(manifest, device="cuda:0", alias=True):
    """Allocate inputs and outputs; optionally alias cache outputs onto inputs."""
    ins = alloc_buffers(manifest["inputs"], device)
    outs = {}
    for item in manifest["outputs"]:
        name = item["name"]
        if (
            alias
            and name.endswith("_out")
            and name[: -len("_out")] in ins
        ):
            outs[name] = ins[name[: -len("_out")]]
        else:
            outs[name] = torch.zeros(
                item["shape"], dtype=TORCH_DTYPES[item["dtype"]], device=device
            )
    torch.cuda.empty_cache()
    return ins, outs


def bind_io(sess, manifest, in_buffers, out_buffers):
    io = sess.io_binding()
    for item in manifest["inputs"]:
        name = item["name"]
        t = in_buffers[name]
        io.bind_input(
            name,
            device_type="cuda",
            device_id=0,
            element_type=NP_DTYPES[item["dtype"]],
            shape=list(t.shape),
            buffer_ptr=t.data_ptr(),
        )
    for item in manifest["outputs"]:
        name = item["name"]
        t = out_buffers[name]
        io.bind_output(
            name,
            device_type="cuda",
            device_id=0,
            element_type=NP_DTYPES[item["dtype"]],
            shape=list(t.shape),
            buffer_ptr=t.data_ptr(),
        )
    return io


def run_bound(sess, io):
    sess.run_with_iobinding(io)
    torch.cuda.synchronize()


def copy_outputs_to_inputs(outs, ins, names):
    for out_name, in_name in names:
        if outs[out_name] is ins[in_name]:
            continue
        ins[in_name].copy_(outs[out_name])


class OnlineModel:
    def __init__(self, manifest_dir: Path, case: str, dtype: str):
        self.dir = manifest_dir
        self.case = case
        self.dtype = dtype
        self.dtype_tag = {"float16": "fp16", "float32": "fp32"}[dtype]
        self.torch_dtype = {"float16": torch.float16, "float32": torch.float32}[dtype]
        self.prefix_path = manifest_dir / f"dit_prefix_{self.dtype_tag}.onnx"
        self.body_path = manifest_dir / f"dit_body_{self.dtype_tag}.onnx"
        self.decoder_path = manifest_dir / f"flashdecoder_{self.dtype_tag}.onnx"
        self.prefix_manifest = json.loads(
            Path(str(self.prefix_path) + ".manifest.json").read_text()
        )
        self.body_manifest = json.loads(
            Path(str(self.body_path) + ".manifest.json").read_text()
        )
        self.decoder_manifest = json.loads(
            Path(str(self.decoder_path) + ".manifest.json").read_text()
        )
        self.spec = CASES[case]
        self.frames, self.rate = read_video(self.spec["input"], limit=self.spec["frames"])
        self.height, self.width = scaled_size(*self.frames.shape[1:3], 4.0)
        self.actions = self.prefix_manifest["actions"]
        self.caps = [
            self._cap(action)
            for action in self.actions
        ]
        self.router_actions = self.actions
        self.router_cfg = self._router_cfg()
        self.cap_actions = sorted(
            {a for a, c in zip(self.actions, self.caps) if c > 0}
        )
        self.prefix_t = self.prefix_manifest["t_latent"]
        self.body_t = self.body_manifest["t_latent"]
        self.span = (
            self.prefix_manifest["token_grid"][0]
            * self.prefix_manifest["token_grid"][1]
        )
        self.latent_h, self.latent_w = self.prefix_manifest["latent_grid"]
        self.ref_dir = ROOT / "benchmarks" / "reference" / case
        self.noise_files = sorted((self.ref_dir / "noise").glob("noise_*.npy"))
        self.vae_cfg = json.loads(
            (ROOT / "checkpoints" / "vae_config.json").read_text()
        )
        self.log = []

    def _router_cfg(self):
        cfg = json.loads((ROOT / "checkpoints" / "model_config.json").read_text())
        return cfg["static_kv_router"]

    @staticmethod
    def _cap(action):
        from baseline_state import action_capacity

        return action_capacity(action)

    def _noise(self, step):
        arr = np.load(self.noise_files[step])
        return torch.from_numpy(arr).to(device="cuda:0", dtype=torch.float32)

    def _prepare_lq(self, start, valid, block):
        lq = prepare_block(
            self.frames, start, valid, block, device="cuda:0", scale=4.0
        )
        return lq.to(self.torch_dtype)

    def _fill_dit_small_inputs(self, buffers, noise, query_positions, metadata):
        buffers["noise"].copy_(noise)
        buffers["query_positions"].copy_(
            torch.tensor(query_positions, dtype=torch.int64, device="cuda:0")
        )
        for action in self.cap_actions:
            valid, pos, src = metadata[action]
            buffers[f"meta_{action}_valid"].copy_(
                torch.tensor(valid, dtype=torch.bool, device="cuda:0")
            )
            buffers[f"meta_{action}_positions"].copy_(
                torch.tensor(pos, dtype=torch.int64, device="cuda:0")
            )
            buffers[f"meta_{action}_src"].copy_(
                torch.tensor(src, dtype=torch.int64, device="cuda:0")
            )

    def _dit_cache_copy_map(self, manifest):
        pairs = []
        for out_item in manifest["outputs"]:
            name = out_item["name"]
            if name.endswith("_key_out"):
                base = name[: -len("_key_out")]
                pairs.append((name, base + "_key"))
            elif name.endswith("_value_out"):
                base = name[: -len("_value_out")]
                pairs.append((name, base + "_value"))
        return pairs

    def run(self, warmups=1, steady_runs=3, out_dir: Path | None = None):
        device = "cuda:0"
        model_loads = {}
        stage_times = {}
        # Load decoder session first.
        sampler = GPUMemorySampler(interval=0.05).start()
        decoder_sess, decoder_load = make_session(self.decoder_path)
        gpu = sampler.stop()
        model_loads["decoder"] = {
            "load_s": decoder_load,
            "memory": gpu,
        }
        decoder_in, decoder_out = alloc_io_buffers(
            self.decoder_manifest, device, alias=False
        )
        decoder_io = bind_io(
            decoder_sess, self.decoder_manifest, decoder_in, decoder_out
        )
        decoder_cache_pairs = []
        for out_item in self.decoder_manifest["outputs"]:
            name = out_item["name"]
            if name.endswith("_key_out"):
                base = name[: -len("_key_out")]
                decoder_cache_pairs.append((name, base + "_key"))
            elif name.endswith("_value_out"):
                base = name[: -len("_value_out")]
                decoder_cache_pairs.append((name, base + "_value"))

        # Prefix session.
        sampler = GPUMemorySampler(interval=0.05).start()
        prefix_sess, prefix_load = make_session(self.prefix_path)
        gpu = sampler.stop()
        model_loads["dit_prefix"] = {
            "load_s": prefix_load,
            "file_bytes": sum(
                p.stat().st_size
                for p in [
                    self.prefix_path,
                    Path(str(self.prefix_path) + ".data"),
                ]
                if p.exists()
            ),
            "memory": gpu,
        }
        prefix_in, prefix_out = alloc_io_buffers(self.prefix_manifest, device)
        prefix_io = bind_io(prefix_sess, self.prefix_manifest, prefix_in, prefix_out)

        schedule = list(block_schedule(len(self.frames)))
        prefix_schedule = schedule[0]
        body_schedule = schedule[1:]
        if len(body_schedule) != 5:
            raise SystemExit(
                f"Expected 5 body blocks for {self.case}, got {len(body_schedule)}"
            )

        def make_prefix_step_inputs(step_idx=0):
            start, valid, block = prefix_schedule
            lq = self._prepare_lq(start, valid, block)  # fp16 cuda
            c1 = torch.cat(
                (lq[:, :, :1].expand(-1, -1, 3, -1, -1), lq), dim=2
            ).contiguous()
            prefix_in["lq_c1_in"].copy_(c1)
            prefix_in["conv2_prev2"].zero_()
            prefix_in["recycle"].zero_()
            noise = self._noise(step_idx)
            planners = make_planners(self.router_actions, self.router_cfg)
            origin, qpos = rope_positions(0, self.prefix_t)
            meta = {}
            for action in self.cap_actions:
                valid_m, pos_m = planners[action].metadata(origin)
                src_m = planners[action].commit_plan(0, self.prefix_t)
                meta[action] = (valid_m, pos_m, src_m)
            self._fill_dit_small_inputs(prefix_in, noise, qpos, meta)
            for item in self.prefix_manifest["inputs"]:
                name = item["name"]
                if name.startswith("layer") and name.endswith("_key"):
                    prefix_in[name].zero_()
                elif name.startswith("layer") and name.endswith("_value"):
                    prefix_in[name].zero_()
            return lq, noise

        # Warmup + steady prefix step.
        prefix_total_times = []
        prefix_graph_times = []
        prefix_warmup = []
        prefix_lq = None
        last_prefix_state = None
        prefix_mem_sampler = GPUMemorySampler(interval=0.05).start()
        for i in range(warmups + steady_runs):
            t_total = time.perf_counter()
            lq, _ = make_prefix_step_inputs(0)
            t0 = time.perf_counter()
            run_bound(prefix_sess, prefix_io)
            elapsed = time.perf_counter() - t0
            total_elapsed = time.perf_counter() - t_total
            if i >= warmups:
                prefix_total_times.append(total_elapsed)
                prefix_graph_times.append(elapsed)
            else:
                prefix_warmup.append(
                    {"total_s": total_elapsed, "graph_s": elapsed}
                )
                print(
                    f"[onnx] prefix warmup {i + 1}: total={total_elapsed:.3f}s "
                    f"graph={elapsed:.3f}s",
                    flush=True,
                )
            if i in (0, warmups + steady_runs - 1):
                last_prefix_state = {
                    item["name"]: prefix_out[item["name"]].detach().cpu().numpy()
                    .copy()
                    for item in self.prefix_manifest["outputs"]
                }
                prefix_lq = lq.clone()
        prefix_mem = prefix_mem_sampler.stop()
        prefix_step_s = statistics.median(prefix_total_times)
        prefix_graph_s = statistics.median(prefix_graph_times)
        stage_times["dit_prefix"] = {
            "total_median_s": prefix_step_s,
            "graph_median_s": prefix_graph_s,
            "total_values_s": prefix_total_times,
            "graph_values_s": prefix_graph_times,
            "warmup": prefix_warmup,
            "memory": prefix_mem,
        }
        print(
            f"[onnx] prefix steady median total={prefix_step_s:.3f}s "
            f"graph={prefix_graph_s:.3f}s",
            flush=True,
        )

        # Free prefix session before loading body.
        del prefix_io, prefix_sess, prefix_in, prefix_out
        gc.collect()
        torch.cuda.empty_cache()

        # Body session.
        sampler = GPUMemorySampler(interval=0.05).start()
        body_sess, body_load = make_session(self.body_path)
        gpu_body = sampler.stop()
        model_loads["dit_body"] = {
            "load_s": body_load,
            "file_bytes": sum(
                p.stat().st_size
                for p in [
                    self.body_path,
                    Path(str(self.body_path) + ".data"),
                ]
                if p.exists()
            ),
            "memory": gpu_body,
        }
        body_in, body_out = alloc_io_buffers(self.body_manifest, device)
        body_io = bind_io(body_sess, self.body_manifest, body_in, body_out)
        body_cache_pairs = self._dit_cache_copy_map(self.body_manifest)

        # Prefix output state on CPU, then restored into body/decoder buffers.
        prefix_result = last_prefix_state["result"]  # [1,48,6,LH,LW] fp32
        prefix_conv2 = last_prefix_state["conv2_prev2_next"]
        prefix_latents = [prefix_result[:, :, i : i + 1] for i in range(self.prefix_t)]
        prefix_cache_cpu = {
            name: arr
            for name, arr in last_prefix_state.items()
            if name.endswith("_key_out") or name.endswith("_value_out")
        }

        # Decoder constants.
        mean = torch.tensor(
            self.vae_cfg["latents_mean"], dtype=torch.float32, device=device
        ).view(1, 48, 1, 1, 1)
        std = torch.tensor(
            self.vae_cfg["latents_std"], dtype=torch.float32, device=device
        ).view(1, 48, 1, 1, 1)
        dec_cache_in_names = [
            item["name"]
            for item in self.decoder_manifest["inputs"]
            if item["name"].endswith("_key") or item["name"].endswith("_value")
        ]

        def reset_decoder_state(first=True):
            decoder_in["cache_valid"].fill_(bool(not first))
            for name in dec_cache_in_names:
                decoder_in[name].zero_()

        def set_tpos(first: bool):
            decoder_in["cache_valid"].fill_(not first)
            if first:
                bb_k = [0.0, 0.0]
                bb_q = [0.0]
                rf_k = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0]
                rf_q = [0.0, 1.0, 2.0, 3.0]
            else:
                bb_k = [0.0, 1.0]
                bb_q = [1.0]
                rf_k = [float(i) for i in range(8)]
                rf_q = [4.0, 5.0, 6.0, 7.0]
            decoder_in["bb_key_tpos"].copy_(
                torch.tensor(bb_k, dtype=torch.float32, device=device)
            )
            decoder_in["bb_query_tpos"].copy_(
                torch.tensor(bb_q, dtype=torch.float32, device=device)
            )
            decoder_in["rf_key_tpos"].copy_(
                torch.tensor(rf_k, dtype=torch.float32, device=device)
            )
            decoder_in["rf_query_tpos"].copy_(
                torch.tensor(rf_q, dtype=torch.float32, device=device)
            )

        # lq frame cursor in the global stream: first latent uses 1 frame, rest 4.
        def prepare_lr_up4(lq_block: torch.Tensor, frame_index: int):
            # frame_index 0 -> repeat frame0 4x; else 4 consecutive frames.
            if frame_index == 0:
                f = lq_block[:, :, :1]
                lr = f.expand(-1, -1, 4, -1, -1)
                return lr.contiguous(), 1
            return None, None

        global_decoder_frame = 0

        def decode_latent_frame(latent_frame: torch.Tensor, lr_up4: torch.Tensor, first: bool):
            nonlocal global_decoder_frame
            latent_norm = (
                latent_frame.to(torch.float32) * std + mean
            ).to(self.torch_dtype).contiguous()
            if latent_norm.ndim == 5:
                latent_norm = latent_norm[:, :, 0]
            decoder_in["latent_norm"].copy_(latent_norm)
            decoder_in["lr_up4"].copy_(lr_up4)
            set_tpos(first)
            run_bound(decoder_sess, decoder_io)
            rgb = decoder_out["rgb"]
            copy_outputs_to_inputs(decoder_out, decoder_in, decoder_cache_pairs)
            if first:
                rgb = rgb[:, :, 3:4]
            # convert all frames of this latent step to uint8 numpy
            u8 = (
                ((rgb.float().clamp(-1, 1) + 1) * 127.5)
                .round()
                .to(torch.uint8)
                .permute(0, 2, 3, 4, 1)
                .contiguous()
                .cpu()
                .numpy()
            )
            global_decoder_frame += 1
            return u8[0]  # [T, H, W, 3]

        def restore_prefix_state():
            # body DiT caches / conv2 / recycle are copied from saved prefix outputs
            for out_name, in_name in body_cache_pairs:
                arr = prefix_cache_cpu[out_name]
                body_in[in_name].copy_(torch.from_numpy(arr).to(device))
            body_in["conv2_prev2"].copy_(torch.from_numpy(prefix_conv2).to(device))
            # recycle from prefix result last 2 frames
            rec = torch.from_numpy(prefix_result[:, :, -2:]).to(device)
            body_in["recycle"].copy_(rec)

        # Decoder prefix latents: prefix_lq FP16 [1,3,21,H,W]
        prefix_lr4 = []
        cursor = 0
        for j in range(self.prefix_t):
            if j == 0:
                lr = prefix_lq[:, :, 0:1].expand(-1, -1, 4, -1, -1).contiguous()
                cursor = 1
            else:
                lr = prefix_lq[:, :, cursor : cursor + 4].contiguous()
                cursor += 4
            prefix_lr4.append(lr)

        body_schedule_full = body_schedule
        self._capture_latents = []
        # Each body block is 8 lq frames -> 2 latent frames -> 2 decoder steps.
        def run_full_once(capture=True):
            nonlocal global_decoder_frame
            wall_start = time.perf_counter()
            prefix_decoder_times = []
            # Reset decoder stream state and outputs list.
            global_decoder_frame = 0
            reset_decoder_state(first=True)
            frames_out = []
            if capture:
                self._capture_latents = [prefix_result.copy()]
            assert len(body_schedule_full) == 5
            # 1) Prefix decoder steps (6 latent frames -> 21 RGB frames)
            remaining_prefix = 21
            for j in range(self.prefix_t):
                first = global_decoder_frame == 0
                t0_d = time.perf_counter()
                u8 = decode_latent_frame(
                    torch.from_numpy(prefix_latents[j]).to(device),
                    prefix_lr4[j],
                    first,
                )
                prefix_decoder_times.append(time.perf_counter() - t0_d)
                take = min(remaining_prefix, u8.shape[0])
                if capture and take:
                    frames_out.append(u8[:take])
                remaining_prefix -= take
            # 2) Body blocks interleaved with decoder
            prev_lq_last2 = prefix_lq[:, :, -2:].clone()
            # Restore body DiT inputs from prefix outputs (outside real flow; subtracted).
            t_restore = time.perf_counter()
            restore_prefix_state()
            torch.cuda.synchronize()
            restore_s = time.perf_counter() - t_restore
            diT_body_times = []
            decoder_extra_times = []
            total_remaining = len(self.frames) - 21
            planners = make_planners(self.router_actions, self.router_cfg)
            for action in self.cap_actions:
                planners[action].commit_plan(0, self.prefix_t)
            latent_offset = self.prefix_t
            for k, (start, valid, block) in enumerate(body_schedule_full):
                lq_fp32 = prepare_block(
                    self.frames, start, valid, block, device=device, scale=4.0
                )
                lq = lq_fp32.to(self.torch_dtype)
                c1 = torch.cat((prev_lq_last2, lq), dim=2).contiguous()
                prev_lq_last2 = lq[:, :, -2:].clone()
                body_in["lq_c1_in"].copy_(c1)
                noise = self._noise(1 + k)  # noise_01..05
                origin, qpos = rope_positions(latent_offset, self.body_t)
                meta = {}
                for action in self.cap_actions:
                    valid_m, pos_m = planners[action].metadata(origin)
                    src_m = planners[action].commit_plan(
                        latent_offset, self.body_t
                    )
                    meta[action] = (valid_m, pos_m, src_m)
                self._fill_dit_small_inputs(body_in, noise, qpos, meta)
                t0_b = time.perf_counter()
                run_bound(body_sess, body_io)
                dt_body = time.perf_counter() - t0_b
                diT_body_times.append(dt_body)
                copy_outputs_to_inputs(body_out, body_in, body_cache_pairs)
                body_in["conv2_prev2"].copy_(body_out["conv2_prev2_next"])
                result = body_out["result"]
                if capture:
                    self._capture_latents.append(
                        result.detach().cpu().numpy().copy()
                    )
                body_in["recycle"].copy_(result[:, :, -2:].to(self.torch_dtype))
                latents = [result[:, :, i : i + 1] for i in range(2)]
                for li in range(2):
                    lr = lq[:, :, li * 4 : li * 4 + 4].contiguous()
                    first = global_decoder_frame == 0
                    t0_d = time.perf_counter()
                    u8 = decode_latent_frame(latents[li], lr, first)
                    decoder_extra_times.append(time.perf_counter() - t0_d)
                    take = min(total_remaining, u8.shape[0])
                    if capture and take:
                        frames_out.append(u8[:take])
                    total_remaining -= take
                latent_offset += self.body_t
            wall = time.perf_counter() - wall_start - restore_s
            return (
                wall,
                frames_out,
                diT_body_times,
                decoder_extra_times,
                prefix_decoder_times,
                restore_s,
            )

        # Warmup full body+decoder (using body session) then timed runs.
        body_mem_sampler = GPUMemorySampler(interval=0.05).start()
        body_decoder_results = []
        warmup_runs = []
        for i in range(warmups + steady_runs):
            wall, frames_out, diT_times, dec_times, prefix_dec_times, restore_s = (
                run_full_once(capture=False)
            )
            print(
                f"[onnx] body+decoder run {i + 1}/{warmups + steady_runs}: "
                f"wall={wall:.2f}s body_dit={sum(diT_times):.2f}s "
                f"decoder={sum(dec_times) + sum(prefix_dec_times):.2f}s",
                flush=True,
            )
            if i < warmups:
                warmup_runs.append(
                    {
                        "wall_s": wall,
                        "diT_body_step_s": diT_times,
                        "prefix_decoder_s": prefix_dec_times,
                        "decoder_body_extra_s": dec_times,
                    }
                )
                continue
            body_decoder_results.append(
                {
                    "wall_s": wall,
                    "prefix_decoder_s": prefix_dec_times,
                    "diT_body_step_s": diT_times,
                    "decoder_body_extra_s": dec_times,
                    "restore_s_excluded": restore_s,
                }
            )
            if i == warmups + steady_runs - 1:
                last_frames = frames_out

        t0 = time.perf_counter()
        _, last_frames, _, _, _, _ = run_full_once(capture=True)
        captured_wall = time.perf_counter() - t0
        out_np = (
            np.concatenate(last_frames, axis=0)
            if last_frames
            else np.empty((0, 0, 0, 0), dtype=np.uint8)
        )
        quality = None
        if (self.ref_dir / "frames").exists():
            ref = load_png_sequence(self.ref_dir / "frames")
            quality = compare_videos(out_np, ref)
        body_mem = body_mem_sampler.stop()
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            np.save(out_dir / f"onnx_{self.dtype_tag}_{self.case}_frames.npy", out_np)
            for step_idx, latent_np in enumerate(self._capture_latents):
                np.save(
                    out_dir
                    / f"onnx_{self.dtype_tag}_{self.case}_latent_{step_idx:02d}.npy",
                    latent_np,
                )

        # Summaries
        bodies = [r["wall_s"] for r in body_decoder_results]
        body_med = statistics.median(bodies)
        total_median = prefix_step_s + body_med
        mem_reports = [m for m in (prefix_mem, body_mem) if m]
        run_memory = {
            "prefix": prefix_mem,
            "body_full": body_mem,
            "peak_total_used_mib": max(
                (m["peak_total_used_mib"] for m in mem_reports), default=None
            ),
            "min_free_mib": min(
                (m["min_free_mib"] for m in mem_reports), default=None
            ),
        }
        summary = {
            "prefix_step_total_s": prefix_step_s,
            "prefix_step_graph_s": prefix_graph_s,
            "body_decoder_median_s": body_med,
            "full_model_loop_median_s": total_median,
            "full_loop_values_s": [prefix_step_s + w for w in bodies],
            "fps": len(self.frames) / total_median if total_median else None,
            "quality_vs_reference": quality,
            "memory": run_memory,
        }
        report = {
            "backend": "onnxruntime",
            "provider": decoder_sess.get_providers()[0],
            "case": self.case,
            "dtype": self.dtype,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "env": {**env_info(), "ort": ort.__version__, **nvidia_smi_info()},
            "git": git_info(),
            "input": {
                "path": str(self.spec["input"]),
                "frames": len(self.frames),
                "height": self.height,
                "width": self.width,
            },
            "settings": {
                "warmups": warmups,
                "steady_runs": steady_runs,
                "enable_mem_pattern": False,
                "enable_mem_reuse": False,
                "provider_options": {
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "do_copy_in_default_stream": "1",
                },
            },
            "model_loads": model_loads,
            "run_memory": run_memory,
            "stage_times": stage_times,
            "warmup_runs": warmup_runs,
            "body_decoder_runs": body_decoder_results,
            "captured_quality_pass_wall_s": captured_wall,
            "summary": summary,
            "files": {
                "prefix_onnx_sha256": sha256_file(self.prefix_path),
                "body_onnx_sha256": sha256_file(self.body_path),
                "decoder_onnx_sha256": sha256_file(self.decoder_path),
            },
        }
        del body_io, body_in, body_out, body_sess, decoder_io, decoder_sess
        gc.collect()
        torch.cuda.empty_cache()
        return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="B1")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, default=None)
    args = parser.parse_args()
    runner = OnlineModel(args.manifest_dir, args.case, args.dtype)
    report = runner.run(args.warmups, args.runs, args.save_dir)
    write_json(args.json_out, report)
    print(json.dumps(report["summary"], indent=2))
    print(f"[onnx] wrote {args.json_out}")


if __name__ == "__main__":
    main()
