"""Build a TensorRT engine from an exported ReCaVSR ONNX graph.

TensorRT 11 strongly-typed networks inherit precision from ONNX tensor types;
FP16 ONNX graphs produce FP16 engines and FP32 graphs produce FP32 compute
(except where the graph explicitly casts attention inputs to FP16 for the
fused IAttention kernel).  Optional weight streaming keeps streamable weights
in host memory (BuilderFlag.WEIGHT_STREAMING).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# The repository root is the directory that holds the "benchmarks" folder.  A
# fixed parents[N] index breaks when the checkout lives at a different depth,
# and this script must run from any of them.
_HERE = Path(__file__).resolve()
ROOT = next(
    (p for p in _HERE.parents if (p / "benchmarks").is_dir()),
    _HERE.parents[2],
)
# TensorRT 11 native libs/bindings are installed in the base conda env.
BASE_SITE = Path(r"C:\Users\hohba\anaconda3\Lib\site-packages")
if BASE_SITE.exists() and str(BASE_SITE) not in sys.path:
    sys.path.append(str(BASE_SITE))

import tensorrt as trt


class ProgressMonitor(trt.IProgressMonitor):
    def __init__(self):
        super().__init__()
        self._seen = {}
        self._total = {}

    def phase_start(self, phase_name, parent_phase, num_steps):
        self._seen[phase_name] = -1
        self._total[phase_name] = int(num_steps)
        print(
            f"[trt] phase_start {parent_phase}{phase_name} steps={num_steps}",
            flush=True,
        )

    def step_complete(self, phase_name, step):
        last = self._seen.get(phase_name, -1)
        total = self._total.get(phase_name, 0)
        if step == 0 or step - last >= max(1, total // 10):
            self._seen[phase_name] = step
            print(f"[trt]   {phase_name} step={step}/{total}", flush=True)
        return True

    def phase_finish(self, phase_name):
        print(f"[trt] phase_finish {phase_name}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workspace-mib", type=int, default=2048)
    parser.add_argument("--opt-level", type=int, default=None)
    parser.add_argument("--max-tactics", type=int, default=None)
    parser.add_argument("--weight-streaming", action="store_true")
    parser.add_argument("--no-strongly-typed", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--timing-cache", type=Path, default=None)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args()

    log_level = getattr(trt.Logger, args.log_level.upper())
    logger = trt.Logger(log_level)
    builder = trt.Builder(logger)
    flags = (
        0
        if args.no_strongly_typed
        else 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    network = builder.create_network(flags)
    parser_trt = trt.OnnxParser(network, logger)
    t0 = time.perf_counter()
    ok = parser_trt.parse_from_file(str(args.onnx))
    parse_s = time.perf_counter() - t0
    if not ok:
        errors = [str(parser_trt.get_error(i)) for i in range(parser_trt.num_errors)]
        raise SystemExit(f"TensorRT ONNX parse failed: {errors[:10]}")
    print(
        f"[trt] parsed {args.onnx.name}: layers={network.num_layers} "
        f"inputs={network.num_inputs} outputs={network.num_outputs} "
        f"parse={parse_s:.1f}s",
        flush=True,
    )
    for i in range(network.num_inputs):
        t = network.get_input(i)
        print(
            f"[trt] input {t.name} {tuple(t.shape)} {t.dtype}",
            flush=True,
        )

    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, args.workspace_mib * 2**20
    )
    if args.opt_level is not None:
        cfg.builder_optimization_level = args.opt_level
    if args.max_tactics is not None:
        cfg.max_num_tactics = args.max_tactics
    print(
        f"[trt] builder_opt_level={cfg.builder_optimization_level} "
        f"max_num_tactics={cfg.max_num_tactics}",
        flush=True,
    )
    if args.progress:
        cfg.progress_monitor = ProgressMonitor()
    timing_cache = None
    if args.timing_cache is not None:
        args.timing_cache.parent.mkdir(parents=True, exist_ok=True)
        if args.timing_cache.exists() and args.timing_cache.stat().st_size:
            timing_cache = cfg.create_timing_cache(args.timing_cache.read_bytes())
            if not cfg.set_timing_cache(timing_cache, False):
                print("[trt] warning: timing cache mismatch", flush=True)
        else:
            timing_cache = cfg.create_timing_cache(b"")
            cfg.set_timing_cache(timing_cache, False)
    if args.fp16:
        cfg.set_flag(trt.BuilderFlag.FP16)
    if args.weight_streaming:
        cfg.set_flag(trt.BuilderFlag.WEIGHT_STREAMING)
        print("[trt] WEIGHT_STREAMING enabled", flush=True)

    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, cfg)
    build_s = time.perf_counter() - t0
    if serialized is None:
        raise SystemExit("TensorRT build_serialized_network returned None")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(serialized)
    if timing_cache is not None and args.timing_cache is not None:
        args.timing_cache.write_bytes(timing_cache.serialize())
    manifest = {
        "onnx": str(args.onnx),
        "engine": str(args.out),
        "engine_bytes": args.out.stat().st_size,
        "parse_s": parse_s,
        "build_s": build_s,
        "workspace_mib": args.workspace_mib,
        "builder_optimization_level": cfg.builder_optimization_level,
        "max_num_tactics": cfg.max_num_tactics,
        "strongly_typed": not args.no_strongly_typed,
        "fp16_flag": bool(args.fp16),
        "weight_streaming": bool(args.weight_streaming),
        "trt_version": trt.__version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    args.out.with_suffix(args.out.suffix + ".build.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print(
        f"[trt] built {args.out} ({args.out.stat().st_size} B) in {build_s:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
