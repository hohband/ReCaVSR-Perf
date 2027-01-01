"""Builds the Pareto matrix of the B1 case from the measured evidence.

Every backend writes a JSON file with the same overall structure, but the
summary block was extended over time, so the fields are collected by name with
a fallback to the older names.  The native executor is measured by the same
protocol: the same input, the same warmups and the same number of runs.

    python benchmarks/scripts/pareto_matrix.py --evidence <dir> --native <json>
    python benchmarks/scripts/pareto_matrix.py --evidence <dir> --native <json> --vulkan <json>

The output is a JSON file and a Markdown table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# The backends of the Pareto matrix and the file that holds their measurement.
BACKENDS = (
    ("PyTorch BF16", "pytorch_B1.json"),
    ("ONNX Runtime FP16", "onnx_fp16_B1.json"),
    ("ONNX Runtime FP32 (权重流式)", "onnx_fp32_B1.json"),
    ("TensorRT FP16", "trt_fp16_B1.json"),
    ("TensorRT FP32 (权重流式)", "trt_fp32_B1.json"),
)


def median(value):
    """The median of a summary field, which is either a number or a record."""
    if isinstance(value, dict):
        return value.get("median")
    return value


def first(summary: dict, *names):
    for name in names:
        if name in summary and summary[name] is not None:
            return median(summary[name])
    return None


def quality_of(summary: dict) -> dict:
    """The quality block, which sits under a different name per backend."""
    quality = summary.get("quality_vs_reference")
    if not isinstance(quality, dict):
        return {}
    block = quality.get("summary", quality)
    return {
        "psnr_y": block.get("psnr_y", {}).get("mean"),
        "psnr_y_worst": block.get("psnr_y", {}).get("min"),
        "ssim_y": block.get("ssim_y", {}).get("mean"),
    }


def read_summary(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    summary = data.get("summary", {})
    memory = summary.get("memory") if isinstance(summary.get("memory"), dict) else {}
    return {
        "loop_s": first(summary, "loop_s", "full_model_loop_median_s"),
        "fps": first(summary, "fps"),
        "dit_s": first(summary, "dit_sum_s", "prefix_step_total_s"),
        "decoder_s": first(summary, "decoder_sum_s", "body_decoder_median_s"),
        "peak_mib": first(summary, "external_peak_total_mib")
        or memory.get("peak_total_mib"),
        **quality_of(summary),
    }


def native_summary(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    summary = data.get("summary", {})
    quality = summary.get("quality_vs_reference", {})
    return {
        "loop_s": summary.get("loop_s"),
        "fps": summary.get("fps"),
        "dit_s": summary.get("dit_sum_s"),
        "decoder_s": summary.get("decoder_sum_s"),
        "peak_mib": summary.get("external_peak_total_mib"),
        "psnr_y": quality.get("psnr_y_mean"),
        "psnr_y_worst": quality.get("psnr_y_min"),
        "ssim_y": quality.get("ssim_y_mean"),
    }


def fmt(value, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument(
        "--vulkan",
        type=Path,
        default=None,
        help="evidence file of the native Vulkan executor (same protocol as --native)",
    )
    parser.add_argument("--native-label", default="原生 CUDA 执行器")
    parser.add_argument("--vulkan-label", default="原生 Vulkan 执行器")
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for label, name in BACKENDS:
        path = args.evidence / name
        if path.is_file():
            rows.append((label, read_summary(path)))
    if args.native.is_file():
        rows.append((args.native_label, native_summary(args.native)))
    if args.vulkan is not None and args.vulkan.is_file():
        rows.append((args.vulkan_label, native_summary(args.vulkan)))

    document = {
        "case": "B1",
        "input": "assets/bench/demo_2.mp4, 61 frames, 320x240 -> 1280x960",
        "backends": [
            {"backend": label, **values} for label, values in rows
        ],
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "| 后端 | 循环 s | fps | DiT s | 解码器 s | 外部显存峰值 MiB | PSNR-Y | SSIM-Y |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, values in rows:
        lines.append(
            f"| {label} | {fmt(values.get('loop_s'))} | {fmt(values.get('fps'))} | "
            f"{fmt(values.get('dit_s'))} | {fmt(values.get('decoder_s'))} | "
            f"{fmt(values.get('peak_mib'), 1)} | {fmt(values.get('psnr_y'), 2)} | "
            f"{fmt(values.get('ssim_y'), 4)} |"
        )
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
