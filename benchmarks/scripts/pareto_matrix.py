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


def quality_of(summary: dict, data: dict | None = None) -> dict:
    """The quality block, which sits under a different name per backend."""
    quality = summary.get("quality_vs_reference")
    if not isinstance(quality, dict) and data is not None:
        quality = data.get("quality_vs_reference")
    if not isinstance(quality, dict):
        return {"psnr_y": None, "psnr_y_worst": None, "ssim_y": None}
    block = quality.get("summary", quality)
    psnr = block.get("psnr_y", {})
    ssim = block.get("ssim_y", {})
    if isinstance(psnr, dict):
        psnr_y = psnr.get("mean")
        psnr_y_worst = psnr.get("min")
    else:
        psnr_y = psnr
        psnr_y_worst = None
    if isinstance(ssim, dict):
        ssim_y = ssim.get("mean")
    else:
        ssim_y = ssim
    # The native executor reports the flat "psnr_y_mean" form.
    if psnr_y is None and "psnr_y_mean" in block:
        psnr_y = block.get("psnr_y_mean")
        psnr_y_worst = block.get("psnr_y_min")
    if ssim_y is None and "ssim_y_mean" in block:
        ssim_y = block.get("ssim_y_mean")
    return {"psnr_y": psnr_y, "psnr_y_worst": psnr_y_worst, "ssim_y": ssim_y}


def read_summary(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    summary = data.get("summary", {})
    memory = summary.get("memory") if isinstance(summary.get("memory"), dict) else {}
    return {
        "loop_s": first(summary, "loop_s", "full_model_loop_median_s"),
        "fps": first(summary, "fps"),
        "dit_s": first(summary, "dit_sum_s", "prefix_step_total_s"),
        "decoder_s": first(summary, "decoder_sum_s", "body_decoder_median_s"),
        "peak_mib": (
            first(summary, "external_peak_total_mib")
            or memory.get("peak_total_mib")
            or memory.get("peak_total_used_mib")
        ),
        **quality_of(summary, data),
    }


def native_summary(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    summary = data.get("summary", {})
    values = quality_of(summary, data)
    return {
        "loop_s": first(summary, "loop_s", "full_model_loop_median_s"),
        "fps": first(summary, "fps"),
        "dit_s": first(summary, "dit_sum_s"),
        "decoder_s": first(summary, "decoder_sum_s"),
        "peak_mib": first(summary, "external_peak_total_mib"),
        "psnr_y": values.get("psnr_y"),
        "psnr_y_worst": values.get("psnr_y_worst"),
        "ssim_y": values.get("ssim_y"),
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
    parser.add_argument(
        "--vulkan-amd",
        type=Path,
        default=None,
        help="evidence file of the Vulkan executor on the AMD target",
    )
    parser.add_argument("--vulkan-amd-label", default="原生 Vulkan 执行器（RX 9060 XT）")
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
    if args.vulkan_amd is not None and args.vulkan_amd.is_file():
        rows.append((args.vulkan_amd_label, native_summary(args.vulkan_amd)))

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
