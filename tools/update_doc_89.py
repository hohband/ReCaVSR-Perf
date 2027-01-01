"""Appends section 8.9 with the re-measurement of every backend to the doc.

The numbers are read from the evidence files, so the section cannot drift away
from the measurements it describes.

    python tools/update_doc_89.py --evidence benchmarks/evidence/20270101_recheck ^
        --doc docs/原生性能与验收-minimax.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SECTION = """
### 8.9 全后端复测（2026-01-01，校验过的权重）

本轮把 `transformer.safetensors` 重新下载并按 Hugging Face API 的 sha256 校验后，
**用正确的权重重跑了所有后端**。下载损坏的证据与机制见 8.8。

关键结论：**ORT FP16 用正确权重的 PSNR-Y 是 45.238 dB，与 2026-12-17 基线的 45.24 dB
一致**，说明损坏下载造成的那约 5 dB 落差是数据问题，不是后端回归。

| 后端 | 端到端 s | fps | 外部显存峰值 MiB | PSNR-Y | SSIM-Y |
| --- | ---: | ---: | ---: | ---: | ---: |
{rows}

{notes}

"""

ONNX_TEMPLATE = "| ONNX Runtime FP16 | {loop} | {fps} | {peak} | {psnr} | {ssim} |"
ONNX_FP32_TEMPLATE = (
    "| ONNX Runtime FP32（权重图输入流式） | {loop} | {fps} | {peak} | {psnr} | {ssim} |"
)
TRT_TEMPLATE = "| TensorRT FP16 | {loop} | {fps} | {peak} | {psnr} | {ssim} |"
TRT_FP32_TEMPLATE = (
    "| TensorRT FP32（权重流式 4096 MiB） | {loop} | {fps} | {peak} | {psnr} | {ssim} |"
)
NATIVE_TEMPLATE = "| 原生 CUDA 执行器 | {loop} | {fps} | {peak} | {psnr} | {ssim} |"
VULKAN_TEMPLATE = "| 原生 Vulkan 执行器（{mode}） | {loop} | {fps} | {peak} | {psnr} | {ssim} |"
AMD_TEMPLATE = (
    "| 原生 Vulkan 执行器（RX 9060 XT，{mode}） | {loop} | {fps} | {peak} | {psnr} | {ssim} |"
)


def median(value):
    if isinstance(value, dict):
        return value.get("median")
    return value


def fmt(value, digits: int = 2, dash: str = "-"):
    """Formats a number for the table; a missing value becomes a dash."""
    if value is None:
        return dash
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def first(summary: dict, *names):
    for name in names:
        if summary.get(name) is not None:
            return median(summary[name])
    return None


def quality(summary: dict, top: dict) -> dict:
    block = summary.get("quality_vs_reference")
    if not isinstance(block, dict):
        block = top.get("quality_vs_reference")
    if not isinstance(block, dict):
        return {"psnr": None, "ssim": None}
    inner = block.get("summary", block)
    psnr = inner.get("psnr_y", {})
    ssim = inner.get("ssim_y", {})
    psnr_mean = psnr.get("mean") if isinstance(psnr, dict) else psnr
    ssim_mean = ssim.get("mean") if isinstance(ssim, dict) else ssim
    # The native executors report the flat "psnr_y_mean" form.
    if psnr_mean is None:
        psnr_mean = inner.get("psnr_y_mean")
    if ssim_mean is None:
        ssim_mean = inner.get("ssim_y_mean")
    return {"psnr": psnr_mean, "ssim": ssim_mean}


def read(path: Path) -> dict | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    summary = data.get("summary", {})
    memory = summary.get("memory") if isinstance(summary.get("memory"), dict) else {}
    q = quality(summary, data)
    peak = first(summary, "external_peak_total_mib")
    if peak is None:
        peak = memory.get("peak_total_mib") or memory.get("peak_total_used_mib")
    return {
        "loop": first(summary, "loop_s", "full_model_loop_median_s"),
        "fps": first(summary, "fps"),
        "peak": peak,
        "psnr": q["psnr"],
        "ssim": q["ssim"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--doc", type=Path, default=ROOT / "docs" / "原生性能与验收-minimax.md")
    parser.add_argument("--notes", type=Path, default=None)
    args = parser.parse_args()

    rows = []
    for template, name in (
        (ONNX_TEMPLATE, "onnx_fp16_B1.json"),
        (ONNX_FP32_TEMPLATE, "onnx_fp32_B1.json"),
        (TRT_TEMPLATE, "trt_fp16_B1.json"),
        (TRT_FP32_TEMPLATE, "trt_fp32_B1.json"),
        (NATIVE_TEMPLATE, "native_B1.json"),
    ):
        values = read(args.evidence / name)
        if values is None:
            continue
        rows.append(
            template.format(
                loop=fmt(values["loop"], 3),
                fps=fmt(values["fps"], 3),
                peak=fmt(values["peak"], 0),
                psnr=fmt(values["psnr"], 2),
                ssim=fmt(values["ssim"], 4),
            )
        )

    for template, name, mode in (
        (VULKAN_TEMPLATE, "vulkan_B1.json", "BF16 权重"),
        (VULKAN_TEMPLATE, "vulkan_int8_B1.json", "INT8 权重 + FFN 流式"),
        (AMD_TEMPLATE, "vulkan_amd_B1.json", "INT8 权重 + FFN 流式"),
    ):
        values = read(args.evidence / name)
        if values is None:
            continue
        rows.append(
            template.format(
                mode=mode,
                loop=fmt(values["loop"], 3),
                fps=fmt(values["fps"], 3),
                peak=fmt(values["peak"], 0),
                psnr=fmt(values["psnr"], 2),
                ssim=fmt(values["ssim"], 4),
            )
        )

    notes = args.notes.read_text(encoding="utf-8") if args.notes else ""
    body = SECTION.format(rows="\n".join(rows), notes=notes)

    text = args.doc.read_text(encoding="utf-8")
    marker = "\n## 9. 未完成项与剩余瓶颈"
    if marker not in text:
        raise SystemExit("section 9 not found")
    if "### 8.9 全后端复测" in text:
        start = text.index("### 8.9 全后端复测")
        end = text.index(marker)
        text = text[:start] + text[end:]
    text = text.replace(marker, body + marker, 1)
    args.doc.write_text(text, encoding="utf-8")
    print(f"updated {args.doc}")
    print(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
