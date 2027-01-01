import json
from pathlib import Path

base = Path("benchmarks/evidence/20261217_baseline")
for name in ("pytorch_B1", "onnx_fp16_B1", "onnx_fp32_B1", "trt_fp16_B1", "trt_fp32_B1"):
    path = base / f"{name}.json"
    if not path.is_file():
        continue
    data = json.loads(path.read_text(encoding="utf-8"))
    summary = data.get("summary", {})
    print("==", name)
    for key, value in summary.items():
        if isinstance(value, dict) and "median" in value:
            print("  %-28s median=%s" % (key, value["median"]))
        elif isinstance(value, (int, float)):
            print("  %-28s %s" % (key, value))
        else:
            print("  %-28s %s" % (key, type(value).__name__))
    quality = summary.get("quality_vs_reference")
    if quality:
        print("  quality keys:", list(quality.keys()))
