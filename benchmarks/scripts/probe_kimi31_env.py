"""Record the actual Python and GPU environment for the independent rerun."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    packages = {}
    for name in (
        "torch",
        "numpy",
        "cv2",
        "av",
        "onnx",
        "onnxruntime",
        "safetensors",
        "diffusers",
        "triton",
        "tensorrt",
    ):
        try:
            module = importlib.import_module(name)
            packages[name] = {
                "version": getattr(module, "__version__", "unknown"),
                "path": getattr(module, "__file__", None),
            }
        except Exception as error:
            packages[name] = {"error": repr(error)}
    result = {
        "python": sys.version,
        "executable": sys.executable,
        "prefix": sys.prefix,
        "cwd": os.getcwd(),
        "platform": platform.platform(),
        "packages": packages,
    }
    try:
        recavsr = importlib.import_module("recavsr_infer")
        result["recavsr_infer"] = str(Path(recavsr.__file__).resolve())
    except Exception as error:
        result["recavsr_infer_error"] = repr(error)
    try:
        import torch

        result["torch_cuda"] = torch.version.cuda
        result["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            prop = torch.cuda.get_device_properties(0)
            result["gpu"] = {
                "name": torch.cuda.get_device_name(0),
                "capability": list(torch.cuda.get_device_capability(0)),
                "total_mib": prop.total_memory / 2**20,
                "multi_processor_count": prop.multi_processor_count,
            }
            result["tf32"] = {
                "matmul_allow": torch.backends.cuda.matmul.allow_tf32,
                "cudnn_allow": torch.backends.cudnn.allow_tf32,
                "fp32_precision": torch.backends.cuda.matmul.fp32_precision,
            }
    except Exception as error:
        result["torch_gpu_error"] = repr(error)
    try:
        import onnxruntime as ort

        result["ort_providers"] = ort.get_available_providers()
    except Exception:
        pass
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
