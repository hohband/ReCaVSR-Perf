"""Shared utilities for ReCaVSR benchmark scripts."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CASES = {
    "B0": {
        "input": ROOT / "assets/bench/smoke_160x120_9f.mp4",
        "frames": 9,
        "out_h": 480,
        "out_w": 640,
    },
    "B1": {
        "input": ROOT / "assets/bench/demo_2.mp4",
        "frames": 61,
        "out_h": 960,
        "out_w": 1280,
    },
    "B2": {
        "input": ROOT / "assets/bench/video_0007.3gp",
        "frames": 61,
        "out_h": 576,
        "out_w": 704,
    },
    "B3": {
        "input": ROOT / "assets/bench/demo_111.mp4",
        "frames": 61,
        "out_h": 1808,
        "out_w": 1792,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(arr).tobytes())


def git_info() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.check_output(
                ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except Exception:
            return ""

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "status": run("status", "--porcelain"),
    }


def env_info() -> dict:
    info = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
    try:
        import torch

        info.update(
            {
                "torch": torch.__version__,
                "torch_cuda": torch.version.cuda,
                "cuda_available": torch.cuda.is_available(),
            }
        )
        if torch.cuda.is_available():
            prop = torch.cuda.get_device_properties(0)
            info.update(
                {
                    "gpu": torch.cuda.get_device_name(0),
                    "gpu_cc": f"{prop.major}.{prop.minor}",
                    "gpu_total_mib": prop.total_memory / 2**20,
                }
            )
    except Exception as error:  # pragma: no cover - diagnostic
        info["torch_error"] = repr(error)
    return info


def nvidia_smi_info() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,compute_cap,utilization.gpu,memory.used",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        return {"nvidia_smi": out}
    except Exception as error:
        return {"nvidia_smi_error": repr(error)}


def weights_manifest(model_dir: Path | None = None) -> dict:
    model_dir = model_dir or (ROOT / "checkpoints")
    names = [
        "transformer.safetensors",
        "flashdecoder.safetensors",
        "prompt.safetensors",
        "model_config.json",
        "flashdecoder_config.json",
        "vae_config.json",
    ]
    result = {}
    for name in names:
        path = model_dir / name
        if path.exists():
            result[name] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path)
                if path.name.endswith(".json")
                else sha256_file(path),
            }
    for name in ("input.py", "recavsr_infer/runtime/transformer.py"):
        path = ROOT / name
        if path.exists():
            result[name] = {"sha256": sha256_file(path)}
    for path in sorted((ROOT / "recavsr_infer").rglob("*.py")):
        key = str(path.relative_to(ROOT)).replace("\\", "/")
        result[key] = {"sha256": sha256_file(path)}
    for path in sorted((ROOT / "benchmarks/scripts").glob("*.py")):
        key = str(path.relative_to(ROOT)).replace("\\", "/")
        result[key] = {"sha256": sha256_file(path)}
    if "inference.py" not in result:
        result["inference.py"] = {"sha256": sha256_file(ROOT / "inference.py")}
    return result


def to_y(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def psnr(a: np.ndarray, b: np.ndarray, peak: float = 255.0) -> float:
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse == 0 else float(10.0 * np.log10(peak * peak / mse))


def ssim_y(a: np.ndarray, b: np.ndarray) -> float:
    """Y-channel SSIM: 11x11 Gaussian sigma=1.5, valid border crop."""
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    k = cv2.getGaussianKernel(11, 1.5)
    win = np.outer(k, k)
    f = lambda x: cv2.filter2D(x, -1, win, borderType=cv2.BORDER_REFLECT)
    mu1, mu2 = f(a), f(b)
    s11 = f(a * a) - mu1 * mu1
    s22 = f(b * b) - mu2 * mu2
    s12 = f(a * b) - mu1 * mu2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / (
        (mu1 * mu1 + mu2 * mu2 + c1) * (s11 + s22 + c2)
    )
    return float(m[5:-5, 5:-5].mean())


def metrics_pair(sr_u8: np.ndarray, ref_u8: np.ndarray) -> dict:
    sr = sr_u8.astype(np.float64)
    ref = ref_u8.astype(np.float64)
    diff = sr - ref
    return {
        "psnr_y": psnr(to_y(sr), to_y(ref)),
        "ssim_y": ssim_y(to_y(sr), to_y(ref)),
        "psnr_rgb": psnr(sr, ref),
        "mean_abs": float(np.mean(np.abs(diff))),
        "max_abs": float(np.max(np.abs(diff))),
    }


def compare_videos(candidate: np.ndarray, reference: np.ndarray) -> dict:
    """Per-frame metrics, mean/std, worst frame; arrays are [T,H,W,3] uint8."""
    if candidate.shape != reference.shape:
        return {
            "error": f"shape mismatch candidate={candidate.shape} reference={reference.shape}"
        }
    rows = [metrics_pair(candidate[i], reference[i]) for i in range(len(candidate))]
    summary = {}
    for key in ("psnr_y", "ssim_y", "psnr_rgb", "mean_abs", "max_abs"):
        vals = np.array([r[key] for r in rows], dtype=np.float64)
        summary[key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "worst_frame": int(np.argmin(vals)) if key != "max_abs" else int(np.argmax(vals)),
        }
    return {
        "frame_count": int(len(candidate)),
        "shape": list(candidate.shape),
        "summary": summary,
        "per_frame": rows,
    }


def load_png_sequence(directory: Path) -> np.ndarray:
    files = sorted(directory.glob("frame_*.png"))
    if not files:
        raise FileNotFoundError(f"No frame_*.png in {directory}")
    frames = []
    for path in files:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Unreadable frame: {path}")
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return np.stack(frames)


def save_png_sequence(directory: Path, frames: np.ndarray) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(frames):
        bgr = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2BGR)
        ok = cv2.imwrite(str(directory / f"frame_{i:04d}.png"), bgr)
        if not ok:
            raise RuntimeError(f"Failed to write frame {i}")
    with open(directory / "frames.sha256", "w", encoding="utf-8") as f:
        f.write(array_sha256(frames) + "\n")


class GPUMemorySampler:
    """Sample CUDA mem_get_info in a background thread (external memory usage)."""

    def __init__(self, interval: float = 0.05, device: int = 0):
        self.interval = interval
        self.device = device
        self.samples = []
        self._stop = threading.Event()
        self._thread = None
        self.total = None
        self.start_free = None
        self.start_used = None
        self.min_free = None
        self.max_used = None

    def _sample(self):
        import torch

        free, total = torch.cuda.mem_get_info(self.device)
        self.total = total
        used = total - free
        self.samples.append((time.perf_counter(), used))
        if self.start_free is None:
            self.start_free = free
            self.start_used = used
        self.min_free = free if self.min_free is None else min(self.min_free, free)
        self.max_used = used if self.max_used is None else max(self.max_used, used)

    def start(self):
        self._sample()
        self._stop.clear()

        def loop():
            while not self._stop.wait(self.interval):
                try:
                    self._sample()
                except Exception:
                    pass

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._sample()
        return self.report()

    def report(self) -> dict:
        if self.total is None:
            return {}
        return {
            "total_mib": self.total / 2**20,
            "start_used_mib": self.start_used / 2**20,
            "max_used_mib": self.max_used / 2**20,
            "min_free_mib": self.min_free / 2**20,
            "peak_used_delta_mib": (self.max_used - self.start_used) / 2**20,
            "peak_total_used_mib": (self.total - self.min_free) / 2**20,
            "samples": len(self.samples),
        }


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))
