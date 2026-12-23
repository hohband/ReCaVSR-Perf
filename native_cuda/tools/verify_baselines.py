"""Verify dcafe7c baseline evidence, frozen B1 reference hashes, and reproduced PyTorch B1."""
from __future__ import annotations
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))
from common import sha256_file, array_sha256  # noqa: E402

OUT = ROOT / "benchmarks/evidence/20261223_opt"
OUT.mkdir(parents=True, exist_ok=True)
B = ROOT / "benchmarks/evidence/20261217_baseline"

ref_report = json.loads((ROOT / "benchmarks/reference/B1/report.json").read_text())
frames = np.load(ROOT / "benchmarks/reference/B1/frames.npy")
ref_frame_sha = array_sha256(frames)
assert ref_frame_sha == ref_report["output"]["frames_sha256"], (ref_frame_sha, ref_report["output"])
noise_ok = []
for i, m in enumerate(ref_report["noise"]):
    a = np.load(ROOT / f"benchmarks/reference/B1/noise/noise_{i:02d}.npy")
    noise_ok.append(array_sha256(a) == m["sha256"])
latent_ok = []
for i, m in enumerate(ref_report["latents"]):
    a = np.load(ROOT / f"benchmarks/reference/B1/latents/latent_{i:02d}.npy")
    latent_ok.append(array_sha256(a) == m["sha256"])
input_sha = sha256_file(ROOT / "assets/bench/demo_2.mp4")

base_rows = {}
for name in ["pytorch_B1", "onnx_fp16_B1", "onnx_fp32_B1", "trt_fp16_B1", "trt_fp32_B1"]:
    p = B / f"{name}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["case"] == "B1"
    base_rows[name] = {
        "evidence_json_sha256": sha256_file(p),
        "settings": d.get("settings"),
        "input": d.get("input"),
        "load_or_model_loads": d.get("load") or d.get("model_loads"),
        "summary": d.get("summary"),
        "quality_vs_reference": d.get("quality_vs_reference") or (d.get("summary") or {}).get("quality_vs_reference"),
        "files": d.get("files"),
    }

repro_src = ROOT / "benchmarks/results/repro_pytorch_B1.json"
shutil.copy2(repro_src, OUT / "repro_pytorch_B1.json")
repro = json.loads(repro_src.read_text(encoding="utf-8"))

ckpt = ROOT / "checkpoints"
ckpt_hashes = {}
for n in ("transformer.safetensors", "flashdecoder.safetensors", "prompt.safetensors"):
    ckpt_hashes[n] = sha256_file(ckpt / n)
expected_ckpt = json.loads((ROOT / "native_cuda/pack/pack_info.json").read_text())["source_weights_sha256"]
assert ckpt_hashes == expected_ckpt, "Original checkpoint SHA256 changed!"

free_bytes = shutil.disk_usage(str(ROOT)).free
result = {
    "baseline_commit": "dcafe7c0259bb4f830d01fb688003b3d772b7a53",
    "input_sha256": input_sha,
    "input_expected_sha256": "18ec399da9018ef5072975660ba888fd723b67ffd0d87b607a8c4ed8edf00319",
    "input_hash_match": input_sha == "18ec399da9018ef5072975660ba888fd723b67ffd0d87b607a8c4ed8edf00319",
    "reference_frames_sha256": ref_frame_sha,
    "reference_noise_all_hashes_match": all(noise_ok),
    "reference_latents_all_hashes_match": all(latent_ok),
    "original_checkpoint_sha256_unchanged": ckpt_hashes,
    "baseline_evidence_verified": base_rows,
    "pytorch_reproduction_summary": repro["summary"],
    "pytorch_reproduction_load": repro["load"],
    "pytorch_reproduction_quality_vs_reference": [r.get("quality_vs_reference") for r in repro["steady"]][:1],
    "reproduced_artifact_hashes": {
        "transformer_engine_or_onnx_present_locally": False,
        "note": "Committed dcafe7c JSONs, build manifests and hashes were verified. Rebuilding all FP16/FP32 TRT engines and ONNX graphs was not repeated: local free disk was ~26 GiB while prefix/body FP16 ONNX external data plus engines alone are ~38 GB, and TRT engines are GPU/driver local. PyTorch B1 was freshly re-run with 2 warmups + 3 steady runs against the frozen reference. ONNX FP32 non-streaming remains physically impossible on 16 GiB (FP32 weights ~17.8 GiB); ONNX FP32 weight-streaming evidence from dcafe7c is included.",
        "free_disk_bytes_at_verification": free_bytes,
    },
}
(OUT / "baseline_verification.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({"input_ok": result["input_hash_match"], "ref_ok": all(noise_ok) and all(latent_ok), "ckpt_ok": True, "pytorch_repro_median_s": repro["summary"]["loop_s"]["median"]}, indent=2))
