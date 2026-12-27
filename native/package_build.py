"""Create and verify the small Windows native binary package (no model weights)."""
from __future__ import annotations
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build/kimi-b1-win64.zip"
MEMBERS = [
    (ROOT / "build/native-cuda/recavsr_cuda.exe", "bin/recavsr_cuda.exe"),
    (ROOT / "build/native-cuda/recavsr_cuda_selftest.exe", "bin/recavsr_cuda_selftest.exe"),
    (ROOT / "build/native-vulkan/recavsr_vulkan_probe.exe", "bin/recavsr_vulkan_probe.exe"),
    (ROOT / "build/native-vulkan/recavsr_vulkan_gemm_selftest.exe", "bin/recavsr_vulkan_gemm_selftest.exe"),
    (ROOT / "build/native-vulkan/gemm_selftest.spv", "shaders/gemm_selftest.spv"),
    (ROOT / "build/native-vulkan/gemm_fp32.spv", "shaders/gemm_fp32.spv"),
    (ROOT / "native/README.md", "README.md"),
    (ROOT / "native/run_cuda_fast.ps1", "run_cuda_fast.ps1"),
    (ROOT / "native/run_cuda_lowmem.ps1", "run_cuda_lowmem.ps1"),
    (ROOT / "native/run_cuda_quality.ps1", "run_cuda_quality.ps1"),
    (ROOT / "docs/原生性能与验收-kimi.md", "docs/原生性能与验收-kimi.md"),
    (ROOT / "LICENSE", "LICENSE"),
]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    manifest = {"files": []}
    for path, name in MEMBERS:
        if not path.is_file():
            raise FileNotFoundError(path)
        manifest["files"].append({"path": name, "bytes": path.stat().st_size, "sha256": sha(path)})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for path, name in MEMBERS:
            z.write(path, name)
        z.writestr("SHA256SUMS.json", json.dumps(manifest, indent=2, ensure_ascii=False))
        z.writestr("SHA256SUMS.txt", "".join(f"{x['sha256']}  {x['path']}\n" for x in manifest["files"]))
    with zipfile.ZipFile(OUT) as z:
        assert z.testzip() is None
        for item in manifest["files"]:
            data = z.read(item["path"])
            assert len(data) == item["bytes"]
            assert hashlib.sha256(data).hexdigest() == item["sha256"]
    result = {"zip": str(OUT), "bytes": OUT.stat().st_size, "sha256": sha(OUT), "members": len(manifest["files"]) + 2, "verified": True}
    (ROOT / "build/kimi-b1-win64.zip.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
