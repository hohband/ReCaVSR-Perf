"""Build FP32-scale group-quantized (G128) INT8 weights from an exported BF16 pack.

Produces patched_weights.bin with the same binary layout/offsets as the export_b1_vk_pack.py output,
but quantizes q using float32 scale (mx/127) (matching CUDA sim-int8 semantics) and writes the exact
float32 scales used for both quantization and dequantization.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", type=Path, default=ROOT / "vulkan_executor/pack_b1_lq",
                    help="Directory containing export_b1_vk_pack.py --lq-int8 output (.json manifest and .bin blob)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    wdir = args.weights_dir
    jfiles = list(wdir.glob("*.json"))
    if not jfiles:
        raise SystemExit(f"No .json manifest in {wdir}")
    meta = json.loads(jfiles[0].read_text(encoding="utf-8"))
    # Prefer the weight json (has format RCVVKB1W1)
    wj = [p for p in jfiles if json.loads(p.read_text(encoding="utf-8")).get("format") == "RCVVKB1W1"][0]
    meta = json.loads(wj.read_text(encoding="utf-8"))
    bin_path = Path(str(wj.with_suffix("")) + ".bin")
    if not bin_path.exists():
        bin_path = next(wdir.glob("*.bin"))
    out_bin = args.out or (wdir / "patched_weights.bin")
    shutil.copyfile(bin_path, out_bin)

    info = json.loads((ROOT / "native_cuda/pack/pack_info.json").read_text(encoding="utf-8"))
    by = {e["name"]: e for e in info["entries"]}
    mm = np.memmap(ROOT / "native_cuda/pack/dit_bf16.pack", dtype=np.uint8, mode="r")
    scale_blob = bytearray()
    s_lines = []
    s_off = 0
    i8_entries = [e for e in meta["entries"] if e["kind"] == "i8w"]
    with open(out_bin, "r+b") as f:
        for e in i8_entries:
            nm = e["name"]
            se = by[nm]
            u = np.frombuffer(mm[se["offset"]:se["offset"] + se["bytes"]], dtype=np.uint16).reshape(se["shape"])
            f32 = (u.astype(np.uint32) << 16).view(np.float32)
            N, K = int(e["N"]), int(e["K"])
            bt = np.ascontiguousarray(f32.T).reshape(K // 128, 128, N)
            mx = np.max(np.abs(bt), axis=1)
            sc32 = (mx / np.float32(127.0)).astype(np.float32)
            q_new = np.clip(np.round(bt / np.maximum(sc32[:, None, :], np.float32(1e-12))), -127, 127).astype(np.int8).reshape(K, N)
            f.seek(e["offset"])
            f.write(q_new.tobytes())
            raw = sc32.tobytes()
            while s_off % 4:
                scale_blob.append(0)
                s_off += 1
            scale_blob += raw
            s_lines.append(f"{nm}.sc {s_off // 4}")
            s_off += len(raw)
    sdir = wdir / "scales32"
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "vk_scales_f32.bin").write_bytes(bytes(scale_blob))
    (sdir / "vk_scales_f32.txt").write_text("\n".join(s_lines) + "\n", encoding="utf-8")
    print(f"Wrote patched weights {out_bin} and FP32 scales {sdir} ({len(i8_entries)} tensors)")


if __name__ == "__main__":
    main()
