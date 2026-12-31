"""Read a tensor straight out of an RCVSPK01 pack (diagnostic helper)."""

import json
import struct
from pathlib import Path

import numpy as np


def read_pack(path: Path):
    raw = path.read_bytes()
    magic, version, count = struct.unpack_from("<8sII", raw, 0)
    assert magic == b"RCVSPK01", magic
    index_offset, data_offset = struct.unpack_from("<qq", raw, 16)
    geom_count = struct.unpack_from("<q", raw, 32)[0]
    geometry = {}
    for i in range(geom_count):
        off = 40 + i * 40
        key = raw[off : off + 32].split(b"\x00")[0].decode()
        geometry[key] = struct.unpack_from("<q", raw, off + 32)[0]
    tensors = {}
    for i in range(count):
        entry = index_offset + i * 160
        name = raw[entry : entry + 96].split(b"\x00")[0].decode()
        dtype, ndim = struct.unpack_from("<II", raw, entry + 96)
        dims = struct.unpack_from("<5q", raw, entry + 104)
        offset, count_elems = struct.unpack_from("<qq", raw, entry + 144)
        tensors[name] = (dtype, dims[:ndim], data_offset + offset, count_elems)
    return geometry, tensors


def main() -> None:
    pack = Path(r"E:\ReCaVSR_minimax_01\pack\recavsr_b1.rcvspk")
    geometry, tensors = read_pack(pack)
    raw = pack.read_bytes()
    dtype, dims, offset, n = tensors["noise0"]
    print("noise0 dtype", dtype, "dims", dims, "offset", offset)
    data = np.frombuffer(raw, dtype=np.float32, count=n, offset=offset)
    frozen = np.load(r"E:\ReCaVSR_minimax_01\reference\B1\noise\noise_00.npy").reshape(-1)
    print("pack vs frozen max", np.abs(data - frozen).max(), "mismatch", int(np.count_nonzero(data != frozen)))
    print("pack[0][:4]", data[:4], "frozen[0][:4]", frozen[:4])
    dtype, dims, offset, n = tensors["dit.patch_emb.weight_gemm"]
    w = np.frombuffer(raw, dtype=np.float32, count=n, offset=offset).reshape(dims)
    print("weight_gemm", dims, "w[0][:4]", w[0, :4])


if __name__ == "__main__":
    main()
