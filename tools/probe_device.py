"""Prints the properties of the CUDA device the executor runs on.

The cudaDeviceProp layout moved between CUDA releases, so the attributes that
matter are read through cudaDeviceGetAttribute instead.
"""

from __future__ import annotations

import ctypes

CUDART = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\cudart64_12.dll"

MULTIPROCESSOR_COUNT = 16
L2_CACHE_SIZE = 38
MAX_THREADS_PER_MULTIPROCESSOR = 39
SHARED_MEMORY_PER_MULTIPROCESSOR = 81
REGISTERS_PER_MULTIPROCESSOR = 82
CLOCK_RATE = 13
MEMORY_BUS_WIDTH = 37
MEMORY_CLOCK_RATE = 36


def main() -> None:
    lib = ctypes.CDLL(CUDART)
    name = ctypes.create_string_buffer(256)
    major = ctypes.c_int()
    minor = ctypes.c_int()
    lib.cudaGetDeviceProperties(None, 0)
    # cudaGetDeviceProperties fills a struct; use the attribute API for the rest.
    lib.cudaDeviceGetAttribute(ctypes.byref(major), 75, 0)
    lib.cudaDeviceGetAttribute(ctypes.byref(minor), 76, 0)

    def attr(code: int) -> int:
        value = ctypes.c_int()
        lib.cudaDeviceGetAttribute(ctypes.byref(value), code, 0)
        return value.value

    print(f"compute           {major.value}.{minor.value}")
    print(f"SMs               {attr(MULTIPROCESSOR_COUNT)}")
    print(f"L2                {attr(L2_CACHE_SIZE) / 1048576:.1f} MB")
    print(f"shared per SM     {attr(SHARED_MEMORY_PER_MULTIPROCESSOR)} bytes")
    print(f"regs per SM       {attr(REGISTERS_PER_MULTIPROCESSOR)}")
    print(f"warps per SM      {attr(MAX_THREADS_PER_MULTIPROCESSOR) // 32}")
    print(f"memory bus        {attr(MEMORY_BUS_WIDTH)} bit")
    print(f"memory clock      {attr(MEMORY_CLOCK_RATE) // 1000} MHz")


if __name__ == "__main__":
    main()
