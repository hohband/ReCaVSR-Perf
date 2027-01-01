// The INT8 weight GEMM lives in kern_gemm.hpp, next to the BF16 one, because
// the GEMM wrapper switches between the two depending on the weight format.
#pragma once

#include "rcsrvk/kern_gemm.hpp"
