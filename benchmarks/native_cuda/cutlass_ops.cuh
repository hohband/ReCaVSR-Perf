// CUTLASS BF16 GEMM/conv wrappers with fused bias epilogue (compile-time only dependency).
#pragma once
#include "native_common.cuh"
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/device/gemm_universal_with_broadcast.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/conv/kernel/default_conv2d_fprop_with_broadcast.h"
#include "cutlass/epilogue/thread/linear_combination_bias_elementwise.h"

using cutlass_bf16 = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using NHWC = cutlass::layout::TensorNHWC;
using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;

template <int Count>
struct BiasOnlyOp
    : cutlass::epilogue::thread::LinearCombinationBiasElementwise<
          cutlass_bf16, float, float, cutlass_bf16, cutlass_bf16, Count,
          cutlass::epilogue::thread::Identity<float>,
          cutlass::plus<float>, false> {
    using Base = cutlass::epilogue::thread::LinearCombinationBiasElementwise<
        cutlass_bf16, float, float, cutlass_bf16, cutlass_bf16, Count,
        cutlass::epilogue::thread::Identity<float>,
        cutlass::plus<float>, false>;
    CUTLASS_HOST_DEVICE BiasOnlyOp(typename Base::Params const& p) : Base(p) {}
};

using EpiBias = BiasOnlyOp<8>;
using Instr16x8x16 = cutlass::gemm::GemmShape<16, 8, 16>;

using BiasGemm = cutlass::gemm::device::GemmUniversalWithBroadcast<
    cutlass_bf16, Row, cutlass_bf16, Col, cutlass_bf16, Row, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    Instr16x8x16, EpiBias, Swizzle, 3>;

using BiasConvKernel = typename cutlass::conv::kernel::DefaultConv2dFpropWithBroadcast<
    cutlass_bf16, NHWC, cutlass_bf16, NHWC, cutlass_bf16, NHWC, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 64, 32>,
    cutlass::gemm::GemmShape<64, 32, 32>,
    Instr16x8x16, EpiBias, Swizzle, 3,
    cutlass::arch::OpMultiplyAdd,
    cutlass::conv::IteratorAlgorithm::kOptimized,
    cutlass::conv::StrideSupport::kStrided>::Kernel;
using BiasConv = cutlass::conv::device::ImplicitGemmConvolution<BiasConvKernel>;

// C[M,N] = A[M,K] * W[N,K]^T + bias[N], all BF16, FP32 accumulation.
inline void cutlass_gemm_bias(cudaStream_t stream,
                              const bf16* A, int M, int K,
                              const bf16* W, const bf16* bias,
                              bf16* C, int N) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    std::string prof_tag;
    if (g_prof) prof_tag = "gemm_M" + std::to_string(M) + "_N" + std::to_string(N) + "_K" + std::to_string(K);
    ProfScope pscope(g_prof ? prof_tag.c_str() : "", stream);
    auto gemm = std::make_unique<BiasGemm>();
    BiasGemm::Arguments args(
        cutlass::gemm::GemmUniversalMode::kGemm,
        {M, N, K}, 1,
        EpiBias::Params(1.f, 0.f),
        A, W, A /*C unused*/, C, (void*)const_cast<bf16*>(bias), nullptr,
        0, 0, 0, 0, 0, 0,
        K, K, N, N, 0, 0);
    CUTLASS_CHECK(gemm->can_implement(args));
    if (gemm->get_workspace_size(args) != 0) throw std::runtime_error("unexpected gemm workspace");
    CUTLASS_CHECK(gemm->initialize(args));
    CUTLASS_CHECK(gemm->run(stream));
}

// 2D NHWC conv (N=1) with bias: input [H,W,C] BF16, filter [K,3,3,C] NHWC,
// output [P,Q,K] BF16.
inline void cutlass_conv3x3_bias(cudaStream_t stream,
                                 const bf16* X, int H, int W, int C,
                                 const bf16* Wt, const bf16* bias,
                                 bf16* Y, int Kout, int stride, int padding) {
    std::string prof_tag;
    if (g_prof) prof_tag = "conv_C" + std::to_string(C) + "_K" + std::to_string(Kout) + "_s" + std::to_string(stride);
    ProfScope pscope(g_prof ? prof_tag.c_str() : "", stream);
    int P = (H + 2 * padding - 3) / stride + 1;
    int Q = (W + 2 * padding - 3) / stride + 1;
    cutlass::conv::Conv2dProblemSize problem(
        {1, H, W, C}, {Kout, 3, 3, C},
        {padding, padding, padding, padding},
        {stride, stride}, {1, 1}, {1, P, Q, Kout},
        cutlass::conv::Mode::kCrossCorrelation, 1);
    auto conv = std::make_unique<BiasConv>();
    BiasConv::Arguments args(
        problem,
        {(cutlass_bf16*)const_cast<bf16*>(X), NHWC::packed({1, H, W, C})},
        {(cutlass_bf16*)const_cast<bf16*>(Wt), NHWC::packed({Kout, 3, 3, C})},
        {(cutlass_bf16*)Y, NHWC::packed({1, P, Q, Kout})},
        {(cutlass_bf16*)Y, NHWC::packed({1, P, Q, Kout})},
        EpiBias::Params(1.f, 0.f),
        cutlass::conv::SplitKMode::kSerial,
        (void*)const_cast<bf16*>(bias));
    CUTLASS_CHECK(conv->can_implement(args));
    if (conv->get_workspace_size(args) != 0) throw std::runtime_error("unexpected conv workspace");
    CUTLASS_CHECK(conv->initialize(args));
    CUTLASS_CHECK(conv->run(stream));
}
