#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <mma.h>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/bfloat16.h>

using namespace nvcuda;

__global__ void peak_mma_kernel(float* out, int iters) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1, c2, c3;
    for (int i = 0; i < a.num_elements; ++i) { a.x[i] = __float2bfloat16(0.01f*(i+1)); b.x[i] = __float2bfloat16(0.02f*(i+1)); }
    #pragma unroll
    for (int i = 0; i < c0.num_elements; ++i) { c0.x[i]=0; c1.x[i]=0; c2.x[i]=0; c3.x[i]=0; }
    for (int it = 0; it < iters; ++it) {
        wmma::mma_sync(c0, a, b, c0);
        wmma::mma_sync(c1, a, b, c1);
        wmma::mma_sync(c2, a, b, c2);
        wmma::mma_sync(c3, a, b, c3);
    }
    float s = c0.x[0]+c1.x[0]+c2.x[0]+c3.x[0];
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}

template<int TM, int TN, int TK, int WM, int WN, int WK, int STAGES, int ALIGN>
void bench_cfg(const char* label, const std::vector<cutlass::bfloat16_t>& ha,
               const std::vector<cutlass::bfloat16_t>& hb, float* dc, size_t elems, int M, int N, int K) {
    using GemmT = cutlass::gemm::device::Gemm<
        cutlass::bfloat16_t, cutlass::layout::RowMajor,
        cutlass::bfloat16_t, cutlass::layout::ColumnMajor,
        float, cutlass::layout::RowMajor, float,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<TM, TN, TK>,
        cutlass::gemm::GemmShape<WM, WN, WK>,
        cutlass::gemm::GemmShape<16, 8, 16>,
        cutlass::epilogue::thread::LinearCombination<float, ALIGN, float, float>,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, STAGES, ALIGN, ALIGN>;
    cutlass::bfloat16_t *da, *db;
    cudaMalloc(&da, ha.size()*2); cudaMalloc(&db, hb.size()*2);
    cudaMemcpy(da, ha.data(), ha.size()*2, cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb.data(), hb.size()*2, cudaMemcpyHostToDevice);
    GemmT gemm;
    typename GemmT::Arguments args(cutlass::gemm::GemmCoord(M,N,K),
        {da,K},{db,K},{dc,N},{dc,N},{1.0f,0.0f});
    cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int i=0;i<10;++i) { cutlass::Status st=gemm(args); if(st!=cutlass::Status::kSuccess){printf("FAIL %s st=%d\n",label,(int)st); goto done;} }
    cudaDeviceSynchronize();
    cudaEventRecord(e0);
    for (int i=0;i<30;++i) gemm(args);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms=0; cudaEventElapsedTime(&ms,e0,e1); ms/=30.0f;
    double tf = 2.0*M*N*K/(ms*1e9);
    printf("M=%5d N=%5d K=%5d %-34s %7.3f ms  %7.2f TFLOPS\n",M,N,K,label,ms,tf);
done:
    cudaFree(da); cudaFree(db); cudaEventDestroy(e0); cudaEventDestroy(e1);
}

int main() {
    // Hardware BF16 wmma peak
    float* dp; cudaMalloc(&dp, 1024*4);
    for (int blocks : {36*4, 36*8}) {
        peak_mma_kernel<<<blocks,256>>>(dp, 10000); cudaDeviceSynchronize();
        cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventRecord(e0);
        peak_mma_kernel<<<blocks,256>>>(dp, 100000);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms,e0,e1);
        // blocks * (256/32 warps) * iters * 4 mma * (2*16*16*16) flops
        double flops = double(blocks)*8.0*100000.0*4.0*(2.0*16*16*16);
        printf("WMMA peak blocks=%d: %.2f TFLOPS (%.3f ms)\n", blocks, flops/(ms*1e9), ms);
    }

    int shapes[][3] = {{2400,3072,3072},{2400,9216,3072},{2400,14336,3072},{2400,3072,14336},{7200,9216,3072}};
    for (auto& s : shapes) {
        int M=s[0],N=s[1],K=s[2];
        size_t asz=(size_t)M*K, bsz=(size_t)N*K;
        std::vector<cutlass::bfloat16_t> ha(asz), hb(bsz);
        for (size_t i=0;i<asz;++i) ha[i]=cutlass::bfloat16_t(0.01f*float((i*131)%97-48));
        for (size_t i=0;i<bsz;++i) hb[i]=cutlass::bfloat16_t(0.01f*float((i*71)%89-44));
        float* dc; cudaMalloc(&dc,(size_t)M*N*4); cudaMemset(dc,0,(size_t)M*N*4);
        bench_cfg<128,128,32,64,64,32,3,8>("tile128x128x32 w64x64 s3 (cur)",ha,hb,dc,(size_t)M*N,M,N,K);
        bench_cfg<128,256,32,64,64,32,3,8>("tile128x256x32 w64x64 s3",ha,hb,dc,(size_t)M*N,M,N,K);
        bench_cfg<256,128,32,64,64,32,3,8>("tile256x128x32 w64x64 s3",ha,hb,dc,(size_t)M*N,M,N,K);
        bench_cfg<128,128,32,32,64,32,4,8>("tile128x128x32 w32x64 s4",ha,hb,dc,(size_t)M*N,M,N,K);
        bench_cfg<128,128,64,64,64,64,3,8>("tile128x128x64 w64x64 s3",ha,hb,dc,(size_t)M*N,M,N,K);
        bench_cfg<64,128,32,32,64,32,3,8>("tile64x128x32 w32x64 s3",ha,hb,dc,(size_t)M*N,M,N,K);
        bench_cfg<64,256,32,32,64,32,3,8>("tile64x256x32 w32x64 s3",ha,hb,dc,(size_t)M*N,M,N,K);
        bench_cfg<128,64,32,32,32,32,3,8>("tile128x64x32 w32x32 s3",ha,hb,dc,(size_t)M*N,M,N,K);
        cudaFree(dc);
    }
    return 0;
}
