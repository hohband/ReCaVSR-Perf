#include "kernels.cuh"
#include <mma.h>
#include <cmath>
using namespace nvcuda;
namespace recavsr {
__device__ __forceinline float g128f(bf16 x){return __bfloat162float(x);}
__device__ __forceinline bf16 g128b(float x){return __float2bfloat16_rn(x);}
__device__ __forceinline float g128gelu(float x){return .5f*x*(1+tanhf(.7978845608028654f*(x+.044715f*x*x*x)));}
extern "C" __global__ void __launch_bounds__(256) gemm128_kernel(
  const bf16* __restrict__ A,const bf16* __restrict__ B,const bf16* __restrict__ bias,bf16* __restrict__ C,
  int M,int N,int K,int epilogue){
  constexpr int BM=128,BN=128,BK=32,LD=40;
  extern __shared__ char smem[]; // union: AB 20 KiB or C 64 KiB
  bf16*sa=(bf16*)smem;bf16*sb=sa+BM*LD;float*sc=(float*)smem;
  int tid=threadIdx.x,warp=tid>>5,wm=(warp>>1)*32,wn=(warp&1)*64;
  int m0=blockIdx.y*BM,n0=blockIdx.x*BN;
  wmma::fragment<wmma::accumulator,16,16,16,float>acc[2][4];
  for(int i=0;i<2;i++)for(int j=0;j<4;j++)wmma::fill_fragment(acc[i][j],0);
  for(int k0=0;k0<K;k0+=BK){
    for(int idx=tid*8;idx<BM*BK;idx+=256*8){int r=idx/BK,k=idx%BK;
      for(int z=0;z<8;z++){int gm=m0+r,gk=k0+k+z;sa[r*LD+k+z]=(gm<M&&gk<K)?A[(int64_t)gm*K+gk]:g128b(0);}}
    for(int idx=tid*8;idx<BN*BK;idx+=256*8){int r=idx/BK,k=idx%BK;
      for(int z=0;z<8;z++){int gn=n0+r,gk=k0+k+z;sb[r*LD+k+z]=(gn<N&&gk<K)?B[(int64_t)gn*K+gk]:g128b(0);}}
    __syncthreads();
    for(int kk=0;kk<BK;kk+=16){
      wmma::fragment<wmma::matrix_a,16,16,16,bf16,wmma::row_major>a[2];
      wmma::fragment<wmma::matrix_b,16,16,16,bf16,wmma::col_major>b[4];
      for(int i=0;i<2;i++)wmma::load_matrix_sync(a[i],sa+(wm+i*16)*LD+kk,LD);
      for(int j=0;j<4;j++)wmma::load_matrix_sync(b[j],sb+(wn+j*16)*LD+kk,LD);
      for(int i=0;i<2;i++)for(int j=0;j<4;j++)wmma::mma_sync(acc[i][j],a[i],b[j],acc[i][j]);
    }
    __syncthreads();
  }
  for(int i=0;i<2;i++)for(int j=0;j<4;j++)wmma::store_matrix_sync(sc+(wm+i*16)*BN+wn+j*16,acc[i][j],BN,wmma::mem_row_major);
  __syncthreads();
  for(int idx=tid;idx<BM*BN;idx+=256){int r=idx/BN,n=idx%BN,gm=m0+r,gn=n0+n;
    if(gm<M&&gn<N){float x=sc[idx];if(bias)x+=g128f(bias[gn]);if(epilogue==1)x=g128gelu(x);else if(epilogue==2)x=x/(1+expf(-x));C[(int64_t)gm*N+gn]=g128b(x);}}
}
void gemm128(const bf16*a,const bf16*b,const bf16*bias,bf16*c,int m,int n,int k,GemmEpilogue ep,cudaStream_t s){
  constexpr int shared=128*128*4;static bool configured=false;if(!configured){cudaFuncSetAttribute(gemm128_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);configured=true;}
  dim3 grid((n+127)/128,(m+127)/128);gemm128_kernel<<<grid,256,shared,s>>>(a,b,bias,c,m,n,k,(int)ep);
}
} // namespace recavsr
