#include "kernels.cuh"
#include <mma.h>
#include <cmath>
using namespace nvcuda;
namespace recavsr {
__device__ __forceinline float wgf(bf16 x){return __bfloat162float(x);}__device__ __forceinline bf16 wgb(float x){return __float2bfloat16_rn(x);}
__device__ __forceinline float wgg(float x){return .5f*x*(1+tanhf(.7978845608028654f*(x+.044715f*x*x*x)));}
__global__ void __launch_bounds__(512) gemm_ultra_kernel(const bf16*A,const bf16*B,const bf16*bias,bf16*C,int M,int N,int K,int ep){
  constexpr int BM=64,BN=256,BK=32,LD=40;extern __shared__ char smem[];bf16*sa=(bf16*)smem;bf16*sb=sa+BM*LD;float*sc=(float*)smem;
  int tid=threadIdx.x,warp=tid>>5,wm=(warp>>3)*32,wn=(warp&7)*32,m0=blockIdx.y*BM,n0=blockIdx.x*BN;
  wmma::fragment<wmma::accumulator,16,16,16,float>acc[2][2];for(int i=0;i<2;i++)for(int j=0;j<2;j++)wmma::fill_fragment(acc[i][j],0);
  for(int k0=0;k0<K;k0+=BK){
    for(int idx=tid*8;idx<BM*BK;idx+=4096){int r=idx/BK,k=idx%BK;for(int z=0;z<8;z++){int gm=m0+r,gk=k0+k+z;sa[r*LD+k+z]=(gm<M&&gk<K)?A[(int64_t)gm*K+gk]:wgb(0);}}
    for(int idx=tid*8;idx<BN*BK;idx+=4096){int r=idx/BK,k=idx%BK;for(int z=0;z<8;z++){int gn=n0+r,gk=k0+k+z;sb[r*LD+k+z]=(gn<N&&gk<K)?B[(int64_t)gn*K+gk]:wgb(0);}}
    __syncthreads();for(int kk=0;kk<BK;kk+=16){wmma::fragment<wmma::matrix_a,16,16,16,bf16,wmma::row_major>a[2];wmma::fragment<wmma::matrix_b,16,16,16,bf16,wmma::col_major>b[2];
      for(int i=0;i<2;i++){wmma::load_matrix_sync(a[i],sa+(wm+i*16)*LD+kk,LD);wmma::load_matrix_sync(b[i],sb+(wn+i*16)*LD+kk,LD);}
      for(int i=0;i<2;i++)for(int j=0;j<2;j++)wmma::mma_sync(acc[i][j],a[i],b[j],acc[i][j]);}__syncthreads();
  }
  for(int i=0;i<2;i++)for(int j=0;j<2;j++)wmma::store_matrix_sync(sc+(wm+i*16)*BN+wn+j*16,acc[i][j],BN,wmma::mem_row_major);__syncthreads();
  for(int idx=tid;idx<BM*BN;idx+=512){int r=idx/BN,n=idx%BN,gm=m0+r,gn=n0+n;if(gm<M&&gn<N){float x=sc[idx];if(bias)x+=wgf(bias[gn]);if(ep==1)x=wgg(x);else if(ep==2)x=x/(1+expf(-x));C[(int64_t)gm*N+gn]=wgb(x);}}
}
void gemm_ultra(const bf16*a,const bf16*b,const bf16*bias,bf16*c,int m,int n,int k,GemmEpilogue ep,cudaStream_t s){constexpr int shared=64*256*4;static bool cfg=false;if(!cfg){cudaFuncSetAttribute(gemm_ultra_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);cfg=true;}dim3 g((n+255)/256,(m+63)/64);gemm_ultra_kernel<<<g,512,shared,s>>>(a,b,bias,c,m,n,k,(int)ep);}
} // namespace recavsr
