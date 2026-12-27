#include "kernels.cuh"
#include <mma.h>
#include <cmath>
using namespace nvcuda;
namespace recavsr {
__device__ __forceinline float wgf(bf16 x){return __bfloat162float(x);}__device__ __forceinline bf16 wgb(float x){return __float2bfloat16_rn(x);}
__device__ __forceinline float wgg(float x){return .5f*x*(1+tanhf(.7978845608028654f*(x+.044715f*x*x*x)));}
__global__ void __launch_bounds__(256) gemm_wide_kernel(const bf16*A,const bf16*B,const bf16*bias,bf16*C,int M,int N,int K,int ep){
  constexpr int BM=64,BN=128,BK=64,LD=72;__shared__ union S{struct{bf16 a[BM*LD],b[BN*LD];}ab;float c[BM*BN];}s;
  int tid=threadIdx.x,warp=tid>>5,wm=(warp>>2)*32,wn=(warp&3)*32,m0=blockIdx.y*BM,n0=blockIdx.x*BN;
  wmma::fragment<wmma::accumulator,16,16,16,float>acc[2][2];for(int i=0;i<2;i++)for(int j=0;j<2;j++)wmma::fill_fragment(acc[i][j],0);
  for(int k0=0;k0<K;k0+=BK){
    for(int idx=tid*8;idx<BM*BK;idx+=2048){int r=idx/BK,k=idx%BK,gm=m0+r,gk=k0+k;
      if(gm<M&&gk+7<K)*(uint4*)(s.ab.a+r*LD+k)=*(const uint4*)(A+(int64_t)gm*K+gk);else for(int z=0;z<8;z++)s.ab.a[r*LD+k+z]=(gm<M&&gk+z<K)?A[(int64_t)gm*K+gk+z]:wgb(0);}
    for(int idx=tid*8;idx<BN*BK;idx+=2048){int r=idx/BK,k=idx%BK,gn=n0+r,gk=k0+k;
      if(gn<N&&gk+7<K)*(uint4*)(s.ab.b+r*LD+k)=*(const uint4*)(B+(int64_t)gn*K+gk);else for(int z=0;z<8;z++)s.ab.b[r*LD+k+z]=(gn<N&&gk+z<K)?B[(int64_t)gn*K+gk+z]:wgb(0);}
    __syncthreads();for(int kk=0;kk<BK;kk+=16){wmma::fragment<wmma::matrix_a,16,16,16,bf16,wmma::row_major>a[2];wmma::fragment<wmma::matrix_b,16,16,16,bf16,wmma::col_major>b[2];
      for(int i=0;i<2;i++){wmma::load_matrix_sync(a[i],s.ab.a+(wm+i*16)*LD+kk,LD);wmma::load_matrix_sync(b[i],s.ab.b+(wn+i*16)*LD+kk,LD);}
      for(int i=0;i<2;i++)for(int j=0;j<2;j++)wmma::mma_sync(acc[i][j],a[i],b[j],acc[i][j]);}__syncthreads();
  }
  for(int i=0;i<2;i++)for(int j=0;j<2;j++)wmma::store_matrix_sync(s.c+(wm+i*16)*BN+wn+j*16,acc[i][j],BN,wmma::mem_row_major);__syncthreads();
  for(int idx=tid;idx<BM*BN;idx+=256){int r=idx/BN,n=idx%BN,gm=m0+r,gn=n0+n;if(gm<M&&gn<N){float x=s.c[idx];if(bias)x+=wgf(bias[gn]);if(ep==1)x=wgg(x);else if(ep==2)x=x/(1+expf(-x));C[(int64_t)gm*N+gn]=wgb(x);}}
}
void gemm_wide(const bf16*a,const bf16*b,const bf16*bias,bf16*c,int m,int n,int k,GemmEpilogue ep,cudaStream_t s){dim3 g((n+127)/128,(m+63)/64);gemm_wide_kernel<<<g,256,0,s>>>(a,b,bias,c,m,n,k,(int)ep);}
} // namespace recavsr
