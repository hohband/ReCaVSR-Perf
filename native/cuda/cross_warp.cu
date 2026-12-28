#include "kernels.cuh"
#include <mma.h>
#include <cmath>
using namespace nvcuda;
namespace recavsr {
__device__ __forceinline float cwf(bf16 x){return __bfloat162float(x);}__device__ __forceinline bf16 cwb(float x){return __float2bfloat16_rn(x);}
__global__ void __launch_bounds__(512) cross_warp_kernel(const bf16*Q,const bf16*K,const bf16*V,bf16*O,int tokens){
  constexpr int D=128,H=24,BM=16,BN=64,WARPS=16;
  extern __shared__ char smem[];bf16*qbuf=(bf16*)smem;bf16*data=qbuf+WARPS*BM*D;
  float*mval=(float*)(data+BN*D),*lval=mval+WARPS*BM;
  int lane=threadIdx.x&31,warp=threadIdx.x>>5,m0=blockIdx.x*256,head=blockIdx.y,rbase=warp*16;
  bool active=m0+rbase<tokens;bf16*myq=qbuf+warp*BM*D,*myprob=qbuf+warp*BM*BN;
  for(int idx=threadIdx.x;idx<WARPS*BM*D/4;idx+=512){int e=idx*4,w=e/(BM*D),rem=e%(BM*D),r=rem/D,d=rem%D,t=m0+w*BM+r;
    if(t<tokens)*(uint2*)(qbuf+e)=*(const uint2*)(Q+((int64_t)t*H+head)*D+d);else*(uint2*)(qbuf+e)=make_uint2(0,0);}
  for(int idx=threadIdx.x;idx<WARPS*BM;idx+=512){mval[idx]=-INFINITY;lval[idx]=0;}__syncthreads();
  wmma::fragment<wmma::matrix_a,16,16,16,bf16,wmma::row_major>qa[8];wmma::fragment<wmma::accumulator,16,16,16,float>acc[8];
  for(int d=0;d<8;d++){wmma::load_matrix_sync(qa[d],myq+d*16,D);wmma::fill_fragment(acc[d],0);}__syncthreads();
  int group=lane>>2,tg=lane&3,rl=group,rh=group+8,tl=m0+rbase+rl,th=m0+rbase+rh;
  float scale=1.4426950408889634f/sqrtf((float)D);
  for(int k0=0;k0<512;k0+=BN){
    for(int idx=threadIdx.x;idx<BN*D/4;idx+=512){int e=idx*4,n=e/D,d=e%D;*(uint2*)(data+e)=*(const uint2*)(K+((int64_t)(k0+n)*H+head)*D+d);}
    __syncthreads();wmma::fragment<wmma::accumulator,16,16,16,float>sc[4];for(int z=0;z<4;z++)wmma::fill_fragment(sc[z],0);
    if(active)for(int d=0;d<8;d++)for(int z=0;z<4;z++){wmma::fragment<wmma::matrix_b,16,16,16,bf16,wmma::col_major>b;wmma::load_matrix_sync(b,data+z*16*D+d*16,D);wmma::mma_sync(sc[z],qa[d],b,sc[z]);}
    float oldl=mval[rbase+rl],oldh=mval[rbase+rh],mxl=oldl,mxh=oldh;
    if(active)for(int z=0;z<4;z++)for(int e=0;e<8;e++){bool high=e&2;bool good=high?th<tokens:tl<tokens;sc[z].x[e]=good?sc[z].x[e]*scale:-INFINITY;}
    if(active)for(int z=0;z<4;z++){mxl=fmaxf(mxl,fmaxf(fmaxf(sc[z].x[0],sc[z].x[1]),fmaxf(sc[z].x[4],sc[z].x[5])));mxh=fmaxf(mxh,fmaxf(fmaxf(sc[z].x[2],sc[z].x[3]),fmaxf(sc[z].x[6],sc[z].x[7])));}
    for(int d=1;d<4;d<<=1){mxl=fmaxf(mxl,__shfl_xor_sync(0xffffffff,mxl,d));mxh=fmaxf(mxh,__shfl_xor_sync(0xffffffff,mxh,d));}
    float cl=oldl==-INFINITY?0:exp2f(oldl-mxl),ch=oldh==-INFINITY?0:exp2f(oldh-mxh),sl=0,sh=0;
    if(active)for(int z=0;z<4;z++){sl+=exp2f(sc[z].x[0]-mxl)+exp2f(sc[z].x[1]-mxl)+exp2f(sc[z].x[4]-mxl)+exp2f(sc[z].x[5]-mxl);
      sh+=exp2f(sc[z].x[2]-mxh)+exp2f(sc[z].x[3]-mxh)+exp2f(sc[z].x[6]-mxh)+exp2f(sc[z].x[7]-mxh);}
    for(int d=1;d<4;d<<=1){sl+=__shfl_xor_sync(0xffffffff,sl,d);sh+=__shfl_xor_sync(0xffffffff,sh,d);}
    if(active&&tg==0){mval[rbase+rl]=mxl;mval[rbase+rh]=mxh;lval[rbase+rl]=lval[rbase+rl]*cl+sl;lval[rbase+rh]=lval[rbase+rh]*ch+sh;}
    if(active){for(int z=0;z<4;z++)for(int e=0;e<8;e++){bool high=e&2;int row=high?rh:rl,col=z*16+tg*2+(e&1)+((e&4)?8:0);float v=sc[z].x[e],mx=high?mxh:mxl;myprob[row*BN+col]=cwb(v==-INFINITY?0:exp2f(v-mx));}
      for(int z=0;z<8;z++)for(int e=0;e<8;e++)acc[z].x[e]*=(e&2)?ch:cl;}
    __syncthreads();for(int idx=threadIdx.x;idx<BN*D/4;idx+=512){int e=idx*4,n=e/D,d=e%D;*(uint2*)(data+e)=*(const uint2*)(V+((int64_t)(k0+n)*H+head)*D+d);}__syncthreads();
    if(active)for(int half=0;half<4;half++){wmma::fragment<wmma::matrix_a,16,16,16,bf16,wmma::row_major>pa;wmma::load_matrix_sync(pa,myprob+half*16,BN);
      for(int z=0;z<8;z++){wmma::fragment<wmma::matrix_b,16,16,16,bf16,wmma::row_major>vb;wmma::load_matrix_sync(vb,data+half*16*D+z*16,D);wmma::mma_sync(acc[z],pa,vb,acc[z]);}}__syncthreads();
  }
  if(active)for(int z=0;z<8;z++){float*tmp=(float*)myprob;__syncwarp();wmma::store_matrix_sync(tmp,acc[z],16,wmma::mem_row_major);__syncwarp();
    for(int idx=lane;idx<256;idx+=32){int r=idx/16,n=idx%16,t=m0+rbase+r;if(t<tokens)O[((int64_t)t*H+head)*D+z*16+n]=cwb(tmp[idx]/fmaxf(lval[rbase+r],1e-20f));}}
}
void cross_attention_warp(const bf16*q,const bf16*k,const bf16*v,bf16*o,int tokens,cudaStream_t s){
  constexpr int shared=16*16*128*2+64*128*2+2*16*16*4;static bool cfg=false;if(!cfg){cudaFuncSetAttribute(cross_warp_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);cfg=true;}
  dim3 grid((tokens+255)/256,24);cross_warp_kernel<<<grid,512,shared,s>>>(q,k,v,o,tokens);
}
} // namespace recavsr
