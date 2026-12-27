#include "kernels.cuh"
#include <mma.h>
#include <cmath>
using namespace nvcuda;
namespace recavsr {
__device__ __forceinline float cf(bf16 x){return __bfloat162float(x);}
__device__ __forceinline bf16 cb(float x){return __float2bfloat16_rn(x);}
__device__ __forceinline float csilu(float x){return x/(1.0f+expf(-x));}

__global__ void preprocess_kernel(const uint8_t* __restrict__ src,bf16* __restrict__ dst){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=61*960*1280*3)return;
  int c=i%3,x=(i/3)%1280,y=(i/3)/1280%960,t=(i/3)/1280/960;
  float fx=(x+0.5f)*0.25f-0.5f,fy=(y+0.5f)*0.25f-0.5f;
  int x0=(int)floorf(fx),y0=(int)floorf(fy);float ax=fx-x0,ay=fy-y0;
  int x1=x0+1,y1=y0+1;x0=max(0,min(319,x0));x1=max(0,min(319,x1));y0=max(0,min(239,y0));y1=max(0,min(239,y1));
  auto at=[&](int yy,int xx){return (float)src[((t*240+yy)*320+xx)*3+c];};
  float v=(at(y0,x0)*(1-ax)+at(y0,x1)*ax)*(1-ay)+(at(y1,x0)*(1-ax)+at(y1,x1)*ax)*ay;
  int u=(int)rintf(v);u=max(0,min(255,u));dst[i]=cb(u/127.5f-1.0f);
}
void preprocess_b1(const uint8_t*rgb,bf16*lq,cudaStream_t s){
  int n=61*960*1280*3;preprocess_kernel<<<(n+255)/256,256,0,s>>>(rgb,lq);
}

__global__ void channel_rms_silu_kernel(const bf16*x,const float*w,bf16*y,int C){
  int row=blockIdx.x,tid=threadIdx.x;__shared__ float red[256];float sum=0;
  for(int c=tid;c<C;c+=256){float v=cf(x[(int64_t)row*C+c]);sum+=v*v;}
  red[tid]=sum;__syncthreads();for(int d=128;d;d>>=1){if(tid<d)red[tid]+=red[tid+d];__syncthreads();}
  float scale=rsqrtf(red[0]/C+1e-6f);
  for(int c=tid;c<C;c+=256){int64_t i=(int64_t)row*C+c;float n=cf(x[i])*scale*w[c];y[i]=cb(csilu(cf(cb(n))));}
}
void channel_rms_silu(const bf16*x,const float*w,bf16*y,int r,int c,cudaStream_t s){
  channel_rms_silu_kernel<<<r,256,0,s>>>(x,w,y,c);
}

__device__ __forceinline bf16 virtual_a(const bf16*in,int level,int m,int k){
  if(level==1){
    constexpr int C=768,H=60,W=80;
    int kw=k%3;k/=3;int kh=k%3;k/=3;int kt=k%4;k/=4;int c=k;
    int ox=m%W,oy=(m/W)%H,ot=m/(H*W);
    int it=ot*2+kt-3,iy=oy+kh-1,ix=ox+kw-1;if(it<0)it=0;
    if(iy<0||iy>=H||ix<0||ix>=W)return cb(0);
    int ph=c%16,pw=0; // overwritten below; channel order is cRGB,ph,pw.
    int packed=c;int rgb=packed/256,rem=packed%256;ph=rem/16;pw=rem%16;
    int sy=iy*16+ph,sx=ix*16+pw;
    return in[((int64_t)(it*960+sy)*1280+sx)*3+rgb];
  }else{
    constexpr int C=2048,H=30,W=40,IH=60,IW=80;
    int kw=k%3;k/=3;int kh=k%3;k/=3;int kt=k%4;k/=4;int c=k;
    int ox=m%W,oy=(m/W)%H,ot=m/(H*W);
    int it=ot*2+kt-3,iy=oy*2+kh-1,ix=ox*2+kw-1;if(it<0)it=0;
    if(iy<0||iy>=IH||ix<0||ix>=IW)return cb(0);
    return in[((int64_t)(it*IH+iy)*IW+ix)*C+c];
  }
}

__global__ void __launch_bounds__(128) lq_conv_kernel(
    const bf16* __restrict__ IN,const bf16* __restrict__ B,const bf16* __restrict__ bias,
    bf16* __restrict__ C,int level){
  constexpr int BM=64,BN=64,BK=64,LD=72;
  __shared__ union S{struct{bf16 a[BM*LD],b[BN*LD];}ab;float c[BM*BN];}s;
  int tid=threadIdx.x,warp=tid>>5,wm=(warp>>1)*32,wn=(warp&1)*32;
  int M=level==1?31*60*80:16*30*40,N=level==1?2048:3072,K=level==1?768*36:2048*36;
  int m0=blockIdx.y*BM,n0=blockIdx.x*BN;
  wmma::fragment<wmma::accumulator,16,16,16,float>acc[2][2];
  for(int i=0;i<2;i++)for(int j=0;j<2;j++)wmma::fill_fragment(acc[i][j],0);
  for(int k0=0;k0<K;k0+=BK){
    for(int idx=tid*8;idx<BM*BK;idx+=1024){int r=idx/BK,k=idx%BK;
      for(int z=0;z<8;z++){int gm=m0+r;s.ab.a[r*LD+k+z]=gm<M?virtual_a(IN,level,gm,k0+k+z):cb(0);}}
    for(int idx=tid*8;idx<BN*BK;idx+=1024){int r=idx/BK,k=idx%BK;
      for(int z=0;z<8;z++){int gn=n0+r,gk=k0+k+z;s.ab.b[r*LD+k+z]=(gn<N&&gk<K)?B[(int64_t)gn*K+gk]:cb(0);}}
    __syncthreads();
    for(int kk=0;kk<BK;kk+=16){
      wmma::fragment<wmma::matrix_a,16,16,16,bf16,wmma::row_major>a[2];
      wmma::fragment<wmma::matrix_b,16,16,16,bf16,wmma::col_major>b[2];
      for(int i=0;i<2;i++){wmma::load_matrix_sync(a[i],s.ab.a+(wm+i*16)*LD+kk,LD);wmma::load_matrix_sync(b[i],s.ab.b+(wn+i*16)*LD+kk,LD);}
      for(int i=0;i<2;i++)for(int j=0;j<2;j++)wmma::mma_sync(acc[i][j],a[i],b[j],acc[i][j]);
    }__syncthreads();
  }
  for(int i=0;i<2;i++)for(int j=0;j<2;j++)wmma::store_matrix_sync(s.c+(wm+i*16)*BN+wn+j*16,acc[i][j],BN,wmma::mem_row_major);
  __syncthreads();for(int idx=tid;idx<BM*BN;idx+=128){int r=idx/BN,n=idx%BN,gm=m0+r,gn=n0+n;
    if(gm<M&&gn<N)C[(int64_t)gm*N+gn]=cb(s.c[idx]+cf(bias[gn]));}
}
__global__ void im2col_kernel(const bf16*in,bf16*out,int level,int m0,int mc){
  int K=level==1?768*36:2048*36;int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
  if(i<(int64_t)mc*K){int m=i/K,k=i%K;out[i]=virtual_a(in,level,m0+m,k);}
}
void lq_conv(const bf16*in,const bf16*w,const bf16*b,bf16*out,bf16*wa,bf16*wc,int level,cudaStream_t s){
  int M=level==1?31*60*80:16*30*40,N=level==1?2048:3072,K=level==1?768*36:2048*36;
  constexpr int CH=1024;
  for(int m0=0;m0<M;m0+=CH){int mc=min(CH,M-m0);int64_t count=(int64_t)mc*K;
    im2col_kernel<<<(count+255)/256,256,0,s>>>(in,wa,level,m0,mc);
    gemm(wa,w,b,wc,mc,N,K,GemmEpilogue::None,s);
    cudaMemcpyAsync(out+(int64_t)m0*N,wc,(size_t)mc*N*2,cudaMemcpyDeviceToDevice,s);
  }
}
} // namespace recavsr
