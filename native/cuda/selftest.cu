#include "kernels.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); std::exit(2);} } while(0)
using ::bf16;

int main() {
  int dev=0; CK(cudaSetDevice(dev));
  cudaDeviceProp p{}; CK(cudaGetDeviceProperties(&p,dev));
  std::printf("device=%s cc=%d.%d memory=%zuMiB runtime=%d\n",p.name,p.major,p.minor,p.totalGlobalMem>>20,[](){int v;cudaRuntimeGetVersion(&v);return v;}());
  if (p.major != 12 || p.minor != 0) { std::fprintf(stderr,"selftest currently targets sm_120\n"); return 3; }
  constexpr int M=1024,N=512,K=192;
  std::vector<bf16> a(M*K),b(N*K),bias(N),c(M*N);
  std::mt19937 rng(42); std::uniform_real_distribution<float> d(-1,1);
  for(auto &x:a)x=__float2bfloat16_rn(d(rng));
  for(auto &x:b)x=__float2bfloat16_rn(d(rng)*0.2f);
  for(auto &x:bias)x=__float2bfloat16_rn(d(rng));
  bf16 *da,*db,*dbias,*dc;
  CK(cudaMalloc(&da,a.size()*2));CK(cudaMalloc(&db,b.size()*2));CK(cudaMalloc(&dbias,bias.size()*2));CK(cudaMalloc(&dc,c.size()*2));
  CK(cudaMemcpy(da,a.data(),a.size()*2,cudaMemcpyHostToDevice));
  CK(cudaMemcpy(db,b.data(),b.size()*2,cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dbias,bias.data(),bias.size()*2,cudaMemcpyHostToDevice));
  recavsr::gemm(da,db,dbias,dc,M,N,K,recavsr::GemmEpilogue::None,0);
  CK(cudaGetLastError());CK(cudaMemcpy(c.data(),dc,c.size()*2,cudaMemcpyDeviceToHost));
  float max_abs=0,max_rel=0; int worst=0;
  for(int m=0;m<M;m++)for(int n=0;n<N;n++){
    float ref=__bfloat162float(bias[n]);
    for(int k=0;k<K;k++)ref+=__bfloat162float(a[m*K+k])*__bfloat162float(b[n*K+k]);
    float got=__bfloat162float(c[m*N+n]);float e=std::abs(got-ref);
    if(e>max_abs){max_abs=e;worst=m*N+n;}
    max_rel=std::max(max_rel,e/(1e-4f+std::abs(ref)));
  }
  std::printf("gemm max_abs=%g max_rel=%g worst=%d\n",max_abs,max_rel,worst);
  CK(cudaFree(da));CK(cudaFree(db));CK(cudaFree(dbias));CK(cudaFree(dc));
  if(max_abs>0.08f || max_rel>0.02f)return 4;

  constexpr int AH=4,AW=4,AT=2,AHEADS=24,AD=128,AN=AT*AH*AW;
  std::vector<bf16> q(AN*AHEADS*AD),k(q.size()),v(q.size()),o(q.size());
  for(auto &x:q)x=__float2bfloat16_rn(d(rng));for(auto &x:k)x=__float2bfloat16_rn(d(rng));
  for(auto &x:v)x=__float2bfloat16_rn(d(rng));
  CK(cudaMalloc(&da,q.size()*2));CK(cudaMalloc(&db,k.size()*2));CK(cudaMalloc(&dbias,v.size()*2));CK(cudaMalloc(&dc,o.size()*2));
  CK(cudaMemcpy(da,q.data(),q.size()*2,cudaMemcpyHostToDevice));CK(cudaMemcpy(db,k.data(),k.size()*2,cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dbias,v.data(),v.size()*2,cudaMemcpyHostToDevice));
  recavsr::LocalAttentionParams ap{};ap.q=da;ap.current_k=db;ap.current_v=dbias;ap.out=dc;
  ap.height=AH;ap.width=AW;ap.query_frames=AT;ap.past_capacity=0;ap.heads=AHEADS;ap.kv_heads=AHEADS;ap.dim=AD;
  ap.window_h=4;ap.window_w=4;recavsr::local_attention(ap,0);CK(cudaGetLastError());
  CK(cudaMemcpy(o.data(),dc,o.size()*2,cudaMemcpyDeviceToHost));
  max_abs=0;
  for(int t=0;t<AT;t++)for(int y=0;y<AH;y++)for(int x=0;x<AW;x++)for(int h=0;h<AHEADS;h++){
    int qi=t*AH*AW+y*AW+x;float ref[AD]={};float scores[AN];float mx=-1e30f,sum=0;
    for(int j=0;j<AN;j++){int jy=(j%(AH*AW))/AW,jx=j%AW;float s=-1e30f;
      if(std::abs(jy-y)<4&&std::abs(jx-x)<4){s=0;for(int z=0;z<AD;z++)s+=__bfloat162float(q[(qi*AHEADS+h)*AD+z])*__bfloat162float(k[(j*AHEADS+h)*AD+z]);s/=std::sqrt((float)AD);}
      scores[j]=s;mx=std::max(mx,s);}
    for(int j=0;j<AN;j++){float e=scores[j]<-1e20f?0:std::exp(scores[j]-mx);sum+=e;for(int z=0;z<AD;z++)ref[z]+=e*__bfloat162float(v[(j*AHEADS+h)*AD+z]);}
    for(int z=0;z<AD;z++){float got=__bfloat162float(o[(qi*AHEADS+h)*AD+z]);max_abs=std::max(max_abs,std::abs(got-ref[z]/sum));}
  }
  std::printf("local_attention max_abs=%g\n",max_abs);
  std::vector<bf16> ow(q.size());ap.out=dc;recavsr::local_attention_warp(ap,0);CK(cudaGetLastError());CK(cudaMemcpy(ow.data(),dc,ow.size()*2,cudaMemcpyDeviceToHost));
  float warp_max=0;for(size_t i=0;i<o.size();i++)warp_max=std::max(warp_max,std::abs(__bfloat162float(o[i])-__bfloat162float(ow[i])));
  std::printf("warp_attention_vs_reference_impl max_abs=%g\n",warp_max);
  CK(cudaFree(da));CK(cudaFree(db));CK(cudaFree(dbias));CK(cudaFree(dc));
  if(max_abs>0.04f)return 5;if(warp_max>0.04f)return 6;
  std::puts("SELFTEST_OK");return 0;
}
