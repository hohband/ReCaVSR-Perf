#include "kernels.cuh"
#include <cmath>
namespace recavsr {
__device__ __forceinline float mf(bf16 x){return __bfloat162float(x);}
__device__ __forceinline bf16 mb(float x){return __float2bfloat16_rn(x);}

__global__ void patch_noise_kernel(const float*n,bf16*o,int T){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=T*1200*192)return;
  int c=i%192,token=i/192;int cc=c/4,ph=(c/2)%2,pw=c%2;
  int y=token%1200/40,x=token%40,t=token/1200;
  int ly=(token%1200/40)*2+ph,lx=(token%40)*2+pw;
  o[i]=mb(n[((int64_t)(cc*T+t)*60+ly)*80+lx]);
}
void prepare_patch_noise(const float*n,bf16*o,int f,cudaStream_t s){int z=f*1200*192;patch_noise_kernel<<<(z+255)/256,256,0,s>>>(n,o,f);}
__global__ void patch_recycle_kernel(const bf16*r,bf16*o,int T){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=T*1200*192)return;
  int cc=(i%192)/4,ph=((i%192)/2)%2,pw=i%2,token=i/192,y=token%1200/40,x=token%40,t=token/1200;
  // The initial six-frame recycle is zero; later bodies use the previous two.
  bf16 v=mb(0);if(T==2){int ly=y*2+ph,lx=x*2+pw;v=r[((int64_t)(cc*T+t)*60+ly)*80+lx];}o[i]=v;
}
void prepare_patch_recycle(const bf16*r,bf16*o,int f,cudaStream_t s){int z=f*1200*192;patch_recycle_kernel<<<(z+255)/256,256,0,s>>>(r,o,f);}

__global__ void finish_dit_kernel(const bf16*p,const float*n,float*all,bf16*recycle,int step,int T){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=T*48*60*80)return;
  int lx=i%80,ly=(i/80)%60,c=(i/(80*60))%48,t=i/(80*60*48);
  int token=t*1200+(ly/2)*40+lx/2,pc=((ly%2)*2+(lx%2))*48+c;
  float pred=mf(p[(int64_t)token*192+pc]);float noise=n[((int64_t)(c*T+t)*60+ly)*80+lx];float result=noise-pred;
  int gt=step==0?t:6+(step-1)*2+t;all[((int64_t)(gt*48+c)*60+ly)*80+lx]=result;
  if(t>=T-2){int rt=t-(T-2);recycle[((int64_t)(c*2+rt)*60+ly)*80+lx]=mb(result);}
}
void finish_dit(const bf16*p,const float*n,float*a,bf16*r,int step,int f,cudaStream_t s){int z=f*48*60*80;finish_dit_kernel<<<(z+255)/256,256,0,s>>>(p,n,a,r,step,f);}

__global__ void pack_lr_kernel(const bf16*lq,bf16*out){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=61*4800*768)return;
  int c=i%768,token=i/768,y=token%4800/80,x=token%80,t=token/4800;
  int rgb=c/256,ph=(c%256)/16,pw=c%16;
  out[i]=lq[((int64_t)(t*960+y*16+ph)*1280+x*16+pw)*3+rgb];
}
void pack_lr_stem(const bf16*lq,bf16*out,cudaStream_t s){int z=61*4800*768;pack_lr_kernel<<<(z+255)/256,256,0,s>>>(lq,out);}

__global__ void flash_qkv_kernel(const bf16*x,const bf16*bias,bf16*q,bf16*k,bf16*v,int tokens){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=tokens*768)return;int c=i%768,t=i/768;float z=mf(x[i])+mf(bias[c]);
  if(c<512)q[(int64_t)t*512+c]=mb(z);else if(c<640)k[(int64_t)t*128+c-512]=mb(z);else v[(int64_t)t*128+c-640]=mb(z);
}
void prepare_flash_qkv(const bf16*x,const bf16*b,bf16*q,bf16*k,bf16*v,int t,cudaStream_t s){int z=t*768;flash_qkv_kernel<<<(z+255)/256,256,0,s>>>(x,b,q,k,v,t);}

__global__ void gather_group_kernel(const bf16*f,bf16*g,int step){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=4800*192)return;int c=i%192,token=i/192;
  int frame=c/48,cc=c%48,actual=step==0?0:(step-1)*4+1+frame;if(step==0)actual=0;
  g[i]=f[((int64_t)actual*4800+token)*48+cc];
}
void gather_lr_group(const bf16*f,bf16*g,int step,cudaStream_t s){int z=4800*192;gather_group_kernel<<<(z+255)/256,256,0,s>>>(f,g,step);}
__global__ void gather_late_kernel(const bf16*f,bf16*g){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=64*4800*48)return;int c=i%48,token=(i/48)%4800,t=i/(48*4800);
  int actual=t<4?0:t-3;g[i]=f[((int64_t)actual*4800+token)*48+c];
}
void gather_lr_late(const bf16*f,bf16*g,cudaStream_t s){int z=64*4800*48;gather_late_kernel<<<(z+255)/256,256,0,s>>>(f,g);}

__global__ void refinement_kernel(const bf16*t,const bf16*late,bf16*h,int step){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=4*4800*512)return;int c=i%512,token=i/512;
  int frame=token/4800,sp=token%4800;float a=mf(t[(int64_t)sp*2048+frame*512+c]);
  int lt=step*4+frame;float b=mf(late[((int64_t)lt*4800+sp)*512+c]);h[i]=mb(a+b);
}
void prepare_refinement(const bf16*t,const bf16*l,bf16*h,int step,cudaStream_t s){int z=4*4800*512;refinement_kernel<<<(z+255)/256,256,0,s>>>(t,l,h,step);}

__global__ void finish_decoder_kernel(const bf16*p,uint8_t*rgb,int step){
  int frames=step==0?1:4;if(blockIdx.x>=frames*960*1280*3)return;
  int i=blockIdx.x*256+threadIdx.x,c=i%3,x=(i/3)%1280,y=(i/3)/1280%960,local_t=(i/3)/1280/960;
  int source_t=step==0?3:local_t,out_t=step==0?0:(step-1)*4+1+local_t;
  int ph=y%16,pw=x%16,sp=(y/16)*80+x/16,pc=c*256+ph*16+pw;
  float v=mf(p[((int64_t)source_t*4800+sp)*768+pc]);v=fminf(1,fmaxf(-1,v));
  rgb[((int64_t)(out_t*960+y)*1280+x)*3+c]=(uint8_t)max(0,min(255,(int)rintf((v+1)*127.5f)));
}
void finish_decoder(const bf16*p,uint8_t*rgb,int step,cudaStream_t s){int frames=step==0?1:4,z=frames*960*1280*3;finish_decoder_kernel<<<z/256,256,0,s>>>(p,rgb,step);}
__global__ void latent_projection_kernel(const float*l,const float*m,const float*s,bf16*o){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=16*4800*48)return;int c=i%48,token=(i/48)%4800,t=i/(48*4800);
  o[i]=mb(l[((int64_t)t*48+c)*4800+token]*s[c]+m[c]);
}
void prepare_latent_projection(const float*l,const float*m,const float*s,bf16*o,cudaStream_t st){int z=16*4800*48;latent_projection_kernel<<<(z+255)/256,256,0,st>>>(l,m,s,o);}
__global__ void commit_cache_kernel(const bf16*k,const bf16*v,bf16*ck,bf16*cv,const int*src,int cap){
  int plane=blockIdx.y;if(plane>=cap||src[plane]<0)return;
  int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;if(i>=1200*3072)return;
  ck[(int64_t)plane*1200*3072+i]=k[(int64_t)src[plane]*1200*3072+i];
  cv[(int64_t)plane*1200*3072+i]=v[(int64_t)src[plane]*1200*3072+i];
}
void commit_dit_cache(const bf16*k,const bf16*v,bf16*ck,bf16*cv,const int*src,int cap,cudaStream_t s){
  if(cap) {dim3 g((1200*3072+255)/256,cap);commit_cache_kernel<<<g,256,0,s>>>(k,v,ck,cv,src,cap);}
}
__global__ void dit_temporal_kernel(bf16*q,bf16*k,int T,const int*pos,const float*cs,const float*sn){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=T*1200*24*22)return;
  int pair=i%22,head=(i/22)%24,token=i/(22*24),t=token/1200,p=pos[t];
  int64_t base=(int64_t)token*3072+head*128+pair*2;
  float c=cs[p*22+pair],s=sn[p*22+pair];
  for(int z=0;z<2;z++){bf16*x=z?k:q;float a=mf(x[base]),b=mf(x[base+1]);x[base]=mb(a*c-b*s);x[base+1]=mb(a*s+b*c);}
}
void apply_dit_temporal(bf16*q,bf16*k,int f,const int*p,const float*c,const float*s,cudaStream_t st){int z=f*1200*24*22;dit_temporal_kernel<<<(z+255)/256,256,0,st>>>(q,k,f,p,c,s);}
__global__ void decoder_rope_kernel(bf16*q,bf16*k,int T,int past,const float*cs,const float*sn){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=T*4800*8*32)return;int pair=i%32,head=(i/32)%8,token=i/(32*8),t=token/4800;
  int64_t qi=(int64_t)token*512+head*64+pair*2,ki=(int64_t)token*128+head*64+pair*2;
  int64_t ro=((int64_t)(past+t)*4800+token%4800)*64+pair*2;float c=cs[ro],s=sn[ro];
  float a=mf(q[qi]),b=mf(q[qi+1]);q[qi]=mb(a*c-b*s);q[qi+1]=mb(a*s+b*c);
  if(head<2){a=mf(k[ki]);b=mf(k[ki+1]);k[ki]=mb(a*c-b*s);k[ki+1]=mb(a*s+b*c);}
}
void apply_decoder_rope(bf16*q,bf16*k,int f,int past,const float*c,const float*s,cudaStream_t st){int z=f*4800*8*32;decoder_rope_kernel<<<(z+255)/256,256,0,st>>>(q,k,f,past,c,s);}
__global__ void decoder_rope_past_kernel(const bf16*in,bf16*out,int past,const float*cs,const float*sn){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=past*4800*2*32)return;int pair=i%32,head=(i/32)%2,token=i/(32*2),t=token/4800;
  int64_t idx=(int64_t)token*128+head*64+pair*2,ro=((int64_t)t*4800+token%4800)*64+pair*2;float c=cs[ro],s=sn[ro];
  float a=mf(in[idx]),b=mf(in[idx+1]);out[idx]=mb(a*c-b*s);out[idx+1]=mb(a*s+b*c);
}
void apply_decoder_rope_past(const bf16*in,bf16*out,int past,const float*c,const float*s,cudaStream_t st){int z=past*4800*2*32;decoder_rope_past_kernel<<<(z+255)/256,256,0,st>>>(in,out,past,c,s);}
} // namespace recavsr
