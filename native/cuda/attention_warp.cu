#include "kernels.cuh"
#include <mma.h>
#include <cmath>
using namespace nvcuda;
namespace recavsr {
__device__ __forceinline float waf(bf16 x){return __bfloat162float(x);}
__device__ __forceinline bf16 wab(float x){return __float2bfloat16_rn(x);}
struct WarpAlignParams{const int*slots,*past_pos,*qpos;const float*tcos,*tsin,*dcos,*dsin;int span,qframes,cap,heads,kv_heads,dim,tdim,wh,ww,H,W;};

template<int MAXD> __global__ void __launch_bounds__(512) local_attn_warp_kernel(
  const bf16*__restrict__ Q,const bf16*__restrict__ CK,const bf16*__restrict__ CV,
  const bf16*__restrict__ PK,const bf16*__restrict__ PV,bf16*__restrict__ OUT,WarpAlignParams p){
  constexpr int BM=16,BN=64,WARPS=16;
  extern __shared__ char smem[];
  bf16*qbuf=(bf16*)smem; // Q and later per-warp P share this allocation.
  bf16*data=(bf16*)((char*)smem+WARPS*BM*MAXD*2);
  float*mval=(float*)(data+BN*MAXD);float*lval=mval+WARPS*BM;
  const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
  const int tiles_x=(p.W+7)/8,spatial_tiles=((p.H+15)/16)*tiles_x;
  const int frame_tile=blockIdx.x/spatial_tiles,spatial_tile=blockIdx.x%spatial_tiles;
  const int y0=(spatial_tile/tiles_x)*16,x0=(spatial_tile%tiles_x)*8,head=blockIdx.y;
  const int rbase=warp*BM,qt=frame_tile*2+rbase/(16*8);const bool active=qt<p.qframes;
  bf16*myq=qbuf+warp*BM*MAXD;bf16*myprob=qbuf+warp*BM*BN;
  // Q load, identical geometry and RoPE boundaries to the production path.
  if(!p.dcos&&!p.tcos){for(int idx=threadIdx.x;idx<WARPS*BM*MAXD/4;idx+=512){int e=idx*4,w=e/(BM*MAXD),rem=e%(BM*MAXD),r=rem/MAXD,d=rem%MAXD;
    int rr=w*BM+r,frame=frame_tile*2+rr/(16*8),y=y0+(rr/8)%16,x=x0+rr%8;
    if(frame<p.qframes&&y<p.H&&x<p.W){int qi=(frame*p.span+y*p.W+x)*p.heads+head;*(uint2*)(qbuf+e)=*(const uint2*)(Q+(int64_t)qi*p.dim+d);}else*(uint2*)(qbuf+e)=make_uint2(0,0);}}
  else for(int idx=threadIdx.x;idx<WARPS*BM*MAXD;idx+=512){int w=idx/(BM*MAXD),rem=idx%(BM*MAXD),r=rem/MAXD,d=rem%MAXD;
    int rr=w*BM+r,frame=frame_tile*2+rr/(16*8),y=y0+(rr/8)%16,x=x0+rr%8;float v=0;
    if(frame<p.qframes&&y<p.H&&x<p.W){int qi=(frame*p.span+y*p.W+x)*p.heads+head;v=waf(Q[(int64_t)qi*p.dim+d]);
      if(p.dcos){int token=(frame+p.cap)*p.span+y*p.W+x,part=d^1;float vp=waf(Q[(int64_t)qi*p.dim+part]);float sign=(d&1)?1.0f:-1.0f;v=v*p.dcos[(int64_t)token*p.dim+d]+vp*p.dsin[(int64_t)token*p.dim+d]*sign;}
      else if(p.tcos&&d<p.tdim){int pos=p.qpos[frame],part=d^1;float vp=waf(Q[(int64_t)qi*p.dim+part]);float sign=(d&1)?1.0f:-1.0f;v=v*p.tcos[pos*(p.tdim/2)+d/2]+vp*p.tsin[pos*(p.tdim/2)+d/2]*sign;}}
    qbuf[idx]=wab(v);}
  for(int idx=threadIdx.x;idx<WARPS*BM;idx+=512){mval[idx]=-INFINITY;lval[idx]=0;}
  __syncthreads();
  wmma::fragment<wmma::matrix_a,16,16,16,bf16,wmma::row_major>qa[MAXD/16];
  wmma::fragment<wmma::accumulator,16,16,16,float>acc[MAXD/16];
  for(int d=0;d<MAXD/16;d++){wmma::load_matrix_sync(qa[d],myq+d*16,MAXD);wmma::fill_fragment(acc[d],0);}
  __syncthreads(); // all Q fragments consumed before qbuf becomes P
  const int rows=min(p.H,p.wh+15),cols=min(p.W,p.ww+7);
  const int base_y=p.dcos?y0-p.wh/2:min(max(y0-p.wh/2,0),p.H-min(p.H,p.wh));
  const int base_x=p.dcos?x0-p.ww/2:min(max(x0-p.ww/2,0),p.W-min(p.W,p.ww));
  const int key_count=rows*cols;
  const int group=lane>>2,tg=lane&3,rl=group,rh=group+8;
  const int rrl=rbase+rl,rrh=rbase+rh;
  const int fl=frame_tile*2+rrl/(16*8),fh=frame_tile*2+rrh/(16*8);
  const int yl=y0+(rrl/8)%16,xl=x0+rrl%8,yh=y0+(rrh/8)%16,xh=x0+rrh%8;
  const int topl=p.dcos?yl-p.wh/2:min(max(yl-p.wh/2,0),p.H-min(p.H,p.wh));
  const int toph=p.dcos?yh-p.wh/2:min(max(yh-p.wh/2,0),p.H-min(p.H,p.wh));
  const int leftl=p.dcos?xl-p.ww/2:min(max(xl-p.ww/2,0),p.W-min(p.W,p.ww));
  const int lefth=p.dcos?xh-p.ww/2:min(max(xh-p.ww/2,0),p.W-min(p.W,p.ww));
  const float scale=1.4426950408889634f/sqrtf((float)p.dim);
  for(int plane=0;plane<p.cap+p.qframes;plane++){
    bool past=plane<p.cap;int slot=past?(p.slots?p.slots[plane]:plane):plane-p.cap;if(slot<0)continue;
    const bf16*kbase=past?PK:CK;const bf16*vbase=past?PV:CV;
    int tpos=past?(p.past_pos?p.past_pos[plane]:plane):(p.qpos?p.qpos[slot]:slot);
    for(int k0=0;k0<key_count;k0+=BN){
      if(!p.dcos&&!p.tcos){for(int idx=threadIdx.x;idx<BN*MAXD/4;idx+=512){int e=idx*4,n=e/MAXD,d=e%MAXD,kk=k0+n,ky=base_y+kk/cols,kx=base_x+kk%cols;
        if(kk<key_count&&ky<p.H&&kx<p.W){int ki=(slot*p.span+ky*p.W+kx)*p.kv_heads+head/(p.heads/p.kv_heads);*(uint2*)(data+e)=*(const uint2*)(kbase+(int64_t)ki*p.dim+d);}else*(uint2*)(data+e)=make_uint2(0,0);}}
      else for(int idx=threadIdx.x;idx<BN*MAXD;idx+=512){int n=idx/MAXD,d=idx%MAXD,kk=k0+n,ky=base_y+kk/cols,kx=base_x+kk%cols;float kv=0;
        if(kk<key_count&&ky<p.H&&kx<p.W){int ki=(slot*p.span+ky*p.W+kx)*p.kv_heads+head/(p.heads/p.kv_heads);kv=waf(kbase[(int64_t)ki*p.dim+d]);
          if(p.dcos){int token=plane*p.span+ky*p.W+kx,part=d^1;float kp=waf(kbase[(int64_t)ki*p.dim+part]);float sign=(d&1)?1.0f:-1.0f;kv=kv*p.dcos[(int64_t)token*p.dim+d]+kp*p.dsin[(int64_t)token*p.dim+d]*sign;}
          else if(p.tcos&&d<p.tdim){int part=d^1;float kp=waf(kbase[(int64_t)ki*p.dim+part]);float sign=(d&1)?1.0f:-1.0f;kv=kv*p.tcos[tpos*(p.tdim/2)+d/2]+kp*p.tsin[tpos*(p.tdim/2)+d/2]*sign;}}
        data[idx]=wab(kv);}
      __syncthreads();
      wmma::fragment<wmma::accumulator,16,16,16,float>sc[4];for(int z=0;z<4;z++)wmma::fill_fragment(sc[z],0);
      if(active){for(int d=0;d<MAXD/16;d++)for(int z=0;z<4;z++){wmma::fragment<wmma::matrix_b,16,16,16,bf16,wmma::col_major>b;
        wmma::load_matrix_sync(b,data+z*16*MAXD+d*16,MAXD);wmma::mma_sync(sc[z],qa[d],b,sc[z]);}}
      // Apply scale/mask directly to accumulator elements.
      if(active){for(int z=0;z<4;z++)for(int e=0;e<8;e++){
        bool high=e&2;int row=high?rh:rl,col=z*16+tg*2+(e&1)+((e&4)?8:0),kk=k0+col,ky=base_y+kk/cols,kx=base_x+kk%cols;
        int frame=high?fh:fl,y=high?yh:yl,x=high?xh:xl,top=high?toph:topl,left=high?lefth:leftl;
        bool good=frame<p.qframes&&y<p.H&&x<p.W&&kk<key_count&&ky<p.H&&kx<p.W&&ky>=top&&ky<top+min(p.H,p.wh)&&kx>=left&&kx<left+min(p.W,p.ww);
        sc[z].x[e]=good?sc[z].x[e]*scale:-INFINITY;}}
      float oldl=mval[warp*BM+rl],oldh=mval[warp*BM+rh],mxl=oldl,mxh=oldh;
      if(active){for(int z=0;z<4;z++){mxl=fmaxf(mxl,fmaxf(fmaxf(sc[z].x[0],sc[z].x[1]),fmaxf(sc[z].x[4],sc[z].x[5])));
        mxh=fmaxf(mxh,fmaxf(fmaxf(sc[z].x[2],sc[z].x[3]),fmaxf(sc[z].x[6],sc[z].x[7])));}}
      for(int d=1;d<4;d<<=1){mxl=fmaxf(mxl,__shfl_xor_sync(0xffffffff,mxl,d));mxh=fmaxf(mxh,__shfl_xor_sync(0xffffffff,mxh,d));}
      float cl=oldl==-INFINITY?0:exp2f(oldl-mxl),ch=oldh==-INFINITY?0:exp2f(oldh-mxh),sl=0,sh=0;
      if(active){for(int z=0;z<4;z++){float a0=sc[z].x[0],a1=sc[z].x[1],a4=sc[z].x[4],a5=sc[z].x[5];
        float b0=sc[z].x[2],b1=sc[z].x[3],b6=sc[z].x[6],b7=sc[z].x[7];
        sl+=(a0==-INFINITY?0:exp2f(a0-mxl))+(a1==-INFINITY?0:exp2f(a1-mxl))+(a4==-INFINITY?0:exp2f(a4-mxl))+(a5==-INFINITY?0:exp2f(a5-mxl));
        sh+=(b0==-INFINITY?0:exp2f(b0-mxh))+(b1==-INFINITY?0:exp2f(b1-mxh))+(b6==-INFINITY?0:exp2f(b6-mxh))+(b7==-INFINITY?0:exp2f(b7-mxh));}}
      for(int d=1;d<4;d<<=1){sl+=__shfl_xor_sync(0xffffffff,sl,d);sh+=__shfl_xor_sync(0xffffffff,sh,d);}
      if(active&&tg==0){mval[warp*BM+rl]=mxl;mval[warp*BM+rh]=mxh;lval[warp*BM+rl]=lval[warp*BM+rl]*cl+sl;lval[warp*BM+rh]=lval[warp*BM+rh]*ch+sh;}
      if(active){for(int z=0;z<4;z++)for(int e=0;e<8;e++){bool high=e&2;int row=high?rh:rl,col=z*16+tg*2+(e&1)+((e&4)?8:0);float v=sc[z].x[e],mx=high?mxh:mxl;
        myprob[row*BN+col]=wab(v==-INFINITY?0:exp2f(v-mx));}
        for(int z=0;z<MAXD/16;z++)for(int e=0;e<8;e++){float c=(e&2)?ch:cl;acc[z].x[e]*=c;}}
      __syncthreads();
      for(int idx=threadIdx.x;idx<BN*MAXD/4;idx+=512){int e=idx*4,n=e/MAXD,d=e%MAXD,kk=k0+n,ky=base_y+kk/cols,kx=base_x+kk%cols;
        if(kk<key_count&&ky<p.H&&kx<p.W)*(uint2*)(data+e)=*(const uint2*)(vbase+((int64_t)((slot*p.span+ky*p.W+kx)*p.kv_heads+head/(p.heads/p.kv_heads))*p.dim+d));else*(uint2*)(data+e)=make_uint2(0,0);}
      __syncthreads();
      if(active)for(int half=0;half<4;half++){wmma::fragment<wmma::matrix_a,16,16,16,bf16,wmma::row_major>pa;wmma::load_matrix_sync(pa,myprob+half*16,BN);
        for(int z=0;z<MAXD/16;z++){wmma::fragment<wmma::matrix_b,16,16,16,bf16,wmma::row_major>vb;wmma::load_matrix_sync(vb,data+half*16*MAXD+z*16,MAXD);wmma::mma_sync(acc[z],pa,vb,acc[z]);}}
      __syncthreads();
    }
  }
  if(active)for(int z=0;z<MAXD/16;z++){float*tmp=(float*)myprob;__syncwarp();wmma::store_matrix_sync(tmp,acc[z],16,wmma::mem_row_major);__syncwarp();
    for(int idx=lane;idx<BM*16;idx+=32){int r=idx/16,n=idx%16,d=z*16+n,rr=rbase+r,frame=frame_tile*2+rr/(16*8),y=y0+(rr/8)%16,x=x0+rr%8;
      if(frame<p.qframes&&y<p.H&&x<p.W){int qi=(frame*p.span+y*p.W+x)*p.heads+head;OUT[(int64_t)qi*p.dim+d]=wab(tmp[idx]/fmaxf(lval[warp*BM+r],1e-20f));}}}
}

void local_attention_warp(const LocalAttentionParams&a,cudaStream_t stream){
  WarpAlignParams p{a.slots,a.past_positions,a.query_positions,a.temporal_cos,a.temporal_sin,a.decoder_cos,a.decoder_sin,a.height*a.width,a.query_frames,a.past_capacity,a.heads,a.kv_heads,a.dim,a.temporal_dim,a.window_h,a.window_w,a.height,a.width};
  const int shared=16*16*a.dim*2+64*a.dim*2+2*16*16*4;
  static bool c128=false,c64=false;dim3 grid(((a.query_frames+1)/2)*((a.height+15)/16)*((a.width+7)/8),a.heads);
  if(a.dim==128){if(!c128){cudaFuncSetAttribute(local_attn_warp_kernel<128>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);c128=true;}local_attn_warp_kernel<128><<<grid,512,shared,stream>>>(a.q,a.current_k,a.current_v,a.past_k,a.past_v,a.out,p);}
  else{if(!c64){cudaFuncSetAttribute(local_attn_warp_kernel<64>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);c64=true;}local_attn_warp_kernel<64><<<grid,512,shared,stream>>>(a.q,a.current_k,a.current_v,a.past_k,a.past_v,a.out,p);}
}
} // namespace recavsr
