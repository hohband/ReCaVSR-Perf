#include "kernels.cuh"
#include <mma.h>
#include <cmath>

using namespace nvcuda;
namespace recavsr {
__device__ __forceinline float af(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline bf16 ab(float x) { return __float2bfloat16_rn(x); }

struct AlignParams {
  const int *slots, *past_pos, *qpos;
  const float *tcos, *tsin, *dcos, *dsin;
  int span, qframes, cap, heads, kv_heads, dim, tdim, wh, ww, H, W;
};

// One warp owns 16 queries on a 4x4 spatial tile. K/V tiles have 16 entries.
template<int MAXD> __global__ void __launch_bounds__(512) local_attn_kernel(
    const bf16* __restrict__ Q, const bf16* __restrict__ CK,
    const bf16* __restrict__ CV, const bf16* __restrict__ PK,
    const bf16* __restrict__ PV, bf16* __restrict__ OUT, AlignParams p) {
  constexpr int BM=16,BN=32,WARPS=16;
  extern __shared__ char smem[];
  float* scores=(float*)smem;
  bf16* qbuf=(bf16*)smem;
  bf16* data=(bf16*)((char*)smem+WARPS*BM*MAXD*2);
  bf16* prob=(bf16*)(data+BN*MAXD);
  float* mval=(float*)(prob+WARPS*BM*BN);         // 4*16
  float* lval=mval+WARPS*BM;                      // 4*16
  float* corr=lval+WARPS*BM;
  const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
  const int tiles_x=(p.W+7)/8,spatial_tiles=((p.H+15)/16)*tiles_x;
  const int frame_tile=blockIdx.x/spatial_tiles,spatial_tile=blockIdx.x%spatial_tiles;
  const int y0=(spatial_tile/tiles_x)*16,x0=(spatial_tile%tiles_x)*8,head=blockIdx.y;
  // Each warp owns 16 rows of a 4x8x2 query tile.
  const int rbase=warp*BM,qt=frame_tile*2+rbase/(16*8);const bool active=qt<p.qframes;
  const int qy0=y0+(rbase/8)%4,qx0=x0+rbase%8,qbase=qt*p.span;
  bf16* myq=qbuf+warp*BM*MAXD;float* myscore=scores+warp*BM*BN;bf16* myprob=prob+warp*BM*BN;
  if(!p.dcos&&!p.tcos){
    for(int idx=threadIdx.x;idx<WARPS*BM*MAXD/4;idx+=512){int e=idx*4,w=e/(BM*MAXD),rem=e%(BM*MAXD),r=rem/MAXD,d=rem%MAXD;
      int rr=w*BM+r,frame=frame_tile*2+rr/(16*8),y=y0+(rr/8)%16,x=x0+rr%8;
      if(frame<p.qframes&&y<p.H&&x<p.W){int qi=(frame*p.span+y*p.W+x)*p.heads+head;*(uint2*)(qbuf+e)=*(const uint2*)(Q+(int64_t)qi*p.dim+d);}else*(uint2*)(qbuf+e)=make_uint2(0,0);}
  }else for(int idx=threadIdx.x;idx<WARPS*BM*MAXD;idx+=512){
    int w=idx/(BM*MAXD),rem=idx%(BM*MAXD),r=rem/MAXD,d=rem%MAXD;
    int rr=w*BM+r,frame=frame_tile*2+rr/(16*8),y=y0+(rr/8)%16,x=x0+rr%8;float v=0;
    if(frame<p.qframes&&y<p.H&&x<p.W){int qi=(frame*p.span+y*p.W+x)*p.heads+head;v=af(Q[(int64_t)qi*p.dim+d]);
      if(p.dcos){int token=(frame+p.cap)*p.span+y*p.W+x,part=d^1;float vp=af(Q[(int64_t)qi*p.dim+part]);float sign=(d&1)?1.0f:-1.0f;
        v=v*p.dcos[(int64_t)token*p.dim+d]+vp*p.dsin[(int64_t)token*p.dim+d]*sign;
      }else if(p.tcos&&d<p.tdim){int pos=p.qpos[frame],part=d^1;float vp=af(Q[(int64_t)qi*p.dim+part]);float sign=(d&1)?1.0f:-1.0f;
        v=v*p.tcos[pos*(p.tdim/2)+d/2]+vp*p.tsin[pos*(p.tdim/2)+d/2]*sign;}}
    qbuf[idx]=ab(v);
  }
  for(int idx=threadIdx.x;idx<WARPS*BM;idx+=512){mval[idx]=-INFINITY;lval[idx]=0;}
  __syncthreads();
  wmma::fragment<wmma::matrix_a,16,16,16,bf16,wmma::row_major> qa[MAXD/16];
  wmma::fragment<wmma::accumulator,16,16,16,float> acc[MAXD/16];
  for(int d=0;d<MAXD/16;d++){wmma::load_matrix_sync(qa[d],myq+d*16,MAXD);wmma::fill_fragment(acc[d],0.0f);}
  const int rows=min(p.H,p.wh+15),cols=min(p.W,p.ww+7);
  const int base_y=p.dcos?y0-p.wh/2:min(max(y0-p.wh/2,0),p.H-min(p.H,p.wh));
  const int base_x=p.dcos?x0-p.ww/2:min(max(x0-p.ww/2,0),p.W-min(p.W,p.ww));
  const int key_count=rows*cols;
  for(int pass=0;pass<1;pass++){
    for(int plane=0;plane<p.cap+p.qframes;++plane){
      bool past=plane<p.cap;int slot=past?(p.slots?p.slots[plane]:plane):plane-p.cap;if(slot<0)continue;
      const bf16* kbase=past?PK:CK;const bf16* vbase=past?PV:CV;
      int tpos=past?(p.past_pos?p.past_pos[plane]:plane):(p.qpos?p.qpos[slot]:slot);
      for(int k0=0;k0<key_count;k0+=BN){
        if(!p.dcos&&!p.tcos){
          for(int idx=threadIdx.x;idx<BN*MAXD/4;idx+=512){int e=idx*4,n=e/MAXD,d=e%MAXD,kk=k0+n,ky=base_y+kk/cols,kx=base_x+kk%cols;
            if(kk<key_count&&ky<p.H&&kx<p.W){int ki=(slot*p.span+ky*p.W+kx)*p.kv_heads+head/(p.heads/p.kv_heads);*(uint2*)(data+e)=*(const uint2*)(kbase+(int64_t)ki*p.dim+d);}else*(uint2*)(data+e)=make_uint2(0,0);}
        }else for(int idx=threadIdx.x;idx<BN*MAXD;idx+=512){
          int n=idx/MAXD,d=idx%MAXD,kk=k0+n,ky=base_y+kk/cols,kx=base_x+kk%cols;float kv=0;
          if(kk<key_count&&ky<p.H&&kx<p.W){int ki=(slot*p.span+ky*p.W+kx)*p.kv_heads+head/(p.heads/p.kv_heads);kv=af(kbase[(int64_t)ki*p.dim+d]);
            if(p.dcos){int token=plane*p.span+ky*p.W+kx,part=d^1;float kp=af(kbase[(int64_t)ki*p.dim+part]);float sign=(d&1)?1.0f:-1.0f;
              kv=kv*p.dcos[(int64_t)token*p.dim+d]+kp*p.dsin[(int64_t)token*p.dim+d]*sign;
            }else if(p.tcos&&d<p.tdim){int part=d^1;float kp=af(kbase[(int64_t)ki*p.dim+part]);float sign=(d&1)?1.0f:-1.0f;
              kv=kv*p.tcos[tpos*(p.tdim/2)+d/2]+kp*p.tsin[tpos*(p.tdim/2)+d/2]*sign;}}
          data[idx]=ab(kv);
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator,16,16,16,float> sc[2];for(int z=0;z<2;z++)wmma::fill_fragment(sc[z],0.0f);
        if(active){
          for(int d=0;d<p.dim/16;d++)for(int z=0;z<2;z++){
            wmma::fragment<wmma::matrix_b,16,16,16,bf16,wmma::col_major> b;
            wmma::load_matrix_sync(b,data+z*16*MAXD+d*16,MAXD);wmma::mma_sync(sc[z],qa[d],b,sc[z]);
          }
          for(int z=0;z<2;z++)wmma::store_matrix_sync(myscore+z*16,sc[z],BN,wmma::mem_row_major);
        }
        __syncwarp();
        if(active&&lane<BM){int r=lane,rr=rbase+r,frame=frame_tile*2+rr/(16*8),y=y0+(rr/8)%16,x=x0+rr%8;float mx=mval[warp*BM+r];
          int top=p.dcos?y-p.wh/2:min(max(y-p.wh/2,0),p.H-min(p.H,p.wh));int left=p.dcos?x-p.ww/2:min(max(x-p.ww/2,0),p.W-min(p.W,p.ww));
          for(int n=0;n<BN;n++){int kk=k0+n,ky=base_y+kk/cols,kx=base_x+kk%cols;
            bool good=frame<p.qframes&&y<p.H&&x<p.W&&kk<key_count&&ky<p.H&&kx<p.W&&ky>=top&&ky<top+min(p.H,p.wh)&&kx>=left&&kx<left+min(p.W,p.ww);
            float s=good?myscore[r*BN+n]*(1.4426950408889634f/sqrtf((float)p.dim)):-INFINITY;myscore[r*BN+n]=s;if(pass==0)mx=fmaxf(mx,s);}
          float safe=mx==-INFINITY?0.0f:mx,c=mval[warp*BM+r]==-INFINITY?0.0f:exp2f(mval[warp*BM+r]-safe),sum=0;
          for(int n=0;n<BN;n++){float pr=myscore[r*BN+n]==-INFINITY?0.0f:exp2f(myscore[r*BN+n]-safe);myprob[r*BN+n]=ab(pr);sum+=pr;}
          mval[warp*BM+r]=mx;lval[warp*BM+r]=lval[warp*BM+r]*c+sum;corr[warp*BM+r]=c;
        }
        __syncthreads();
        for(int z=0;z<MAXD/16;z++)for(int e=0;e<8;e++){int row=(lane>>2)+((e&2)?8:0);acc[z].x[e]*=corr[warp*BM+row];}
        __syncthreads();
        for(int idx=threadIdx.x;idx<BN*MAXD/4;idx+=512){int e=idx*4,n=e/MAXD,d=e%MAXD,kk=k0+n,ky=base_y+kk/cols,kx=base_x+kk%cols;
          if(kk<key_count&&ky<p.H&&kx<p.W)*(uint2*)(data+e)=*(const uint2*)(vbase+((int64_t)((slot*p.span+ky*p.W+kx)*p.kv_heads+head/(p.heads/p.kv_heads))*p.dim+d));else*(uint2*)(data+e)=make_uint2(0,0);
        }
        __syncthreads();
        if(active)for(int half=0;half<2;half++){
          wmma::fragment<wmma::matrix_a,16,16,16,bf16,wmma::row_major> pa;wmma::load_matrix_sync(pa,myprob+half*16,BN);
          for(int z=0;z<p.dim/16;z++){wmma::fragment<wmma::matrix_b,16,16,16,bf16,wmma::row_major> vb;
            wmma::load_matrix_sync(vb,data+half*16*MAXD+z*16,MAXD);wmma::mma_sync(acc[z],pa,vb,acc[z]);}
        }
        __syncthreads();
      }
    }
  }
  if(active)for(int z=0;z<p.dim/16;z++){
    __syncwarp();wmma::store_matrix_sync(myscore,acc[z],16,wmma::mem_row_major);__syncwarp();
    for(int idx=lane;idx<BM*16;idx+=32){int r=idx/16,n=idx%16,d=z*16+n,rr=rbase+r,frame=frame_tile*2+rr/(16*8),y=y0+(rr/8)%16,x=x0+rr%8;
      if(frame<p.qframes&&y<p.H&&x<p.W&&d<p.dim){int qi=(frame*p.span+y*p.W+x)*p.heads+head;OUT[(int64_t)qi*p.dim+d]=ab(myscore[idx]/fmaxf(lval[warp*BM+r],1e-20f));}}
  }
}


void local_attention(const LocalAttentionParams& a, cudaStream_t stream){
  AlignParams p{a.slots,a.past_positions,a.query_positions,a.temporal_cos,a.temporal_sin,
    a.decoder_cos,a.decoder_sin,a.height*a.width,a.query_frames,a.past_capacity,a.heads,
    a.kv_heads,a.dim,a.temporal_dim,a.window_h,a.window_w,a.height,a.width};
  const int shared=16*16*a.dim*2 + 32*a.dim*2 + 16*16*32*2 + 3*16*16*4;
  static bool configured128=false,configured64=false;
  dim3 grid(((a.query_frames+1)/2)*((a.height+15)/16)*((a.width+7)/8),a.heads);
  if(a.dim==128){if(!configured128){cudaFuncSetAttribute(local_attn_kernel<128>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);configured128=true;}local_attn_kernel<128><<<grid,512,shared,stream>>>(a.q,a.current_k,a.current_v,a.past_k,a.past_v,a.out,p);
  }else{if(!configured64){cudaFuncSetAttribute(local_attn_kernel<64>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);configured64=true;}local_attn_kernel<64><<<grid,512,shared,stream>>>(a.q,a.current_k,a.current_v,a.past_k,a.past_v,a.out,p);}
}

// Full prompt attention with the same tensor-core online-softmax structure.
__global__ void __launch_bounds__(32) cross_attn_kernel(
    const bf16* __restrict__ Q,const bf16* __restrict__ K,
    const bf16* __restrict__ V,bf16* __restrict__ O,int tokens){
  constexpr int D=128,H=24,BM=16,BN=16;
  __shared__ bf16 q[BM*D],k[BN*D],v[BN*D],prob[BM*BN];
  __shared__ float score[BM*BN],acc[BM*D],m[BM],l[BM];
  int lane=threadIdx.x,head=blockIdx.y,m0=blockIdx.x*BM;
  for(int i=lane;i<BM*D;i+=32){int r=i/D,d=i%D;q[i]=(m0+r<tokens)?Q[((int64_t)(m0+r)*H+head)*D+d]:ab(0);}
  for(int i=lane;i<BM;i+=32){m[i]=-INFINITY;l[i]=0;}
  for(int i=lane;i<BM*D;i+=32)acc[i]=0;__syncwarp();
  for(int k0=0;k0<512;k0+=BN){
    for(int i=lane;i<BN*D;i+=32){int n=i/D,d=i%D;k[i]=K[((int64_t)(k0+n)*H+head)*D+d];v[i]=V[((int64_t)(k0+n)*H+head)*D+d];}
    __syncwarp();
    wmma::fragment<wmma::accumulator,16,16,16,float> s;wmma::fill_fragment(s,0.0f);
    for(int d=0;d<D;d+=16){wmma::fragment<wmma::matrix_a,16,16,16,bf16,wmma::row_major>a;
      wmma::fragment<wmma::matrix_b,16,16,16,bf16,wmma::col_major>b;
      wmma::load_matrix_sync(a,q+d,D);wmma::load_matrix_sync(b,k+d,D);wmma::mma_sync(s,a,b,s);}
    wmma::store_matrix_sync(score,s,BN,wmma::mem_row_major);__syncwarp();
    if(lane<BM){int r=lane;float mx=m[r];for(int n=0;n<BN;n++){score[r*BN+n]*=1.4426950408889634f/sqrtf((float)D);mx=fmaxf(mx,score[r*BN+n]);}
      float safe=mx==-INFINITY?0:mx,corr=m[r]==-INFINITY?0:exp2f(m[r]-safe),sum=0;
      for(int n=0;n<BN;n++){float x=exp2f(score[r*BN+n]-safe);prob[r*BN+n]=ab(x);sum+=x;}
      m[r]=mx;l[r]=l[r]*corr+sum;score[r*BN]=corr;}
    __syncwarp();for(int i=lane;i<BM*D;i+=32){int r=i/D;acc[i]*=score[r*BN];}__syncwarp();
    for(int n=0;n<D;n+=16){wmma::fragment<wmma::matrix_a,16,16,16,bf16,wmma::row_major>a;
      wmma::fragment<wmma::matrix_b,16,16,16,bf16,wmma::row_major>b;wmma::fragment<wmma::accumulator,16,16,16,float>c;
      wmma::load_matrix_sync(a,prob,BN);wmma::load_matrix_sync(b,v+n,D);wmma::load_matrix_sync(c,acc+n,D,wmma::mem_row_major);
      wmma::mma_sync(c,a,b,c);wmma::store_matrix_sync(acc+n,c,D,wmma::mem_row_major);}__syncwarp();
  }
  for(int i=lane;i<BM*D;i+=32){int r=i/D,d=i%D;if(m0+r<tokens)O[((int64_t)(m0+r)*H+head)*D+d]=ab(acc[i]/fmaxf(l[r],1e-20f));}
}
void cross_attention(const bf16*q,const bf16*k,const bf16*v,bf16*o,int tokens,cudaStream_t s){
  dim3 grid((tokens+15)/16,24);cross_attn_kernel<<<grid,32,0,s>>>(q,k,v,o,tokens);
}
} // namespace recavsr
