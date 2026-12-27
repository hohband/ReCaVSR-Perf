// One warp per 16 queries. The fragment order is PTX mma.m16n8k16 row.col.
// Scores never leave registers. Accumulators and online softmax are FP32.
__device__ __forceinline__ unsigned pair16(float x,float y){
    return asBits(__floats2half2_rn(x,y));
}
__device__ __forceinline__ void mma(float *r,unsigned a,unsigned b,unsigned c,unsigned d,unsigned e,unsigned f){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(r[0]),"+f"(r[1]),"+f"(r[2]),"+f"(r[3])
                 : "r"(a),"r"(b),"r"(c),"r"(d),"r"(e),"r"(f));
}
template<int mode>
__global__ void flash(Op op){
    constexpr int D=mode==2?64:128,H=mode==2?8:24,KV=mode==2?2:24;
    int lane=threadIdx.x%32,r=lane/4,l=lane%4;
    int tile=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(tile*16>=op.n)return;
    int head=blockIdx.y,kh=mode==2?head/4:head;
    const unsigned *q=(unsigned*)op.x+head*(D/2);
    const unsigned *k=(unsigned*)op.b+kh*(D/2);
    unsigned *out=(unsigned*)op.y+head*(D/2);
    int origin=mode==2?(tile/20*320+tile%20*4):tile*16;
    int qr=origin+(mode==2?r/4*80+r%4:r);
    constexpr int delta=mode==2?160:8;
    unsigned query[D/8][2];
    float acc[D/8][4]={};
    #pragma unroll
    for(int i=0;i<D/8;i++){
        query[i][0]=q[qr*H*(D/2)+4*i+l];
        query[i][1]=q[(qr+delta)*H*(D/2)+4*i+l];
    }
    int left=max(0,min(origin%80-12,48)), top=max(0,min(origin/80%60-12,33));
    int y0=max(0,min(origin%1200/40-11,8));
    int ymax=max(0,min((origin%1200+15)/40-11,8));
    int limit=mode==2?864:mode==1?512:(22+ymax-y0)*40;
    float mx[2]={-1e30f,-1e30f},den[2]={};
    for(int p=0;p<op.w;p++)for(int start=0;start<limit;start+=32){
        float score[4][4]={};
        int base=mode==2?p*4800+(top+start/32)*80+left:
            mode==1?start:p*1200+y0*40+start;
        #pragma unroll
        for(int i=0;i<D/16;i++){
            #pragma unroll
            for(int j=0;j<4;j++){
                int row=base+8*j+r;
                if(mode==0)row=min(row,(p+1)*1200-1);
                int o=row*KV*(D/2)+i*8+l;
                mma(score[j],query[2*i][0],query[2*i][1],query[2*i+1][0],query[2*i+1][1],
                    k[o],k[o+4]);
            }
        }
        #pragma unroll
        for(int u=0;u<2;u++){
            int qi=qr+u*delta;
            float m=mx[u];
            #pragma unroll
            for(int j=0;j<4;j++){
                #pragma unroll
                for(int z=0;z<2;z++){
                    int off=8*j+2*l+z;
                    bool valid=true;
                    if(mode==0){
                        int y=max(0,min(qi%1200/40-11,8));
                        valid=unsigned(start+off+(y0-y)*40)<880;
                    }else if(mode==2){
                        int dx=left+off-qi%80,dy=top+start/32-qi/80%60;
                        valid=dx>=-12&&dx<12&&dy>=-12&&dy<12;
                    }
                    float val=valid?score[j][u*2+z]*(1.442695041f/sqrtf(float(D))):-1e30f;
                    score[j][u*2+z]=val;
                    m=fmaxf(m,val);
                }
            }
            m=fmaxf(m,__shfl_xor_sync(~0u,m,1));
            m=fmaxf(m,__shfl_xor_sync(~0u,m,2));
            float alpha=exp2f(mx[u]-m);
            mx[u]=m;
            float sum=0;
            #pragma unroll
            for(int j=0;j<4;j++){
                #pragma unroll
                for(int z=0;z<2;z++){
                    float a=score[j][u*2+z];
                    float prob=a<-1e29f?0.f:exp2f(a-m);
                    score[j][u*2+z]=prob;
                    sum+=prob;
                }
            }
            den[u]=den[u]*alpha+sum;
            #pragma unroll
            for(int j=0;j<D/8;j++){
                acc[j][2*u]*=alpha;
                acc[j][2*u+1]*=alpha;
            }
        }
        #pragma unroll
        for(int j=0;j<4;j+=2){
            unsigned a=pair16(score[j][0],score[j][1]),b=pair16(score[j][2],score[j][3]);
            unsigned c=pair16(score[j+1][0],score[j+1][1]),d=pair16(score[j+1][2],score[j+1][3]);
            int row=base+j*8+l*2;
            #pragma unroll
            for(int h=0;h<D/8;h++){
                unsigned vv[2];
                #pragma unroll
                for(int z=0;z<2;z++){
                    int ri=row+8*z;
                    if(mode==0)ri=min(ri,(p+1)*1200-2);
                    // The decoder's left edge can start four pixels
                    // into a group. Other windows start on group boundaries.
                    int off=(ri/8*KV+kh)*4*D+h*32+(ri%8/2)*8+r;
                    vv[z]=((const unsigned*)op.c)[off];
                }
                mma(acc[h],a,b,c,d,vv[0],vv[1]);
            }
        }
    }
    #pragma unroll
    for(int u=0;u<2;u++){
        float d=den[u];
        d+=__shfl_xor_sync(~0u,d,1);
        d+=__shfl_xor_sync(~0u,d,2);
        #pragma unroll
        for(int i=0;i<D/8;i++)
            out[(qr+u*delta)*H*(D/2)+4*i+l]=pair16(acc[i][2*u]/d,acc[i][2*u+1]/d);
    }
}
