#include "graph.hpp"
#include <cuda_fp16.h>
bool gemmProduct(int,int,int,void*,void*,void*,void*);
static void cu(cudaError_t e){
    if(e!=cudaSuccess)throw runtime_error(cudaGetErrorString(e));
}
__device__ unsigned asBits(half2 h){return reinterpret_cast<unsigned&>(h);}
#include "attention.cuh"

#define HALF(p,i) __half2float(((half*)(p))[i])
#define FLOAT(p,i) (((float*)(p))[i])
#define BYTE(p,i) (((unsigned char*)(p))[i])
#define STORE(p,i,z) (((half*)(p))[i]=__float2half(z))
#define WRITE_BYTE(p,i,z) (BYTE(p,i)=(unsigned char)(z))
#define ROUND __float2int_rn
#define CLAMP(x,l,h) min(h,max(l,x))
#define MAX max
#define TANH tanhf
#define EXP __expf
#define PRESENT(p) ((p)!=0)
__global__ void pointKernel(Op op){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    Ptr x=op.x,y=op.y,b=op.b,c=op.c;
    int n=op.n,w=op.w,s=op.s,t=op.t,mode=op.mode;
    #include "point.inc"
}

template<int N> __global__ void normalize(Op op){
    __shared__ float sm[2][N/32];
    int tid=threadIdx.x,base=blockIdx.x*op.w;
    float sum=0,sq=0;
    bool center=op.mode==1||op.mode==3;
    for(int j=tid;j<op.w;j+=N){
        float a=HALF(op.x,base+j);sum+=a;sq+=a*a;
    }
    for(int d=16;d;d/=2){
        sum+=__shfl_xor_sync(~0u,sum,d);sq+=__shfl_xor_sync(~0u,sq,d);
    }
    if(tid%32==0){sm[0][tid/32]=sum;sm[1][tid/32]=sq;}
    __syncthreads();
    sum=sq=0;
    #pragma unroll
    for(int j=0;j<N/32;j++){sum+=sm[0][j];sq+=sm[1][j];}
    float mean=center?sum/op.w:0.f;
    float inv=rsqrtf(fmaxf(0.f,sq/op.w-mean*mean)+(op.mode==4?1.e-5f:1.e-6f));
    for(int j=tid;j<op.w;j+=N){
        float a=(HALF(op.x,base+j)-mean)*inv;
        a=a*(HALF(op.b,j)+(op.mode==1?1.f:0.f))+(center?HALF(op.c,j):0.f);
        if(op.mode==2)a/=1.f+__expf(-a);
        STORE(op.y,base+j,a);
    }
}

// Transpose a group of eight consecutive token rows in place. Each
// 32-bit lane of a V operand now contains the same channel of two tokens.
// A whole group fits in 48 KiB, and every 1200-token cache plane starts
// on a group boundary. Cross attention reads from the immutable model.
template<int D,int H>
__global__ void packValues(const half* src,half* dst){
    constexpr int width=D*H;
    __shared__ uint4 rows[width];
    int tile=blockIdx.x*width;
    for(int i=threadIdx.x;i<width;i+=blockDim.x)
        rows[i]=((const uint4*)src)[tile+i];
    __syncthreads();
    for(int i=threadIdx.x;i<width/2;i+=blockDim.x){
        int pair=i%4,col=i/4;
        uint4 a=rows[2*pair*(width/8)+col];
        uint4 b=rows[(2*pair+1)*(width/8)+col];
        auto x=(const unsigned*)&a,y=(const unsigned*)&b;
        #pragma unroll
        for(int j=0;j<2;j++){
            unsigned u=x[2*j],v=y[2*j],w=x[2*j+1],z=y[2*j+1];
            ((uint4*)dst)[tile+i*2+j]=make_uint4(__byte_perm(u,v,0x5410),__byte_perm(u,v,0x7632),
                                               __byte_perm(w,z,0x5410),__byte_perm(w,z,0x7632));
        }
    }
}
__global__ void im2col(Op op){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=op.n/8)return;
    int w=op.w/8,row=i/(36*w)+op.s,u=(i/w)%36;
    int stride=w==96?1:2,ow=80/stride,oh=60/stride;
    int a=max(0,row/(ow*oh)*2+u/9-op.t);
    int py=(row/ow%oh)*stride+u/3%3-1,px=(row%ow)*stride+u%3-1;
    uint4 value=make_uint4(0,0,0,0);
    if(px>=0&&px<80&&py>=0&&py<60)
        value=((const uint4*)op.x)[((a*60+py)*80+px)*w+i%w];
    ((uint4*)op.y)[i]=value;
}

struct Cuda {
    bool hostKV=getenv("ASTRA_HOST_KV")!=nullptr;
    void *history=nullptr;
    size_t kvSize=0,kvBytes=0;
    vector<cudaEvent_t> kvEvents;
    size_t kvCount=0;
    Ptr cache(size_t n){
        cu(cudaMallocHost(&history,n));kvSize=n;
        for(int i=0;i<2400;i++){
            cudaEvent_t e;cu(cudaEventCreate(&e));kvEvents.push_back(e);
        }
        return Ptr(history);
    }
    bool onHost(Ptr p)const{return p>=Ptr(history)&&p-Ptr(history)<kvSize;}
    size_t allocated=0;
    vector<void*> buffers;
    vector<cudaEvent_t> events;
    vector<string> stages;
    unsigned char* host=nullptr;
    bool pinned=false,profile=getenv("ASTRA_PROFILE")!=nullptr;
    Weights *weights=nullptr;
    size_t hostStart=0;
    Ptr spare=0,sharedSlots=0,convSlot=0;
    size_t stride=0;
    int step=0;
    Ptr slot(int i)const{
        if(!sharedSlots)return spare;
        if(i==2)return convSlot;
        return sharedSlots+(i%2?0:stride);
    }
    cudaStream_t transfer{};
    cudaEvent_t available{},loaded{};
    vector<cudaEvent_t> copyTimes;
    int current=0,pending=0;
    size_t requested=0;
    void queue(int i,Ptr target){
        auto &g=weights->g[i];
        cu(cudaEventRecord(available));
        cu(cudaStreamWaitEvent(transfer,available));
        cu(cudaEventRecord(copyTimes.at(current++),transfer));
        cu(cudaMemcpyAsync((void*)(target+g.frontBytes),host+(g.offset-hostStart)+g.frontBytes,
                           g.bytes-g.frontBytes,cudaMemcpyHostToDevice,transfer));
        cu(cudaEventRecord(copyTimes.at(current++),transfer));
        cu(cudaEventRecord(loaded,transfer));
        requested=g.offset;
    }
    Cuda(){
        cu(cudaSetDevice(0));
        cudaDeviceProp prop{};
        cu(cudaGetDeviceProperties(&prop,0));
        cout<<prop.name<<" sm "<<prop.major<<prop.minor<<" cudart "<<CUDART_VERSION<<endl;
    }
    Ptr alloc(size_t n){
        void *p;cu(cudaMalloc(&p,n));buffers.push_back(p);allocated+=n;return (Ptr)p;
    }
    void init(Ptr dst,void *src,size_t n){cu(cudaMemcpy((void*)dst,src,n,cudaMemcpyHostToDevice));}
    // CUDA registers the non-resident suffix as one contiguous host range.
    unsigned char* uploadBuffer(const Group&){return nullptr;}
    void ready(Weights &w){
        host=w.data.data();
        if(w.stream){
            weights=&w;
            size_t maxSize=0;
            hostStart=w.data.size();
            for(auto &g:w.g)if(!g.gpu){
                hostStart=min(hostStart,g.offset);
                maxSize=max(maxSize,g.bytes);
            }
            host+=hostStart;
            cu(cudaHostRegister(host,w.data.size()-hostStart,cudaHostRegisterDefault));
            pinned=true;
            if(getenv("ASTRA_PREFETCH")){
                // With all 32 groups streamed, odd groups always use the
                // spare slot. The large second convolution uses the main slot.
                if(!w.g[1].gpu){
                    maxSize=0;
                    for(int i=1;i<=32;i+=2)maxSize=max(maxSize,w.g[i].bytes);
                }
                spare=sharedSlots?sharedSlots:alloc(maxSize);
                if(auto s=getenv("ASTRA_HOT")){
                    size_t end=0;
                    int count=stoi(s,&end);
                    check(!s[end]&&count>=0&&count<=3,"ASTRA_HOT expects 0..3");
                    const char* next[]={"to_q","to_k","to_v","to_out.0"};
                    for(int i=3;count&&i<=32;i++)if(!w.g[i].gpu){
                        auto &g=w.g[i];
                        auto edge=w.index.at("blocks."+to_string(i-3)+".attn1."+next[count]+".weight");
                        check(edge.id==i&&edge.offset&&edge.offset<g.bytes,"projection prefix");
                        g.frontBytes=edge.offset;
                        g.front=alloc(g.frontBytes);
                        init(g.front,host+(g.offset-hostStart),g.frontBytes);
                    }
                }
                cu(cudaStreamCreateWithFlags(&transfer,cudaStreamNonBlocking));
                cu(cudaEventCreateWithFlags(&available,cudaEventDisableTiming));
                cu(cudaEventCreateWithFlags(&loaded,cudaEventDisableTiming));
                for(int i=0;i<384;i++){
                    cudaEvent_t e;cu(cudaEventCreate(&e));copyTimes.push_back(e);
                }
            }
        }
        if(!pinned){w.data.clear();w.data.shrink_to_fit();}
        for(int i=0;i<(profile?30000:512);i++){
            cudaEvent_t e;cu(cudaEventCreate(&e));events.push_back(e);
        }
        cout<<"allocated "<<allocated<<" pinned "<<(pinned?w.data.size()-hostStart:0)+kvSize<<" pinned_kv "<<kvSize<<endl;
    }
    void inputCopy(Ptr dst,unsigned char* p,int n){init(dst,p,n);}
    void upload(Ptr dst,size_t off,size_t n){
        mark("compute");
        if(spare){
            int i=1;
            while(i<=32&&weights->g[i].offset!=off)i++;
            check(i<=32,"unknown group");
            if(!requested)queue(i,slot(i));
            check(requested==off,"unexpected streaming order");
            cu(cudaStreamWaitEvent(nullptr,loaded));
            if(sharedSlots)weights->stream=slot(i);
            else swap(spare,weights->stream);
            requested=0;
            // With host KV, launching a 296 MB copy here can block the
            // current layer's small cache reads on the same H2D engine.
            if(i==32){
                // The next step starts with group 1. Its slot is no longer
                // needed after 31, so hide this copy behind 32 and decode.
                if(++step<6&&!weights->g[1].gpu)queue(1,slot(1));
            }else if(!(sharedSlots&&i==2)){
                // The second convolution overlaps slot A. Wait until
                // group 3 is actually requested before reusing its bytes.
                if(hostKV&&i>=3&&!getenv("ASTRA_EARLY_WEIGHTS"))pending=i+1;
                else queue(i+1,slot(i+1));
            }
        }else cu(cudaMemcpyAsync((void*)dst,host+(off-hostStart),n,cudaMemcpyHostToDevice));
        mark("stream");
    }
    void download(unsigned char* p,Ptr src,int n){
        cu(cudaMemcpy(p,(void*)src,n,cudaMemcpyDeviceToHost));
    }
    void dispatch(Kind kind,Op op){
        switch(kind){
        case Gemm:{
            // The first projection follows the layer's two history reads.
            if(pending){queue(pending,slot(pending));pending=0;}
            check(gemmProduct(op.n,op.w,op.s,(void*)op.x,(void*)op.b,(void*)op.c,(void*)op.y),"gemm");
            break;
        }
        case Point:
            if(op.mode==2)im2col<<<(op.n/8+255)/256,256>>>(op);
            else pointKernel<<<(op.n+255)/256,256>>>(op);
            break;
        case Norm:
            if(op.w==64)normalize<32><<<op.n,32>>>(op);
            else normalize<256><<<op.n,256>>>(op);
            break;
        case Attention:{
            dim3 grid((op.n+31)/32,op.mode==2?8:24);
            if(op.mode==2){
                // The decoder caches V before attention, in linear order.
                packValues<64,2><<<op.w*4800/8,64>>>((half*)op.c,(half*)op.c);
                flash<2><<<grid,64>>>(op);
            }else if(op.mode==1){
                packValues<128,24><<<512/8,384>>>((half*)op.c,(half*)op.d);
                op.c=op.d;
                flash<1><<<grid,64>>>(op);
            }else{
                // DiT caches V after attention. Only pack the new suffix.
                half* current=(half*)op.c+(op.w*1200-op.n)*3072;
                packValues<128,24><<<op.n/8,384>>>(current,current);
                flash<0><<<grid,64>>>(op);
            }
            break;
        }
        case Copy:{
            bool read=onHost(op.x),write=onHost(op.y);
            if(read||write){
                kvBytes+=2*op.n;
                cu(cudaEventRecord(kvEvents.at(kvCount++)));
            }
            cu(cudaMemcpyAsync((void*)op.y,(void*)op.x,2*op.n,
                read?cudaMemcpyHostToDevice:write?cudaMemcpyDeviceToHost:cudaMemcpyDeviceToDevice));
            if(read||write)cu(cudaEventRecord(kvEvents.at(kvCount++)));
            break;
        }
        }
        cu(cudaGetLastError());
        if(profile){
            static const char* tag[]={"point","norm","gemm","attention","cache"};
            if(kind==Attention)mark(op.mode==0?"self":op.mode==1?"cross":"gqa");
            else if(kind==Gemm&&op.s>=27648)mark("conv_gemm");
            else if(kind==Point&&op.mode==2)mark("im2col");
            else mark(tag[kind]);
        }
    }
    void mark(string name){stages.push_back(name);cu(cudaEventRecord(events.at(stages.size())));}
    void begin(){kvCount=kvBytes=0;current=step=0;stages.clear();cu(cudaEventRecord(events[0]));}
    void end(){cu(cudaDeviceSynchronize());}
    void report(){
        map<string,double> times;
        for(size_t i=0;i<stages.size();i++){
            float ms;cu(cudaEventElapsedTime(&ms,events[i],events[i+1]));
            string key=stages[i];
            if(key=="compute"){
                size_t j=i+1;
                while(stages[j]=="stream"||stages[j]=="compute")j++;
                key=stages[j];
            }
            times[key]+=ms/1000.;
        }
        for(int i=0;i<current;i+=2){
            float ms;cu(cudaEventElapsedTime(&ms,copyTimes[i],copyTimes[i+1]));
            times["overlapped_copy"]+=ms/1000.;
        }
        for(size_t i=0;i<kvCount;i+=2){
            float ms;cu(cudaEventElapsedTime(&ms,kvEvents[i],kvEvents[i+1]));
            times["kv_copy_in_dit"]+=ms/1000.;
        }
        if(hostKV)cout<<" kv_bytes "<<kvBytes;
        size_t free,total;cu(cudaMemGetInfo(&free,&total));
        cout<<" used "<<total-free<<" free "<<free;
        for(auto &kv:times)cout<<" "<<kv.first<<" "<<kv.second;
    }
    void release(){if(pinned)cudaHostUnregister(host);}
    ~Cuda(){
        if(history)cudaFreeHost(history);
        for(auto e:kvEvents)cudaEventDestroy(e);
        if(transfer){cudaStreamDestroy(transfer);cudaEventDestroy(available);cudaEventDestroy(loaded);}
        for(auto e:copyTimes)cudaEventDestroy(e);
        for(auto e:events)cudaEventDestroy(e);
        for(auto p:buffers)cudaFree(p);
    }
};
// Convolutions 1 and 2 can share a single allocation with the two
// smaller alternating DiT slots. This trades away one prefetch per step.
template<> Ptr B1<Cuda>::allocateStream(size_t bytes){
    if(!compact||!getenv("ASTRA_PREFETCH")||wt.g[1].gpu)return dev.alloc(bytes);
    size_t width=0;
    for(int i=3;i<=32;i++)width=max(width,wt.g[i].bytes);
    size_t size=max(2*width,wt.g[1].bytes+wt.g[2].bytes);
    dev.stride=width;
    dev.sharedSlots=dev.alloc(size);
    dev.convSlot=dev.sharedSlots+size-wt.g[2].bytes;
    return dev.sharedSlots;
}
int main(int argc,char** argv){return execute<Cuda>(argc,argv);}
