#include "kernels.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using ::bf16;
#define CK(x) do{cudaError_t cuda_err_=(x);if(cuda_err_!=cudaSuccess)throw std::runtime_error(std::string("CUDA ")+#x+": "+cudaGetErrorString(cuda_err_));}while(0)
static void sync(cudaStream_t s=0){CK(cudaStreamSynchronize(s));}
static std::string format(const char* f,...){char b[256];va_list a;va_start(a,f);vsnprintf(b,sizeof(b),f,a);va_end(a);return b;}

struct Buffer {
  void* p=nullptr;size_t bytes=0;static size_t total;
  Buffer()=default;explicit Buffer(size_t n):bytes(n){if(n){CK(cudaMalloc(&p,n));total+=n;}}
  ~Buffer(){if(p)cudaFree(p);}
  Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
  Buffer(Buffer&&o) noexcept:p(o.p),bytes(o.bytes){o.p=nullptr;o.bytes=0;}
  Buffer& operator=(Buffer&&o) noexcept{if(this!=&o){if(p)cudaFree(p);p=o.p;bytes=o.bytes;o.p=nullptr;o.bytes=0;}return *this;}
  template<class T>T* as(){return static_cast<T*>(p);}template<class T>const T* as()const{return static_cast<const T*>(p);}
};size_t Buffer::total=0;

struct Entry{size_t off=0,bytes=0;std::string dtype;std::vector<int>shape;};
struct Pack{
  Buffer data,flash,layer;std::unordered_map<std::string,Entry> e;fs::path dir;bool streaming=false;
  size_t block0=0,flashBase=0,currentBase=0,layerBytes=0;void*host=nullptr;void*host_all=nullptr;static constexpr size_t CH=32<<20;
  void read_into(Buffer&buf,const std::string&file,size_t off,size_t bytes,cudaStream_t stream){
    std::ifstream f(dir/file,std::ios::binary);if(!f)throw std::runtime_error("cannot open pack");f.seekg(off);size_t done=0;
    while(done<bytes){size_t n=std::min(CH,bytes-done);f.read((char*)host,n);if((size_t)f.gcount()!=n)throw std::runtime_error("short pack read");
      CK(cudaMemcpy((char*)buf.p+done,host,n,cudaMemcpyHostToDevice));done+=n;}sync(stream);
  }
  Pack(const fs::path&d,const std::string&stem,bool stream_blocks=false):dir(d){
    std::ifstream mf(dir/(stem+".txt"));std::string line;std::getline(mf,line);if(line!="RCVK1")throw std::runtime_error("bad pack manifest");
    size_t total=0;while(std::getline(mf,line)){if(line.empty())continue;std::istringstream s(line);std::string name;Entry x;s>>name>>x.off>>x.bytes>>x.dtype;int z;while(s>>z)x.shape.push_back(z);e[name]=x;total=std::max(total,x.off+x.bytes);}
    streaming=stream_blocks&&stem=="weights";CK(cudaHostAlloc(&host,CH,cudaHostAllocDefault));
    if(!streaming){data=Buffer(total);read_into(data,stem+".bin",0,total,0);return;}
    block0=e["blocks.0.attn1.qkv.weight"].off;auto last=e["blocks.29.ffn.net.2.bias"];flashBase=last.off+last.bytes;
    data=Buffer(block0);flash=Buffer(total-flashBase);read_into(data,"weights.bin",0,block0,0);read_into(flash,"weights.bin",flashBase,total-flashBase,0);
    for(int i=0;i<30;i++){auto a=e["blocks."+std::to_string(i)+".attn1.qkv.weight"];auto b=e["blocks."+std::to_string(i)+".ffn.net.2.bias"];layerBytes=std::max(layerBytes,b.off+b.bytes-a.off);}
    layer=Buffer(layerBytes);
    CK(cudaHostAlloc(&host_all,total,cudaHostAllocDefault));std::ifstream all(dir/"weights.bin",std::ios::binary);all.read((char*)host_all,total);if((size_t)all.gcount()!=total)throw std::runtime_error("short host weight read");
  }
  ~Pack(){if(host)cudaFreeHost(host);if(host_all)cudaFreeHost(host_all);}
  void stream_layer(int i,cudaStream_t stream){if(!streaming)return;auto a=e["blocks."+std::to_string(i)+".attn1.qkv.weight"];auto b=e["blocks."+std::to_string(i)+".ffn.net.2.bias"];currentBase=a.off;size_t bytes=b.off+b.bytes-a.off;CK(cudaMemcpyAsync(layer.p,(char*)host_all+a.off,bytes,cudaMemcpyHostToDevice,stream));}
  template<class T>T* get(const std::string&n){auto i=e.find(n);if(i==e.end())throw std::runtime_error("missing tensor "+n);size_t off=i->second.off;
    if(!streaming)return (T*)((char*)data.p+off);if(off<block0)return (T*)((char*)data.p+off);if(off>=flashBase)return (T*)((char*)flash.p+off-flashBase);return (T*)((char*)layer.p+off-currentBase);}
  bf16* b(const std::string&n){return get<bf16>(n);}float* f(const std::string&n){return get<float>(n);}
};

static const std::array<const char*,30> actions={"none","none","recent_1","none","recent_2","none","recent_2","recent_4","none","recent_2_anchor","recent_4","recent_4_anchor","recent_2","recent_4_anchor","anchor","recent_4_anchor","recent_2","recent_4_anchor","recent_2_anchor","recent_4","recent_2","none","recent_2_anchor","recent_2","none","recent_2","none","recent_1","none","none"};
static int capacity(const std::string&a){if(a=="none")return 0;if(a=="recent_1")return 1;if(a=="recent_2"||a=="anchor")return 2;if(a=="recent_4"||a=="recent_2_anchor")return 4;if(a=="recent_4_anchor")return 6;throw std::runtime_error("action");}
struct Plan{std::vector<int>slots=std::vector<int>(6*30*6,-1),pos=std::vector<int>(6*30*6),src=std::vector<int>(6*30*6,-1);};
static Plan make_plan(){
  Plan p;
  for(int l=0;l<30;l++){
    std::string a=actions[l];int cap=capacity(a),recent=0;bool anchor=false;
    if(a=="recent_1")recent=1;else if(a=="recent_2")recent=2;else if(a=="recent_4")recent=4;
    else if(a=="anchor")anchor=true;else if(a=="recent_2_anchor"){recent=2;anchor=true;}else if(a=="recent_4_anchor"){recent=4;anchor=true;}
    std::map<int,int> cache;int start=0;
    for(int st=0;st<6;st++){
      int frames=st==0?6:2;
      for(int j=0;j<cap;j++){auto it=std::find_if(cache.begin(),cache.end(),[&](auto x){return x.second==j;});int idx=(st*30+l)*6+j;
        p.slots[idx]=it==cache.end()?-1:j;p.pos[idx]=it==cache.end()?0:it->first;}
      std::set<int> ids;for(auto x:cache)ids.insert(x.first);for(int t=0;t<frames;t++)ids.insert(start+t);
      std::set<int> keep;if(recent){auto it=ids.end();for(int j=0;j<recent;j++){--it;keep.insert(*it);}}
      if(anchor){std::vector<int> aa;for(int x:ids)if(x>=5&&(x-5)%6==0)aa.push_back(x);for(int j=std::max(0,(int)aa.size()-2);j<(int)aa.size();j++)keep.insert(aa[j]);}
      std::map<int,int> remain;for(auto x:cache)if(keep.count(x.first))remain[x.first]=x.second;
      std::set<int> used;for(auto x:remain)used.insert(x.second);int free=0;
      for(int frame:keep){if(remain.count(frame))continue;while(used.count(free))free++;int off=frame-start;if(off<0)throw std::runtime_error("bad cache plan");
        remain[frame]=free;p.src[(st*30+l)*6+free]=off;used.insert(free);}
      cache=remain;start+=frames;
    }
  }return p;
}

struct Workspace{
  Buffer raw{61ull*240*320*3},lq{61ull*960*1280*3*2},conv1{31ull*60*80*2048*2},conv2{16ull*30*40*3072*2},lqtok{16ull*30*40*3072*2};
  Buffer packed{61ull*4800*768*2},features{61ull*4800*48*2},gather{64ull*4800*48*2},late{64ull*4800*512*2},latentproj{16ull*4800*512*2};
  Buffer latents{16ull*48*60*80*4},recycle{2ull*48*60*80*2},rgb{61ull*960*1280*3};
  Buffer a{7200ull*14336*2},b{7200ull*9216*2},q{7200ull*3072*2},k{7200ull*3072*2},v{7200ull*3072*2},o{7200ull*3072*2},tmp{7200ull*3072*2};
  Buffer patch{7200ull*192*2},early{4800ull*512*2};
  Buffer bbk[12],bbv[12],rfk[2],rfv[2];
  Workspace(){for(int i=0;i<12;i++){bbk[i]=Buffer(4800ull*128*2);bbv[i]=Buffer(4800ull*128*2);}for(int i=0;i<2;i++){rfk[i]=Buffer(4*4800ull*128*2);rfv[i]=Buffer(4*4800ull*128*2);}}
};
struct Result{double loop=0,prep=0,dit=0,dec=0,readback=0;std::vector<double>dit_steps,dec_steps;};

class Executor{
  Pack w,f;Workspace x;Plan plan;Buffer slots,pos,src,qpos;std::vector<Buffer>ck,cv;cudaStream_t stream=0;
  std::vector<cudaEvent_t>events;std::vector<uint8_t>input;fs::path debug;bool decoder_prerope=true;bool use_warp_attention=false;
  void dump(const std::string&name,const void*ptr,size_t bytes){if(debug.empty())return;sync(stream);fs::path path=debug/(name+".bf16");if(fs::exists(path))throw std::runtime_error("debug output exists");std::vector<uint8_t>host(bytes);CK(cudaMemcpy(host.data(),ptr,bytes,cudaMemcpyDeviceToHost));std::ofstream f(path,std::ios::binary);f.write((char*)host.data(),bytes);}
public:
  Executor(const fs::path&dir,bool stream_weights=false,bool prerope=true,bool warp_attention=false):w(dir,"weights",stream_weights),f(dir,"fixed"),plan(make_plan()),decoder_prerope(prerope),use_warp_attention(warp_attention){
    slots=Buffer(plan.slots.size()*4);pos=Buffer(plan.pos.size()*4);src=Buffer(plan.src.size()*4);qpos=Buffer(36*4);
    CK(cudaMemcpy(slots.p,plan.slots.data(),slots.bytes,cudaMemcpyHostToDevice));CK(cudaMemcpy(pos.p,plan.pos.data(),pos.bytes,cudaMemcpyHostToDevice));CK(cudaMemcpy(src.p,plan.src.data(),src.bytes,cudaMemcpyHostToDevice));
    static const int qp[36]={0,1,2,3,4,5,6,7,0,0,0,0,8,9,0,0,0,0,10,11,0,0,0,0,12,13,0,0,0,0,14,15,0,0,0,0};CK(cudaMemcpy(qpos.p,qp,36*4,cudaMemcpyHostToDevice));
    for(int l=0;l<30;l++){size_t z=(size_t)capacity(actions[l])*1200*3072*2;ck.emplace_back(z);cv.emplace_back(z);}
    input.resize(x.raw.bytes);std::ifstream in(dir/"b1_input.rgb",std::ios::binary);in.read((char*)input.data(),input.size());if((size_t)in.gcount()!=input.size())throw std::runtime_error("bad input");
    for(int i=0;i<15;i++){cudaEvent_t e;CK(cudaEventCreate(&e));events.push_back(e);}CK(cudaStreamCreate(&stream));
  }
  ~Executor(){for(auto e:events)cudaEventDestroy(e);if(stream)cudaStreamDestroy(stream);}
  bf16*B(const std::string&n){return w.b(n);}float*F(const std::string&n){return f.e.count(n)?f.f(n):w.f(n);}bf16*FB(const std::string&n){return f.b(n);}
  void linear(const bf16*a,const bf16*weight,const bf16*bias,bf16*c,int m,int n,int k,recavsr::GemmEpilogue ep=recavsr::GemmEpilogue::None){recavsr::gemm(a,weight,bias,c,m,n,k,ep,stream);}
  void dit_step(int st){
    int T=st==0?6:2,M=T*1200;auto noise=F(format("noise.%d",st));
    if(st==0){dump("patch_weight",B("patch_embedding.weight"),3072*192*2);dump("patch_bias",B("patch_embedding.bias"),3072*2);}
    recavsr::prepare_patch_noise(noise,x.patch.as<bf16>(),T,stream);
    if(st==0)dump("patchinput",x.patch.p,(size_t)M*192*2);
    linear(x.patch.as<bf16>(),B("patch_embedding.weight"),B("patch_embedding.bias"),x.q.as<bf16>(),M,3072,192);
    if(st==0)dump("patchnoise",x.q.p,(size_t)M*3072*2);
    recavsr::prepare_patch_recycle(x.recycle.as<bf16>(),x.patch.as<bf16>(),T,stream);
    linear(x.patch.as<bf16>(),B("patch_embedding.weight"),B("patch_embedding.bias"),x.o.as<bf16>(),M,3072,192);
    linear(x.o.as<bf16>(),B("sr_proj.weight"),B("sr_proj.bias"),x.tmp.as<bf16>(),M,3072,3072);
    if(st==0)dump("patchrecycle",x.o.p,(size_t)M*3072*2);
    if(st==0)dump("srout",x.tmp.p,(size_t)M*3072*2);
    int latent_start=st==0?0:6+(st-1)*2;
    recavsr::add_tensors(x.q.as<bf16>(),x.lqtok.as<bf16>()+(size_t)latent_start*1200*3072,x.tmp.as<bf16>(),(int64_t)M*3072,stream);
    if(st==0)dump("initial",x.q.p,(size_t)M*3072*2);
    if(st==0&&debug.string().find("initial")!=std::string::npos)return;
    for(int l=0;l<30;l++){
      w.stream_layer(l,stream);
      std::string p=format("blocks.%d.",l);float*mod=F(p+"modulation");
      recavsr::layer_norm(x.q.as<bf16>(),nullptr,nullptr,mod+3072,mod,x.o.as<bf16>(),M,3072,1e-6f,stream);
      linear(x.o.as<bf16>(),B(p+"attn1.qkv.weight"),nullptr,x.b.as<bf16>(),M,9216,3072);
      recavsr::prepare_dit_qkv(x.b.as<bf16>(),B(p+"attn1.qkv.bias"),F(p+"attn1.norm_q.weight"),F(p+"attn1.norm_k.weight"),F("rope.spatial_cos"),F("rope.spatial_sin"),x.k.as<bf16>(),x.v.as<bf16>(),x.o.as<bf16>(),M,1200,stream);
      // x.k=Q, x.v=K, x.o=V; use x.b's tail as attention output only after QKV is consumed.
      recavsr::LocalAttentionParams ap{};ap.q=x.k.as<bf16>();ap.current_k=x.v.as<bf16>();ap.current_v=x.o.as<bf16>();ap.out=x.b.as<bf16>();
      ap.past_k=ck[l].as<bf16>();ap.past_v=cv[l].as<bf16>();ap.slots=slots.as<int>()+(st*30+l)*6;ap.past_positions=pos.as<int>()+(st*30+l)*6;
      ap.query_positions=qpos.as<int>()+st*6;
      recavsr::apply_dit_temporal(x.k.as<bf16>(),x.v.as<bf16>(),T,ap.query_positions,F("rope.temporal_cos"),F("rope.temporal_sin"),stream);
      ap.height=30;ap.width=40;ap.query_frames=T;ap.past_capacity=capacity(actions[l]);ap.heads=24;ap.kv_heads=24;ap.dim=128;ap.temporal_dim=44;ap.window_h=22;ap.window_w=40;
      if(use_warp_attention)recavsr::local_attention_warp(ap,stream);else recavsr::local_attention(ap,stream);
      recavsr::commit_dit_cache(x.v.as<bf16>(),x.o.as<bf16>(),ck[l].as<bf16>(),cv[l].as<bf16>(),src.as<int>()+(st*30+l)*6,capacity(actions[l]),stream);
      linear(x.b.as<bf16>(),B(p+"attn1.to_out.0.weight"),B(p+"attn1.to_out.0.bias"),x.o.as<bf16>(),M,3072,3072);
      recavsr::add_residual_gate(x.q.as<bf16>(),x.o.as<bf16>(),mod+2*3072,M,3072,stream);
      recavsr::layer_norm(x.q.as<bf16>(),F(p+"norm2.weight"),F(p+"norm2.bias"),nullptr,nullptr,x.o.as<bf16>(),M,3072,1e-6f,stream);
      linear(x.o.as<bf16>(),B(p+"attn2.to_q.weight"),B(p+"attn2.to_q.bias"),x.b.as<bf16>(),M,3072,3072);
      recavsr::rms_norm(x.b.as<bf16>(),F(p+"attn2.norm_q.weight"),x.k.as<bf16>(),M,3072,1e-6f,stream);
      if(use_warp_attention)recavsr::cross_attention_warp(x.k.as<bf16>(),FB(p+"cross_k"),FB(p+"cross_v"),x.b.as<bf16>(),M,stream);else recavsr::cross_attention(x.k.as<bf16>(),FB(p+"cross_k"),FB(p+"cross_v"),x.b.as<bf16>(),M,stream);
      linear(x.b.as<bf16>(),B(p+"attn2.to_out.0.weight"),B(p+"attn2.to_out.0.bias"),x.o.as<bf16>(),M,3072,3072);
      recavsr::add_residual(x.q.as<bf16>(),x.o.as<bf16>(),(int64_t)M*3072,stream);
      recavsr::layer_norm(x.q.as<bf16>(),nullptr,nullptr,mod+4*3072,mod+3*3072,x.o.as<bf16>(),M,3072,1e-6f,stream);
      linear(x.o.as<bf16>(),B(p+"ffn.net.0.proj.weight"),B(p+"ffn.net.0.proj.bias"),x.a.as<bf16>(),M,14336,3072,recavsr::GemmEpilogue::GeluTanh);
      linear(x.a.as<bf16>(),B(p+"ffn.net.2.weight"),B(p+"ffn.net.2.bias"),x.o.as<bf16>(),M,3072,14336);
      recavsr::add_residual_gate(x.q.as<bf16>(),x.o.as<bf16>(),mod+5*3072,M,3072,stream);
      if(st==0)dump(format("layer%02d",l),x.q.p,(size_t)M*3072*2);
    }
    recavsr::layer_norm(x.q.as<bf16>(),nullptr,nullptr,F("out_scale"),F("out_shift"),x.o.as<bf16>(),M,3072,1e-6f,stream);
    linear(x.o.as<bf16>(),B("proj_out.weight"),B("proj_out.bias"),x.b.as<bf16>(),M,192,3072);
    if(st==0)dump("prediction",x.b.p,(size_t)M*192*2);
    if(st==0)dump("noise0_f32",noise,(size_t)T*48*60*80*4);
    recavsr::finish_dit(x.b.as<bf16>(),noise,x.latents.as<float>(),x.recycle.as<bf16>(),st,T,stream);
    if(st==0)dump("latentstep0_f32",x.latents.p,(size_t)T*48*60*80*4);
  }

  void decoder_block(const std::string&p,int tokens,int past,bf16*hidden,bf16*q,bf16*k,bf16*v,bf16*out,bf16*norm,bf16*gu,bf16*cachek,bf16*cachev,bool decoder){
    recavsr::rms_norm(hidden,F(p+"attention_norm.weight"),norm,tokens,512,1e-5f,stream);
    linear(norm,B(p+"attention.qkv.weight"),nullptr,q,tokens,768,512);
    recavsr::prepare_flash_qkv(q,B(p+"attention.qkv.bias"),out,k,v,tokens,stream);
    recavsr::rms_norm(k,F(p+"attention.key_norm.weight"),k,tokens*2,64,1e-5f,stream);
    recavsr::rms_norm(v,F(p+"attention.value_norm.weight"),v,tokens*2,64,1e-5f,stream);
    const float*rope_cos=F("decoder.backbone_rope.cos");const float*rope_sin=F("decoder.backbone_rope.sin");
    if(p.find("temporal_refinement")!=std::string::npos){rope_cos=F("decoder.refinement_rope.cos");rope_sin=F("decoder.refinement_rope.sin");}
    int curbytes=tokens*128*2;
    if(decoder_prerope){if(past)recavsr::apply_decoder_rope_past(cachek,gu,past,rope_cos,rope_sin,stream);CK(cudaMemcpyAsync(cachek,k,curbytes,cudaMemcpyDeviceToDevice,stream));recavsr::apply_decoder_rope(out,k,tokens/4800,past,rope_cos,rope_sin,stream);}
    recavsr::LocalAttentionParams ap{};ap.q=out;ap.current_k=k;ap.current_v=v;ap.out=q;ap.past_k=decoder_prerope?gu:cachek;ap.past_v=cachev;
    if(!decoder_prerope){ap.decoder_cos=rope_cos;ap.decoder_sin=rope_sin;}
    ap.height=60;ap.width=80;ap.query_frames=tokens/4800;ap.past_capacity=past;ap.heads=8;ap.kv_heads=2;ap.dim=64;ap.window_h=24;ap.window_w=24;
    if(use_warp_attention)recavsr::local_attention_warp(ap,stream);else recavsr::local_attention(ap,stream);
    if(!decoder_prerope)CK(cudaMemcpyAsync(cachek,k,curbytes,cudaMemcpyDeviceToDevice,stream));CK(cudaMemcpyAsync(cachev,v,curbytes,cudaMemcpyDeviceToDevice,stream));
    linear(q,B(p+"attention.output.weight"),B(p+"attention.output.bias"),out,tokens,512,512);recavsr::add_residual(hidden,out,(int64_t)tokens*512,stream);
    recavsr::rms_norm(hidden,F(p+"feed_forward_norm.weight"),norm,tokens,512,1e-5f,stream);
    linear(norm,B(p+"feed_forward.gate_up.weight"),nullptr,gu,tokens,4096,512);
    recavsr::swiglu(gu,B(p+"feed_forward.gate_up.bias"),q,tokens,2048,stream);
    linear(q,B(p+"feed_forward.down.weight"),B(p+"feed_forward.down.bias"),out,tokens,512,2048);recavsr::add_residual(hidden,out,(int64_t)tokens*512,stream);
  }

  void decode_step(int st){
    int T=1,span=4800,tokens=span;
    recavsr::gather_lr_group(x.features.as<bf16>(),x.patch.as<bf16>(),st,stream);
    linear(x.patch.as<bf16>(),B("lr_early_projection.weight"),nullptr,x.early.as<bf16>(),span,512,192);
    if(st==0)dump("dec_early",x.early.p,(size_t)span*512*2);
    if(st==0){linear(x.latentproj.as<bf16>(),B("latent_projection.weight"),B("latent_projection.bias"),x.tmp.as<bf16>(),span,512,48);dump("dec_latent_projection",x.tmp.p,(size_t)span*512*2);}
    CK(cudaMemcpyAsync(x.q.as<bf16>(),x.latentproj.as<bf16>()+(size_t)st*span*512,span*512*2,cudaMemcpyDeviceToDevice,stream));
    recavsr::add_residual(x.q.as<bf16>(),x.early.as<bf16>(),span*512,stream);
    if(st==0)dump("dec_initial",x.q.p,(size_t)span*512*2);
    for(int l=0;l<12;l++)decoder_block(format("backbone.blocks.%d.",l),span,st?1:0,x.q.as<bf16>(),x.b.as<bf16>(),x.k.as<bf16>(),x.v.as<bf16>(),x.o.as<bf16>(),x.tmp.as<bf16>(),x.a.as<bf16>(),x.bbk[l].as<bf16>(),x.bbv[l].as<bf16>(),true);
    if(st==0)dump("dec_backbone",x.q.p,(size_t)span*512*2);
    linear(x.q.as<bf16>(),B("temporal_projection.weight"),B("temporal_projection.bias"),x.o.as<bf16>(),span,2048,512);
    recavsr::prepare_refinement(x.o.as<bf16>(),x.late.as<bf16>(),x.q.as<bf16>(),st,stream);tokens=4*span;
    if(st==0)dump("dec_refinement_input",x.q.p,(size_t)tokens*512*2);
    for(int l=0;l<2;l++)decoder_block(format("temporal_refinement.blocks.%d.",l),tokens,st?4:0,x.q.as<bf16>(),x.b.as<bf16>(),x.k.as<bf16>(),x.v.as<bf16>(),x.o.as<bf16>(),x.tmp.as<bf16>(),x.a.as<bf16>(),x.rfk[l].as<bf16>(),x.rfv[l].as<bf16>(),true);
    if(st==0)dump("dec_refinement_output",x.q.p,(size_t)tokens*512*2);
    linear(x.q.as<bf16>(),B("spatial_projection.0.weight"),B("spatial_projection.0.bias"),x.a.as<bf16>(),tokens,2048,512,recavsr::GemmEpilogue::SiLU);
    linear(x.a.as<bf16>(),B("spatial_projection.2.weight"),B("spatial_projection.2.bias"),x.o.as<bf16>(),tokens,768,2048);
    if(st==0)dump("dec_pixels",x.o.p,(size_t)tokens*768*2);
    recavsr::finish_decoder(x.o.as<bf16>(),x.rgb.as<uint8_t>(),st,stream);
  }

  Result run(uint8_t*host_out){
    Result r;dump("patch_weight_before",B("patch_embedding.weight"),3072*192*2);auto wall=std::chrono::steady_clock::now();CK(cudaMemcpyAsync(x.raw.p,input.data(),x.raw.bytes,cudaMemcpyHostToDevice,stream));CK(cudaEventRecord(events[0],stream));
    recavsr::preprocess_b1(x.raw.as<uint8_t>(),x.lq.as<bf16>(),stream);
    recavsr::lq_conv(x.lq.as<bf16>(),B("lq_proj.conv1.weight"),B("lq_proj.conv1.bias"),x.conv1.as<bf16>(),x.a.as<bf16>(),x.b.as<bf16>(),1,stream);
    recavsr::channel_rms_silu(x.conv1.as<bf16>(),F("lq_proj.norm1.weight"),x.conv1.as<bf16>(),31*60*80,2048,stream);
    recavsr::lq_conv(x.conv1.as<bf16>(),B("lq_proj.conv2.weight"),B("lq_proj.conv2.bias"),x.conv2.as<bf16>(),x.a.as<bf16>(),x.b.as<bf16>(),2,stream);
    recavsr::channel_rms_silu(x.conv2.as<bf16>(),F("lq_proj.norm2.weight"),x.conv2.as<bf16>(),16*30*40,3072,stream);
    linear(x.conv2.as<bf16>(),B("lq_proj.out_proj.weight"),B("lq_proj.out_proj.bias"),x.lqtok.as<bf16>(),16*30*40,3072,3072);
    dump("patch_weight_after_lq",B("patch_embedding.weight"),3072*192*2);
    recavsr::pack_lr_stem(x.lq.as<bf16>(),x.packed.as<bf16>(),stream);
    linear(x.packed.as<bf16>(),B("lr_stem.weight"),B("lr_stem.bias"),x.features.as<bf16>(),61*4800,48,768);
    recavsr::gather_lr_late(x.features.as<bf16>(),x.gather.as<bf16>(),stream);
    linear(x.gather.as<bf16>(),B("lr_late_projection.weight"),nullptr,x.late.as<bf16>(),64*4800,512,48);
    dump("patch_weight_after_lr",B("patch_embedding.weight"),3072*192*2);
    CK(cudaEventRecord(events[1],stream));
    if(!debug.empty()&&debug.string().find("decoder")==std::string::npos){dump("lqtokens",x.lqtok.p,x.lqtok.bytes);dit_step(0);sync(stream);r.loop=std::chrono::duration<double>(std::chrono::steady_clock::now()-wall).count();return r;}
    for(int st=0;st<6;st++){CK(cudaEventRecord(events[2+st],stream));dit_step(st);CK(cudaEventRecord(events[8+st],stream));}
    recavsr::prepare_latent_projection(x.latents.as<float>(),F("latent_mean"),F("latent_std"),x.packed.as<bf16>(),stream);
    linear(x.packed.as<bf16>(),B("latent_projection.weight"),B("latent_projection.bias"),x.latentproj.as<bf16>(),16*4800,512,48);
    if(!debug.empty()){dump("dec_latent_norm",x.packed.p,(size_t)4800*48*2);decode_step(0);sync(stream);r.loop=std::chrono::duration<double>(std::chrono::steady_clock::now()-wall).count();return r;}
    for(int st=0;st<16;st++)decode_step(st);
    CK(cudaEventRecord(events[14],stream));
    CK(cudaMemcpyAsync(host_out,x.rgb.p,x.rgb.bytes,cudaMemcpyDeviceToHost,stream));sync(stream);r.loop=std::chrono::duration<double>(std::chrono::steady_clock::now()-wall).count();
    float ms;CK(cudaEventElapsedTime(&ms,events[0],events[1]));r.prep=ms/1000.;CK(cudaEventElapsedTime(&ms,events[1],events[14]));r.dec=0;
    for(int st=0;st<6;st++){CK(cudaEventElapsedTime(&ms,events[2+st],events[8+st]));r.dit_steps.push_back(ms/1000.);r.dit+=ms/1000.;}
    r.dec=r.loop-r.prep-r.dit;r.readback=0;return r;
  }
  size_t allocated()const{return Buffer::total;}
  void set_debug(const fs::path&dir){debug=dir;fs::create_directories(dir);}
  void copy_latents(float*out){CK(cudaMemcpy(out,x.latents.p,16ull*48*60*80*4,cudaMemcpyDeviceToHost));}
};

int main(int argc,char**argv){
  try{
    fs::path pack,out,latentOut,debug;int warmups=2,runs=3;bool stream_weights=false,prerope=true,warp_attention=false;std::string report;
    for(int i=1;i<argc;i++){std::string a=argv[i];if(a=="--pack")pack=argv[++i];else if(a=="--output")out=argv[++i];else if(a=="--latents-output")latentOut=argv[++i];else if(a=="--debug-prefix")debug=argv[++i];else if(a=="--stream-weights")stream_weights=true;else if(a=="--no-decoder-prerope")prerope=false;else if(a=="--warp-attention")warp_attention=true;else if(a=="--warmups")warmups=std::stoi(argv[++i]);else if(a=="--runs")runs=std::stoi(argv[++i]);else if(a=="--report")report=argv[++i];else throw std::runtime_error("unknown arg "+a);}
    if(pack.empty()||out.empty())throw std::runtime_error("usage: --pack DIR --output RGB [--warmups 2 --runs 3 --report JSON]");
    if(fs::exists(out))throw std::runtime_error("output exists");if(!report.empty()&&fs::exists(report))throw std::runtime_error("report exists");if(!latentOut.empty()&&fs::exists(latentOut))throw std::runtime_error("latent output exists");std::vector<fs::path> runPaths;for(int r=0;r<runs;r++){fs::path rp=out.parent_path()/(out.stem().string()+".run"+std::to_string(r+1)+out.extension().string());if(fs::exists(rp))throw std::runtime_error("run output exists");runPaths.push_back(rp);}cudaDeviceProp prop{};CK(cudaGetDeviceProperties(&prop,0));
    auto t0=std::chrono::steady_clock::now();Executor ex(pack,stream_weights,prerope,warp_attention);if(!debug.empty())ex.set_debug(debug);sync();double load=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    std::vector<uint8_t>host(61ull*960*1280*3);std::vector<Result>all;
    for(int i=0;i<warmups+runs;i++){Result r=ex.run(host.data());std::printf("%s %d loop=%.6f prep=%.6f dit=%.6f dec+read=%.6f\n",i<warmups?"warmup":"steady",i+1,r.loop,r.prep,r.dit,r.dec);if(i>=warmups){std::ofstream rf(runPaths[i-warmups],std::ios::binary);rf.write((char*)host.data(),host.size());rf.close();}all.push_back(r);}
    std::ofstream f(out,std::ios::binary);f.write((char*)host.data(),host.size());f.close();
    if(!latentOut.empty()){if(fs::exists(latentOut))throw std::runtime_error("latent output exists");std::vector<float> lv(16ull*48*60*80);ex.copy_latents(lv.data());std::ofstream lf(latentOut,std::ios::binary);lf.write((char*)lv.data(),lv.size()*4);}
    if(!report.empty()){std::ofstream j(report);j<<"{\n  \"device\": \""<<prop.name<<"\",\n  \"stream_weights\": "<<(stream_weights?"true":"false")<<",\n  \"decoder_prerope\": "<<(prerope?"true":"false")<<",\n  \"warp_attention\": "<<(warp_attention?"true":"false")<<",\n  \"cc\": \""<<prop.major<<"."<<prop.minor<<"\",\n  \"load_s\": "<<load<<",\n  \"allocator_bytes\": "<<ex.allocated()<<",\n  \"runs\": [\n";
      for(size_t i=0;i<all.size();i++){auto&r=all[i];j<<"    {\"warmup\": "<<(i<(size_t)warmups?"true":"false")<<", \"loop_s\": "<<r.loop<<", \"prep_s\": "<<r.prep<<", \"dit_s\": "<<r.dit<<", \"dit_steps_s\": [";for(size_t z=0;z<r.dit_steps.size();z++){if(z)j<<",";j<<r.dit_steps[z];}j<<"], \"decoder_readback_s\": "<<r.dec<<"}"<<(i+1<all.size()?",":"")<<"\n";}j<<"  ]\n}\n";}
    return 0;
  }catch(const std::exception&e){std::fprintf(stderr,"ERROR: %s\n",e.what());return 2;}
}
