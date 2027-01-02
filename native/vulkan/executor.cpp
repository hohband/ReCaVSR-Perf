#include "vk_runtime.hpp"
#include <psapi.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

struct MappedFile {
    HANDLE file = INVALID_HANDLE_VALUE, mapping = nullptr;
    const uint8_t* data = nullptr;
    uint64_t size = 0;
    explicit MappedFile(const std::string& path) {
        file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot open " + path);
        LARGE_INTEGER value{};
        if (!GetFileSizeEx(file, &value)) throw std::runtime_error("GetFileSizeEx failed");
        size = value.QuadPart;
        mapping = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping) throw std::runtime_error("CreateFileMapping failed");
        data = static_cast<const uint8_t*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
        if (!data) throw std::runtime_error("MapViewOfFile failed");
    }
    ~MappedFile() {
        if (data) UnmapViewOfFile(data);
        if (mapping) CloseHandle(mapping);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    }
};

struct TensorView { uint64_t offset = 0, bytes = 0; };
struct Pack {
    MappedFile mapped;
    std::string header;
    explicit Pack(const std::string& path) : mapped(path) {
        if (mapped.size < 16 || std::memcmp(mapped.data, "RCVSR001", 8) != 0) throw std::runtime_error("Invalid model pack");
        uint64_t bytes = 0;
        std::memcpy(&bytes, mapped.data + 8, 8);
        header.assign(reinterpret_cast<const char*>(mapped.data + 16), bytes);
    }
    TensorView view(const std::string& name) const {
        const std::string needle = "\"name\":\"" + name + "\"";
        size_t p = header.find(needle);
        if (p == std::string::npos) throw std::runtime_error("Missing tensor " + name);
        auto field = [&](const std::string& key) {
            size_t pos = header.find("\"" + key + "\":", p);
            if (pos == std::string::npos) throw std::runtime_error("Missing field " + key);
            return pos + key.size() + 3;
        };
        return {std::stoull(header.substr(field("offset"))), std::stoull(header.substr(field("bytes")))};
    }
    const void* get(const std::string& name) const {
        auto v = view(name);
        if (v.offset + v.bytes > mapped.size) throw std::runtime_error("Tensor outside file");
        return mapped.data + v.offset;
    }
};

struct Linear {
    rvk::Buffer weight, bias;
    const uint16_t *host_w = nullptr, *host_b = nullptr;
    uint64_t host_w_bytes = 0, host_b_bytes = 0;
};
struct Cache { rvk::Buffer key, value; };
struct DiTLayer {
    Linear qkv, out1, q2, out2, ffn1, ffn2;
    rvk::Buffer norm2w, norm2b, normq1, normk1, normq2, mods, crossk, crossv;
    Cache cache;
    int cap = 0;
    std::string action;
};
struct DecoderLayer {
    Linear q, k, v, out, gate, up, down;
    rvk::Buffer attn_norm, ffn_norm, key_norm, value_norm, cache_k, cache_v;
};
struct Tables { rvk::Buffer cos, sin; };
struct StepMeta { std::map<std::string, std::vector<int>> valid, positions, source, slots; };
int action_cap(const std::string& action) {
    if (action == "none") return 0;
    if (action == "recent_1") return 1;
    if (action == "recent_2" || action == "anchor") return 2;
    if (action == "recent_4" || action == "recent_2_anchor") return 4;
    if (action == "recent_4_anchor") return 6;
    throw std::runtime_error("Unknown action " + action);
}
std::vector<int> retained(const std::vector<int>& ids, const std::string& action) {
    int recent = 0; bool anchor = false;
    if (action == "recent_1") recent = 1;
    else if (action == "recent_2") recent = 2;
    else if (action == "recent_4") recent = 4;
    else if (action == "anchor") anchor = true;
    else if (action == "recent_2_anchor") { recent = 2; anchor = true; }
    else if (action == "recent_4_anchor") { recent = 4; anchor = true; }
    std::vector<int> anchors;
    if (anchor) for (int id : ids) if (id >= 5 && (id - 5) % 6 == 0) anchors.push_back(id);
    int first = anchors.size() > 2 ? anchors[anchors.size() - 2] : 0;
    std::vector<int> keep;
    for (int id : ids) {
        bool take = recent && id >= ids.back() - recent + 1;
        if (anchor && id >= first && std::find(anchors.begin(), anchors.end(), id) != anchors.end()) take = true;
        if (take) keep.push_back(id);
    }
    return keep;
}
struct Planner {
    std::string action; int cap; std::map<int, int> frame_to_slot;
    void metadata(int origin, StepMeta& out) const {
        auto& valid = out.valid[action]; auto& positions = out.positions[action]; auto& slots = out.slots[action];
        valid.assign(cap, 0); positions.assign(cap, 0); slots.assign(cap, -1);
        for (const auto& [frame, slot] : frame_to_slot) { valid[slot] = 1; positions[slot] = frame - origin; slots[slot] = slot; }
    }
    void commit(int start, int frames, StepMeta& out) {
        std::vector<int> candidates;
        for (const auto& [frame, slot] : frame_to_slot) candidates.push_back(frame);
        for (int i = start; i < start + frames; ++i) candidates.push_back(i);
        auto selected = retained(candidates, action);
        std::map<int, int> remain;
        for (int frame : selected) if (frame_to_slot.count(frame)) remain[frame] = frame_to_slot[frame];
        std::vector<bool> used(cap, false);
        for (const auto& [frame, slot] : remain) used[slot] = true;
        auto& src = out.source[action]; src.assign(cap, -1);
        for (int frame : selected) {
            if (remain.count(frame)) continue;
            int slot = 0; while (used[slot]) ++slot;
            used[slot] = true; src[slot] = frame - start; remain[frame] = slot;
        }
        frame_to_slot = remain;
    }
};

class Executor {
public:
    Executor(const std::string& pack_path, const std::string& input_path, const std::string& shader_dir, int max_steps)
        : pack(pack_path), input(input_path), shaders(shader_dir), max_steps(max_steps) {
        if (std::memcmp(input.data, "RCVIN001", 8) != 0) throw std::runtime_error("Invalid input pack");
        std::cout << "device=" << context.properties.deviceName << "\n";
        create_pipelines(); std::cout << "stage=pipelines_ok\n";
        load_weights(); std::cout << "stage=weights_ok\n";
        allocate(); std::cout << "stage=allocate_ok\n";
        prepare_tables(); std::cout << "stage=tables_ok\n";
        prepare_input(); std::cout << "stage=input_ok\n";
        prepare_metadata(); std::cout << "stage=metadata_ok\n";
    }
    void run(int run_index, const std::string& output_path);
private:
    static constexpr int H=960,W=1280,LH=60,LW=80,SPAN=1200,DIM=3072,FFN=14336;
    rvk::Context context;
    Pack pack;
    MappedFile input;
    std::string shaders;
    int max_steps = 6;
    std::unique_ptr<rvk::Pipeline> gemm_p, scalar_gemm_p, epilogue_p, norm_p, element_p, dit_attention_p, cross_attention_p, flash_attention_p, layout_p, kv_p;
    Linear patch,sr,lq_out,lq_conv1,lq_conv2,back_proj;
    rvk::Buffer lq_norm1,lq_norm2,back_shift,back_scale,back_mod,dec_mean,dec_std;
    std::vector<DiTLayer> layers;
    std::array<DecoderLayer,14> decoder;
    Linear dec_latent,dec_temporal,dec_spatial0,dec_spatial1,dec_lr_stem,dec_lr_early,dec_lr_late;
    rvk::Buffer source_u8,noise_all,output_u8,lq,previous_lq,result,recycle,hidden,hidden2,norm,qkv,qnorm,knorm;
    rvk::Buffer qrot,krot,kspat,past_rot,vnorm,attn,ffn,temp,temp2,im2col,c1,c1_prev;
    rvk::Buffer tables_spatial_cos,tables_spatial_sin,tables_combined_cos,tables_combined_sin,meta_src,meta_slots,dummy,gemm_float;
    rvk::Buffer dec_hidden,dec_norm,dec_q,dec_k,dec_v,dec_allk,dec_allv,dec_attn;
    rvk::Buffer dec_gate,dec_up,dec_features,dec_early,dec_late,dec_packed,dec_temp,dec_qcos,dec_qsin,dec_kcos,dec_ksin;
    std::array<Tables,6> current_tables,spatial_tables;
    std::map<std::pair<int,std::string>,Tables> past_tables;
    Tables bbq_first,bbq_later,bbk_first,bbk_later,rfq_first,rfq_later,rfk_first,rfk_later;
    std::array<StepMeta,6> metadata;
    std::vector<uint8_t> host_output;
    uint64_t streamed_bytes = 0;
    void create_pipelines();
    void load_weights();
    void allocate();
    void prepare_tables();
    void prepare_input();
    void prepare_metadata();
    void reset_state();
    void debug_dump(const std::string& name,rvk::Buffer& buffer,uint64_t bytes);
    void dit_step(int step,int start,int valid,int frames);
    void decode_step(int latent_index,int lq_offset,int output_offset);
    Linear load_linear(const std::string& name,bool bias=true,bool stream=false);
    rvk::Buffer upload(const void* data,uint64_t bytes);
    rvk::Buffer upload_pack(const std::string& name);
    void stage_layer(DiTLayer& layer);
    void release_layer(DiTLayer& layer);
    void copy(const rvk::Buffer& src,rvk::Buffer& dst,uint64_t bytes,uint64_t src_offset=0,uint64_t dst_offset=0);
    void gemm(rvk::Buffer& A,rvk::Buffer& B,rvk::Buffer* bias,rvk::Buffer& C,int M,int N,int K,int activation=0,int c_offset=0);
    void normalize(rvk::Buffer& x,int x_stride,rvk::Buffer* w,rvk::Buffer* wf,rvk::Buffer* bias,rvk::Buffer* mod,rvk::Buffer& y,int rows,int dim,float eps,bool rms,int x_offset=0,int mod_offset=0);
    void element(rvk::Buffer& a,rvk::Buffer& b,rvk::Buffer* gate,rvk::Buffer& out,int count,int dim,int op,int gate_offset=0);
    void layout(int op,rvk::Buffer& a,rvk::Buffer& b,rvk::Buffer& f0,rvk::Buffer& f1,rvk::Buffer& meta,rvk::Buffer& u8,rvk::Buffer& out,rvk::Buffer& outf,rvk::Buffer& outu8,std::array<uint32_t,16> values,uint32_t groups,uint64_t f0_offset=0);
};

Linear Executor::load_linear(const std::string& name,bool bias,bool stream) {
    Linear out;
    auto w = pack.view(name+"_w");
    out.host_w = static_cast<const uint16_t*>(pack.get(name+"_w")); out.host_w_bytes = w.bytes;
    if (bias) { auto b=pack.view(name+"_b"); out.host_b=static_cast<const uint16_t*>(pack.get(name+"_b")); out.host_b_bytes=b.bytes; }
    if (!stream) {
        out.weight=upload(out.host_w,out.host_w_bytes);
        if (bias) out.bias=upload(out.host_b,out.host_b_bytes);
    }
    return out;
}
rvk::Buffer Executor::upload(const void* data,uint64_t bytes) {
    rvk::Buffer out(context,bytes,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    out.upload_device(data,bytes);
    return out;
}
rvk::Buffer Executor::upload_pack(const std::string& name) { return upload(pack.get(name),pack.view(name).bytes); }
void Executor::create_pipelines() {
    gemm_p=std::make_unique<rvk::Pipeline>(context,shaders+"\\gemm_tiled_bf16.spv",3,12);
    scalar_gemm_p=std::make_unique<rvk::Pipeline>(context,shaders+"\\gemm_bf16.spv",4,20);
    epilogue_p=std::make_unique<rvk::Pipeline>(context,shaders+"\\gemm_epilogue.spv",3,20);
    norm_p=std::make_unique<rvk::Pipeline>(context,shaders+"\\norm_bf16.spv",6,28);
    element_p=std::make_unique<rvk::Pipeline>(context,shaders+"\\elementwise_bf16.spv",4,16);
    dit_attention_p=std::make_unique<rvk::Pipeline>(context,shaders+"\\attention_dit_scalar.spv",7,16);
    cross_attention_p=std::make_unique<rvk::Pipeline>(context,shaders+"\\attention_cross_scalar.spv",4,4);
    flash_attention_p=std::make_unique<rvk::Pipeline>(context,shaders+"\\attention_flash_scalar.spv",4,16);
    layout_p=std::make_unique<rvk::Pipeline>(context,shaders+"\\layout_ops.spv",9,64);
    kv_p=std::make_unique<rvk::Pipeline>(context,shaders+"\\kv_commit.spv",5,12);
}
void Executor::load_weights() {
    patch=load_linear("front.patch"); sr=load_linear("front.sr"); lq_out=load_linear("front.lq_out");
    lq_conv1=load_linear("front.lq_conv1"); lq_conv2=load_linear("front.lq_conv2"); back_proj=load_linear("back.proj");
    lq_norm1=upload_pack("front.lq_norm1_w"); lq_norm2=upload_pack("front.lq_norm2_w");
    back_shift=upload_pack("back.shift"); back_scale=upload_pack("back.scale");
    back_mod=rvk::Buffer(context,2*DIM*4,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    copy(back_shift,back_mod,DIM*4);
    copy(back_scale,back_mod,DIM*4,0,DIM*4);
    const std::string actions[]={"none","none","recent_1","none","recent_2","none","recent_2","recent_4","none","recent_2_anchor","recent_4","recent_4_anchor","recent_2","recent_4_anchor","anchor","recent_4_anchor","recent_2","recent_4_anchor","recent_2_anchor","recent_4","recent_2","none","recent_2_anchor","recent_2","none","recent_2","none","recent_1","none","none"};
    layers.resize(30);
    for(int i=0;i<30;++i){
        std::string p="layer"+std::string(i<10?"0":"")+std::to_string(i)+"."; auto& l=layers[i];
        l.qkv=load_linear(p+"a1_qkv",true,true); l.out1=load_linear(p+"a1_out",true,true); l.q2=load_linear(p+"a2_q",true,true);
        l.out2=load_linear(p+"a2_out",true,true); l.ffn1=load_linear(p+"ffn1",true,true); l.ffn2=load_linear(p+"ffn2",true,true);
        l.norm2w=upload_pack(p+"norm2_w"); l.norm2b=upload_pack(p+"norm2_b"); l.normq1=upload_pack(p+"a1_norm_q_w"); l.normk1=upload_pack(p+"a1_norm_k_w");
        l.normq2=upload_pack(p+"a2_norm_q_w"); l.mods=upload_pack(p+"mods"); l.crossk=upload_pack(p+"cross_k"); l.crossv=upload_pack(p+"cross_v");
        l.action=actions[i];l.cap=action_cap(l.action);
        if(l.cap){l.cache.key=rvk::Buffer(context,(uint64_t)l.cap*SPAN*DIM*2,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);l.cache.value=rvk::Buffer(context,(uint64_t)l.cap*SPAN*DIM*2,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);}
    }
    dec_latent=load_linear("dec.latent");dec_temporal=load_linear("dec.temporal");dec_spatial0=load_linear("dec.spatial0");dec_spatial1=load_linear("dec.spatial1");
    dec_lr_stem=load_linear("dec.lr_stem");dec_lr_early=load_linear("dec.lr_early",false);dec_lr_late=load_linear("dec.lr_late",false);
    dec_mean=upload_pack("dec.latent_mean");dec_std=upload_pack("dec.latent_std");
    for(int i=0;i<14;++i){
        bool backbone=i<12;int index=backbone?i:i-12;std::string p="dec."+std::string(backbone?"backbone":"temporal_refinement")+(index<10?"0":"")+std::to_string(index)+".";auto& l=decoder[i];
        l.q=load_linear(p+"q");l.k=load_linear(p+"k");l.v=load_linear(p+"v");l.out=load_linear(p+"out");l.gate=load_linear(p+"gate");l.up=load_linear(p+"up");l.down=load_linear(p+"down");
        l.attn_norm=upload_pack(p+"attn_norm");l.ffn_norm=upload_pack(p+"ffn_norm");l.key_norm=upload_pack(p+"key_norm");l.value_norm=upload_pack(p+"value_norm");
    }
}

void Executor::allocate() {
    auto device=[&](uint64_t bytes){return rvk::Buffer(context,bytes,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);};
    int max_tokens=6*SPAN;
    source_u8=device(61*240*320*3);output_u8=device((uint64_t)61*H*W*3);host_output.resize((uint64_t)61*H*W*3);
    lq=device((uint64_t)21*3*H*W*2);previous_lq=device((uint64_t)2*3*H*W*2);result=device((uint64_t)6*48*LH*LW*4);recycle=device((uint64_t)6*48*LH*LW*2);
    hidden=device((uint64_t)max_tokens*DIM*2);hidden2=device((uint64_t)max_tokens*DIM*2);norm=device((uint64_t)max_tokens*DIM*2);qkv=device((uint64_t)max_tokens*3*DIM*2);
    qnorm=device((uint64_t)max_tokens*DIM*2);knorm=device((uint64_t)max_tokens*DIM*2);qrot=device((uint64_t)max_tokens*DIM*2);krot=device((uint64_t)max_tokens*DIM*2);kspat=device((uint64_t)max_tokens*DIM*2);
    vnorm=device((uint64_t)max_tokens*DIM*2);past_rot=device((uint64_t)max_tokens*DIM*2);attn=device((uint64_t)max_tokens*DIM*2);ffn=device((uint64_t)max_tokens*FFN*2);
    temp=device((uint64_t)max_tokens*DIM*2);temp2=device((uint64_t)max_tokens*DIM*2);im2col=device((uint64_t)4096*73728*2);c1=device((uint64_t)52800*2048*2);c1_prev=device((uint64_t)2*4800*2048*2);
    meta_src=device(6*4);meta_slots=device(6*4);dummy=upload(std::array<uint8_t,16>{}.data(),16);gemm_float=device((uint64_t)52800*2048*4);
    int dt=4*LH*LW;dec_hidden=device((uint64_t)dt*512*2);dec_norm=device((uint64_t)dt*512*2);dec_q=device((uint64_t)dt*512*2);dec_k=device((uint64_t)dt*128*2);dec_v=device((uint64_t)dt*128*2);
    dec_allk=device((uint64_t)8*LH*LW*128*2);dec_allv=device((uint64_t)8*LH*LW*128*2);dec_attn=device((uint64_t)dt*512*2);dec_gate=device((uint64_t)dt*2048*2);dec_up=device((uint64_t)dt*2048*2);
    dec_features=device((uint64_t)dt*48*2);dec_early=device((uint64_t)dt*512*2);dec_late=device((uint64_t)dt*512*2);dec_packed=device((uint64_t)dt*768*2);dec_temp=device((uint64_t)LH*LW*2048*2);
    for(int i=0;i<14;++i){int tokens=i<12?LH*LW:4*LH*LW;decoder[i].cache_k=device((uint64_t)tokens*128*2);decoder[i].cache_v=device((uint64_t)tokens*128*2);}
}
void Executor::stage_layer(DiTLayer& layer) {
    for(Linear* l:{&layer.qkv,&layer.out1,&layer.q2,&layer.out2,&layer.ffn1,&layer.ffn2}){
        l->weight=upload(l->host_w,l->host_w_bytes);streamed_bytes+=l->host_w_bytes;
        if(l->host_b){l->bias=upload(l->host_b,l->host_b_bytes);streamed_bytes+=l->host_b_bytes;}
    }
}
void Executor::release_layer(DiTLayer& layer) {
    for(Linear* l:{&layer.qkv,&layer.out1,&layer.q2,&layer.out2,&layer.ffn1,&layer.ffn2}){l->weight=rvk::Buffer();l->bias=rvk::Buffer();}
}
void Executor::copy(const rvk::Buffer& src,rvk::Buffer& dst,uint64_t bytes,uint64_t src_offset,uint64_t dst_offset) {
    VkCommandBuffer cmd=context.command();VkBufferCopy region{src_offset,dst_offset,bytes};rvk::last_operation="device_copy";context.api.CmdCopyBuffer(cmd,src.handle,dst.handle,1,&region);context.submit(cmd);
}
void Executor::gemm(rvk::Buffer& A,rvk::Buffer& B,rvk::Buffer* bias,rvk::Buffer& C,int M,int N,int K,int activation,int c_offset) {
    if((K<64||(getenv("RECAVSR_SCALAR_GEMM")&&K<20000))&&c_offset==0){struct{uint32_t M,N,K,activation,use_bias;} sp{(uint32_t)M,(uint32_t)N,(uint32_t)K,(uint32_t)activation,bias?1u:0u};scalar_gemm_p->bind({&A,&B,&C,bias?bias:&dummy});VkCommandBuffer sc=context.command();scalar_gemm_p->dispatch(sc,(N+15)/16,(M+15)/16,1,&sp,sizeof(sp));context.submit(sc);return;}
    struct{uint32_t M,N,K;} p{(uint32_t)M,(uint32_t)N,(uint32_t)K};
    gemm_p->bind({&A,&B,&gemm_float});VkCommandBuffer cmd=context.command();gemm_p->dispatch(cmd,(N+63)/64,(M+63)/64,1,&p,sizeof(p));context.submit(cmd);
    struct{uint32_t count,n,activation,use_bias,offset;} e{(uint32_t)M*N,(uint32_t)N,(uint32_t)activation,bias?1u:0u,(uint32_t)c_offset};
    epilogue_p->bind({&gemm_float,bias?bias:&dummy,&C});cmd=context.command();epilogue_p->dispatch(cmd,(M*N+255)/256,1,1,&e,sizeof(e));context.submit(cmd);
}
void Executor::normalize(rvk::Buffer& x,int x_stride,rvk::Buffer* w,rvk::Buffer* wf,rvk::Buffer* bias,rvk::Buffer* mod,rvk::Buffer& y,int rows,int dim,float eps,bool rms,int x_offset,int mod_offset) {
    struct{uint32_t rows,dim,stride,flags;float eps;uint32_t offset,modoffset;} p{(uint32_t)rows,(uint32_t)dim,(uint32_t)x_stride,(rms?1u:0u)|(w?2u:0u)|(wf?4u:0u)|(bias?8u:0u)|(mod?16u:0u),eps,(uint32_t)x_offset,(uint32_t)mod_offset};
    norm_p->bind({&x,w?w:&dummy,wf?wf:&dummy,bias?bias:&dummy,mod?mod:&dummy,&y});VkCommandBuffer cmd=context.command();norm_p->dispatch(cmd,rows,1,1,&p,sizeof(p));context.submit(cmd);
}
void Executor::element(rvk::Buffer& a,rvk::Buffer& b,rvk::Buffer* gate,rvk::Buffer& out,int count,int dim,int op,int gate_offset) {
    struct{uint32_t count,dim,op,offset;} p{(uint32_t)count,(uint32_t)dim,(uint32_t)op,(uint32_t)gate_offset};
    element_p->bind({&a,&b,gate?gate:&dummy,&out});VkCommandBuffer cmd=context.command();element_p->dispatch(cmd,(count+255)/256,1,1,&p,sizeof(p));context.submit(cmd);
}
void Executor::layout(int op,rvk::Buffer& a,rvk::Buffer& b,rvk::Buffer& f0,rvk::Buffer& f1,rvk::Buffer& meta,rvk::Buffer& u8,rvk::Buffer& out,rvk::Buffer& outf,rvk::Buffer& outu8,std::array<uint32_t,16> v,uint32_t threads,uint64_t f0_offset) {
    v[0]=op;std::vector<VkDeviceSize> offsets(9,0);offsets[2]=f0_offset;layout_p->bind({&a,&b,&f0,&f1,&meta,&u8,&out,&outf,&outu8},offsets);VkCommandBuffer cmd=context.command();layout_p->dispatch(cmd,(threads+255)/256,1,1,v.data(),64);context.submit(cmd);
}
static std::vector<float> dit_table_values(int frames,int start,bool spatial_only) {
    int tokens=frames*1200;std::vector<float> values((size_t)tokens*64*2);float* cs=values.data();float* sn=cs+(size_t)tokens*64;
    for(int token=0;token<tokens;++token){int f=token/1200,pixel=token%1200,y=pixel/40,x=pixel%40;
        for(int p=0;p<64;++p){double angle=0;bool zero=true,one=true;
            if(!spatial_only&&p<22){angle=(start+f)*std::pow(10000.0,-2.0*p/44.0);one=zero=false;}
            else if(spatial_only&&p>=22&&p<43){angle=y*std::pow(10000.0,-2.0*(p-22)/42.0);one=zero=false;}
            else if(spatial_only&&p>=43){angle=x*std::pow(10000.0,-2.0*(p-43)/42.0);one=zero=false;}
            cs[(size_t)token*64+p]=one?1.0f:float(std::cos(angle));sn[(size_t)token*64+p]=zero?0.0f:float(std::sin(angle));}}
    return values;
}
static std::vector<float> past_table_values(int cap,const std::vector<int>& positions) {
    int tokens=cap*1200;std::vector<float> values((size_t)tokens*64*2,0);float* cs=values.data();float* sn=cs+(size_t)tokens*64;
    for(int slot=0;slot<cap;++slot)for(int pixel=0;pixel<1200;++pixel)for(int p=0;p<64;++p){int token=slot*1200+pixel;
        if(p<22){double angle=positions[slot]*std::pow(10000.0,-2.0*p/44.0);cs[(size_t)token*64+p]=float(std::cos(angle));sn[(size_t)token*64+p]=float(std::sin(angle));}
        else cs[(size_t)token*64+p]=1.0f;}
    return values;
}
static std::vector<float> dec_table_values(int frames,const std::vector<int>& tpos) {
    int tokens=frames*4800;std::vector<float> values((size_t)tokens*32*2);float* cs=values.data();float* sn=cs+(size_t)tokens*32;
    for(int token=0;token<tokens;++token){int f=token/4800,pixel=token%4800,y=pixel/80,x=pixel%80;
        for(int p=0;p<32;++p){double angle;if(p<8)angle=tpos[f]*std::pow(10000.0,-2.0*p/16.0);else if(p<20)angle=y*std::pow(10000.0,-2.0*(p-8)/24.0);else angle=x*std::pow(10000.0,-2.0*(p-20)/24.0);
            cs[(size_t)token*32+p]=float(std::cos(angle));sn[(size_t)token*32+p]=float(std::sin(angle));}}
    return values;
}
void Executor::prepare_tables() {
    for(int step=0;step<6;++step){int frames=step==0?6:2,start=step==0?0:6+(step-1)*2;
        auto spatial=dit_table_values(frames,start,true),current=dit_table_values(frames,start,false);
        spatial_tables[step].cos=upload(spatial.data(),frames*1200*64*4);spatial_tables[step].sin=upload(spatial.data()+frames*1200*64,frames*1200*64*4);
        current_tables[step].cos=upload(current.data(),frames*1200*64*4);current_tables[step].sin=upload(current.data()+frames*1200*64,frames*1200*64*4);}
    auto dec=[&](Tables& t,const std::vector<int>& positions){auto v=dec_table_values(positions.size(),positions);size_t half=v.size()/2;t.cos=upload(v.data(),half*4);t.sin=upload(v.data()+half,half*4);};
    dec(bbq_first,{0});dec(bbq_later,{1});dec(bbk_first,{0});dec(bbk_later,{0,1});dec(rfq_first,{0,1,2,3});dec(rfq_later,{4,5,6,7});dec(rfk_first,{0,1,2,3});dec(rfk_later,{0,1,2,3,4,5,6,7});
    debug_dump("bbq_cos.f32",bbq_first.cos,128*4);debug_dump("bbq_sin.f32",bbq_first.sin,128*4);
    std::array<uint32_t,16> v{};v[1]=4800;v[2]=8;v[3]=64;v[5]=4116;layout(21,dec_q,dummy,bbq_first.cos,bbq_first.sin,dummy,dummy,dec_q,gemm_float,dummy,v,16);debug_dump("rope_lookup.f32",gemm_float,64);
}
void Executor::prepare_input() {
    uint64_t header=0;std::memcpy(&header,input.data+8,8);uint64_t offset=16+header;
    source_u8.upload_device(input.data+offset,61*240*320*3);noise_all=rvk::Buffer(context,(uint64_t)48*(6+5*2)*LH*LW*4,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    noise_all.upload_device(input.data+offset+61*240*320*3,noise_all.size);
    debug_dump("noise_device.f32",noise_all,64);
    debug_dump("source_first.u8",source_u8,32);
}
void Executor::prepare_metadata() {
    std::map<std::string,Planner> planners;for(const auto& l:layers)if(l.cap&&!planners.count(l.action))planners[l.action]=Planner{l.action,l.cap,{}};
    for(int step=0;step<6;++step){int frames=step==0?6:2,start=step==0?0:6+(step-1)*2,origin=std::max(0,start+frames-22);
        for(auto& [action,planner]:planners){planner.metadata(origin,metadata[step]);planner.commit(start,frames,metadata[step]);auto v=past_table_values(planner.cap,metadata[step].positions[action]);size_t half=v.size()/2;past_tables[{step,action}].cos=upload(v.data(),half*4);past_tables[{step,action}].sin=upload(v.data()+half,half*4);}}
    debug_dump("past_cos.f32",past_tables[{1,"recent_1"}].cos,1200*64*4);debug_dump("past_sin.f32",past_tables[{1,"recent_1"}].sin,1200*64*4);
}
void Executor::debug_dump(const std::string& name,rvk::Buffer& buffer,uint64_t bytes) {
    const char* directory=getenv("RECAVSR_DEBUG_DIR");if(!directory)return;
    std::vector<uint8_t> values(bytes);buffer.download_device(values.data(),bytes);
    std::ofstream stream(std::string(directory)+"\\"+name,std::ios::binary|std::ios::trunc);stream.write(reinterpret_cast<const char*>(values.data()),bytes);
}
void Executor::reset_state() {
    std::array<uint32_t,16> v{};v[1]=1;
    for(auto& l:layers)if(l.cap){v[1]=l.cap*SPAN*DIM;layout(14,dummy,dummy,dummy,dummy,dummy,dummy,l.cache.key,dummy,dummy,v,v[1]);layout(14,dummy,dummy,dummy,dummy,dummy,dummy,l.cache.value,dummy,dummy,v,v[1]);}
    v[1]=2*4800*2048;layout(14,dummy,dummy,dummy,dummy,dummy,dummy,c1_prev,dummy,dummy,v,v[1]);
    v[1]=6*48*LH*LW;layout(14,dummy,dummy,dummy,dummy,dummy,dummy,recycle,dummy,dummy,v,v[1]);
    v[1]=2*3*H*W;layout(14,dummy,dummy,dummy,dummy,dummy,dummy,previous_lq,dummy,dummy,v,v[1]);
    for(auto& l:decoder){v[1]=l.cache_k.size/2;layout(14,dummy,dummy,dummy,dummy,dummy,dummy,l.cache_k,dummy,dummy,v,v[1]);v[1]=l.cache_v.size/2;layout(14,dummy,dummy,dummy,dummy,dummy,dummy,l.cache_v,dummy,dummy,v,v[1]);}
}

void Executor::dit_step(int step,int start,int valid,int rgb_frames) {
    std::cout<<"stage=dit_step_"<<step<<"\n";
    int frames=step==0?6:2,tokens=frames*SPAN;bool prefix=step==0;
    uint64_t noise_offset=(uint64_t)48*(prefix?0:6+(step-1)*2)*LH*LW;
    std::array<uint32_t,16> v{};
    v[1]=start;v[2]=valid;v[3]=rgb_frames;v[4]=240;v[5]=320;v[6]=H;v[7]=W;
    layout(2,dummy,dummy,dummy,dummy,dummy,source_u8,lq,dummy,dummy,v,3*rgb_frames*H*W);
    if(step==0)debug_dump("lq_0.bf16",lq,(uint64_t)rgb_frames*3*H*W*2);
    v={};v[1]=frames;v[2]=LH;v[3]=LW;v[4]=1;
    layout(0,dummy,dummy,noise_all,dummy,dummy,dummy,im2col,dummy,dummy,v,tokens*192,noise_offset*4);
    if(step==0)debug_dump("patch_a_0.bf16",im2col,(uint64_t)tokens*192*2);
    gemm(im2col,patch.weight,&patch.bias,hidden,tokens,DIM,192);
    if(step==0)debug_dump("patch_only_0.bf16",hidden,(uint64_t)tokens*DIM*2);
    v[4]=0;layout(19,recycle,dummy,dummy,dummy,dummy,dummy,im2col,dummy,dummy,v,tokens*192);
    gemm(im2col,patch.weight,&patch.bias,hidden2,tokens,DIM,192);gemm(hidden2,sr.weight,&sr.bias,temp2,tokens,DIM,DIM);element(hidden,temp2,nullptr,hidden,tokens*DIM,DIM,0);
    if(step==0)debug_dump("initial_0.bf16",hidden,(uint64_t)tokens*DIM*2);
    if(getenv("RECAVSR_INITIAL_ONLY"))return;
    int c1_frames=prefix?11:4;v={};v[1]=c1_frames;v[2]=LH;v[3]=LW;v[4]=768;v[5]=4;v[6]=2;v[7]=1;v[8]=rgb_frames;v[9]=prefix;v[10]=1;
    for(int m0=0;m0<c1_frames*LH*LW;m0+=4096){int rows=std::min(4096,c1_frames*LH*LW-m0);v[12]=m0;
        layout(3,lq,previous_lq,dummy,dummy,dummy,dummy,im2col,dummy,dummy,v,rows*768*36);
        if(step==0&&m0==0)debug_dump("im2col_0.bf16",im2col,4096);
        if(step==0&&m0==4096)debug_dump("im2col_4096.bf16",im2col,4096);
        gemm(im2col,lq_conv1.weight,&lq_conv1.bias,c1,rows,2048,27648,0,m0*2048);}
    if(step==0)debug_dump("c1_raw_0.bf16",c1,(uint64_t)c1_frames*LH*LW*2048*2);
    normalize(c1,2048,&lq_norm1,nullptr,nullptr,nullptr,c1,c1_frames*LH*LW,2048,1e-6,true);element(c1,c1,nullptr,c1,c1_frames*LH*LW*2048,2048,2);
    if(step==0)debug_dump("c1_0.bf16",c1,(uint64_t)c1_frames*LH*LW*2048*2);
    v={};v[1]=frames;v[2]=30;v[3]=40;v[4]=2048;v[5]=4;v[6]=2;v[7]=2;v[8]=c1_frames;v[9]=prefix;v[10]=0;
    for(int m0=0;m0<tokens;m0+=4096){int rows=std::min(4096,tokens-m0);v[12]=m0;
        layout(3,c1,c1_prev,dummy,dummy,dummy,dummy,im2col,dummy,dummy,v,rows*2048*36);
        gemm(im2col,lq_conv2.weight,&lq_conv2.bias,temp,rows,DIM,73728,0,m0*DIM);}
    if(step==0)debug_dump("c2_raw_0.bf16",temp,(uint64_t)tokens*DIM*2);
    normalize(temp,DIM,&lq_norm2,nullptr,nullptr,nullptr,temp,tokens,DIM,1e-6,true);element(temp,temp,nullptr,temp,tokens*DIM,DIM,2);
    if(step==0)debug_dump("c2_0.bf16",temp,(uint64_t)tokens*DIM*2);
    gemm(temp,lq_out.weight,&lq_out.bias,temp2,tokens,DIM,DIM);element(hidden,temp2,nullptr,hidden,tokens*DIM,DIM,0);
    copy(c1,c1_prev,2*LH*LW*2048*2,(uint64_t)(c1_frames-2)*LH*LW*2048*2);
    v={};v[1]=rgb_frames;v[2]=3;v[3]=H*W;layout(8,lq,dummy,dummy,dummy,dummy,dummy,previous_lq,dummy,dummy,v,2*3*H*W);
    if(step==0)debug_dump("front_0.bf16",hidden,(uint64_t)tokens*DIM*2);
    if(step==1)debug_dump("front_1.bf16",hidden,(uint64_t)tokens*DIM*2);
    if(getenv("RECAVSR_STOP_BEFORE_LAYERS"))return;
    for(int index=0;index<30;++index){
        std::cout<<"stage=dit_layer_"<<index<<"\n"<<std::flush;
        auto& l=layers[index];stage_layer(l);
        normalize(hidden,DIM,nullptr,nullptr,nullptr,&l.mods,norm,tokens,DIM,1e-6,false);
        if(step==0&&index==0)debug_dump("norm.bf16",norm,(uint64_t)tokens*DIM*2);
        gemm(norm,l.qkv.weight,&l.qkv.bias,qkv,tokens,3*DIM,DIM);
        if(step==0&&index==0)debug_dump("qkv.bf16",qkv,(uint64_t)tokens*3*DIM*2);
        normalize(qkv,3*DIM,&l.normq1,nullptr,nullptr,nullptr,qnorm,tokens,DIM,1e-6,true);normalize(qkv,3*DIM,&l.normk1,nullptr,nullptr,nullptr,knorm,tokens,DIM,1e-6,true,DIM);
        v={};v[1]=tokens;v[2]=24;v[3]=128;layout(4,qnorm,dummy,spatial_tables[step].cos,spatial_tables[step].sin,dummy,dummy,qrot,dummy,dummy,v,tokens*24*64);
        layout(4,qrot,dummy,current_tables[step].cos,current_tables[step].sin,dummy,dummy,qnorm,dummy,dummy,v,tokens*24*64);
        if(step==0&&index==0)debug_dump("q_temporal.bf16",qnorm,(uint64_t)tokens*DIM*2);
        layout(4,knorm,dummy,spatial_tables[step].cos,spatial_tables[step].sin,dummy,dummy,kspat,dummy,dummy,v,tokens*24*64);
        layout(4,kspat,dummy,current_tables[step].cos,current_tables[step].sin,dummy,dummy,krot,dummy,dummy,v,tokens*24*64);
        if(step==0&&index==0)debug_dump("k_temporal.bf16",krot,(uint64_t)tokens*DIM*2);
        if(l.cap){if(step==1&&index==2){debug_dump("past_key_2.bf16",l.cache.key,(uint64_t)l.cap*SPAN*DIM*2);debug_dump("past_value_2.bf16",l.cache.value,(uint64_t)l.cap*SPAN*DIM*2);}auto& t=past_tables[{step,l.action}];layout(4,l.cache.key,dummy,t.cos,t.sin,dummy,dummy,past_rot,dummy,dummy,v,l.cap*SPAN*24*64);if(step==1&&index==2)debug_dump("past_rot_2.bf16",past_rot,(uint64_t)l.cap*SPAN*DIM*2);meta_slots.upload_device(metadata[step].slots[l.action].data(),l.cap*4);}
        v={};v[1]=tokens;v[2]=DIM;layout(6,qkv,dummy,dummy,dummy,dummy,dummy,vnorm,dummy,dummy,v,tokens*DIM);
        struct{uint32_t frames,height,width,cap;} ap{(uint32_t)frames,30,40,(uint32_t)l.cap};
        dit_attention_p->bind({&qnorm,&krot,&vnorm,l.cap?&l.cache.key:&dummy,l.cap?&l.cache.value:&dummy,l.cap?&meta_slots:&dummy,&attn});
        VkCommandBuffer ac=context.command();dit_attention_p->dispatch(ac,(tokens*24+127)/128,1,1,&ap,sizeof(ap));context.submit(ac);
        if(step==0&&index==0)debug_dump("attention.bf16",attn,(uint64_t)tokens*DIM*2);
        if(step==1&&index==2){debug_dump("attention_2.bf16",attn,(uint64_t)tokens*DIM*2);debug_dump("q_2.bf16",qnorm,(uint64_t)tokens*DIM*2);debug_dump("k_2.bf16",krot,(uint64_t)tokens*DIM*2);debug_dump("v_2.bf16",vnorm,(uint64_t)tokens*DIM*2);}
        gemm(attn,l.out1.weight,&l.out1.bias,norm,tokens,DIM,DIM);element(hidden,norm,&l.mods,hidden,tokens*DIM,DIM,1,2*DIM);
        if(step==0&&index==0)debug_dump("hidden_self.bf16",hidden,(uint64_t)tokens*DIM*2);
        normalize(hidden,DIM,&l.norm2w,nullptr,&l.norm2b,nullptr,norm,tokens,DIM,1e-6,false);gemm(norm,l.q2.weight,&l.q2.bias,qnorm,tokens,DIM,DIM);
        normalize(qnorm,DIM,&l.normq2,nullptr,nullptr,nullptr,qrot,tokens,DIM,1e-6,true);
        struct{uint32_t tokens;} cp{(uint32_t)tokens};cross_attention_p->bind({&qrot,&l.crossk,&l.crossv,&attn});VkCommandBuffer cc=context.command();cross_attention_p->dispatch(cc,(tokens*24+127)/128,1,1,&cp,sizeof(cp));context.submit(cc);
        if(step==0&&index==0)debug_dump("cross.bf16",attn,(uint64_t)tokens*DIM*2);
        gemm(attn,l.out2.weight,&l.out2.bias,norm,tokens,DIM,DIM);element(hidden,norm,nullptr,hidden,tokens*DIM,DIM,4);
        if(step==0&&index==0)debug_dump("hidden_cross.bf16",hidden,(uint64_t)tokens*DIM*2);
        normalize(hidden,DIM,nullptr,nullptr,nullptr,&l.mods,norm,tokens,DIM,1e-6,false,0,3*DIM);gemm(norm,l.ffn1.weight,&l.ffn1.bias,ffn,tokens,FFN,DIM,1);gemm(ffn,l.ffn2.weight,&l.ffn2.bias,norm,tokens,DIM,FFN);
        element(hidden,norm,&l.mods,hidden,tokens*DIM,DIM,1,5*DIM);
        if(step==0&&index==0)debug_dump("layer_0.bf16",hidden,(uint64_t)tokens*DIM*2);
        if(step==1)debug_dump((std::string("layer_")+std::to_string(index)+".bf16").c_str(),hidden,(uint64_t)tokens*DIM*2);
        if(step==1&&index==2)debug_dump("layer_2.bf16",hidden,(uint64_t)tokens*DIM*2);
        if(getenv("RECAVSR_STOP_AFTER_LAYER0"))return;
        if(l.cap){meta_src.upload_device(metadata[step].source[l.action].data(),l.cap*4);struct{uint32_t cap,span,dim;} kp{(uint32_t)l.cap,SPAN,DIM};kv_p->bind({&l.cache.key,&l.cache.value,&kspat,&vnorm,&meta_src});VkCommandBuffer kc=context.command();kv_p->dispatch(kc,(l.cap*SPAN*DIM+255)/256,1,1,&kp,sizeof(kp));context.submit(kc);}
        release_layer(l);
    }
    normalize(hidden,DIM,nullptr,nullptr,nullptr,&back_mod,norm,tokens,DIM,1e-6,false);gemm(norm,back_proj.weight,&back_proj.bias,temp,tokens,192,DIM);
    v={};v[1]=frames;v[2]=LH;v[3]=LW;layout(1,temp,dummy,noise_all,dummy,dummy,dummy,dummy,result,dummy,v,frames*48*LH*LW,noise_offset*4);
    v={};v[1]=frames;v[2]=LH*LW;layout(7,dummy,dummy,result,dummy,dummy,dummy,recycle,dummy,dummy,v,2*48*LH*LW);
    if(step==0)debug_dump("latent_0.f32",result,(uint64_t)frames*48*LH*LW*4);
    if(step==1)debug_dump("latent_1.f32",result,(uint64_t)frames*48*LH*LW*4);
}

void Executor::decode_step(int latent_index,int lq_offset,int output_offset) {
    const int SPAN=LH*LW;
    bool first=output_offset==0;std::array<uint32_t,16> v{};int lq_total=output_offset<21?21:8;
    v[1]=SPAN;v[2]=LH;v[3]=LW;v[4]=first;v[5]=lq_offset;v[6]=lq_total;layout(10,lq,dummy,dummy,dummy,dummy,dummy,dec_packed,dummy,dummy,v,4*SPAN*768);
    gemm(dec_packed,dec_lr_stem.weight,&dec_lr_stem.bias,dec_features,4*SPAN,48,768);
    v={};v[1]=SPAN;layout(11,dec_features,dummy,dummy,dummy,dummy,dummy,dec_packed,dummy,dummy,v,SPAN*192);
    gemm(dec_packed,dec_lr_early.weight,nullptr,dec_early,SPAN,512,192);gemm(dec_features,dec_lr_late.weight,nullptr,dec_late,4*SPAN,512,48);
    if(first){debug_dump("early.bf16",dec_early,(uint64_t)SPAN*512*2);debug_dump("late.bf16",dec_late,(uint64_t)4*SPAN*512*2);}
    int latent_frames=output_offset<21?6:2;v={};v[1]=SPAN;v[2]=latent_frames;v[3]=latent_index;
    layout(9,dec_mean,dec_std,result,dummy,dummy,dummy,dec_q,dummy,dummy,v,SPAN*48);
    if(first)debug_dump("dec_input.bf16",dec_q,(uint64_t)SPAN*48*2);
    gemm(dec_q,dec_latent.weight,&dec_latent.bias,dec_hidden,SPAN,512,48);
    if(first)debug_dump("latent_hidden.bf16",dec_hidden,(uint64_t)SPAN*512*2);
    element(dec_hidden,dec_early,nullptr,dec_hidden,SPAN*512,512,0);
    if(first)debug_dump("dec_hidden.bf16",dec_hidden,(uint64_t)SPAN*512*2);
    auto run_block=[&](int index,int query_frames){
        auto& l=decoder[index];int qtokens=query_frames*SPAN,total_frames=first?query_frames:query_frames*2,all_tokens=total_frames*SPAN;
        normalize(dec_hidden,512,nullptr,&l.attn_norm,nullptr,nullptr,dec_norm,qtokens,512,1e-5,true);
        gemm(dec_norm,l.q.weight,&l.q.bias,dec_q,qtokens,512,512);gemm(dec_norm,l.k.weight,&l.k.bias,dec_k,qtokens,128,512);gemm(dec_norm,l.v.weight,&l.v.bias,dec_v,qtokens,128,512);
        if(first&&index==0){debug_dump("first_k_linear.bf16",dec_k,(uint64_t)qtokens*128*2);debug_dump("first_v_linear.bf16",dec_v,(uint64_t)qtokens*128*2);}
        normalize(dec_k,64,nullptr,&l.key_norm,nullptr,nullptr,dec_k,qtokens*2,64,1e-5,true);normalize(dec_v,64,nullptr,&l.value_norm,nullptr,nullptr,dec_v,qtokens*2,64,1e-5,true);
        if(first&&index==0){debug_dump("first_q.bf16",dec_q,(uint64_t)qtokens*512*2);debug_dump("first_k.bf16",dec_k,(uint64_t)qtokens*128*2);debug_dump("first_v.bf16",dec_v,(uint64_t)qtokens*128*2);}
        if(first){copy(dec_k,dec_allk,(uint64_t)qtokens*128*2);copy(dec_v,dec_allv,(uint64_t)qtokens*128*2);}
        else{copy(l.cache_k,dec_allk,l.cache_k.size);copy(l.cache_v,dec_allv,l.cache_v.size);copy(dec_k,dec_allk,(uint64_t)qtokens*128*2,0,(uint64_t)qtokens*128*2);copy(dec_v,dec_allv,(uint64_t)qtokens*128*2,0,(uint64_t)qtokens*128*2);}
        Tables* qt=index<12?(first?&bbq_first:&bbq_later):(first?&rfq_first:&rfq_later);Tables* kt=index<12?(first?&bbk_first:&bbk_later):(first?&rfk_first:&rfk_later);
        if(first&&index==0){std::array<uint32_t,16> dv{};dv[1]=qtokens;dv[2]=8;dv[3]=64;dv[5]=4116;layout(21,dec_q,dummy,qt->cos,qt->sin,dummy,dummy,dec_q,gemm_float,dummy,dv,16);debug_dump("rope_lookup.f32",gemm_float,64);}
        v={};v[1]=qtokens;v[2]=8;v[3]=64;layout(4,dec_q,dummy,qt->cos,qt->sin,dummy,dummy,dec_attn,dummy,dummy,v,qtokens*8*32);
        v[1]=all_tokens;v[2]=2;layout(4,dec_allk,dummy,kt->cos,kt->sin,dummy,dummy,dec_temp,dummy,dummy,v,all_tokens*2*32);
        if(first&&index==0){debug_dump("first_q_rope.bf16",dec_attn,(uint64_t)qtokens*512*2);debug_dump("first_k_rope.bf16",dec_temp,(uint64_t)all_tokens*128*2);}
        struct{uint32_t qf,tf,h,w;} ap{(uint32_t)query_frames,(uint32_t)total_frames,LH,LW};flash_attention_p->bind({&dec_attn,&dec_temp,&dec_allv,&dec_norm});
        VkCommandBuffer ac=context.command();flash_attention_p->dispatch(ac,(qtokens*8+127)/128,1,1,&ap,sizeof(ap));context.submit(ac);
        if(first&&index==0)debug_dump("first_attention_input.bf16",dec_norm,(uint64_t)qtokens*512*2);
        gemm(dec_norm,l.out.weight,&l.out.bias,dec_attn,qtokens,512,512);element(dec_hidden,dec_attn,nullptr,dec_hidden,qtokens*512,512,4);
        if(first&&index==0)debug_dump("first_after_attention.bf16",dec_hidden,(uint64_t)qtokens*512*2);
        normalize(dec_hidden,512,nullptr,&l.ffn_norm,nullptr,nullptr,dec_norm,qtokens,512,1e-5,true);
        gemm(dec_norm,l.gate.weight,&l.gate.bias,dec_gate,qtokens,2048,512);gemm(dec_norm,l.up.weight,&l.up.bias,dec_up,qtokens,2048,512);element(dec_gate,dec_up,nullptr,dec_gate,qtokens*2048,2048,3);
        gemm(dec_gate,l.down.weight,&l.down.bias,dec_norm,qtokens,512,2048);
        if(first&&index==0)debug_dump("first_ffn.bf16",dec_norm,(uint64_t)qtokens*512*2);
        element(dec_hidden,dec_norm,nullptr,dec_hidden,qtokens*512,512,4);
        copy(dec_k,l.cache_k,(uint64_t)qtokens*128*2);copy(dec_v,l.cache_v,(uint64_t)qtokens*128*2);
        if(first)debug_dump((std::string("dec_block_")+(index<10?"0":"")+std::to_string(index)+".bf16").c_str(),dec_hidden,(uint64_t)qtokens*512*2);
    };
    for(int i=0;i<12;++i)run_block(i,1);
    gemm(dec_hidden,dec_temporal.weight,&dec_temporal.bias,dec_temp,SPAN,2048,512);
    v={};v[1]=SPAN;layout(12,dec_temp,dec_late,dummy,dummy,dummy,dummy,dec_hidden,dummy,dummy,v,4*SPAN*512);
    run_block(12,4);run_block(13,4);
    if(first)debug_dump("dec_final_hidden.bf16",dec_hidden,(uint64_t)4*SPAN*512*2);
    gemm(dec_hidden,dec_spatial0.weight,&dec_spatial0.bias,dec_gate,4*SPAN,2048,512,2);gemm(dec_gate,dec_spatial1.weight,&dec_spatial1.bias,dec_packed,4*SPAN,768,2048);
    if(first)debug_dump("dec_packed.bf16",dec_packed,(uint64_t)4*SPAN*768*2);
    v={};v[1]=output_offset;v[2]=first?3:0;v[3]=LH;v[4]=LW;layout(13,dec_packed,dummy,dummy,dummy,dummy,dummy,dummy,dummy,output_u8,v,(4-(first?3:0))*H*W*3);
    if(first)debug_dump("rgb_first.u8",output_u8,32);
}
void Executor::run(int run_index,const std::string& output_path) {
    streamed_bytes=0;reset_state();std::cout<<"stage=reset_ok\n";auto started=std::chrono::steady_clock::now();int latent_base=0;
    for(int step=0;step<max_steps;++step){int start=step==0?0:21+(step-1)*8,rgb_frames=step==0?21:8;dit_step(step,start,rgb_frames,rgb_frames);if(getenv("RECAVSR_FRONT_ONLY"))break;int latents=step==0?6:2;
        for(int j=0;j<latents;++j){int global=latent_base+j,output_offset=global==0?0:1+(global-1)*4,lq_offset=step==0?(j==0?0:1+(j-1)*4):j*4;decode_step(j,lq_offset,output_offset);if(getenv("RECAVSR_STOP_AFTER_DECODER0"))break;}
        latent_base+=latents;std::cout<<"run="<<run_index<<" step="<<step+1<<"/6\n"<<std::flush;}
    output_u8.download_device(host_output.data(),host_output.size());double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    HANDLE file=CreateFileA(output_path.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);if(file==INVALID_HANDLE_VALUE)throw std::runtime_error("Cannot create new output "+output_path);
    DWORD written=0;if(!WriteFile(file,host_output.data(),static_cast<DWORD>(host_output.size()),&written,nullptr)||written!=host_output.size()){CloseHandle(file);throw std::runtime_error("Failed to write output");}CloseHandle(file);
    PROCESS_MEMORY_COUNTERS_EX memory{};memory.cb=sizeof(memory);GetProcessMemoryInfo(GetCurrentProcess(),reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&memory),sizeof(memory));
    std::ofstream report(output_path+".json");report<<"{\n  \"run\": "<<run_index<<",\n  \"frames\": 61,\n  \"loop_s\": "<<elapsed<<",\n  \"fps\": "<<61.0/elapsed<<",\n  \"allocator_peak_bytes\": "<<rvk::Buffer::peak_total<<",\n  \"streamed_bytes_this_run\": "<<streamed_bytes<<",\n  \"process_peak_working_set_bytes\": "<<memory.PeakWorkingSetSize<<",\n  \"output_bytes\": "<<host_output.size()<<"\n}\n";
    std::cout<<"run="<<run_index<<" loop_s="<<elapsed<<" allocator_peak="<<rvk::Buffer::peak_total<<"\n";
}
}  // namespace
int main(int argc,char** argv) {
    try{
        std::string pack,input,output,shaders;int warmups=0,runs=1,max_steps=6;
        for(int i=1;i<argc;++i){std::string arg=argv[i];auto next=[&]{return std::string(argv[++i]);};
            if(arg=="--pack")pack=next();else if(arg=="--input")input=next();else if(arg=="--output-dir")output=next();else if(arg=="--shaders")shaders=next();else if(arg=="--warmups")warmups=std::stoi(next());else if(arg=="--runs")runs=std::stoi(next());else if(arg=="--max-steps")max_steps=std::stoi(next());else throw std::runtime_error("Unknown argument "+arg);}
        if(pack.empty()||input.empty()||output.empty()||shaders.empty())throw std::runtime_error("Required: --pack --input --output-dir --shaders [--warmups 0 --runs 1]");
        if(CreateDirectoryA(output.c_str(),nullptr)==0)throw std::runtime_error("Output directory must not already exist: "+output);
        Executor executor(pack,input,shaders,max_steps);for(int i=0;i<warmups;++i)executor.run(-1-i,output+"\\warmup_"+std::to_string(i)+".rgb");for(int i=0;i<runs;++i)executor.run(i,output+"\\run_"+std::to_string(i)+".rgb");return 0;
    }catch(const std::exception& error){std::cerr<<"EXECUTOR_ERROR: "<<error.what()<<"\n";return 1;}
}
