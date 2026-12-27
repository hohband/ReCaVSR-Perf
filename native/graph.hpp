#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
using Ptr = uint64_t; // device byte address
constexpr size_t MiB = 1ull << 20;
constexpr int plane = 4800, spanB1 = 1200, dim = 3072, rgb = plane*768;
inline void check(bool ok, const string &what) {
    if (!ok) throw runtime_error(what);
}
inline double now() {
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}
struct Op {
    Ptr y, x, b=0, c=0, d=0;
    int n=0, w=0, s=0, t=0, mode=0;
};
enum Kind {Point, Norm, Gemm, Attention, Copy};
struct Group {size_t offset=0, bytes=0; Ptr gpu=0,front=0; size_t frontBytes=0;};
// A backend may rearrange the in-memory copy of a tensor during loading.
// The indexed disk format is shared and remains read-only.
template<class Device> struct TensorReader {
    void read(ifstream& f,const string&,unsigned char* dst,size_t n){
        check(bool(f.read((char*)dst,n)),"short read");
    }
};
struct Weights {
    Group g[33]{};
    struct Entry {int id; size_t offset;};
    map<string, Entry> index;
    vector<unsigned char> data;
    Ptr stream=0;
    size_t streamed=0;
    template<class Device> void read(string dir,Device &dev,int resident) {
        ifstream idx(dir+"/index.txt");
        int i; size_t off, n; string name;
        size_t end=0;
        struct Range {int id; size_t dst,len; string key;};
        vector<Range> spans;
        while(idx >> i >> name >> off >> n) {
            check(i>=0 && i<33 && off==end && n && n<512*MiB, "bad index");

            index[name]={i,g[i].bytes};
            end=off+((n+255)&~size_t(255));
            spans.push_back({i,g[i].bytes,end-off,name});
            g[i].bytes+=end-off;
        }
        for(auto &a:g) check(a.bytes>0,"missing group");
        check(filesystem::file_size(dir+"/model.bin")==end,"bad model length");
        ifstream f(dir+"/model.bin",ios::binary);
        for(int j=1;j<33;j++)g[j].offset=g[j-1].offset+g[j-1].bytes;
        // Backends may expose their upload buffers directly. Keep the
        // resident prefix (and any unmapped groups) in ordinary CPU memory.
        unsigned char *dest[33]{};
        size_t bytes=0;
        for(int j=0;j<33;j++){
            if(j>resident)dest[j]=dev.uploadBuffer(g[j]);
            if(!dest[j])bytes=g[j].offset+g[j].bytes;
        }
        data.resize(bytes);
        TensorReader<Device> reader;
        for(const auto &a:spans){
            auto p=dest[a.id]?dest[a.id]:data.data()+g[a.id].offset;
            reader.read(f,a.key,p+a.dst,a.len);
        }
    }
    Ptr operator()(const string &name) const {
        auto it=index.find(name);
        check(it!=index.end(),"missing "+name);
        auto a=it->second;
        auto &group=g[a.id];
        if(a.offset<group.frontBytes)return group.front+a.offset;
        return (group.gpu?group.gpu:stream)+a.offset;
    }
};

// Device provides alloc, init, upload, dispatch, mark and download.
// group 0 is the small persistent set, 1/2 causal convolutions, 3..32 DiT.
template<class Device> struct B1 {
    Device &dev;
    Weights wt;
    Ptr base=0,input,output,lq,state,recycle,latent,hidden,tmp,q,k,v,att,ff;
    Ptr dk[30]{},dv[30]{},fk[14],fv[14];
    bool compact=getenv("ASTRA_COMPACT")!=nullptr;
    int hostFrom=0;
    size_t used=0,cacheBytes=0;
    Ptr cacheBase=0;
    static constexpr int recent[30]={0,0,1,0,2,0,2,4,0,2,4,4,2,4,0,4,2,4,2,4,2,0,2,2,0,2,0,1,0,0};
    static bool anchor(int i) {return i==9||i==11||i==13||i==14||i==15||i==17||i==18||i==22;}
    Ptr take(size_t elements) {
        Ptr p=base+used;
        used+=(elements*2+255)&~size_t(255);
        return p;
    }
    void layout(){
        used=0;
        input=take(21*rgb/32);
        // RGB8 output trails consumed LQ frames (2 bytes per packed sample).
        output=lq=take(21*rgb);
        // The first two planes survive across blocks. After conv2 consumes
        // the 11 current planes, reuse them for Q/K/V, attention and LR projections.
        state=take(2*plane*2048);
        const auto scratch=used;
        take(plane*4*(48+512));
        // At step 0 there are six current frames, then two plus at most
        // five cached frames (anchor 11 overlaps the four most recent).
        int capacity=compact?7:8;
        q=take(7200*dim);k=take(capacity*spanB1*dim);v=take(capacity*spanB1*dim);
        att=take(7200*dim);
        used=max(used,scratch+size_t(11*plane*2048)*2);
        if(compact){
            // Attention has finished before the FFN. Keep the decoder's
            // late features below Q intact until temporal projection.
            ff=q;
            used=max(used,size_t(ff-base)+size_t(2)*7200*14336);
        }
        recycle=take(7200*192); latent=take(7200*192);
        cacheBytes=0;
        for(int i=0;i<30;i++){
            size_t frames=recent[i]+2*anchor(i);
            if(compact){
                frames=0;
                for(int end=6;end<16;end+=2)frames=max(frames,history(i,end).size());
                check(frames+2<=size_t(capacity),"KV history capacity");
            }
            size_t n=frames*spanB1*dim;
            if(dev.hostKV&&i>=hostFrom){
                dk[i]=cacheBase+cacheBytes; dv[i]=dk[i]+2*n; cacheBytes+=4*n;
            }else{
                dk[i]=take(n);dv[i]=take(n);
            }
        }
        for(int i=0;i<14;i++){
            size_t n=(i<12?1:4)*plane*128;
            fk[i]=take(n);fv[i]=take(n);
        }
        hidden=take(7200*dim);tmp=take(7200*dim);
        if(!compact)ff=take(7200*14336); // also used for tiled im2col and decoder SwiGLU
    }
    Ptr allocateStream(size_t bytes){return dev.alloc(bytes);}
    B1(Device &device,string dir,int resident):dev(device){
        if(dev.hostKV)if(auto s=getenv("ASTRA_KV_FROM")){
            size_t consumed=0;
            hostFrom=stoi(s,&consumed);
            check(!s[consumed]&&hostFrom>=0&&hostFrom<28,"ASTRA_KV_FROM expects 0..27");
        }
        wt.read(dir,dev,resident);
        layout();
        base=dev.alloc(used);
        if(cacheBytes)cacheBase=dev.cache(cacheBytes);
        layout();
        cout<<"arena_bytes "<<used<<endl;
        size_t mx=0;
        for(int i=0;i<33;i++){
            Group &g=wt.g[i];
            if(i<=resident){
                g.gpu=dev.alloc(g.bytes);
                dev.init(g.gpu,wt.data.data()+g.offset,g.bytes);
            }else mx=max(mx,g.bytes);
        }
        if(mx) wt.stream=allocateStream(mx);
        dev.ready(wt);
    }
    ~B1(){dev.release();}
    void select(int i){
        Group &g=wt.g[i];
        if(!g.gpu){
            dev.upload(wt.stream,g.offset,g.bytes);
            wt.streamed+=g.bytes-g.frontBytes;
        }
    }
    void copy(Ptr dst,Ptr src,int count){
        if(count) dev.dispatch(Copy,{dst,src,0,0,0,count});
    }
    void point(int mode,Ptr y,Ptr x,int n,int w=0,int s=0,int t=0,Ptr b=0,Ptr c=0){
        dev.dispatch(Point,{y,x,b,c,0,n,w,s,t,mode});
    }
    void norm(Ptr y,Ptr x,int rows,int width,Ptr weight,Ptr bias=0,int mode=0){
        dev.dispatch(Norm,{y,x,weight,bias,0,rows,width,0,0,mode});
    }
    void linear(Ptr y,Ptr x,int m,int n,int inner,const string &name,bool bias=true){
        dev.dispatch(Gemm,{y,x,wt(name+".weight"),bias?wt(name+".bias"):0,0,m,n,inner});
    }
    void attention(Ptr y,Ptr query,Ptr key,Ptr val,int rows,int frames,int mode){
        dev.dispatch(Attention,{y,query,key,val,mode==1?tmp:0,rows,frames,0,0,mode});
    }
    void conv(Ptr dst,Ptr src,int rows,int stage,bool prefix){
        int width=stage==1?768:2048, out=stage==1?2048:3072;
        string suffix=to_string(stage);
        select(stage);
        // Both convolutions precede the first write to hidden. Its
        // 7200x3072 elements fit 768 or 256 im2col rows respectively.
        Ptr columns=compact?hidden:ff;
        int tile=compact?(stage==1?768:256):1280;
        for(int i=0;i<rows;i+=tile){
            int count=min(tile,rows-i);
            point(2,columns,src,count*36*width,width,i,prefix?3:0);
            linear(dst+2ull*i*out,columns,count,out,width*36,"lq_proj.conv"+suffix);
        }
        norm(dst,dst,rows,out,wt("lq_proj.norm"+suffix+".weight"),0,2);
    }
    void front(int step,int start,int frames){
        int m=frames*spanB1, n=m*dim;
        int c1=step?4:11;
        conv(state+2ull*2*plane*2048,lq,c1*plane,1,!step);
        conv(tmp,step?state:state+2ull*2*plane*2048,m,2,!step);
        copy(state,state+2ull*c1*plane*2048,2*plane*2048);
        linear(hidden,tmp,m,dim,dim,"lq_proj.out_proj");
        point(3,q,wt("noise"+to_string(step)),m*192);
        linear(tmp,q,m,dim,192,"patch_embedding");
        point(4,hidden,tmp,n);
        if(!start)point(0,recycle,0,m*192);
        linear(tmp,recycle,m,dim,192,"patch_embedding");
        linear(q,tmp,m,dim,dim,"sr_proj");
        point(4,hidden,q,n);
    }
    // Pack valid history first, followed by every current plane (bidirectional).
    // For this 16-latent clip the rolling origin never moves.
    vector<int> history(int i,int end){
        vector<int> ids;
        for(int f=0;f<end;f++)
            if(f>=end-recent[i] || (anchor(i)&&f%6==5)) ids.push_back(f);
        return ids;
    }
    void layer(int i,int start,int frames){
        select(i+3);
        string p="blocks."+to_string(i)+".";
        auto past=history(i,start);
        int m=frames*spanB1,n=m*dim,unit=spanB1*dim,old=int(past.size())*unit;
        Ptr mod=wt(p+"mod"), rope=wt("ditrope")+4ull*start*spanB1*128;
        norm(tmp,hidden,m,dim,mod+2*dim,mod,1);
        copy(k,dk[i],old);copy(v,dv[i],old);
        Ptr cur=k+2*old;
        linear(q,tmp,m,dim,dim,p+"attn1.to_q");
        linear(cur,tmp,m,dim,dim,p+"attn1.to_k");
        linear(v+2*old,tmp,m,dim,dim,p+"attn1.to_v");
        norm(q,q,m,dim,wt(p+"attn1.norm_q.weight"));
        norm(cur,cur,m,dim,wt(p+"attn1.norm_k.weight"));
        point(5,q,q,n/2,128,24,0,rope);
        point(5,cur,cur,n/2,128,24,0,rope);
        attention(att,q,k,v,m,int(past.size())+frames,0);
        int j=0;
        if(start+frames<16)for(int f:history(i,start+frames)){
            int idx=f<start?int(find(past.begin(),past.end(),f)-past.begin()):int(past.size())+f-start;
            if(idx!=j||f>=start){
                copy(dk[i]+2ull*j*unit,k+2ull*idx*unit,unit);
                copy(dv[i]+2ull*j*unit,v+2ull*idx*unit,unit);
            }
            j++;
        }
        linear(tmp,att,m,dim,dim,p+"attn1.to_out.0");
        point(4,hidden,tmp,n,dim,0,0,mod+4*dim);
        norm(tmp,hidden,m,dim,wt(p+"norm2.weight"),wt(p+"norm2.bias"),3);
        linear(q,tmp,m,dim,dim,p+"attn2.to_q");
        norm(q,q,m,dim,wt(p+"attn2.norm_q.weight"));
        attention(att,q,wt(p+"cross_k"),wt(p+"cross_v"),m,1,1);
        linear(tmp,att,m,dim,dim,p+"attn2.to_out.0");
        point(4,hidden,tmp,n);
        norm(tmp,hidden,m,dim,mod+8*dim,mod+6*dim,1);
        linear(ff,tmp,m,14336,dim,p+"ffn.net.0.proj");
        point(6,ff,ff,m*14336);
        linear(tmp,ff,m,dim,14336,p+"ffn.net.2");
        point(4,hidden,tmp,n,dim,0,0,mod+10*dim);
    }
    void back(int step,int frames){
        int m=frames*spanB1;
        Ptr mod=wt("outmod");
        norm(tmp,hidden,m,dim,mod+2*dim,mod,1);
        linear(q,tmp,m,192,dim,"proj_out");
        point(7,latent,q,m*192,0,0,0,wt("noise"+to_string(step)),recycle);
        copy(recycle,recycle+2ull*(m-2400)*192,step?0:2400*192);
        point(8,latent,latent,m*192,48,0,0,wt("std"),wt("mean"));
    }
    void decoderLayer(int i,bool first){
        bool refine=i>=12;
        string p=(refine?"temporal_refinement.blocks.":"backbone.blocks.")+to_string(refine?i-12:i)+".";
        int frames=refine?4:1, m=frames*plane,n=m*512,kv=m*128,prev=first?0:kv;
        norm(tmp,hidden,m,512,wt(p+"attention_norm.weight"),0,4);
        linear(q,tmp,m,512,512,p+"attention.query");
        copy(k,fk[i],prev);copy(v,fv[i],prev);
        Ptr ck=k+2*prev,cv=v+2*prev;
        linear(ck,tmp,m,128,512,p+"attention.key");
        linear(cv,tmp,m,128,512,p+"attention.value");
        norm(ck,ck,m*2,64,wt(p+"attention.key_norm.weight"),0,4);
        norm(cv,cv,m*2,64,wt(p+"attention.value_norm.weight"),0,4);
        // Store unrotated keys. Next step restarts the two-block window at t=0.
        copy(fk[i],ck,kv);copy(fv[i],cv,kv);
        Ptr rope=wt("decrope");
        point(5,q,q,n/2,64,8,0,rope+4ull*(first?0:m)*64);
        point(5,k,k,(prev+kv)/2,64,2,0,rope);
        attention(att,q,k,v,m,frames*(first?1:2),2);
        linear(tmp,att,m,512,512,p+"attention.output");
        point(4,hidden,tmp,n);
        norm(tmp,hidden,m,512,wt(p+"feed_forward_norm.weight"),0,4);
        linear(ff,tmp,m,2048,512,p+"feed_forward.gate");
        Ptr up=ff+2ull*m*2048;
        linear(up,tmp,m,2048,512,p+"feed_forward.up");
        point(9,ff,ff,m*2048,0,0,0,up);
        linear(tmp,ff,m,512,2048,p+"feed_forward.down");
        point(4,hidden,tmp,n);
    }
    void decode(int f,int frame,bool first,int srcOffset){
        int m=plane;
        Ptr features=state+2ull*2*plane*2048; // first two planes hold LQ history
        Ptr late=features+2ull*m*192;
        Ptr lr=lq+2ull*srcOffset*rgb;
        linear(features,lr,first?m:4*m,48,768,"lr_stem");
        point(10,tmp,features,m*192,48,first);
        linear(hidden,tmp,m,512,192,"lr_early_projection",false);
        linear(tmp,latent+2ull*f*m*48,m,512,48,"latent_projection");
        point(4,hidden,tmp,m*512);
        if(first)for(int j=1;j<4;j++)copy(features+2ull*m*48*j,features,m*48);
        linear(late,features,4*m,512,48,"lr_late_projection",false);
        for(int i=0;i<12;i++)decoderLayer(i,first);
        linear(tmp,hidden,m,2048,512,"temporal_projection");
        point(11,hidden,tmp,4*m*512,512,0,0,late);
        for(int i=12;i<14;i++)decoderLayer(i,first);
        linear(ff,hidden,4*m,2048,512,"spatial_projection.0");
        point(9,ff,ff,4*m*2048);
        linear(tmp,ff,4*m,768,2048,"spatial_projection.2");
        point(12,output+size_t(frame)*rgb,tmp+(first?6ull*rgb:0),first?rgb:4*rgb);
    }
    void run(unsigned char* in,unsigned char* out){
        wt.streamed=0;
        int start=0,offset=0;
        dev.begin();
        for(int step=0;step<6;step++){
            int frames=step?2:6, valid=step?8:21,extra=step?2:0;
            dev.inputCopy(input,in+size_t(offset-extra)*(rgb/16),(valid+extra)*(rgb/16));
            point(1,lq,input,(valid+extra)*rgb);
            dev.mark("prep");
            front(step,start,frames);
            dev.mark("lq_patch");
            for(int i=0;i<30;i++)layer(i,start,frames);
            back(step,frames);
            dev.mark("dit_blocks_out");
            int frame=0;
            for(int j=0;j<frames;j++){
                bool first=step==0 && j==0;
                decode(j,frame,first,frame+extra);
                frame+=first?1:4;
            }
            check(frame==valid,"bad schedule");
            dev.mark("decoder");
            dev.download(out+size_t(offset)*rgb,output,valid*rgb);
            dev.mark("download");
            start+=frames;offset+=frame;
        }
        dev.end();
        check(start==16 && offset==61,"incomplete");
    }
};

void audit();
template<class Device> int execute(int argc,char** argv) try {
    check(argc==6,"usage: exe pack_dir NEW_output_dir resident_groups[0..32] warmups runs");
    string dir=argv[1],outdir=argv[2];
    int resident=stoi(argv[3]),warm=stoi(argv[4]),runs=stoi(argv[5]);
    check(resident>=0&&resident<=32&&warm>=0&&runs>0,"bad arguments");
    check(filesystem::create_directory(outdir),"output exists");
    double t=now();
    Device dev;
    cout<<"device_s "<<now()-t<<endl;
    t=now();
    B1<Device> net(dev,dir,resident);
    cout<<"load_s "<<now()-t<<" resident "<<resident<<endl;
    vector<unsigned char> input(61*rgb/16),output(61*rgb);
    ifstream file(dir+"/lr.rgb",ios::binary);
    check(bool(file.read((char*)input.data(),input.size())),"input");
    for(int i=-warm;i<runs;i++){
        t=now();
        net.run(input.data(),output.data());
        double loop=now()-t;
        cout<<"run "<<i<<" loop_s "<<loop<<" stream_bytes "<<net.wt.streamed;
        dev.report();
        cout<<endl;
        if(i>=0){
            ofstream f(outdir+"/"+to_string(i)+".rgb",ios::binary);
            check(bool(f.write((char*)output.data(),output.size())),"output");
        }
    }
    audit();
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
