#include <cmath>
#define NOMINMAX
#include <windows.h>
#undef CreateSemaphore
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include "graph.hpp"

static void vk(VkResult code){
    check(code==VK_SUCCESS,"VkResult "+to_string(code));
}
#define INSTANCE(F) PFN_vk##F F=nullptr
#define FUNCTIONS(X) \
 X(CreateSemaphore) X(DestroySemaphore) X(EnumeratePhysicalDevices) X(GetPhysicalDeviceProperties) X(GetPhysicalDeviceQueueFamilyProperties) \
 X(GetPhysicalDeviceMemoryProperties2) X(GetPhysicalDeviceCooperativeMatrixPropertiesKHR) \
 X(CreateDevice) X(GetDeviceQueue) X(CreatePipelineLayout) X(CreateComputePipelines) \
 X(CreateShaderModule) X(CreateCommandPool) X(AllocateCommandBuffers) X(CreateQueryPool) \
 X(ResetCommandBuffer) X(BeginCommandBuffer) X(EndCommandBuffer) X(QueueSubmit) X(QueueWaitIdle) \
 X(CmdResetQueryPool) X(CmdWriteTimestamp) X(GetQueryPoolResults) X(CmdCopyBuffer) \
 X(CmdPipelineBarrier) X(CmdBindPipeline) X(CmdPushConstants) X(CmdDispatch) \
 X(CreateBuffer) X(GetBufferMemoryRequirements) X(AllocateMemory) X(BindBufferMemory) \
 X(GetBufferDeviceAddress) X(MapMemory) X(DestroyDevice) X(DestroyInstance) \
 X(DestroyBuffer) X(FreeMemory) X(DestroyShaderModule) X(DestroyPipelineLayout) \
 X(DestroyPipeline) X(DestroyCommandPool) X(DestroyQueryPool)
struct Vulkan {
    bool hostKV=getenv("ASTRA_HOST_KV")!=nullptr;
    bool profile=getenv("ASTRA_PROFILE")!=nullptr;
    size_t kvBytes=0;
    uint32_t queryLimit=profile?32768:4096;
#define DECL(F) INSTANCE(F);
    FUNCTIONS(DECL)
#undef DECL
    VkInstance instance{};
    VkPhysicalDevice gpu{};
    VkDevice dev{};
    VkQueue queue{},dma{};
    VkCommandPool dmaPool{};
    VkCommandBuffer prefetch{};
    VkSemaphore loaded{};
    uint32_t share[2]{};
    bool overlap=getenv("ASTRA_PREFETCH")!=nullptr;
    Weights* model=nullptr;
    Ptr spare=0,sharedSlots=0,convSlot=0;
    size_t stride=0;
    Ptr slot(int i)const{
        if(!sharedSlots)return spare;
        if(i==2)return convSlot;
        return sharedSlots+(i%2?0:stride);
    }
    size_t expected=0;
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkPipelineLayout layout{};
    VkPipeline pipeline[6]{};
    VkQueryPool queries{};
    VkPhysicalDeviceMemoryProperties2 mem{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    unsigned heap=0;
    size_t allocated=0,staged=0,peak=0;
    float period;
    struct Buffer {
        VkBuffer buf;VkDeviceMemory memory;Ptr addr;size_t n;unsigned char* host;
    };
    vector<Buffer> all;
    map<size_t,Buffer> weights;
    Buffer staging{},history{};
    Ptr cache(size_t n){
        // Logical addresses for Copy only. These never enter a shader.
        history=make(n,true);
        history.addr=UINT64_MAX-n;
        return history.addr;
    }
    unsigned char* uploadBuffer(const Group& g){
        if(getenv("ASTRA_BUFFERED_LOAD"))return nullptr;
        auto h=make(g.bytes,true);
        weights[g.offset]=h;
        return h.host;
    }
    vector<string> stages;
    bool recording=false;
    Vulkan(){
        auto dll=LoadLibraryExW(L"vulkan-1.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
        check(dll,"vulkan loader");
        auto get=(PFN_vkGetInstanceProcAddr)GetProcAddress(dll,"vkGetInstanceProcAddr");
        check(get,"vkGetInstanceProcAddr");
        auto create=(PFN_vkCreateInstance)get(nullptr,"vkCreateInstance");
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion=VK_API_VERSION_1_3;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo=&app;
        vk(create(&ci,nullptr,&instance));
#define LOAD(F) F=(PFN_vk##F)get(instance,"vk" #F);check(F,#F);
        FUNCTIONS(LOAD)
#undef LOAD
        uint32_t count=0;
        vk(EnumeratePhysicalDevices(instance,&count,nullptr));
        vector<VkPhysicalDevice> devices(count);
        vk(EnumeratePhysicalDevices(instance,&count,devices.data()));
        for(auto physical:devices){
            VkPhysicalDeviceProperties prop;
            GetPhysicalDeviceProperties(physical,&prop);
            if(prop.vendorID==(getenv("ASTRA_NV_VULKAN")?0x10de:0x1002)&&
               prop.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU){
                gpu=physical;period=prop.limits.timestampPeriod;
                cout<<prop.deviceName<<" driver "<<prop.driverVersion<<" api "<<prop.apiVersion
                    <<" timestamp_ns "<<period<<endl;
                break;
            }
        }
        check(gpu,"requested discrete device");
        vk(GetPhysicalDeviceCooperativeMatrixPropertiesKHR(gpu,&count,nullptr));
        vector<VkCooperativeMatrixPropertiesKHR> shapes(count,{VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
        vk(GetPhysicalDeviceCooperativeMatrixPropertiesKHR(gpu,&count,shapes.data()));
        bool available=false;
        for(auto a:shapes)if(a.MSize==16&&a.NSize==16&&a.KSize==16&&
            a.AType==VK_COMPONENT_TYPE_FLOAT16_KHR&&a.BType==VK_COMPONENT_TYPE_FLOAT16_KHR&&
            a.CType==VK_COMPONENT_TYPE_FLOAT32_KHR&&a.ResultType==VK_COMPONENT_TYPE_FLOAT32_KHR&&
            a.scope==VK_SCOPE_SUBGROUP_KHR&&!a.saturatingAccumulation)available=true;
        check(available,"16x16x16 FP16 FP32 unavailable");
        GetPhysicalDeviceQueueFamilyProperties(gpu,&count,nullptr);
        vector<VkQueueFamilyProperties> families(count);
        GetPhysicalDeviceQueueFamilyProperties(gpu,&count,families.data());
        uint32_t family=0;
        while(family<count&&(!(families[family].queueFlags&VK_QUEUE_COMPUTE_BIT)||!families[family].timestampValidBits))family++;
        check(family<count,"compute queue");
        float priority=1;
        VkDeviceQueueCreateInfo qc{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qc.queueCount=1;qc.queueFamilyIndex=family;qc.pQueuePriorities=&priority;
        VkDeviceQueueCreateInfo queues[]={qc,qc};
        share[0]=family;
        while(share[1]<count && (families[share[1]].queueFlags &
             (VK_QUEUE_TRANSFER_BIT|VK_QUEUE_GRAPHICS_BIT|VK_QUEUE_COMPUTE_BIT))!=VK_QUEUE_TRANSFER_BIT)share[1]++;
        if(overlap)check(share[1]<count,"transfer queue unavailable");
        queues[1].queueFamilyIndex=share[1];
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        cm.cooperativeMatrix=true;
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,&cm};
        f13.subgroupSizeControl=f13.maintenance4=true;
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,&f13};
        f12.bufferDeviceAddress=f12.shaderFloat16=f12.shaderInt8=f12.storageBuffer8BitAccess=f12.vulkanMemoryModel=true;
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,&f12};
        f11.storageBuffer16BitAccess=true;
        VkPhysicalDeviceFeatures features{};features.shaderInt64=true;
        const char* ext[]={"VK_KHR_cooperative_matrix","VK_EXT_memory_budget"};
        VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,&f11};
        dc.queueCreateInfoCount=overlap?2:1;dc.pQueueCreateInfos=queues;dc.pEnabledFeatures=&features;
        dc.enabledExtensionCount=2;dc.ppEnabledExtensionNames=ext;
        check(!getenv("ASTRA_HOT")||overlap,"ASTRA_HOT requires ASTRA_PREFETCH");
        vk(CreateDevice(gpu,&dc,nullptr,&dev));GetDeviceQueue(dev,family,0,&queue);
        mem.pNext=&budget;GetPhysicalDeviceMemoryProperties2(gpu,&mem);
        auto &mp=mem.memoryProperties;
        while(heap<mp.memoryHeapCount&&!(mp.memoryHeaps[heap].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT))heap++;
        check(heap<mp.memoryHeapCount,"VRAM");
        cout<<"heap "<<mp.memoryHeaps[heap].size<<" budget "<<budget.heapBudget[heap]<<" start "<<budget.heapUsage[heap]<<endl;
        VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pc.queueFamilyIndex=family;pc.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vk(CreateCommandPool(dev,&pc,nullptr,&pool));
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool=pool;ca.commandBufferCount=1;
        vk(AllocateCommandBuffers(dev,&ca,&cmd));
        if(overlap){
            GetDeviceQueue(dev,share[1],0,&dma);
            pc.queueFamilyIndex=share[1];
            vk(CreateCommandPool(dev,&pc,nullptr,&dmaPool));
            ca.commandPool=dmaPool;
            vk(AllocateCommandBuffers(dev,&ca,&prefetch));
            VkSemaphoreCreateInfo sc{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            vk(CreateSemaphore(dev,&sc,nullptr,&loaded));
        }
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType=VK_QUERY_TYPE_TIMESTAMP;qi.queryCount=queryLimit;
        vk(CreateQueryPool(dev,&qi,nullptr,&queries));
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Op)};
        VkPipelineLayoutCreateInfo lc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        lc.pushConstantRangeCount=1;lc.pPushConstantRanges=&range;
        vk(CreatePipelineLayout(dev,&lc,nullptr,&layout));
        for(int i=0;i<6;i++){
            ifstream f(to_string(i)+".spv",ios::binary|ios::ate);
            check(f.good(),"missing shader "+to_string(i));
            vector<uint32_t> words(size_t(f.tellg())/4);
            f.seekg(0);f.read((char*)words.data(),words.size()*4);
            VkShaderModuleCreateInfo sc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            sc.codeSize=words.size()*4;sc.pCode=words.data();
            VkShaderModule module;
            vk(CreateShaderModule(dev,&sc,nullptr,&module));
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sub{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
            sub.requiredSubgroupSize=32;
            VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            cp.layout=layout;
            cp.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,&sub};
            cp.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;cp.stage.module=module;cp.stage.pName="main";
            vk(CreateComputePipelines(dev,VK_NULL_HANDLE,1,&cp,nullptr,&pipeline[i]));
            DestroyShaderModule(dev,module,nullptr);
        }
        cout<<"pipelines 6 subgroup 32 MMA 16x16x16 fp16 fp32"<<endl;
        staging=make(433*MiB,true,getenv("ASTRA_UNCACHED")==nullptr);
    }
    Buffer make(size_t bytes,bool system,bool cached=false){
        VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bc.size=bytes;bc.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if(!system)bc.usage|=VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT|VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        if(overlap){
            bc.sharingMode=VK_SHARING_MODE_CONCURRENT;
            bc.queueFamilyIndexCount=2;bc.pQueueFamilyIndices=share;
        }
        Buffer b{};b.n=bytes;
        vk(CreateBuffer(dev,&bc,nullptr,&b.buf));
        VkMemoryRequirements req;
        GetBufferMemoryRequirements(dev,b.buf,&req);
        auto &mp=mem.memoryProperties;
        unsigned i=0;
        for(;i<mp.memoryTypeCount;i++){
            auto type=mp.memoryTypes[i];
            if(!(req.memoryTypeBits&(1u<<i)))continue;
            int flags=VK_MEMORY_PROPERTY_HOST_COHERENT_BIT|VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            if(cached)flags|=VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            if(system?(type.heapIndex!=heap&&(type.propertyFlags&flags)==flags):type.heapIndex==heap)break;
        }
        check(i<mp.memoryTypeCount,"memory type");
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags.flags=VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,system?nullptr:&flags};
        ma.allocationSize=req.size;ma.memoryTypeIndex=i;
        if(!system)check(allocated+req.size<budget.heapBudget[heap],"device memory budget exceeded");
        vk(AllocateMemory(dev,&ma,nullptr,&b.memory));
        vk(BindBufferMemory(dev,b.buf,b.memory,0));
        if(system){
            staged+=req.size;
            vk(MapMemory(dev,b.memory,0,VK_WHOLE_SIZE,0,(void**)&b.host));
        }else{
            allocated+=req.size;
            VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            info.buffer=b.buf;b.addr=GetBufferDeviceAddress(dev,&info);
            check(b.addr,"zero address");
        }
        all.push_back(b);
        return b;
    }
    Ptr alloc(size_t n){return make(n,false).addr;}
    Buffer find(Ptr p,size_t len){
        if(history.n&&p>=history.addr){
            check(len<=UINT64_MAX-p,"history out of range");
            return history;
        }
        for(auto a:all)if(a.addr&&p>=a.addr&&p+len<=a.addr+a.n)return a;
        throw runtime_error("address out of range");
    }
    void record(){
        if(recording)return;
        vk(ResetCommandBuffer(cmd,0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vk(BeginCommandBuffer(cmd,&bi));recording=true;
    }
    void sample(){
        GetPhysicalDeviceMemoryProperties2(gpu,&mem);
        peak=max(peak,size_t(budget.heapUsage[heap]));
        check(peak<budget.heapBudget[heap],"heap usage exceeds budget");
    }
    void flush(bool consume=false){
        if(!recording)return;
        vk(EndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount=1;si.pCommandBuffers=&cmd;
        VkPipelineStageFlags wait=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        if(consume){
            si.waitSemaphoreCount=1;si.pWaitSemaphores=&loaded;si.pWaitDstStageMask=&wait;
        }
        vk(QueueSubmit(queue,1,&si,VK_NULL_HANDLE));vk(QueueWaitIdle(queue));
        recording=false;sample();
    }
    void barrier(){
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask=VK_ACCESS_MEMORY_WRITE_BIT|VK_ACCESS_MEMORY_READ_BIT;
        CmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,1,&mb,0,nullptr,0,nullptr);
    }
    void write(Ptr dst,Buffer source,size_t n){
        auto d=find(dst,n);
        VkBufferCopy cp{0,dst-d.addr,n};
        record();barrier();CmdCopyBuffer(cmd,source.buf,d.buf,1,&cp);barrier();
    }
    void init(Ptr dst,void* p,size_t n){
        check(n<=staging.n,"staging");
        memcpy(staging.host,p,n);
        write(dst,staging,n);flush();
    }
    void ready(Weights& w){
        for(auto &g:w.g)if(!g.gpu&&!weights.count(g.offset)){
            auto h=make(g.bytes,true);
            memcpy(h.host,w.data.data()+g.offset,g.bytes);
            weights[g.offset]=h;
        }
        if(overlap&&w.stream){
            model=&w;
            size_t slot=find(w.stream,1).n;
            if(!w.g[1].gpu){
                slot=0;
                for(int i=1;i<=32;i+=2)slot=max(slot,w.g[i].bytes);
            }
            spare=sharedSlots?sharedSlots:alloc(slot);
            // Keep a prefix of each streamed block on-device. Unlike
            // whole-layer residency this shortens every pending DMA.
            if(auto s=getenv("ASTRA_HOT")){
                size_t end=0;
                int count=stoi(s,&end);
                check(!s[end]&&count>=0&&count<=3,"ASTRA_HOT expects 0..3");
                const char* next[]={"to_q","to_k","to_v","to_out.0"};
                for(int i=3;count&&i<=32;i++)if(!w.g[i].gpu){
                    auto &g=w.g[i];
                    auto boundary=w.index.at("blocks."+to_string(i-3)+".attn1."+next[count]+".weight");
                    check(boundary.id==i&&boundary.offset&&boundary.offset<g.bytes,"projection prefix");
                    g.frontBytes=boundary.offset;
                    g.front=alloc(g.frontBytes);
                    write(g.front,weights.at(g.offset),g.frontBytes);
                }
                flush();
            }
        }
        w.data.clear();w.data.shrink_to_fit();
        cout<<"allocated "<<allocated<<" host_visible "<<staged<<" host_kv_bytes "<<history.n<<endl;
    }
    void inputCopy(Ptr dst,unsigned char* src,int n){
        memcpy(staging.host,src,n);write(dst,staging,n);
    }
    void stage(int i){
        auto &g=model->g[i];
        vk(ResetCommandBuffer(prefetch,0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vk(BeginCommandBuffer(prefetch,&bi));
        VkBufferCopy cp{g.frontBytes,g.frontBytes,g.bytes-g.frontBytes};
        auto target=find(slot(i),g.bytes);
        cp.dstOffset+=slot(i)-target.addr;
        CmdCopyBuffer(prefetch,weights.at(g.offset).buf,target.buf,1,&cp);
        vk(EndCommandBuffer(prefetch));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount=1;si.pCommandBuffers=&prefetch;
        si.signalSemaphoreCount=1;si.pSignalSemaphores=&loaded;
        vk(QueueSubmit(dma,1,&si,VK_NULL_HANDLE));
        expected=g.offset;
    }
    void upload(Ptr dst,size_t off,size_t n){
        mark("compute");
        if(!overlap){write(dst,weights.at(off),n);mark("stream");return;}
        // Retire all users of the previous group before reusing its slot.
        flush();
        int i=1;
        while(i<=32&&model->g[i].offset!=off)i++;
        check(i<=32,"stream group");
        if(!expected)stage(i);
        check(expected==off,"prefetch order");
        mark("stream");flush(true);
        if(sharedSlots)model->stream=slot(i);
        else swap(model->stream,spare);
        expected=0;
        if(i<32){
            // In compact mode conv2 spans both slots. Wait until its
            // consumers finish before submitting the first DiT transfer.
            if(!sharedSlots||i!=2)stage(i+1);
        }
        // With all 32 groups streamed the odd slot is free again. Hide
        // next step's conv1 transfer behind block 29 and the decoder.
        else if(step<5&&!model->g[1].gpu)stage(1);
        record();
    }
    void download(unsigned char* p,Ptr src,int n){
        record();
        auto s=find(src,n);
        VkBufferCopy cp{src-s.addr,0,VkDeviceSize(n)};
        barrier();CmdCopyBuffer(cmd,s.buf,staging.buf,1,&cp);
        flush();memcpy(p,staging.host,n);step++;
    }
    bool trace=getenv("ASTRA_TRACE")!=nullptr;
    int opCount=0,step=0;
    void dispatch(Kind kind,Op op){
        if(kind==Point&&op.mode==6)return; // GELU is folded into the FFN up projection.
        if(kind==Attention&&op.mode!=2){
            int rows=op.mode==1?512:1200*op.w;
            check(rows<=8400&&op.d,"packed value capacity");
            Ptr packedV=op.d;
            dispatch(Point,{packedV,op.c,0,0,0,rows/16*24*8*32,0,0,0,13});
            op.c=packedV;
        }
        if(trace||opCount%64==0){flush();record();}
        if(trace)cout<<"op "<<opCount<<" kind "<<kind<<" mode "<<op.mode<<" n "<<op.n<<" w "<<op.w<<" stride "<<op.s<<endl;
        opCount++;
        barrier();
        if(kind==Copy){
            auto x=find(op.x,op.n*2),y=find(op.y,op.n*2);
            bool offload=history.n&&(x.buf==history.buf||y.buf==history.buf);
            if(offload){
                kvBytes+=2ull*op.n;
                mark("compute");
            }
            VkBufferCopy cp{op.x-x.addr,op.y-y.addr,VkDeviceSize(op.n)*2};
            CmdCopyBuffer(cmd,x.buf,y.buf,1,&cp);
            if(offload)mark("kv_copy");
            else if(profile)mark("cache");
            return;
        }
        int gx=op.n,gy=1,id=int(kind);
        if(kind==Point){
            int elements=op.mode==2?op.n/8:
                (op.mode==4||op.mode==9)?op.n/4:op.mode==5?op.n/2:op.n;
            gx=(elements+255)/256;gy=(gx+65534)/65535;gx=min(65535,gx);
        }
        if(kind==Gemm){
            check(!(op.n%16||op.w%16||op.s%16),"MMA shape");
            gx=(op.w+127)/128;gy=(op.n+127)/128;
        }
        if(kind==Attention){gx=op.n/16;gy=op.mode==2?8:24;id+=op.mode;}
        CmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline[id]);
        CmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(op),&op);
        CmdDispatch(cmd,gx,gy,1);
        if(profile){
            if(kind==Gemm)mark(op.s>=27648?"conv_gemm":"gemm");
            else if(kind==Attention)mark(op.mode==0?"self":op.mode==1?"cross":"gqa");
            else if(kind==Point)mark(op.mode==2?"im2col":op.mode==13?"pack_v":"point");
            else mark("norm");
        }
    }
    void mark(string name){
        check(stages.size()+1<queryLimit,"timestamp capacity");
        record();stages.push_back(name);
        CmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,queries,uint32_t(stages.size()));
    }
    void begin(){
        record();stages.clear();opCount=0;kvBytes=0;step=0;
        CmdResetQueryPool(cmd,queries,0,queryLimit);
        CmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,queries,0);
    }
    void end(){flush();}
    void report(){
        vector<uint64_t> ts(stages.size()+1);
        vk(GetQueryPoolResults(dev,queries,0,uint32_t(ts.size()),ts.size()*8,ts.data(),8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));
        map<string,double> times;
        for(size_t i=0;i<stages.size();i++){
            size_t j=i;
            if(stages[i]=="compute"){
                while(j<stages.size()&&(stages[j]=="compute"||stages[j]=="stream"||stages[j]=="kv_copy"))j++;
                check(j<stages.size(),"unfinished compute");
            }
            times[stages[j]]+=double(ts[i+1]-ts[i])*period*1e-9;
        }
        if(hostKV)cout<<" kv_bytes "<<kvBytes;
        cout<<" peak "<<peak<<" budget "<<budget.heapBudget[heap]<<" used "<<budget.heapUsage[heap];
        for(auto &kv:times)cout<<" "<<kv.first<<" "<<kv.second;
    }
    void release(){}
    ~Vulkan(){
        if(dma){
            QueueWaitIdle(dma);
            DestroySemaphore(dev,loaded,nullptr);
            DestroyCommandPool(dev,dmaPool,nullptr);
        }
        for(auto b:all){DestroyBuffer(dev,b.buf,nullptr);FreeMemory(dev,b.memory,nullptr);}
        for(auto p:pipeline)DestroyPipeline(dev,p,nullptr);
        DestroyPipelineLayout(dev,layout,nullptr);
        DestroyQueryPool(dev,queries,nullptr);
        DestroyCommandPool(dev,pool,nullptr);
        DestroyDevice(dev,nullptr);DestroyInstance(instance,nullptr);
    }
};
// During DiT attention tmp is dead. The only seven-plane windows
// occur on two-plane steps, where the unused end of hidden is adjacent.
template<> void B1<Vulkan>::attention(Ptr y,Ptr query,Ptr key,Ptr val,int rows,int frames,int mode){
    Ptr scratch=0;
    if(mode!=2){
        size_t tokens=mode==1?512:frames*spanB1;
        check(tokens<=8400&&tokens+rows<=14400&&tmp==hidden+2ull*7200*dim,"attention scratch");
        scratch=tmp+2ull*7200*dim-2ull*tokens*dim;
    }
    dev.dispatch(Attention,{y,query,key,val,scratch,rows,frames,0,0,mode});
}
// The two convolution groups never execute alongside the DiT pair.
template<> Ptr B1<Vulkan>::allocateStream(size_t bytes){
    if(!compact||!dev.overlap||wt.g[1].gpu)return dev.alloc(bytes);
    size_t width=0;
    for(int i=3;i<=32;i++)width=max(width,wt.g[i].bytes);
    size_t size=max(2*width,wt.g[1].bytes+wt.g[2].bytes);
    dev.stride=width;
    dev.sharedSlots=dev.alloc(size);
    dev.convSlot=dev.sharedSlots+size-wt.g[2].bytes;
    return dev.sharedSlots;
}
// Activation inputs for these projections are produced in panel order
// directly by the two DiT layer norms and by self/cross attention.
static bool panelProjection(const string& key){
    if(key.size()<7||key.compare(key.size()-7,7,".weight"))return false;
    if(key=="proj_out.weight")return true;
    if(key.rfind("blocks.",0)!=0)return false;
    return key.find(".attn1.to_")!=string::npos||
           key.find(".attn2.to_")!=string::npos||
           key.find(".ffn.net.0.proj.")!=string::npos;
}
template<> void B1<Vulkan>::linear(Ptr y,Ptr x,int rows,int cols,int inner,const string& name,bool bias){
    string key=name+".weight";
    bool panel=inner==3072&&panelProjection(key);
    dev.dispatch(Gemm,{y,x,wt(key),bias?wt(name+".bias"):0,0,rows,cols,inner,0,int(panel)});
}
// A 128-column panel keeps cooperating workgroups close together in
// memory even for the 73,728-wide second convolution. Copy bytes only.
template<> struct TensorReader<Vulkan> {
    vector<unsigned char> tmp;
    static constexpr int panel=128;
    static void pack(unsigned char* dst,const unsigned char* src,int rows,int width){
        for(int k=0;k<width;k+=panel){
            for(int i=0;i<rows;i++)
                memcpy(dst+2ull*(k*rows+i*panel),src+2ull*(i*width+k),panel*2);
        }
    }
    void read(ifstream& f,const string& key,unsigned char* dst,size_t n){
        int width=0;
        if(key=="lq_proj.conv1.weight")width=27648;
        else if(key=="lq_proj.conv2.weight")width=73728;
        else if(key.find(".ffn.net.2.weight")!=string::npos)width=14336;
        else if(panelProjection(key))width=3072;
        if(!width){
            check(bool(f.read((char*)dst,n)),"short read");
            return;
        }
        int rows=width==27648?2048:3072;
        if(width==3072){
            if(key=="proj_out.weight")rows=192;
            else if(key.find(".ffn.net.0.proj.")!=string::npos)rows=14336;
        }
        check(n==size_t(rows)*width*2,"unexpected panel weight size");
        tmp.resize(n);
        check(bool(f.read((char*)tmp.data(),n)),"short panel read");
        pack(dst,tmp.data(),rows,width);
    }
};
// Exercise partial tiles and non-uniform attention against scalar CPU math.
// Only generate small integers or +/-1 so the inputs are exact binary16.
static float fromHalf(uint16_t a){
    int e=(a>>10)&31;
    if(e==31)throw runtime_error("non-finite output");
    return ldexp(float((a&1023)+(e?1024:0)),max(1,e)-25)*(a&32768?-1:1);
}
static int signAt(unsigned i){
    i=(i^(i>>16))*0x7feb352du;
    i=(i^(i>>15))*0x846ca68bu;
    return (i>>31)?1:-1;
}
static void numerical(Vulkan &v,Ptr x,Ptr k,Ptr val,Ptr y){
    auto fillSigns=[&](Ptr addr,int count,int seed){
        vector<uint16_t> a(count);
        for(int i=0;i<count;i++)a[i]=signAt(i+seed)==1?0x3c00:0xbc00;
        v.init(addr,a.data(),2ull*count);
    };
    int M=144,N=192,K=48;
    fillSigns(x,M*K,1);fillSigns(k,N*K,79);fillSigns(val,N,13);
    vector<uint16_t> out(M*N);
    v.begin();
    v.dispatch(Gemm,{y,x,k,val,0,M,N,K});
    v.download((unsigned char*)out.data(),y,M*N*2);
    for(int i=0;i<M;i++)for(int j=0;j<N;j++){
        int sum=signAt(j+13);
        for(int l=0;l<K;l++)sum+=signAt(i*K+l+1)*signAt(j*K+l+79);
        check(fromHalf(out[i*N+j])==sum,"partial GEMM mismatch");
    }
    cout<<"partial_gemm_ok"<<endl;
    // Verify both sides of the panel boundary on the GPU. Use a
    // non-square tile and integer dot products exactly representable in FP16.
    using Reader=TensorReader<Vulkan>;
    auto panelCheck=[&](int width,int cols,bool packedInput){
        int rows=32;
        auto fill=[&](Ptr ptr,int count,int seed){
            vector<uint16_t> a(count*width),tmp(a.size());
            for(int j=0;j<int(a.size());j++)a[j]=signAt(j+seed)>0?0x3c00:0xbc00;
            if(packedInput)Reader::pack((unsigned char*)tmp.data(),(unsigned char*)a.data(),count,width);
            v.init(ptr,packedInput?tmp.data():a.data(),a.size()*2);
        };
        fill(x,rows,7);fill(k,cols,91);
        out.resize(rows*cols);
        v.begin();
        v.dispatch(Gemm,{y,x,k,0,0,rows,cols,width,0,int(width==3072)});
        v.download((unsigned char*)out.data(),y,rows*cols*2);
        for(int i=0;i<rows;i+=3)for(int j=0;j<cols;j+=17){
            int dot=0;
            for(int u=0;u<width;u++)dot+=signAt(i*width+u+7)*signAt(j*width+u+91);
            int index=packedInput?i*cols+j:(j/Reader::panel*rows+i)*Reader::panel+j%Reader::panel;
            check(fromHalf(out[index])==dot,"panel GEMM mismatch");
        }
    };
    panelCheck(48,14336,false);
    panelCheck(14336,144,true);
    panelCheck(3072,144,true);
    cout<<"panel_gemm_ok"<<endl;
    Ptr scratch=v.alloc(7200ull*3072*2);
    for(int mode=0;mode<3;mode++){
        int rows=mode==2?4800:1200,keys=mode==1?512:2*rows;
        int H=mode==2?8:24,KV=mode==2?2:24,D=mode==2?64:128;
        fillSigns(x,rows*H*D,7);fillSigns(k,keys*KV*D,31);fillSigns(val,keys*KV*D,91);
        out.resize(rows*H*D);
        v.begin();
        v.dispatch(Attention,{y,x,k,val,scratch,rows,mode==1?1:2,0,0,mode});
        v.download((unsigned char*)out.data(),y,rows*H*D*2);
        float worst=0;
        for(int r=0;r<rows;r+=13){
            int h=r%H,kh=mode==2?h/4:h,d=(r*5)%D;
            double sum=0,den=0;
            for(int j=0;j<keys;j++){
                if(!mode){
                    int lo=clamp(r/40-11,0,8);
                    if(j%1200/40<lo||j%1200/40>=lo+22)continue;
                }
                if(mode==2){
                    int dx=j%80-r%80,dy=j/80%60-r/80;
                    if(dx< -12||dx>=12||dy< -12||dy>=12)continue;
                }
                int dot=0;
                for(int l=0;l<D;l++)dot+=signAt((r*H+h)*D+l+7)*signAt((j*KV+kh)*D+l+31);
                double a=exp(dot/sqrt(double(D)));
                sum+=a*signAt((j*KV+kh)*D+d+91);den+=a;
            }
            worst=max(worst,abs(fromHalf(out[mode==2?(r*H+h)*D+d:(h*rows+r)*D+d])-float(sum/den)));
        }
        cout<<"mode "<<mode<<" max_abs "<<worst<<endl;
        check(worst<0.0005f,"attention mismatch");
    }
}
int main(int argc,char**argv){
    if(argc==2&&string(argv[1])=="probe"){
        try{
            Vulkan v;
            Ptr p=v.alloc(3*512);
            uint16_t ones[256];
            fill_n(ones,256,0x3c00);
            v.init(p,ones,512);v.init(p+512,ones,512);
            v.begin();v.dispatch(Gemm,{p+1024,p,p+512,0,0,16,16,16});
            v.mark("matrix");v.download((unsigned char*)ones,p+1024,512);v.end();v.report();
            for(auto x:ones)check(x==0x4c00,"matrix result");
            cout<<" matrix_ok"<<endl;
            // Shape and numerical smoke tests, with generated operands only.
            const int n=7200,w=3072;
            Ptr x=v.alloc(n*w*2),k=v.alloc(n*w*2),val=v.alloc(n*w*2),y=v.alloc(n*14336*2);
            Ptr weight=v.alloc(w*14336*2);
            numerical(v,x,k,val,y);
            vector<uint16_t> data(w*14336,0);
            v.init(x,data.data(),n*w*2);v.init(k,data.data(),n*w*2);
            v.init(weight,data.data(),w*14336*2);
            fill(data.begin(),data.end(),0x3800);
            v.init(val,data.data(),n*w*2);
            for(int j=0;j<4;j++){
                v.begin();
                v.dispatch(Gemm,{y,x,weight,0,0,n,14336,w,0,1});v.mark("ffn_up");
                v.dispatch(Attention,{y,x,k,val,weight,n,6,0,0,0});v.mark("self");
                v.download((unsigned char*)data.data(),y,n*w*2);
                for(int i=0;i<n*w;i++)check(data[i]==0x3800,"self result");
                v.mark("read_check");
                v.dispatch(Attention,{y,x,k,val,0,19200,8,0,0,2});v.mark("refine");
                v.download((unsigned char*)data.data(),y,19200*512*2);
                v.end();v.report();cout<<endl;
                for(int i=0;i<19200*512;i++)check(data[i]==0x3800,"GQA result");
            }
            cout<<"synthetic_ok"<<endl;audit();return 0;
        }catch(const exception&e){cerr<<e.what()<<endl;return 1;}
    }
    return execute<Vulkan>(argc,argv);
}
