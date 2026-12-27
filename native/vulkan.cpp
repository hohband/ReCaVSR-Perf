#define NOMINMAX
#include <windows.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include "graph.hpp"

static void vk(VkResult code){
    check(code==VK_SUCCESS,"VkResult "+to_string(code));
}
#define INSTANCE(F) PFN_vk##F F=nullptr
#define FUNCTIONS(X) \
 X(EnumeratePhysicalDevices) X(GetPhysicalDeviceProperties) X(GetPhysicalDeviceQueueFamilyProperties) \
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
#define DECL(F) INSTANCE(F);
    FUNCTIONS(DECL)
#undef DECL
    VkInstance instance{};
    VkPhysicalDevice gpu{};
    VkDevice dev{};
    VkQueue queue{};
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
    Buffer staging{};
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
            if(prop.vendorID==0x1002&&prop.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU){
                gpu=physical;period=prop.limits.timestampPeriod;
                cout<<prop.deviceName<<" driver "<<prop.driverVersion<<" api "<<prop.apiVersion
                    <<" timestamp_ns "<<period<<endl;
                break;
            }
        }
        check(gpu,"AMD discrete device");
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
        dc.queueCreateInfoCount=1;dc.pQueueCreateInfos=&qc;dc.pEnabledFeatures=&features;
        dc.enabledExtensionCount=2;dc.ppEnabledExtensionNames=ext;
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
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType=VK_QUERY_TYPE_TIMESTAMP;qi.queryCount=512;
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
        staging=make(432*MiB+MiB,true);
    }
    Buffer make(size_t bytes,bool system){
        VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bc.size=bytes;bc.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if(!system)bc.usage|=VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT|VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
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
    void flush(){
        if(!recording)return;
        vk(EndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount=1;si.pCommandBuffers=&cmd;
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
        for(auto &g:w.g)if(!g.gpu){
            auto h=make(g.bytes,true);
            memcpy(h.host,w.data.data()+g.offset,g.bytes);
            weights[g.offset]=h;
        }
        w.data.clear();w.data.shrink_to_fit();
        cout<<"allocated "<<allocated<<" host_visible "<<staged<<endl;
    }
    void inputCopy(Ptr dst,unsigned char* src,int n){
        memcpy(staging.host,src,n);write(dst,staging,n);
    }
    void upload(Ptr dst,size_t off,size_t n){
        mark("compute");write(dst,weights.at(off),n);mark("stream");
    }
    void download(unsigned char* p,Ptr src,int n){
        auto s=find(src,n);
        VkBufferCopy cp{src-s.addr,0,VkDeviceSize(n)};
        barrier();CmdCopyBuffer(cmd,s.buf,staging.buf,1,&cp);
        flush();memcpy(p,staging.host,n);
    }
    void dispatch(Kind kind,Op op){
        barrier();
        if(kind==Copy){
            auto x=find(op.x,op.n*2),y=find(op.y,op.n*2);
            VkBufferCopy cp{op.x-x.addr,op.y-y.addr,VkDeviceSize(op.n)*2};
            CmdCopyBuffer(cmd,x.buf,y.buf,1,&cp);return;
        }
        int gx=op.n,gy=1,id=int(kind);
        if(kind==Point){
            gx=(op.n+255)/256;gy=(gx+65534)/65535;gx=min(65535,gx);
        }
        if(kind==Gemm){
            check(!(op.n%16||op.w%16||op.s%16),"MMA shape");
            gx=(op.w+127)/128;gy=(op.n+127)/128;
        }
        if(kind==Attention){gx=op.n/16;gy=op.mode==2?8:24;id+=op.mode;}
        CmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline[id]);
        CmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(op),&op);
        CmdDispatch(cmd,gx,gy,1);
    }
    void mark(string name){
        record();stages.push_back(name);
        CmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,queries,uint32_t(stages.size()));
    }
    void begin(){
        record();stages.clear();
        CmdResetQueryPool(cmd,queries,0,512);
        CmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,queries,0);
    }
    void end(){flush();}
    void report(){
        vector<uint64_t> ts(stages.size()+1);
        vk(GetQueryPoolResults(dev,queries,0,uint32_t(ts.size()),ts.size()*8,ts.data(),8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));
        map<string,double> times;
        for(size_t i=0;i<stages.size();i++){
            size_t j=i;
            if(stages[i]=="compute")while(stages[j]=="compute"||stages[j]=="stream")j++;
            times[stages[j]]+=double(ts[i+1]-ts[i])*period*1e-9;
        }
        cout<<" peak "<<peak<<" budget "<<budget.heapBudget[heap]<<" used "<<budget.heapUsage[heap];
        for(auto &kv:times)cout<<" "<<kv.first<<" "<<kv.second;
    }
    void release(){}
    ~Vulkan(){
        for(auto b:all){DestroyBuffer(dev,b.buf,nullptr);FreeMemory(dev,b.memory,nullptr);}
        for(auto p:pipeline)DestroyPipeline(dev,p,nullptr);
        DestroyPipelineLayout(dev,layout,nullptr);
        DestroyQueryPool(dev,queries,nullptr);
        DestroyCommandPool(dev,pool,nullptr);
        DestroyDevice(dev,nullptr);DestroyInstance(instance,nullptr);
    }
};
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
            vector<uint16_t> data(w*14336,0);
            v.init(x,data.data(),n*w*2);v.init(k,data.data(),n*w*2);
            v.init(weight,data.data(),w*14336*2);
            fill(data.begin(),data.end(),0x3800);
            v.init(val,data.data(),n*w*2);
            for(int j=0;j<4;j++){
                v.begin();
                v.dispatch(Gemm,{y,x,weight,0,0,n,14336,w});v.mark("ffn_up");
                v.dispatch(Attention,{y,x,k,val,0,n,6,0,0,0});v.mark("self");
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
