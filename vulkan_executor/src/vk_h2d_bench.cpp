#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <windows.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>

static PFN_vkGetInstanceProcAddr gipa = nullptr;
#define IGET(n) auto n = reinterpret_cast<PFN_##n>(gipa(inst, #n))
#define DGET(d,n) auto n = reinterpret_cast<PFN_##n>(d.getProc(d.dev, #n))
#define VKC(x) do { VkResult r=(x); if(r!=VK_SUCCESS){ fprintf(stderr,"VK fail %d at %d\n",(int)r,__LINE__); exit(2);} } while(0)
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Dev {
    VkDevice dev{}; PFN_vkGetDeviceProcAddr getProc = nullptr;
};

int main() {
    HMODULE lib = LoadLibraryA("vulkan-1.dll"); if (!lib) { fprintf(stderr, "no loader\n"); return 1; }
    gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(lib, "vkGetInstanceProcAddr"));
    auto createI = reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
    VkInstance inst{};
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.pApplicationName="vk-h2d"; app.apiVersion=VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo=&app; VKC(createI(&ici,nullptr,&inst));
    IGET(vkEnumeratePhysicalDevices); IGET(vkGetPhysicalDeviceProperties); IGET(vkGetPhysicalDeviceQueueFamilyProperties); IGET(vkGetPhysicalDeviceMemoryProperties); IGET(vkCreateDevice); IGET(vkDestroyInstance);
    uint32_t nd=0; vkEnumeratePhysicalDevices(inst,&nd,nullptr); std::vector<VkPhysicalDevice> pds(nd); vkEnumeratePhysicalDevices(inst,&nd,pds.data());
    VkPhysicalDevice pd=VK_NULL_HANDLE; for(auto p:pds){VkPhysicalDeviceProperties pr;vkGetPhysicalDeviceProperties(p,&pr);if(pr.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU){pd=p;printf("GPU: %s\n",pr.deviceName);break;}}
    if(!pd) pd=pds[0];
    uint32_t nq=0; vkGetPhysicalDeviceQueueFamilyProperties(pd,&nq,nullptr); std::vector<VkQueueFamilyProperties> qf(nq); vkGetPhysicalDeviceQueueFamilyProperties(pd,&nq,qf.data());
    for(uint32_t i=0;i<nq;++i) printf("family %u flags=0x%x queues=%u\n",i,qf[i].queueFlags,qf[i].queueCount);
    uint32_t cf=0, tf=0; bool t_set=false;
    for(uint32_t i=0;i<nq;++i) if(qf[i].queueFlags&VK_QUEUE_COMPUTE_BIT){cf=i;break;}
    for(uint32_t i=0;i<nq;++i) if((qf[i].queueFlags&VK_QUEUE_TRANSFER_BIT) && !(qf[i].queueFlags&VK_QUEUE_COMPUTE_BIT) && !(qf[i].queueFlags&VK_QUEUE_GRAPHICS_BIT)){tf=i;t_set=true;break;}
    if(!t_set) for(uint32_t i=0;i<nq;++i) if(i!=cf && (qf[i].queueFlags&VK_QUEUE_TRANSFER_BIT)){tf=i;t_set=true;break;}
    if(!t_set) tf=cf;
    printf("compute family=%u transfer family=%u\n",cf,tf);
    float prio=1.0f; VkDeviceQueueCreateInfo qc[2]{}; uint32_t nqc=1;
    qc[0].sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;qc[0].queueFamilyIndex=cf;qc[0].queueCount=1;qc[0].pQueuePriorities=&prio;
    if(tf!=cf){qc[1]=qc[0];qc[1].queueFamilyIndex=tf;nqc=2;}
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};dci.queueCreateInfoCount=nqc;dci.pQueueCreateInfos=qc;
    VkDevice dev{}; VKC(vkCreateDevice(pd,&dci,nullptr,&dev));
    auto getD = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(inst,"vkGetDeviceProcAddr"));
    #define G(n) PFN_##n n = reinterpret_cast<PFN_##n>(getD(dev,#n))
    G(vkGetDeviceQueue);G(vkQueueSubmit);G(vkQueueWaitIdle);G(vkDeviceWaitIdle);G(vkCreateCommandPool);G(vkAllocateCommandBuffers);G(vkBeginCommandBuffer);G(vkEndCommandBuffer);
    G(vkCmdCopyBuffer);G(vkCreateBuffer);G(vkGetBufferMemoryRequirements);G(vkAllocateMemory);G(vkBindBufferMemory);G(vkMapMemory);G(vkFlushMappedMemoryRanges);G(vkCreateFence);G(vkGetFenceStatus);G(vkDestroyFence);G(vkResetCommandPool);
    #undef G
    VkQueue cq{},tq{}; vkGetDeviceQueue(dev,cf,0,&cq); vkGetDeviceQueue(dev,tf,0,&tq);
    uint32_t mf=cf, xf=tf;
    auto make_pool=[&](uint32_t fam){VkCommandPool p{};VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};pci.queueFamilyIndex=fam;pci.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;VKC(vkCreateCommandPool(dev,&pci,nullptr,&p));return p;};
    VkCommandPool cp=make_pool(cf), tp=make_pool(tf);
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};

    VkPhysicalDeviceMemoryProperties mem; vkGetPhysicalDeviceMemoryProperties(pd,&mem);
    auto make_buf=[&](VkDeviceSize sz,bool host,uint32_t flags)->std::pair<VkBuffer,VkDeviceMemory>{
        VkBuffer b{};VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};bi.size=sz;bi.usage=flags;bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;VKC(vkCreateBuffer(dev,&bi,nullptr,&b));
        VkMemoryRequirements mr;vkGetBufferMemoryRequirements(dev,b,&mr);
        uint32_t mt=0;uint32_t want=host?(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT):VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        for(uint32_t i=0;i<mem.memoryTypeCount;++i) if((mr.memoryTypeBits&(1u<<i)) && ((mem.memoryTypes[i].propertyFlags&want)==want)){mt=i;break;}
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};ai.allocationSize=mr.size;ai.memoryTypeIndex=mt;VkDeviceMemory m{};VKC(vkAllocateMemory(dev,&ai,nullptr,&m));VKC(vkBindBufferMemory(dev,b,m,0));return {b,m};
    };
    const VkDeviceSize chunk = 136ULL*1024*1024ULL;
    VkDeviceSize host_sz = 1024ULL*1024*1024ULL, dev_sz = 32ULL*chunk;
    auto hb=make_buf(host_sz,true,VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    auto db=make_buf(dev_sz,false,VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    void* mapped=nullptr; vkMapMemory(dev,hb.second,0,VK_WHOLE_SIZE,0,&mapped); memset(mapped,0x5a,(size_t)host_sz);

    // Pure H2D test using transfer queue and compute queue separately.
    for (int use_xfer = (tf!=cf?0:-1); use_xfer < (tf!=cf?2:1); ++use_xfer) {
        bool isx = use_xfer==0;
        VkQueue q = isx?tq:cq; VkCommandPool pool = isx?tp:cp;
        std::vector<VkCommandBuffer> cmds(1);
        for (int ci=0; ci<1; ++ci) {
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=pool;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;vkAllocateCommandBuffers(dev,&ai,&cmds[ci]);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;vkBeginCommandBuffer(cmds[ci],&bi);
            int ncopy = 32;
            for(int i=0;i<ncopy;++i){VkBufferCopy bc{(VkDeviceSize)(i%6)*chunk,(VkDeviceSize)i*chunk,chunk};vkCmdCopyBuffer(cmds[ci],hb.first,db.first,1,&bc);}
            vkEndCommandBuffer(cmds[ci]);
        }
        double times[2]={0,0};
        for(int rep=0;rep<6;++rep){
            VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};VkFence f{};vkCreateFence(dev,&fi,nullptr,&f);
            double t0=now_s();VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&cmds[0];VKC(vkQueueSubmit(q,1,&si,f));vkQueueWaitIdle(q);double dt=now_s()-t0;
            vkDestroyFence(dev,f,nullptr);
            if(rep==1) times[0]=dt*1000.0; if(rep==5) times[1]=dt*1000.0;
        }
        printf("%s pure H2D 4.25GB median-of-2: %.2f ms (%.2f GB/s) first=%.2f last=%.2f\n", isx?"transfer-family":"compute-family", times[0], (32.0*chunk/1e9)/(times[0]/1000.0), times[0], times[1]);
    }
    vkDeviceWaitIdle(dev); vkDestroyInstance(inst,nullptr); return 0;
}
