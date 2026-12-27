#define VK_NO_PROTOTYPES
#define NOMINMAX
#include <vulkan/vulkan.h>
#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#define CK(x) do{VkResult r=(x);if(r!=VK_SUCCESS){std::fprintf(stderr,"VK error %d line %d\n",r,__LINE__);std::exit(2);}}while(0)
static HMODULE lib;static PFN_vkGetInstanceProcAddr gp;static VkInstance inst;static VkDevice dev;
template<class T>static T g(const char*n){return (T)gp(nullptr,n);}template<class T>static T i(const char*n){return (T)gp(inst,n);}template<class T>static T d(const char*n);
static PFN_vkGetDeviceProcAddr gd;template<class T>static T d(const char*n){return (T)gd(dev,n);}
static uint16_t bf(float x){uint32_t u;std::memcpy(&u,&x,4);uint32_t r=(u>>16)&1;u+=0x7fff+r;return (u>>16)&0xffff;}
static float fb(uint16_t x){uint32_t u=(uint32_t)x<<16;float f;std::memcpy(&f,&u,4);return f;}
struct Buffer{VkBuffer b=VK_NULL_HANDLE;VkDeviceMemory m=VK_NULL_HANDLE;size_t size=0;};
int main(int argc,char**argv){
  if(argc<2){std::fprintf(stderr,"usage: gemm_selftest shader.spv\n");return 1;}lib=LoadLibraryA("vulkan-1.dll");gp=(PFN_vkGetInstanceProcAddr)GetProcAddress(lib,"vkGetInstanceProcAddr");
  auto CreateInstance=g<PFN_vkCreateInstance>("vkCreateInstance");VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};app.apiVersion=VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ici.pApplicationInfo=&app;CK(CreateInstance(&ici,nullptr,&inst));
  auto EnumeratePhysicalDevices=i<PFN_vkEnumeratePhysicalDevices>("vkEnumeratePhysicalDevices");auto GetPhysicalDeviceProperties=i<PFN_vkGetPhysicalDeviceProperties>("vkGetPhysicalDeviceProperties");
  auto GetPhysicalDeviceQueueFamilyProperties=i<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");auto GetPhysicalDeviceFeatures2=i<PFN_vkGetPhysicalDeviceFeatures2>("vkGetPhysicalDeviceFeatures2");
  auto GetPhysicalDeviceMemoryProperties=i<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties");auto CreateDevice=i<PFN_vkCreateDevice>("vkCreateDevice");
  uint32_t nd=0;EnumeratePhysicalDevices(inst,&nd,nullptr);std::vector<VkPhysicalDevice>pds(nd);EnumeratePhysicalDevices(inst,&nd,pds.data());VkPhysicalDevice pd=pds[0];
  for(auto p:pds){VkPhysicalDeviceProperties pr;GetPhysicalDeviceProperties(p,&pr);if(pr.vendorID==0x1002){pd=p;break;}}
  uint32_t nq=0;GetPhysicalDeviceQueueFamilyProperties(pd,&nq,nullptr);std::vector<VkQueueFamilyProperties>qprops(nq);GetPhysicalDeviceQueueFamilyProperties(pd,&nq,qprops.data());uint32_t qf=0;while(qf<nq&&!(qprops[qf].queueFlags&VK_QUEUE_COMPUTE_BIT))qf++;
  VkPhysicalDeviceShaderBfloat16FeaturesKHR bf16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};bf16.pNext=&cm;
  VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};v11.pNext=&bf16;VkPhysicalDeviceFeatures2 ff{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};ff.pNext=&v11;GetPhysicalDeviceFeatures2(pd,&ff);
  if(!cm.cooperativeMatrix||!bf16.shaderBFloat16Type||!bf16.shaderBFloat16CooperativeMatrix){std::fprintf(stderr,"missing BF16 cooperative matrix\n");return 3;}
  float priority=1;VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qci.queueFamilyIndex=qf;qci.queueCount=1;qci.pQueuePriorities=&priority;
  const char*exts[]={VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME};
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};dci.pNext=&v11;dci.pEnabledFeatures=&ff.features;dci.queueCreateInfoCount=1;dci.pQueueCreateInfos=&qci;dci.enabledExtensionCount=2;dci.ppEnabledExtensionNames=exts;CK(CreateDevice(pd,&dci,nullptr,&dev));
  gd=(PFN_vkGetDeviceProcAddr)i<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");auto GetDeviceQueue=d<PFN_vkGetDeviceQueue>("vkGetDeviceQueue");VkQueue queue;GetDeviceQueue(dev,qf,0,&queue);
  auto CreateBuffer=d<PFN_vkCreateBuffer>("vkCreateBuffer");auto GetBufferMemoryRequirements=d<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements");auto AllocateMemory=d<PFN_vkAllocateMemory>("vkAllocateMemory");auto BindBufferMemory=d<PFN_vkBindBufferMemory>("vkBindBufferMemory");auto MapMemory=d<PFN_vkMapMemory>("vkMapMemory");auto UnmapMemory=d<PFN_vkUnmapMemory>("vkUnmapMemory");
  VkPhysicalDeviceMemoryProperties mp;GetPhysicalDeviceMemoryProperties(pd,&mp);
  auto make=[&](size_t size){Buffer z;z.size=size;VkBufferCreateInfo b{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};b.size=size;b.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;b.sharingMode=VK_SHARING_MODE_EXCLUSIVE;CK(CreateBuffer(dev,&b,nullptr,&z.b));VkMemoryRequirements req;GetBufferMemoryRequirements(dev,z.b,&req);uint32_t mt=0;while(mt<mp.memoryTypeCount){if((req.memoryTypeBits&(1<<mt))&&(mp.memoryTypes[mt].propertyFlags&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)&&(mp.memoryTypes[mt].propertyFlags&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))break;mt++;}
    VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};a.allocationSize=req.size;a.memoryTypeIndex=mt;CK(AllocateMemory(dev,&a,nullptr,&z.m));CK(BindBufferMemory(dev,z.b,z.m,0));return z;};
  auto put=[&](Buffer&z,const void*data){void*p;CK(MapMemory(dev,z.m,0,z.size,0,&p));std::memcpy(p,data,z.size);UnmapMemory(dev,z.m);};
  constexpr int M=64,N=48,K=32;std::vector<uint16_t>a(M*K),b(N*K);std::vector<float>c(M*N);std::mt19937 rng(42);std::uniform_real_distribution<float>dist(-1,1);for(auto&x:a)x=bf(dist(rng));for(auto&x:b)x=bf(dist(rng)*.2f);
  Buffer ba=make(a.size()*2),bb=make(b.size()*2),bc=make(c.size()*4);put(ba,a.data());put(bb,b.data());
  std::ifstream sf(argv[1],std::ios::binary|std::ios::ate);size_t sn=sf.tellg();sf.seekg(0);std::vector<char>spv(sn);sf.read(spv.data(),sn);
  auto CreateShaderModule=d<PFN_vkCreateShaderModule>("vkCreateShaderModule");VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};sm.codeSize=sn;sm.pCode=(uint32_t*)spv.data();VkShaderModule shader;CK(CreateShaderModule(dev,&sm,nullptr,&shader));
  auto CreateDescriptorSetLayout=d<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout");VkDescriptorSetLayoutBinding binds[3]{};for(int z=0;z<3;z++){binds[z].binding=z;binds[z].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;binds[z].descriptorCount=1;binds[z].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;}
  VkDescriptorSetLayoutCreateInfo dsl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};dsl.bindingCount=3;dsl.pBindings=binds;VkDescriptorSetLayout layout;CK(CreateDescriptorSetLayout(dev,&dsl,nullptr,&layout));
  auto CreatePipelineLayout=d<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout");VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT,0,12};VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pl.setLayoutCount=1;pl.pSetLayouts=&layout;pl.pushConstantRangeCount=1;pl.pPushConstantRanges=&pc;VkPipelineLayout pipeLayout;CK(CreatePipelineLayout(dev,&pl,nullptr,&pipeLayout));
  auto CreateComputePipelines=d<PFN_vkCreateComputePipelines>("vkCreateComputePipelines");VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};cp.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};cp.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;cp.stage.module=shader;cp.stage.pName="main";cp.layout=pipeLayout;VkPipeline pipe;CK(CreateComputePipelines(dev,VK_NULL_HANDLE,1,&cp,nullptr,&pipe));
  auto CreateDescriptorPool=d<PFN_vkCreateDescriptorPool>("vkCreateDescriptorPool");VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3};VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};dp.maxSets=1;dp.poolSizeCount=1;dp.pPoolSizes=&ps;VkDescriptorPool pool;CK(CreateDescriptorPool(dev,&dp,nullptr,&pool));
  auto AllocateDescriptorSets=d<PFN_vkAllocateDescriptorSets>("vkAllocateDescriptorSets");VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};da.descriptorPool=pool;da.descriptorSetCount=1;da.pSetLayouts=&layout;VkDescriptorSet set;CK(AllocateDescriptorSets(dev,&da,&set));
  VkDescriptorBufferInfo infos[]={{ba.b,0,ba.size},{bb.b,0,bb.size},{bc.b,0,bc.size}};VkWriteDescriptorSet writes[3]{};for(int z=0;z<3;z++){writes[z].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;writes[z].dstSet=set;writes[z].dstBinding=z;writes[z].descriptorCount=1;writes[z].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;writes[z].pBufferInfo=&infos[z];}
  auto UpdateDescriptorSets=d<PFN_vkUpdateDescriptorSets>("vkUpdateDescriptorSets");UpdateDescriptorSets(dev,3,writes,0,nullptr);
  auto CreateCommandPool=d<PFN_vkCreateCommandPool>("vkCreateCommandPool");VkCommandPoolCreateInfo cpinfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};cpinfo.queueFamilyIndex=qf;VkCommandPool commandPool;CK(CreateCommandPool(dev,&cpinfo,nullptr,&commandPool));
  auto AllocateCommandBuffers=d<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers");VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ca.commandPool=commandPool;ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ca.commandBufferCount=1;VkCommandBuffer cmd;CK(AllocateCommandBuffers(dev,&ca,&cmd));
  auto BeginCommandBuffer=d<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer");auto CmdBindPipeline=d<PFN_vkCmdBindPipeline>("vkCmdBindPipeline");auto CmdBindDescriptorSets=d<PFN_vkCmdBindDescriptorSets>("vkCmdBindDescriptorSets");auto CmdPushConstants=d<PFN_vkCmdPushConstants>("vkCmdPushConstants");auto CmdDispatch=d<PFN_vkCmdDispatch>("vkCmdDispatch");auto EndCommandBuffer=d<PFN_vkEndCommandBuffer>("vkEndCommandBuffer");
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;CK(BeginCommandBuffer(cmd,&begin));CmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);CmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeLayout,0,1,&set,0,nullptr);int dims[]={M,N,K};CmdPushConstants(cmd,pipeLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,12,dims);CmdDispatch(cmd,N/16,M/16,1);CK(EndCommandBuffer(cmd));
  auto QueueSubmit=d<PFN_vkQueueSubmit>("vkQueueSubmit");auto QueueWaitIdle=d<PFN_vkQueueWaitIdle>("vkQueueWaitIdle");VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};submit.commandBufferCount=1;submit.pCommandBuffers=&cmd;CK(QueueSubmit(queue,1,&submit,VK_NULL_HANDLE));CK(QueueWaitIdle(queue));
  void*out;CK(MapMemory(dev,bc.m,0,bc.size,0,&out));std::memcpy(c.data(),out,bc.size);UnmapMemory(dev,bc.m);float maxe=0;
  for(int m=0;m<M;m++)for(int n=0;n<N;n++){float ref=0;for(int k=0;k<K;k++)ref+=fb(a[m*K+k])*fb(b[n*K+k]);maxe=std::max(maxe,std::abs(ref-c[m*N+n]));}
  std::printf("{\"device\":\"AMD\",\"M\":%d,\"N\":%d,\"K\":%d,\"max_abs\":%.9g,\"pass\":%s}\n",M,N,K,maxe,maxe<0.05?"true":"false");return maxe<0.05?0:4;
}
