#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static HMODULE lib;
static PFN_vkGetInstanceProcAddr gp;
template<class T>static T global(const char*n){return (T)gp(nullptr,n);}
#define GN(n) auto n=global<PFN_##n>(#n)
#define LI(n) auto n=(PFN_##n)gp(inst,#n)
static void fail(const char*m){std::fprintf(stderr,"ERROR %s\n",m);std::exit(2);}
int main(){
  lib=LoadLibraryA("vulkan-1.dll");if(!lib)fail("LoadLibrary vulkan-1.dll");gp=(PFN_vkGetInstanceProcAddr)GetProcAddress(lib,"vkGetInstanceProcAddr");if(!gp)fail("vkGetInstanceProcAddr");
  GN(vkEnumerateInstanceVersion);GN(vkCreateInstance);
  uint32_t version=VK_API_VERSION_1_0;if(vkEnumerateInstanceVersion)vkEnumerateInstanceVersion(&version);
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};app.pApplicationName="recavsr_kimi_probe";app.apiVersion=VK_API_VERSION_1_3;
  VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ci.pApplicationInfo=&app;VkInstance inst;
  if(vkCreateInstance(&ci,nullptr,&inst)!=VK_SUCCESS)fail("vkCreateInstance");
  LI(vkEnumeratePhysicalDevices);LI(vkEnumerateDeviceExtensionProperties);LI(vkGetPhysicalDeviceProperties2);LI(vkGetPhysicalDeviceFeatures2);LI(vkGetPhysicalDeviceMemoryProperties2);LI(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR);LI(vkDestroyInstance);
  uint32_t count=0;vkEnumeratePhysicalDevices(inst,&count,nullptr);std::vector<VkPhysicalDevice>devs(count);vkEnumeratePhysicalDevices(inst,&count,devs.data());
  std::printf("{\"instance_api\":\"%u.%u.%u\",\"devices\":[\n",VK_VERSION_MAJOR(version),VK_VERSION_MINOR(version),VK_VERSION_PATCH(version));
  for(uint32_t di=0;di<count;di++){
    VkPhysicalDeviceCooperativeMatrixPropertiesKHR coop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
    VkPhysicalDeviceSubgroupProperties sub{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};sub.pNext=&coop;
    VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};p.pNext=&sub;vkGetPhysicalDeviceProperties2(devs[di],&p);
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceShaderFloat16Int8FeaturesKHR f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR};f16.pNext=&cf;
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};v12.pNext=&f16;
    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};v11.pNext=&v12;
    VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};f.pNext=&v11;vkGetPhysicalDeviceFeatures2(devs[di],&f);
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 mem{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};mem.pNext=&budget;vkGetPhysicalDeviceMemoryProperties2(devs[di],&mem);
    std::printf("{\"index\":%u,\"name\":\"%s\",\"device_api\":\"%u.%u.%u\",\"driver\":\"%u.%u.%u\",\"vendorID\":%u,\"deviceID\":%u,\"subgroupSize\":%u,\"subgroupStages\":%u,\"cooperativeMatrix\":%u,\"coopStages\":%u,\"shaderFloat16\":%u,\"shaderInt8\":%u,\"storageBuffer16BitAccess\":%u,\"memory\":[\n",
      di,p.properties.deviceName,VK_VERSION_MAJOR(p.properties.apiVersion),VK_VERSION_MINOR(p.properties.apiVersion),VK_VERSION_PATCH(p.properties.apiVersion),
      VK_VERSION_MAJOR(p.properties.driverVersion),VK_VERSION_MINOR(p.properties.driverVersion),VK_VERSION_PATCH(p.properties.driverVersion),p.properties.vendorID,p.properties.deviceID,
      sub.subgroupSize,sub.supportedStages,cf.cooperativeMatrix,coop.cooperativeMatrixSupportedStages,v12.shaderFloat16,v12.shaderInt8,v11.storageBuffer16BitAccess);
    for(uint32_t h=0;h<mem.memoryProperties.memoryHeapCount;h++)std::printf("%s{\"heap\":%u,\"size\":%llu,\"budget\":%llu,\"usage\":%llu,\"deviceLocal\":%u}",h?",":"",h,(unsigned long long)mem.memoryProperties.memoryHeaps[h].size,(unsigned long long)budget.heapBudget[h],(unsigned long long)budget.heapUsage[h],!!(mem.memoryProperties.memoryHeaps[h].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT));
    std::printf("],\"limits\":{\"maxComputeSharedMemorySize\":%u,\"maxComputeWorkGroupInvocations\":%u,\"timestampPeriod\":%g},\"extensions\":[",p.properties.limits.maxComputeSharedMemorySize,p.properties.limits.maxComputeWorkGroupInvocations,p.properties.limits.timestampPeriod);
    uint32_t ec=0;vkEnumerateDeviceExtensionProperties(devs[di],nullptr,&ec,nullptr);std::vector<VkExtensionProperties>ext(ec);vkEnumerateDeviceExtensionProperties(devs[di],nullptr,&ec,ext.data());bool first=true;
    for(auto&e:ext)if(std::strstr(e.extensionName,"cooperative")||std::strstr(e.extensionName,"float16")||std::strstr(e.extensionName,"memory_budget")||std::strstr(e.extensionName,"subgroup")){std::printf("%s\"%s\"",first?"":",",e.extensionName);first=false;}
    std::printf("],\"matrix_combinations\":[");
    if(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR){uint32_t mc=0;vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(devs[di],&mc,nullptr);std::vector<VkCooperativeMatrixPropertiesKHR> combos(mc);for(auto&c:combos)c.sType=VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(devs[di],&mc,combos.data());for(uint32_t z=0;z<mc;z++){auto&c=combos[z];std::printf("%s{\"M\":%u,\"N\":%u,\"K\":%u,\"A\":%u,\"B\":%u,\"C\":%u,\"Result\":%u,\"scope\":%u}",z?",":"",c.MSize,c.NSize,c.KSize,c.AType,c.BType,c.CType,c.ResultType,c.scope);}}
    std::printf("]}%s\n",di+1<count?",":"");
  }
  std::printf("]}\n");vkDestroyInstance(inst,nullptr);FreeLibrary(lib);return 0;
}
