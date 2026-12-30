#pragma once
#define VK_NO_PROTOTYPES
#define NOMINMAX
#include <vulkan/vulkan.h>
#include <windows.h>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace rvk {
struct Buffer { VkBuffer buffer=VK_NULL_HANDLE;VkDeviceMemory memory=VK_NULL_HANDLE;size_t size=0;void*mapped=nullptr;bool host=false; };
struct PC { uint32_t u[16]{};uint32_t& operator[](int i){return u[i];}const uint32_t& operator[](int i)const{return u[i];} };
class Runtime {
public:
  Runtime();~Runtime();
  Buffer alloc(size_t bytes,bool host=false);void free(Buffer&b);
  void set_buffers(const std::vector<Buffer*>&buffers);
  double wait_ms=0,record_ms=0;uint64_t submits=0;
  uint32_t pipeline(const std::string&spirv_path);
  void upload(Buffer&dst,const void*src,size_t bytes,size_t offset=0);
  void read(const Buffer&src,void*dst,size_t bytes,size_t offset=0);
  void begin();void copy(const Buffer&src,const Buffer&dst,size_t bytes,size_t src_off=0,size_t dst_off=0);
  void copy_nb(const Buffer&src,const Buffer&dst,size_t bytes,size_t src_off=0,size_t dst_off=0);
  void dispatch(uint32_t pipeline,const PC&pc,uint32_t x,uint32_t y=1,uint32_t z=1,bool barrier=true);
  void barrier();void end();
  bool has_transfer()const{return transfer_queue!=nullptr;}void upload_async(const Buffer&src,const Buffer&dst,size_t bytes);void upload_wait();
  void profile_start();void profile_report();void set_bucket(uint32_t pipe,uint32_t bucket);
  VkDevice device()const{return dev;}VkPhysicalDevice physical()const{return pd;}
  uint64_t device_allocated()const{return device_bytes;}uint64_t host_allocated()const{return host_bytes;}
  const VkPhysicalDeviceProperties&properties()const{return props;}
private:
  HMODULE lib=nullptr;VkInstance inst=nullptr;VkPhysicalDevice pd=nullptr;VkDevice dev=nullptr;VkQueue queue=nullptr;uint32_t qf=0;
  VkCommandPool cmd_pool=nullptr;VkCommandBuffer cmd=nullptr;VkFence fence=nullptr;VkDescriptorSetLayout dsl=nullptr;VkPipelineLayout playout=nullptr;
  VkQueue transfer_queue=nullptr;VkCommandPool transfer_pool=nullptr;VkCommandBuffer transfer_cmd=nullptr;VkFence transfer_fence=nullptr;
  VkDescriptorPool dpool=nullptr;VkDescriptorSet dset=nullptr;bool recording=false;
  VkQueryPool query_pool=nullptr;bool profiling=false;uint32_t query_count=0;std::vector<uint32_t>query_pipes;
  std::unordered_map<uint32_t,uint32_t>buckets;std::vector<Buffer*>bound;std::unordered_map<std::string,uint32_t>pipelines;std::vector<VkPipeline>pipe_handles;std::vector<VkShaderModule>modules;
  VkPhysicalDeviceProperties props{};VkPhysicalDeviceMemoryProperties memprops{};uint64_t device_bytes=0,host_bytes=0;
  uint32_t memory_type(uint32_t bits,bool host);void compute_barrier();Buffer current_bound(uint32_t i)const;
};
} // namespace rvk
