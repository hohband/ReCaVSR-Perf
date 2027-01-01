// Minimal Vulkan compute host layer for the ReCaVSR native executor.
//
// The layer is intentionally small: it owns the instance/device, a flat buffer
// allocator, compute pipelines with storage-buffer bindings plus push
// constants, and a single command recorder that batches a whole frame into
// one submission (a per-dispatch submit would cost more than the kernels).
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace rcsvk {

// -------------------------------------------------------------------- errors
// Every Vulkan call that can fail goes through this; it aborts with a message
// that names the call and the Vulkan result, because a silently ignored
// validation error would show up much later as wrong pixels.
void vk_check(VkResult result, const char* what);

#define RCSR_VK_CHECK(expr) ::rcsvk::vk_check((expr), #expr)

// ------------------------------------------------------------------- shaders
// One entry per compiled .comp file; the names are the shader file stems.
struct SpirvModule {
  const char* name;
  const uint32_t* code;
  size_t words;
};

// Looks up an embedded shader module, or nullptr when the name is unknown.
const SpirvModule* find_spirv(const char* name);

// The name of the module whose SPIR-V starts at the given address, or nullptr.
const char* spirv_name(const uint32_t* code);

// -------------------------------------------------------------------- buffer
struct Buffer {
  VkBuffer handle = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  void* mapped = nullptr;  // non-null for host visible memory
  // Byte offset of this view inside its allocation.  The weight package
  // stores every tensor in one blob, so the executor creates one view per
  // tensor instead of one allocation per tensor.
  VkDeviceSize offset = 0;
  // A view does not own the allocation and must not destroy it.
  bool owned = true;
  // True when the allocation is HOST_COHERENT.  A non coherent host visible
  // allocation needs an explicit flush after a host write and an invalidate
  // before a host read, otherwise the GPU can see stale data.
  bool coherent = true;
  // The number of bytes this view added to the device local memory counter;
  // zero when the allocation is not device local.
  VkDeviceSize counted = 0;
};

// ------------------------------------------------------------------ pipeline
// A compute pipeline with a fixed number of storage buffer bindings and a
// fixed push constant block.  Descriptor sets are allocated per pipeline and
// handed out one per dispatch: a descriptor set that a pending dispatch still
// references must not be updated, so every dispatch needs its own set.
struct Pipeline {
  // The name of the shader module, used by the dispatch probe.
  const char* name = nullptr;
  VkShaderModule module = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  std::vector<VkDescriptorSet> sets;
  std::vector<VkDescriptorBufferInfo> pending;
  uint32_t next_set = 0;
  uint32_t bindings = 0;
  uint32_t push_bytes = 0;
};

// --------------------------------------------------------------------- device
class Device {
 public:
  Device() = default;
  ~Device();

  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  // Picks a physical device.  With index < 0 the discrete GPU with the most
  // device local memory wins, which is the right default for the weight
  // resident budget; index >= 0 selects explicitly (for the integrated GPU
  // smoke test).
  bool init(int physical_device_index, std::string* error);
  void destroy();

  VkDevice device() const { return device_; }
  VkPhysicalDevice physical() const { return physical_; }
  const std::string& name() const { return name_; }
  const std::string& driver() const { return driver_; }
  uint32_t apiVersion() const { return api_version_; }
  uint32_t driverVersion() const { return driver_version_; }
  uint64_t deviceLocalMemory() const { return device_local_bytes_; }
  uint64_t usedDeviceLocalBytes() const { return used_bytes_; }
  uint32_t subgroupSize() const { return subgroup_size_; }
  bool supportsFloat16Storage() const { return fp16_storage_; }
  bool supportsFloat16Arithmetic() const { return float16_arithmetic_; }
  bool supportsCooperativeMatrix() const { return coop_matrix_; }

  // Buffers.  `host_visible` asks for a host mappable allocation; the memory
  // type search prefers DEVICE_LOCAL|HOST_VISIBLE so that weight buffers
  // live in video memory on a discrete card (ReBAR) instead of system RAM.
  bool createBuffer(Buffer* out, VkDeviceSize bytes, VkBufferUsageFlags usage,
                    bool host_visible);
  void destroyBuffer(Buffer* buffer);
  bool upload(const Buffer& dst, const void* src, VkDeviceSize bytes,
              VkDeviceSize offset = 0);
  bool download(void* dst, const Buffer& src, VkDeviceSize bytes,
                VkDeviceSize offset = 0);

  bool createPipeline(Pipeline* out, const uint32_t* spirv, size_t words,
                      uint32_t bindings, uint32_t push_bytes);
  void destroyPipeline(Pipeline* pipeline);

  // Binds a storage buffer to a descriptor binding of the given pipeline.  The
  // binding is written into the descriptor set of the next dispatch.
  void bind(Pipeline& pipeline, uint32_t binding, const Buffer& buffer);
  void bindOffset(Pipeline& pipeline, uint32_t binding, const Buffer& buffer,
                  VkDeviceSize offset);

  // Submits and waits for the fence after every dispatch.  Batching many
  // dispatches into a single submission makes the NVIDIA driver lose the
  // device (VK_ERROR_DEVICE_LOST, Xid 153) after a few thousand dispatches,
  // so the executor synchronises per dispatch by default.  The cost is about
  // 16 % of the runtime.
  void setSyncEveryDispatch(bool on) { sync_every_dispatch_ = on; }
  bool syncEveryDispatch() const { return sync_every_dispatch_; }

  // Records a dispatch of the pipeline.  `push` may be null.
  void dispatch(Pipeline& pipeline, uint32_t groups_x, uint32_t groups_y,
                uint32_t groups_z, const void* push, uint32_t push_bytes);

  // Starts recording into the single command buffer.  All dispatches until
  // submitAndWait() are batched into one submission.
  bool beginRecording();

  // Submits everything recorded so far and waits for the fence.
  bool submitAndWait(std::string* error);

 private:
  bool createCommandResources();
  bool allocateBufferMemory(Buffer* out, VkDeviceSize bytes,
                            VkMemoryPropertyFlags flags);

  VkInstance instance_ = VK_NULL_HANDLE;
  VkPhysicalDevice physical_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  uint32_t queue_family_ = 0;
  VkCommandPool command_pool_ = VK_NULL_HANDLE;
  VkCommandBuffer command_ = VK_NULL_HANDLE;
  VkFence fence_ = VK_NULL_HANDLE;
  bool recording_ = false;
  bool recording_started_ = false;
  // The cached staging buffer of the uploads.
  Buffer upload_staging_{};

  std::string name_;
  std::string driver_;
  uint32_t api_version_ = 0;
  uint32_t driver_version_ = 0;
  uint64_t device_local_bytes_ = 0;
  uint64_t max_storage_buffer_range_ = 0;
  uint64_t used_bytes_ = 0;
  uint32_t subgroup_size_ = 0;
  bool fp16_storage_ = false;
  bool float16_arithmetic_ = false;
  bool coop_matrix_ = false;
  bool sync_every_dispatch_ = true;
  VkPhysicalDeviceMemoryProperties memory_properties_{};
};

// ------------------------------------------------------------------- timing
// Timestamp queries; the executor uses them for the per stage profile.
class Timer {
 public:
  bool init(Device& device, uint32_t count);
  void destroy();
  // Returns the elapsed milliseconds between two query indices, or -1.
  double elapsedMs(uint32_t begin, uint32_t end);

 private:
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueryPool pool_ = VK_NULL_HANDLE;
  uint32_t count_ = 0;
  double period_ns_ = 1.0;
};

}  // namespace rcsvk
