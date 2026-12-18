// Shared Vulkan runtime for ReCaVSR native executor.
#pragma once
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#define VK_CHECK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { fprintf(stderr, "VK error %d at %s:%d\n", (int)_r, __FILE__, __LINE__); exit(1); } } while (0)

struct HostTensorInfo {
  std::string name;
  int group;
  uint64_t offset;
  uint64_t numel;
  std::string dtype;
  uint64_t rows, cols;
};

struct GroupInfo {
  int id;
  std::string name;
  std::string file;  // optional override weights file (manifest "F <id> <file>")
  uint64_t file_offset = 0;
  uint64_t size = 0;
  VkBuffer host_buf = VK_NULL_HANDLE;
  VkDeviceMemory host_mem = VK_NULL_HANDLE;
  void* host_ptr = nullptr;
  VkBuffer dev_buf = VK_NULL_HANDLE;
  VkDeviceMemory dev_mem = VK_NULL_HANDLE;
  bool resident = false;
  bool host_loaded = false;
};

struct Buffer {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  void* mapped = nullptr;
  uint32_t mem_type = 0;
  bool host = false;
};

struct MemBudget {
  uint64_t heap_budget[VK_MAX_MEMORY_HEAPS]{};
  uint64_t heap_usage[VK_MAX_MEMORY_HEAPS]{};
  uint32_t heap_count = 0;
};

struct VkRuntime {
  HMODULE hmod = nullptr;
  VkInstance inst = VK_NULL_HANDLE;
  VkPhysicalDevice pd = VK_NULL_HANDLE;
  VkDevice dev = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t qfi = 0;
  uint32_t xfer_qfi = 0;
  bool has_xfer_queue = false;
  VkQueue xfer_queue = VK_NULL_HANDLE;
  VkCommandPool xfer_pool = VK_NULL_HANDLE;
  VkCommandBuffer xfer_cmd = VK_NULL_HANDLE;
  VkFence xfer_fence = VK_NULL_HANDLE;
  bool xfer_in_flight = false;
  VkPhysicalDeviceProperties props{};
  VkPhysicalDeviceMemoryProperties memProps{};
  bool has_memory_budget = false;
  float timestampPeriod = 10.0f;
  uint64_t max_alloc_size = 0;

  // function pointers
#define DECL_FN(name) PFN_##name name = nullptr;
  DECL_FN(vkGetPhysicalDeviceProperties)
  DECL_FN(vkGetPhysicalDeviceFeatures2)
  DECL_FN(vkGetPhysicalDeviceQueueFamilyProperties)
  DECL_FN(vkEnumerateDeviceExtensionProperties)
  DECL_FN(vkGetPhysicalDeviceMemoryProperties2)
  DECL_FN(vkCreateDevice)
  DECL_FN(vkDestroyDevice)
  DECL_FN(vkGetDeviceQueue)
  DECL_FN(vkDeviceWaitIdle)
  DECL_FN(vkCreateBuffer)
  DECL_FN(vkDestroyBuffer)
  DECL_FN(vkGetBufferMemoryRequirements)
  DECL_FN(vkAllocateMemory)
  DECL_FN(vkFreeMemory)
  DECL_FN(vkBindBufferMemory)
  DECL_FN(vkMapMemory)
  DECL_FN(vkUnmapMemory)
  DECL_FN(vkCreateCommandPool)
  DECL_FN(vkDestroyCommandPool)
  DECL_FN(vkAllocateCommandBuffers)
  DECL_FN(vkBeginCommandBuffer)
  DECL_FN(vkEndCommandBuffer)
  DECL_FN(vkResetCommandBuffer)
  DECL_FN(vkCmdCopyBuffer)
  DECL_FN(vkCmdFillBuffer)
  DECL_FN(vkCmdPipelineBarrier)
  DECL_FN(vkCmdWriteTimestamp)
  DECL_FN(vkCmdResetQueryPool)
  DECL_FN(vkCreateQueryPool)
  DECL_FN(vkDestroyQueryPool)
  DECL_FN(vkGetQueryPoolResults)
  DECL_FN(vkQueueSubmit)
  DECL_FN(vkQueueWaitIdle)
  DECL_FN(vkCreateFence)
  DECL_FN(vkDestroyFence)
  DECL_FN(vkWaitForFences)
  DECL_FN(vkResetFences)
  DECL_FN(vkCreateShaderModule)
  DECL_FN(vkDestroyShaderModule)
  DECL_FN(vkCreateDescriptorSetLayout)
  DECL_FN(vkDestroyDescriptorSetLayout)
  DECL_FN(vkCreatePipelineLayout)
  DECL_FN(vkDestroyPipelineLayout)
  DECL_FN(vkCreateComputePipelines)
  DECL_FN(vkDestroyPipeline)
  DECL_FN(vkCreateDescriptorPool)
  DECL_FN(vkDestroyDescriptorPool)
  DECL_FN(vkResetDescriptorPool)
  DECL_FN(vkAllocateDescriptorSets)
  DECL_FN(vkUpdateDescriptorSets)
  DECL_FN(vkCmdBindPipeline)
  DECL_FN(vkCmdBindDescriptorSets)
  DECL_FN(vkCmdPushConstants)
  DECL_FN(vkCmdDispatch)
#undef DECL_FN

  VkCommandPool cmd_pool = VK_NULL_HANDLE;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkCommandBuffer cmd_b[2]{};
  VkFence fence_b[2]{};
  bool fence_busy[2]{false, false};
  int cur_slot = 0;
  VkQueryPool qpool = VK_NULL_HANDLE;
  VkQueryPool gpu_qpool = VK_NULL_HANDLE;   // VK_GPU_PROFILE per-dispatch timestamps
  uint32_t gpu_qcount = 0;
  static constexpr uint32_t GPU_QMAX = 65536;
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkPipelineLayout pl = VK_NULL_HANDLE;
  VkDescriptorPool dpool = VK_NULL_HANDLE;
  VkBuffer dummy_buf = VK_NULL_HANDLE;
  VkDeviceMemory dummy_mem = VK_NULL_HANDLE;
  static constexpr uint32_t NUM_BINDINGS = 16;
  static constexpr uint32_t MAX_SETS = 60000;
  uint32_t sets_used = 0;

  std::unordered_map<std::string, VkPipeline> pipelines;
  std::string spv_dir;
  PFN_vkGetInstanceProcAddr p_gipa = nullptr;

  template <typename T> void load_fn(const char* name, T* out) {
    *out = (T)p_gipa(inst, name);
    if (!*out) { fprintf(stderr, "missing Vulkan function %s\n", name); exit(1); }
  }

  void init(const char* spv_dir_);
  void create_device();
  void create_cmd_and_desc();
  int find_mem_type(uint32_t typeBits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags pref) const;
  Buffer make_buffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host_visible, bool prefer_cached = true);
  void destroy_buffer(Buffer& b);
  void submit_sync();
  void xfer_submit_copy(VkBuffer src, VkBuffer dst, uint64_t size);
  void xfer_submit_copy_hole(VkBuffer src, VkBuffer dst, uint64_t size, uint64_t holeOff, uint64_t holeLen);
  void xfer_submit_copy_holes(VkBuffer src, VkBuffer dst, uint64_t size, const uint64_t* holeOff, const uint64_t* holeLen, uint32_t nHoles);
  void xfer_wait();
  void record_begin();
  void record_end_submit();
  void begin_slot(int s, bool reset_desc);
  void end_submit_async();
  void wait_slot(int s);
  void wait_all_slots();
  void barrier_all();
  void barrier_compute();
  void copy_buf(VkBuffer src, VkBuffer dst, VkDeviceSize src_off, VkDeviceSize dst_off, VkDeviceSize size);
  void fill_zero(Buffer& b);
  MemBudget query_budget();
  VkPipeline get_pipeline(const std::string& name);
  struct Desc { VkBuffer buf; uint64_t offset; uint64_t range; };
  void dispatch(const char* pipe_name, uint32_t gx, uint32_t gy, uint32_t gz,
                const void* pc, uint32_t pc_size, const std::vector<Desc>& descs, bool add_barrier = true);
};

static inline uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

void VkRuntime::init(const char* spv_dir_) {
  spv_dir = spv_dir_;
  hmod = LoadLibraryA("vulkan-1.dll");
  if (!hmod) { fprintf(stderr, "cannot load vulkan-1.dll\n"); exit(1); }
  p_gipa = (PFN_vkGetInstanceProcAddr)GetProcAddress(hmod, "vkGetInstanceProcAddr");
  auto create_inst = (PFN_vkCreateInstance)p_gipa(VK_NULL_HANDLE, "vkCreateInstance");
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "recavsr-vulkan-executor";
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  VK_CHECK(create_inst(&ici, nullptr, &inst));

  PFN_vkEnumeratePhysicalDevices enum_pd = (PFN_vkEnumeratePhysicalDevices)p_gipa(inst, "vkEnumeratePhysicalDevices");
  uint32_t npd = 0; enum_pd(inst, &npd, nullptr);
  std::vector<VkPhysicalDevice> pds(npd); enum_pd(inst, &npd, pds.data());
  pd = pds[0];
  load_fn("vkGetPhysicalDeviceProperties", &vkGetPhysicalDeviceProperties);
  for (auto c : pds) {
    VkPhysicalDeviceProperties p{};
    vkGetPhysicalDeviceProperties(c, &p);
    if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { pd = c; break; }
  }
  vkGetPhysicalDeviceProperties(pd, &props);
  timestampPeriod = props.limits.timestampPeriod;

  load_fn("vkGetPhysicalDeviceFeatures2", &vkGetPhysicalDeviceFeatures2);
  load_fn("vkGetPhysicalDeviceQueueFamilyProperties", &vkGetPhysicalDeviceQueueFamilyProperties);
  load_fn("vkEnumerateDeviceExtensionProperties", &vkEnumerateDeviceExtensionProperties);
  load_fn("vkGetPhysicalDeviceMemoryProperties2", &vkGetPhysicalDeviceMemoryProperties2);
  load_fn("vkCreateDevice", &vkCreateDevice);

  uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, nullptr);
  std::vector<VkExtensionProperties> exts(ne);
  vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, exts.data());
  auto has_ext = [&](const char* n) {
    for (auto& e : exts) if (!strcmp(e.extensionName, n)) return true;
    return false;
  };
  bool ext_coop = has_ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
  bool ext_bf16 = has_ext(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
  bool ext_budget = has_ext(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
  has_memory_budget = ext_budget;

  VkPhysicalDeviceVulkan11Features q11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceVulkan12Features q12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR qc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  VkPhysicalDeviceShaderBfloat16FeaturesKHR qb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
  q11.pNext = &q12; q12.pNext = ext_coop ? (void*)&qc : nullptr;
  if (ext_coop) qc.pNext = ext_bf16 ? (void*)&qb : nullptr;
  VkPhysicalDeviceFeatures2 qf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  qf.pNext = &q11;
  vkGetPhysicalDeviceFeatures2(pd, &qf);

  VkPhysicalDeviceVulkan11Features e11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceVulkan12Features e12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR ec{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  VkPhysicalDeviceShaderBfloat16FeaturesKHR eb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
  e11.storageBuffer16BitAccess = q11.storageBuffer16BitAccess;
  e11.uniformAndStorageBuffer16BitAccess = q11.uniformAndStorageBuffer16BitAccess;
  e12.storageBuffer8BitAccess = q12.storageBuffer8BitAccess;
  e12.uniformAndStorageBuffer8BitAccess = q12.uniformAndStorageBuffer8BitAccess;
  e12.shaderFloat16 = q12.shaderFloat16;
  e12.shaderInt8 = q12.shaderInt8;
  ec.cooperativeMatrix = qc.cooperativeMatrix;
  eb.shaderBFloat16Type = qb.shaderBFloat16Type;
  eb.shaderBFloat16DotProduct = qb.shaderBFloat16DotProduct;
  eb.shaderBFloat16CooperativeMatrix = qb.shaderBFloat16CooperativeMatrix;
  e11.pNext = &e12; e12.pNext = ext_coop ? (void*)&ec : nullptr;
  if (ext_coop) ec.pNext = ext_bf16 ? (void*)&eb : nullptr;
  VkPhysicalDeviceFeatures2 ef{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  ef.pNext = &e11;

  uint32_t nqf = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(nqf);
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfs.data());
  qfi = 0;
  for (uint32_t i = 0; i < nqf; ++i)
    if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT)) { qfi = i; break; }
  // Prefer a transfer-only queue family for asynchronous weight streaming.
  has_xfer_queue = false;
  for (uint32_t i = 0; i < nqf; ++i) {
    bool t = (qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT) != 0;
    bool gc = (qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != 0;
    if (t && !gc && qfs[i].queueCount > 0) { xfer_qfi = i; has_xfer_queue = true; break; }
  }
  if (!has_xfer_queue) xfer_qfi = qfi;
  float prio = 1.f, xprio = 1.f;
  VkDeviceQueueCreateInfo qci[2]{};
  uint32_t nqci = 0;
  qci[nqci].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qci[nqci].queueFamilyIndex = qfi; qci[nqci].queueCount = 1; qci[nqci].pQueuePriorities = &prio; nqci++;
  if (has_xfer_queue) {
    qci[nqci].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci[nqci].queueFamilyIndex = xfer_qfi; qci[nqci].queueCount = 1; qci[nqci].pQueuePriorities = &xprio; nqci++;
  }
  std::vector<const char*> en;
  if (ext_coop) en.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
  if (ext_bf16) en.push_back(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
  if (ext_budget) en.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext = &ef; dci.queueCreateInfoCount = nqci; dci.pQueueCreateInfos = qci;
  dci.enabledExtensionCount = (uint32_t)en.size(); dci.ppEnabledExtensionNames = en.empty() ? nullptr : en.data();
  VK_CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));

  auto gdpa = (PFN_vkGetDeviceProcAddr)p_gipa(inst, "vkGetDeviceProcAddr");
#define LOAD_DEV_PTR(fn) do { fn = (PFN_##fn)gdpa(dev, #fn); if (!fn) { fprintf(stderr, "missing %s\n", #fn); exit(1); } } while(0)
  LOAD_DEV_PTR(vkDestroyDevice);
  LOAD_DEV_PTR(vkGetDeviceQueue);
  LOAD_DEV_PTR(vkDeviceWaitIdle);
  LOAD_DEV_PTR(vkCreateBuffer);
  LOAD_DEV_PTR(vkDestroyBuffer);
  LOAD_DEV_PTR(vkGetBufferMemoryRequirements);
  LOAD_DEV_PTR(vkAllocateMemory);
  LOAD_DEV_PTR(vkFreeMemory);
  LOAD_DEV_PTR(vkBindBufferMemory);
  LOAD_DEV_PTR(vkMapMemory);
  LOAD_DEV_PTR(vkUnmapMemory);
  LOAD_DEV_PTR(vkCreateCommandPool);
  LOAD_DEV_PTR(vkDestroyCommandPool);
  LOAD_DEV_PTR(vkAllocateCommandBuffers);
  LOAD_DEV_PTR(vkBeginCommandBuffer);
  LOAD_DEV_PTR(vkEndCommandBuffer);
  LOAD_DEV_PTR(vkResetCommandBuffer);
  LOAD_DEV_PTR(vkCmdCopyBuffer);
  LOAD_DEV_PTR(vkCmdFillBuffer);
  LOAD_DEV_PTR(vkCmdPipelineBarrier);
  LOAD_DEV_PTR(vkCmdWriteTimestamp);
  LOAD_DEV_PTR(vkCmdResetQueryPool);
  LOAD_DEV_PTR(vkCreateQueryPool);
  LOAD_DEV_PTR(vkDestroyQueryPool);
  LOAD_DEV_PTR(vkGetQueryPoolResults);
  LOAD_DEV_PTR(vkQueueSubmit);
  LOAD_DEV_PTR(vkQueueWaitIdle);
  LOAD_DEV_PTR(vkCreateFence);
  LOAD_DEV_PTR(vkDestroyFence);
  LOAD_DEV_PTR(vkWaitForFences);
  LOAD_DEV_PTR(vkResetFences);
  LOAD_DEV_PTR(vkCreateShaderModule);
  LOAD_DEV_PTR(vkDestroyShaderModule);
  LOAD_DEV_PTR(vkCreateDescriptorSetLayout);
  LOAD_DEV_PTR(vkDestroyDescriptorSetLayout);
  LOAD_DEV_PTR(vkCreatePipelineLayout);
  LOAD_DEV_PTR(vkDestroyPipelineLayout);
  LOAD_DEV_PTR(vkCreateComputePipelines);
  LOAD_DEV_PTR(vkDestroyPipeline);
  LOAD_DEV_PTR(vkCreateDescriptorPool);
  LOAD_DEV_PTR(vkDestroyDescriptorPool);
  LOAD_DEV_PTR(vkResetDescriptorPool);
  LOAD_DEV_PTR(vkAllocateDescriptorSets);
  LOAD_DEV_PTR(vkUpdateDescriptorSets);
  LOAD_DEV_PTR(vkCmdBindPipeline);
  LOAD_DEV_PTR(vkCmdBindDescriptorSets);
  LOAD_DEV_PTR(vkCmdPushConstants);
  LOAD_DEV_PTR(vkCmdDispatch);
#undef LOAD_DEV_PTR

  // memory props
  VkPhysicalDeviceMemoryBudgetPropertiesEXT mb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
  VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
  if (has_memory_budget) mp2.pNext = &mb;
  vkGetPhysicalDeviceMemoryProperties2(pd, &mp2);
  memProps = mp2.memoryProperties;

  vkGetDeviceQueue(dev, qfi, 0, &queue);
  create_cmd_and_desc();
  if (has_xfer_queue) {
    vkGetDeviceQueue(dev, xfer_qfi, 0, &xfer_queue);
    VkCommandPoolCreateInfo xcpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    xcpci.queueFamilyIndex = xfer_qfi;
    xcpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK_CHECK(vkCreateCommandPool(dev, &xcpci, nullptr, &xfer_pool));
    VkCommandBufferAllocateInfo xcbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    xcbai.commandPool = xfer_pool; xcbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; xcbai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(dev, &xcbai, &xfer_cmd));
    VkFenceCreateInfo xfci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(dev, &xfci, nullptr, &xfer_fence));
  }
}

void VkRuntime::create_device() {}

void VkRuntime::create_cmd_and_desc() {
  VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpci.queueFamilyIndex = qfi;
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cmd_pool));
  VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cbai.commandPool = cmd_pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 2;
  VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, cmd_b));
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence_b[0]));
  VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence_b[1]));
  cmd = cmd_b[0]; fence = fence_b[0];
  VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = 64;
  VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &qpool));
  if (getenv("VK_GPU_PROFILE")) {
    qpci.queryCount = GPU_QMAX;
    VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &gpu_qpool));
  }

  VkDescriptorSetLayoutBinding bnd[NUM_BINDINGS]{};
  for (uint32_t i = 0; i < NUM_BINDINGS; ++i) {
    bnd[i].binding = i;
    bnd[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bnd[i].descriptorCount = 1;
    bnd[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dslci.bindingCount = NUM_BINDINGS; dslci.pBindings = bnd;
  VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));
  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
  VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
  plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
  VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));
  VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NUM_BINDINGS * MAX_SETS};
  VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpci.maxSets = MAX_SETS; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
  VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));
  // dummy buffer 256 bytes device-local storage
  Buffer b = make_buffer(256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
  dummy_buf = b.buf; dummy_mem = b.mem;
}

int VkRuntime::find_mem_type(uint32_t typeBits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags pref) const {
  int best = -1, bs = -1;
  for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
    if (!(typeBits & (1u << i))) continue;
    VkMemoryPropertyFlags f = memProps.memoryTypes[i].propertyFlags;
    if ((f & req) != req) continue;
    int score = 0; VkMemoryPropertyFlags t = f & pref;
    while (t) { score += (t & 1u) ? 1 : 0; t >>= 1; }
    if (score > bs) { bs = score; best = (int)i; }
  }
  return best;
}

Buffer VkRuntime::make_buffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host_visible, bool prefer_cached) {
  Buffer out;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.size = size; bci.usage = usage; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &out.buf));
  VkMemoryRequirements req{};
  vkGetBufferMemoryRequirements(dev, out.buf, &req);
  int mt;
  if (host_visible) {
    VkMemoryPropertyFlags pref = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    if (!prefer_cached) pref = 0;
    mt = find_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, pref);
  } else {
    mt = find_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
  }
  if (mt < 0) { fprintf(stderr, "no memory type for buffer size=%llu host=%d\n", (unsigned long long)size, (int)host_visible); exit(1); }
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.allocationSize = req.size; mai.memoryTypeIndex = (uint32_t)mt;
  VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &out.mem));
  VK_CHECK(vkBindBufferMemory(dev, out.buf, out.mem, 0));
  out.size = req.size; out.mem_type = (uint32_t)mt; out.host = host_visible;
  if (host_visible) {
    VK_CHECK(vkMapMemory(dev, out.mem, 0, VK_WHOLE_SIZE, 0, &out.mapped));
    memset(out.mapped, 0, (size_t)size);
  }
  return out;
}

void VkRuntime::destroy_buffer(Buffer& b) {
  if (b.mapped) { vkUnmapMemory(dev, b.mem); b.mapped = nullptr; }
  if (b.buf) { vkDestroyBuffer(dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
  if (b.mem) { vkFreeMemory(dev, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
}

void VkRuntime::submit_sync() {
  vkResetFences(dev, 1, &fence);
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
  VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
  VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
}

void VkRuntime::xfer_submit_copy(VkBuffer src, VkBuffer dst, uint64_t size) {
  if (!has_xfer_queue) { fprintf(stderr, "no dedicated transfer queue\n"); exit(1); }
  if (xfer_in_flight) { fprintf(stderr, "xfer queue already busy\n"); exit(1); }
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VK_CHECK(vkBeginCommandBuffer(xfer_cmd, &bi));
  VkBufferCopy c{0, 0, size};
  vkCmdCopyBuffer(xfer_cmd, src, dst, 1, &c);
  VK_CHECK(vkEndCommandBuffer(xfer_cmd));
  vkResetFences(dev, 1, &xfer_fence);
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1; si.pCommandBuffers = &xfer_cmd;
  VK_CHECK(vkQueueSubmit(xfer_queue, 1, &si, xfer_fence));
  xfer_in_flight = true;
}

void VkRuntime::xfer_submit_copy_holes(VkBuffer src, VkBuffer dst, uint64_t size, const uint64_t* holeOff, const uint64_t* holeLen, uint32_t nHoles) {
  if (!has_xfer_queue) { fprintf(stderr, "no dedicated transfer queue\n"); exit(1); }
  if (xfer_in_flight) { fprintf(stderr, "xfer queue already busy\n"); exit(1); }
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VK_CHECK(vkBeginCommandBuffer(xfer_cmd, &bi));
  if (nHoles > 14) nHoles = 14;
  VkBufferCopy cs[16];
  uint32_t n = 0;
  uint64_t pos = 0;
  for (uint32_t i = 0; i < nHoles; ++i) {
    uint64_t ho = holeOff[i], hl = holeLen[i];
    if (hl == 0 || ho >= size) continue;
    if (ho > pos) cs[n++] = {pos, pos, ho - pos};
    uint64_t end = ho + hl;
    if (end > pos) pos = end;
    if (pos >= size) break;
  }
  if (pos < size) cs[n++] = {pos, pos, size - pos};
  if (n) vkCmdCopyBuffer(xfer_cmd, src, dst, n, cs);
  VK_CHECK(vkEndCommandBuffer(xfer_cmd));
  vkResetFences(dev, 1, &xfer_fence);
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1; si.pCommandBuffers = &xfer_cmd;
  VK_CHECK(vkQueueSubmit(xfer_queue, 1, &si, xfer_fence));
  xfer_in_flight = true;
}

void VkRuntime::xfer_submit_copy_hole(VkBuffer src, VkBuffer dst, uint64_t size, uint64_t holeOff, uint64_t holeLen) {
  if (holeLen == 0) xfer_submit_copy(src, dst, size);
  else xfer_submit_copy_holes(src, dst, size, &holeOff, &holeLen, 1);
}

void VkRuntime::xfer_wait() {
  if (!xfer_in_flight) return;
  VK_CHECK(vkWaitForFences(dev, 1, &xfer_fence, VK_TRUE, UINT64_MAX));
  xfer_in_flight = false;
}

void VkRuntime::wait_slot(int s) {
  if (fence_busy[s]) {
    VK_CHECK(vkWaitForFences(dev, 1, &fence_b[s], VK_TRUE, UINT64_MAX));
    fence_busy[s] = false;
  }
}

void VkRuntime::wait_all_slots() {
  wait_slot(0);
  wait_slot(1);
}

void VkRuntime::begin_slot(int s, bool reset_desc) {
  wait_slot(s);
  cur_slot = s;
  cmd = cmd_b[s];
  fence = fence_b[s];
  vkResetCommandBuffer(cmd, 0);
  if (reset_desc) {
    vkResetDescriptorPool(dev, dpool, 0);
    sets_used = 0;
  }
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
}

void VkRuntime::end_submit_async() {
  VK_CHECK(vkEndCommandBuffer(cmd));
  VkFence f = fence_b[cur_slot];
  VK_CHECK(vkResetFences(dev, 1, &f));
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
  VK_CHECK(vkQueueSubmit(queue, 1, &si, f));
  fence_busy[cur_slot] = true;
}

void VkRuntime::record_begin() {
  begin_slot(0, true);
}

void VkRuntime::record_end_submit() {
  end_submit_async();
  wait_slot(cur_slot);
}

void VkRuntime::barrier_all() {
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                       0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkRuntime::barrier_compute() {
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkRuntime::copy_buf(VkBuffer src, VkBuffer dst, VkDeviceSize src_off, VkDeviceSize dst_off, VkDeviceSize size) {
  VkBufferCopy c{src_off, dst_off, size};
  vkCmdCopyBuffer(cmd, src, dst, 1, &c);
}

void VkRuntime::fill_zero(Buffer& b) {
  vkCmdFillBuffer(cmd, b.buf, 0, b.size, 0);
}

MemBudget VkRuntime::query_budget() {
  MemBudget out;
  VkPhysicalDeviceMemoryBudgetPropertiesEXT mb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
  VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
  if (has_memory_budget) mp2.pNext = &mb;
  vkGetPhysicalDeviceMemoryProperties2(pd, &mp2);
  memProps = mp2.memoryProperties;
  out.heap_count = memProps.memoryHeapCount;
  for (uint32_t i = 0; i < memProps.memoryHeapCount && i < VK_MAX_MEMORY_HEAPS; ++i) {
    if (has_memory_budget) { out.heap_budget[i] = mb.heapBudget[i]; out.heap_usage[i] = mb.heapUsage[i]; }
  }
  return out;
}

VkPipeline VkRuntime::get_pipeline(const std::string& name) {
  auto it = pipelines.find(name);
  if (it != pipelines.end()) return it->second;
  std::string path = spv_dir + "/" + name + ".spv";
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) { fprintf(stderr, "cannot open shader %s\n", path.c_str()); exit(1); }
  fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> code(sz);
  if (fread(code.data(), 1, sz, f) != (size_t)sz) { fprintf(stderr, "short read %s\n", path.c_str()); exit(1); }
  fclose(f);
  VkShaderModule sm = VK_NULL_HANDLE;
  VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  smci.codeSize = code.size(); smci.pCode = (const uint32_t*)code.data();
  VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &sm));
  VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpi.stage.module = sm; cpi.stage.pName = "main"; cpi.layout = pl;
  VkPipeline pipe = VK_NULL_HANDLE;
  VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe);
  vkDestroyShaderModule(dev, sm, nullptr);
  if (r != VK_SUCCESS) { fprintf(stderr, "pipeline create failed for %s (%d)\n", name.c_str(), (int)r); exit(1); }
  pipelines[name] = pipe;
  return pipe;
}

void VkRuntime::dispatch(const char* pipe_name, uint32_t gx, uint32_t gy, uint32_t gz,
                         const void* pc, uint32_t pc_size, const std::vector<Desc>& descs, bool add_barrier) {
  if (sets_used >= MAX_SETS) { fprintf(stderr, "descriptor pool exhausted\n"); exit(1); }
  VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  dsai.descriptorPool = dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
  VkDescriptorSet dset = VK_NULL_HANDLE;
  VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));
  sets_used++;
  uint32_t nb = (uint32_t)std::min<size_t>(descs.size(), NUM_BINDINGS);
  VkDescriptorBufferInfo dbi[NUM_BINDINGS]{};
  VkWriteDescriptorSet writes[NUM_BINDINGS]{};
  for (uint32_t i = 0; i < nb; ++i) {
    if (descs[i].buf) {
      dbi[i].buffer = descs[i].buf; dbi[i].offset = descs[i].offset; dbi[i].range = descs[i].range ? descs[i].range : VK_WHOLE_SIZE;
    } else {
      dbi[i].buffer = dummy_buf; dbi[i].offset = 0; dbi[i].range = VK_WHOLE_SIZE;
    }
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = dset; writes[i].dstBinding = i; writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[i].pBufferInfo = &dbi[i];
  }
  vkUpdateDescriptorSets(dev, nb, writes, 0, nullptr);
  if (add_barrier) barrier_compute();
  VkPipeline pipe = get_pipeline(pipe_name);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, nullptr);
  if (pc_size) vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size, pc);
  if (gpu_qpool) {
    if (gpu_qcount + 2u <= GPU_QMAX) {
      vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, gpu_qpool, gpu_qcount++);
    } else {
      gpu_qcount = GPU_QMAX + 1u;
    }
  }
  vkCmdDispatch(cmd, gx, gy, gz);
  if (gpu_qpool && gpu_qcount <= GPU_QMAX) {
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, gpu_qpool, gpu_qcount++);
  }
}
