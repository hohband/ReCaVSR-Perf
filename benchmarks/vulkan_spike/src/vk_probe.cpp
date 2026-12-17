// Standalone Vulkan capability + memory + PCIe transfer probe for RX 9060 XT.
// Dynamic vulkan-1.dll loading, VK_NO_PROTOTYPES, no Vulkan import library.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr = nullptr;

#define LOAD_DEV(name) PFN_##name p_##name = (PFN_##name)p_vkGetDeviceProcAddr(dev, #name); if (!p_##name) { fprintf(stderr, "missing %s\n", #name); return 1; }

static const char* vk_res(VkResult r) {
  switch (r) {
    case VK_SUCCESS: return "SUCCESS";
    case VK_NOT_READY: return "NOT_READY";
    case VK_TIMEOUT: return "TIMEOUT";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "DEVICE_LOST";
    case VK_ERROR_MEMORY_MAP_FAILED: return "MEMORY_MAP_FAILED";
    case VK_ERROR_LAYER_NOT_PRESENT: return "LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER: return "INCOMPATIBLE_DRIVER";
    default: return "OTHER";
  }
}

static std::string json_escape(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (c == '"' || c == '\\') { out += '\\'; out += c; }
    else if (c == '\n') out += "\\n";
    else if ((unsigned char)c >= 0x20) out += c;
  }
  return out;
}

static double qpc_seconds() {
  static LARGE_INTEGER freq = {};
  if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
  LARGE_INTEGER c;
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)freq.QuadPart;
}

struct MemAlloc {
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  uint32_t typeIndex = 0;
  VkMemoryPropertyFlags props = 0;
  void* mapped = nullptr;
};

int main(int argc, char** argv) {
  bool want_json = true;
  if (argc > 1 && strcmp(argv[1], "--text") == 0) want_json = false;

  HMODULE h = LoadLibraryA("vulkan-1.dll");
  if (!h) { fprintf(stderr, "LoadLibrary(vulkan-1.dll) failed\n"); return 1; }
  p_vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)GetProcAddress(h, "vkGetInstanceProcAddr");
  if (!p_vkGetInstanceProcAddr) { fprintf(stderr, "vkGetInstanceProcAddr missing\n"); return 1; }

  PFN_vkEnumerateInstanceVersion p_vkEnumerateInstanceVersion =
      (PFN_vkEnumerateInstanceVersion)p_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion");
  PFN_vkCreateInstance p_vkCreateInstance =
      (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
  PFN_vkEnumerateInstanceExtensionProperties p_vkEnumerateInstanceExtensionProperties =
      (PFN_vkEnumerateInstanceExtensionProperties)p_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties");
  PFN_vkEnumerateInstanceLayerProperties p_vkEnumerateInstanceLayerProperties =
      (PFN_vkEnumerateInstanceLayerProperties)p_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceLayerProperties");

  uint32_t inst_version = VK_API_VERSION_1_0;
  if (p_vkEnumerateInstanceVersion) p_vkEnumerateInstanceVersion(&inst_version);

  std::vector<VkExtensionProperties> inst_exts;
  if (p_vkEnumerateInstanceExtensionProperties) {
    uint32_t n = 0;
    p_vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
    inst_exts.resize(n);
    p_vkEnumerateInstanceExtensionProperties(nullptr, &n, inst_exts.data());
  }
  std::vector<VkLayerProperties> layers;
  if (p_vkEnumerateInstanceLayerProperties) {
    uint32_t n = 0;
    p_vkEnumerateInstanceLayerProperties(&n, nullptr);
    layers.resize(n);
    p_vkEnumerateInstanceLayerProperties(&n, layers.data());
  }

  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "recavsr-vk-probe";
  app.applicationVersion = 1;
  app.pEngineName = "none";
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  VkInstance inst = VK_NULL_HANDLE;
  VkResult res = p_vkCreateInstance(&ici, nullptr, &inst);
  if (res != VK_SUCCESS) { fprintf(stderr, "vkCreateInstance failed: %s\n", vk_res(res)); return 1; }

  PFN_vkEnumeratePhysicalDevices p_vkEnumeratePhysicalDevices =
      (PFN_vkEnumeratePhysicalDevices)p_vkGetInstanceProcAddr(inst, "vkEnumeratePhysicalDevices");
  PFN_vkGetPhysicalDeviceProperties2 p_vkGetPhysicalDeviceProperties2 =
      (PFN_vkGetPhysicalDeviceProperties2)p_vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2");
  PFN_vkGetPhysicalDeviceFeatures2 p_vkGetPhysicalDeviceFeatures2 =
      (PFN_vkGetPhysicalDeviceFeatures2)p_vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceFeatures2");
  PFN_vkEnumerateDeviceExtensionProperties p_vkEnumerateDeviceExtensionProperties =
      (PFN_vkEnumerateDeviceExtensionProperties)p_vkGetInstanceProcAddr(inst, "vkEnumerateDeviceExtensionProperties");
  PFN_vkGetPhysicalDeviceQueueFamilyProperties p_vkGetPhysicalDeviceQueueFamilyProperties =
      (PFN_vkGetPhysicalDeviceQueueFamilyProperties)p_vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceQueueFamilyProperties");
  PFN_vkGetPhysicalDeviceMemoryProperties2 p_vkGetPhysicalDeviceMemoryProperties2 =
      (PFN_vkGetPhysicalDeviceMemoryProperties2)p_vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceMemoryProperties2");
  PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR p_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR =
      (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)p_vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
  PFN_vkCreateDevice p_vkCreateDevice = (PFN_vkCreateDevice)p_vkGetInstanceProcAddr(inst, "vkCreateDevice");
  PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr = (PFN_vkGetDeviceProcAddr)p_vkGetInstanceProcAddr(inst, "vkGetDeviceProcAddr");
  if (!p_vkEnumeratePhysicalDevices || !p_vkCreateDevice || !p_vkGetDeviceProcAddr) { fprintf(stderr, "instance funcs missing\n"); return 1; }

  uint32_t pd_count = 0;
  p_vkEnumeratePhysicalDevices(inst, &pd_count, nullptr);
  std::vector<VkPhysicalDevice> pds(pd_count);
  p_vkEnumeratePhysicalDevices(inst, &pd_count, pds.data());
  if (pd_count == 0) { fprintf(stderr, "no Vulkan physical devices\n"); return 1; }

  // Prefer discrete GPU.
  VkPhysicalDevice pd = pds[0];
  for (auto cand : pds) {
    VkPhysicalDeviceProperties p{};
    PFN_vkGetPhysicalDeviceProperties p_getProps =
        (PFN_vkGetPhysicalDeviceProperties)p_vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties");
    p_getProps(cand, &p);
    if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { pd = cand; break; }
  }

  // Extensions
  uint32_t ext_n = 0;
  p_vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_n, nullptr);
  std::vector<VkExtensionProperties> dev_exts(ext_n);
  p_vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_n, dev_exts.data());
  auto has_ext = [&](const char* name) {
    for (auto& e : dev_exts) if (strcmp(e.extensionName, name) == 0) return true;
    return false;
  };
  const bool ext_coop = has_ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
  const bool ext_bf16 = has_ext(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
  const bool ext_fp8 = has_ext(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
  const bool ext_budget = has_ext(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
  const bool ext_subgrp_ctl = has_ext(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
  const bool ext_f16_i8 = has_ext(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
  const bool ext_16bit = has_ext(VK_KHR_16BIT_STORAGE_EXTENSION_NAME);
  const bool ext_8bit = has_ext(VK_KHR_8BIT_STORAGE_EXTENSION_NAME);
  const bool ext_maint4 = has_ext(VK_KHR_MAINTENANCE_4_EXTENSION_NAME);

  // Properties2
  VkPhysicalDeviceMaintenance3Properties maint3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
  VkPhysicalDeviceSubgroupProperties subgrp_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
  VkPhysicalDeviceCooperativeMatrixPropertiesKHR coop_dev_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
  maint3.pNext = &subgrp_props;
  subgrp_props.pNext = ext_coop ? (void*)&coop_dev_props : nullptr;
  VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  props2.pNext = &maint3;
  p_vkGetPhysicalDeviceProperties2(pd, &props2);
  const VkPhysicalDeviceProperties& props = props2.properties;

  // Memory properties + budget
  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
  VkPhysicalDeviceMemoryProperties2 mem2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
  if (ext_budget) mem2.pNext = &budget;
  p_vkGetPhysicalDeviceMemoryProperties2(pd, &mem2);
  const VkPhysicalDeviceMemoryProperties& mp = mem2.memoryProperties;

  // Query each feature struct separately to avoid duplicate/promoted chain conflicts.
  VkPhysicalDeviceFeatures2 feats2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  p_vkGetPhysicalDeviceFeatures2(pd, &feats2);
  auto query_feat = [&](void* s) {
    VkPhysicalDeviceFeatures2 q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    q.pNext = s;
    p_vkGetPhysicalDeviceFeatures2(pd, &q);
  };
  VkPhysicalDeviceShaderFloat16Int8Features f_f16i8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
  VkPhysicalDevice16BitStorageFeatures f_16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
  VkPhysicalDevice8BitStorageFeatures f_8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR f_coop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  VkPhysicalDeviceShaderBfloat16FeaturesKHR f_bf16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
  VkPhysicalDeviceShaderFloat8FeaturesEXT f_fp8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
  VkPhysicalDeviceSubgroupSizeControlFeatures f_subctl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
  VkPhysicalDeviceVulkan12Features f_v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  query_feat(&f_f16i8);
  query_feat(&f_16);
  query_feat(&f_8);
  if (ext_coop) query_feat(&f_coop);
  if (ext_bf16) query_feat(&f_bf16);
  if (ext_fp8) query_feat(&f_fp8);
  if (ext_subgrp_ctl) query_feat(&f_subctl);
  if (props.apiVersion >= VK_API_VERSION_1_2) query_feat(&f_v12);

  // Cooperative matrix properties
  std::vector<VkCooperativeMatrixPropertiesKHR> coop_props;
  if (ext_coop && p_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) {
    uint32_t n = 0;
    VkResult r = p_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(pd, &n, nullptr);
    if (r == VK_SUCCESS && n > 0) {
      coop_props.resize(n);
      for (auto& c : coop_props) c = {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
      r = p_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(pd, &n, coop_props.data());
      if (r != VK_SUCCESS) coop_props.clear(); else coop_props.resize(n);
    }
  }

  // Queue families
  uint32_t qf_n = 0;
  p_vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_n, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(qf_n);
  p_vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_n, qfs.data());
  int qf_idx = -1;
  for (uint32_t i = 0; i < qf_n; ++i) {
    if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT)) {
      if (qfs[i].timestampValidBits > 0) { qf_idx = (int)i; break; }
      if (qf_idx < 0) qf_idx = (int)i;
    }
  }
  if (qf_idx < 0) {
    for (uint32_t i = 0; i < qf_n; ++i) if (qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT) { qf_idx = (int)i; break; }
  }
  if (qf_idx < 0) { fprintf(stderr, "no transfer queue\n"); return 1; }

  // Create logical device
  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = (uint32_t)qf_idx;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  std::vector<const char*> enable_exts;
  if (ext_coop) enable_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
  if (ext_bf16) enable_exts.push_back(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
  if (ext_fp8) enable_exts.push_back(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
  if (ext_budget) enable_exts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
  VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = (uint32_t)enable_exts.size();
  dci.ppEnabledExtensionNames = enable_exts.empty() ? nullptr : enable_exts.data();
  VkDevice dev = VK_NULL_HANDLE;
  res = p_vkCreateDevice(pd, &dci, nullptr, &dev);
  if (res != VK_SUCCESS) { fprintf(stderr, "vkCreateDevice failed: %s\n", vk_res(res)); return 1; }

  LOAD_DEV(vkGetDeviceQueue);
  LOAD_DEV(vkCreateBuffer);
  LOAD_DEV(vkDestroyBuffer);
  LOAD_DEV(vkGetBufferMemoryRequirements);
  LOAD_DEV(vkAllocateMemory);
  LOAD_DEV(vkFreeMemory);
  LOAD_DEV(vkBindBufferMemory);
  LOAD_DEV(vkMapMemory);
  LOAD_DEV(vkUnmapMemory);
  LOAD_DEV(vkCreateCommandPool);
  LOAD_DEV(vkDestroyCommandPool);
  LOAD_DEV(vkAllocateCommandBuffers);
  LOAD_DEV(vkFreeCommandBuffers);
  LOAD_DEV(vkBeginCommandBuffer);
  LOAD_DEV(vkEndCommandBuffer);
  LOAD_DEV(vkResetCommandBuffer);
  LOAD_DEV(vkCmdCopyBuffer);
  LOAD_DEV(vkCmdFillBuffer);
  LOAD_DEV(vkCmdWriteTimestamp);
  LOAD_DEV(vkCmdResetQueryPool);
  LOAD_DEV(vkCreateQueryPool);
  LOAD_DEV(vkDestroyQueryPool);
  LOAD_DEV(vkGetQueryPoolResults);
  LOAD_DEV(vkQueueSubmit);
  LOAD_DEV(vkQueueWaitIdle);
  LOAD_DEV(vkCreateFence);
  LOAD_DEV(vkDestroyFence);
  LOAD_DEV(vkWaitForFences);
  LOAD_DEV(vkResetFences);
  LOAD_DEV(vkDeviceWaitIdle);
  LOAD_DEV(vkDestroyDevice);

  VkQueue queue = VK_NULL_HANDLE;
  p_vkGetDeviceQueue(dev, (uint32_t)qf_idx, 0, &queue);
  VkCommandPoolCreateInfo cpci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpci.queueFamilyIndex = (uint32_t)qf_idx;
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  VkCommandPool cmd_pool = VK_NULL_HANDLE;
  res = p_vkCreateCommandPool(dev, &cpci, nullptr, &cmd_pool);
  if (res != VK_SUCCESS) { fprintf(stderr, "vkCreateCommandPool failed: %s\n", vk_res(res)); return 1; }
  VkCommandBufferAllocateInfo cbai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cbai.commandPool = cmd_pool;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  p_vkAllocateCommandBuffers(dev, &cbai, &cmd);

  VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence = VK_NULL_HANDLE;
  p_vkCreateFence(dev, &fci, nullptr, &fence);
  VkQueryPoolCreateInfo qpci = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qpci.queryCount = 2;
  VkQueryPool qpool = VK_NULL_HANDLE;
  p_vkCreateQueryPool(dev, &qpci, nullptr, &qpool);

  auto find_mem_type = [&](uint32_t typeBits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred, uint32_t* outProps) -> int {
    int best = -1;
    int best_score = -1;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
      if (!(typeBits & (1u << i))) continue;
      VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
      if ((f & required) != required) continue;
      int score = 0;
      VkMemoryPropertyFlags hit = f & preferred;
      while (hit) { score += (hit & 1u) ? 1 : 0; hit >>= 1; }
      if (score > best_score) { best_score = score; best = (int)i; }
    }
    if (outProps && best >= 0) *outProps = mp.memoryTypes[best].propertyFlags;
    return best;
  };

  auto create_buffer_alloc = [&](VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred, VkBuffer* outBuf, MemAlloc* outAlloc) -> bool {
    VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult r = p_vkCreateBuffer(dev, &bci, nullptr, outBuf);
    if (r != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    p_vkGetBufferMemoryRequirements(dev, *outBuf, &req);
    uint32_t propsfl = 0;
    int mt = find_mem_type(req.memoryTypeBits, required, preferred, &propsfl);
    if (mt < 0) { p_vkDestroyBuffer(dev, *outBuf, nullptr); *outBuf = VK_NULL_HANDLE; return false; }
    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = (uint32_t)mt;
    r = p_vkAllocateMemory(dev, &mai, nullptr, &outAlloc->mem);
    if (r != VK_SUCCESS) { p_vkDestroyBuffer(dev, *outBuf, nullptr); *outBuf = VK_NULL_HANDLE; return false; }
    r = p_vkBindBufferMemory(dev, *outBuf, outAlloc->mem, 0);
    if (r != VK_SUCCESS) { p_vkFreeMemory(dev, outAlloc->mem, nullptr); p_vkDestroyBuffer(dev, *outBuf, nullptr); return false; }
    outAlloc->size = req.size;
    outAlloc->typeIndex = (uint32_t)mt;
    outAlloc->props = propsfl;
    return true;
  };

  // Host-visible coherent staging 384 MiB + device local 2 x 384 MiB.
  const VkDeviceSize BIG = (VkDeviceSize)384 * 1024 * 1024;
  VkBuffer hbuf = VK_NULL_HANDLE, dbuf = VK_NULL_HANDLE, dbuf2 = VK_NULL_HANDLE;
  MemAlloc halloc{}, dalloc{}, dalloc2{};
  bool ok_h = create_buffer_alloc(BIG, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                  VK_MEMORY_PROPERTY_HOST_CACHED_BIT, &hbuf, &halloc);
  bool ok_d = create_buffer_alloc(BIG, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &dbuf, &dalloc);
  bool ok_d2 = create_buffer_alloc(BIG, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &dbuf2, &dalloc2);
  if (!ok_h || !ok_d || !ok_d2) { fprintf(stderr, "buffer alloc failed h=%d d=%d d2=%d\n", ok_h, ok_d, ok_d2); return 1; }
  void* hptr = nullptr;
  p_vkMapMemory(dev, halloc.mem, 0, BIG, 0, &hptr);
  memset(hptr, 0x5A, BIG);
  void* dptr = nullptr;
  p_vkMapMemory(dev, dalloc.mem, 0, BIG, 0, &dptr); // null if not host-visible

  // BAR-style host-visible device-local probe
  VkBuffer barbuf = VK_NULL_HANDLE;
  MemAlloc baralloc{};
  const VkDeviceSize BAR_SIZE = (VkDeviceSize)256 * 1024 * 1024;
  bool ok_bar = create_buffer_alloc(BAR_SIZE, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &barbuf, &baralloc);
  void* barptr = nullptr;
  if (ok_bar) p_vkMapMemory(dev, baralloc.mem, 0, BAR_SIZE, 0, &barptr);

  struct CopyResult { const char* dir; VkDeviceSize chunk; VkDeviceSize total; double gpu_ms; double wall_ms; double gbps; };
  std::vector<CopyResult> results;

  auto run_copy = [&](const char* label, VkBuffer src, VkBuffer dst, VkDeviceSize chunk, VkDeviceSize total, int reps) -> CopyResult {
    // Record one command buffer with (total/chunk) copy commands; repeat command buffer reps times.
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkDeviceSize n = total / chunk;
    double best_gpu_ms = 1e18, best_wall_ms = 1e18;
    uint64_t ts0 = 0, ts1 = 0;
    VkResult qres = VK_SUCCESS;
    for (int rep = 0; rep < reps; ++rep) {
      p_vkResetCommandBuffer(cmd, 0);
      p_vkBeginCommandBuffer(cmd, &bi);
      p_vkCmdResetQueryPool(cmd, qpool, 0, 2);
      p_vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
      for (VkDeviceSize i = 0; i < n; ++i) {
        VkBufferCopy c{};
        c.srcOffset = i * chunk;
        c.dstOffset = i * chunk;
        c.size = chunk;
        p_vkCmdCopyBuffer(cmd, src, dst, 1, &c);
      }
      p_vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
      p_vkEndCommandBuffer(cmd);
      p_vkResetFences(dev, 1, &fence);
      double t0 = qpc_seconds();
      VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
      si.commandBufferCount = 1;
      si.pCommandBuffers = &cmd;
      p_vkQueueSubmit(queue, 1, &si, fence);
      p_vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
      double t1 = qpc_seconds();
      uint64_t ts[2] = {0, 0};
      qres = p_vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      if (qres == VK_SUCCESS) { ts0 = ts[0]; ts1 = ts[1]; }
      double gpu_ms = (double)(ts1 - ts0) * (double)props.limits.timestampPeriod / 1e6;
      double wall_ms = (t1 - t0) * 1e3;
      if (gpu_ms < best_gpu_ms) best_gpu_ms = gpu_ms;
      if (wall_ms < best_wall_ms) best_wall_ms = wall_ms;
    }
    CopyResult r{label, chunk, total, best_gpu_ms, best_wall_ms,
                 (double)total / (best_gpu_ms / 1e3) / 1e9};
    return r;
  };

  const VkDeviceSize MiB = 1024 * 1024;
  results.push_back(run_copy("H2D_384MiB", hbuf, dbuf, BIG, BIG, 5));
  results.push_back(run_copy("H2D_64MiB_chunks", hbuf, dbuf, 64 * MiB, BIG, 5));
  results.push_back(run_copy("H2D_16MiB_chunks", hbuf, dbuf, 16 * MiB, BIG, 5));
  results.push_back(run_copy("H2D_4MiB_chunks", hbuf, dbuf, 4 * MiB, 256 * MiB, 7));
  results.push_back(run_copy("H2D_1MiB_chunks", hbuf, dbuf, 1 * MiB, 128 * MiB, 7));
  results.push_back(run_copy("H2D_64KiB_chunks", hbuf, dbuf, 64 * 1024, 32 * MiB, 7));
  results.push_back(run_copy("D2H_384MiB", dbuf, hbuf, BIG, BIG, 5));
  results.push_back(run_copy("D2H_16MiB_chunks", dbuf, hbuf, 16 * MiB, BIG, 5));
  results.push_back(run_copy("D2D_384MiB", dbuf, dbuf2, BIG, BIG, 5));
  results.push_back(run_copy("D2D_16MiB_chunks", dbuf, dbuf2, 16 * MiB, BIG, 5));

  // Minimal single-copy latency (GPU timestamp + wall), repeated 20x
  struct LatResult { VkDeviceSize bytes; double gpu_us; double wall_us; };
  std::vector<LatResult> lats;
  for (VkDeviceSize sz : {(VkDeviceSize)64 * 1024, (VkDeviceSize)1 * MiB, (VkDeviceSize)4 * MiB, (VkDeviceSize)16 * MiB, (VkDeviceSize)64 * MiB}) {
    double sum_gpu = 0, sum_wall = 0;
    int reps = 21;
    for (int k = 0; k < reps; ++k) {
      VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
      p_vkResetCommandBuffer(cmd, 0);
      p_vkBeginCommandBuffer(cmd, &bi);
      p_vkCmdResetQueryPool(cmd, qpool, 0, 2);
      p_vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
      VkBufferCopy c{0, 0, sz};
      p_vkCmdCopyBuffer(cmd, hbuf, dbuf, 1, &c);
      p_vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
      p_vkEndCommandBuffer(cmd);
      p_vkResetFences(dev, 1, &fence);
      double t0 = qpc_seconds();
      VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
      si.commandBufferCount = 1;
      si.pCommandBuffers = &cmd;
      p_vkQueueSubmit(queue, 1, &si, fence);
      p_vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
      double t1 = qpc_seconds();
      uint64_t ts[2] = {0, 0};
      p_vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      double gpu_us = (double)(ts[1] - ts[0]) * (double)props.limits.timestampPeriod / 1e3;
      if (k > 0) { sum_gpu += gpu_us; sum_wall += (t1 - t0) * 1e6; }
    }
    lats.push_back({sz, sum_gpu / (reps - 1), sum_wall / (reps - 1)});
  }

  // Host mapped BAR write test (CPU memcpy -> mapped device-local host-visible memory)
  struct MapWriteResult { bool ok; double gbps; double ms; };
  MapWriteResult mapwrite{false, 0, 0};
  if (ok_bar && barptr) {
    std::vector<unsigned char> src(64 * 1024 * 1024, 0x3C);
    // warmup
    memcpy(barptr, src.data(), src.size());
    double best = 1e18;
    for (int k = 0; k < 5; ++k) {
      double t0 = qpc_seconds();
      memcpy(barptr, src.data(), src.size());
      double t1 = qpc_seconds();
      if (t1 - t0 < best) best = t1 - t0;
    }
    mapwrite.ok = true;
    mapwrite.ms = best * 1e3;
    mapwrite.gbps = (double)src.size() / best / 1e9;
  }

  // Re-query budget after allocations
  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget_after{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
  VkPhysicalDeviceMemoryProperties2 mem2_after{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
  if (ext_budget) mem2_after.pNext = &budget_after;
  p_vkGetPhysicalDeviceMemoryProperties2(pd, &mem2_after);

  // Build JSON
  printf("{\n");
  printf("  \"instance_version\": \"%u.%u.%u\",\n", VK_VERSION_MAJOR(inst_version), VK_VERSION_MINOR(inst_version), VK_VERSION_PATCH(inst_version));
  printf("  \"physical_device_count\": %u,\n", pd_count);
  printf("  \"selected\": {\n");
  printf("    \"name\": \"%s\",\n", json_escape(props.deviceName).c_str());
  printf("    \"api_version\": \"%u.%u.%u\",\n", VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion));
  printf("    \"driver_version_raw\": %u,\n", props.driverVersion);
  printf("    \"driver_version_decoded\": \"%u.%u.%u\",\n", VK_API_VERSION_MAJOR(props.driverVersion), VK_API_VERSION_MINOR(props.driverVersion), VK_API_VERSION_PATCH(props.driverVersion));
  printf("    \"vendor_id\": %u,\n", props.vendorID);
  printf("    \"device_id\": %u,\n", props.deviceID);
  printf("    \"device_type\": %u,\n", (unsigned)props.deviceType);
  printf("    \"timestamp_period_ns\": %f,\n", (double)props.limits.timestampPeriod);
  printf("    \"max_compute_shared_memory_size\": %u,\n", props.limits.maxComputeSharedMemorySize);
  printf("    \"max_compute_workgroup_invocations\": %u,\n", props.limits.maxComputeWorkGroupInvocations);
  printf("    \"max_compute_workgroup_size\": [%u,%u,%u],\n", props.limits.maxComputeWorkGroupSize[0], props.limits.maxComputeWorkGroupSize[1], props.limits.maxComputeWorkGroupSize[2]);
  printf("    \"max_compute_workgroup_count\": [%u,%u,%u],\n", props.limits.maxComputeWorkGroupCount[0], props.limits.maxComputeWorkGroupCount[1], props.limits.maxComputeWorkGroupCount[2]);
  printf("    \"max_storage_buffer_range\": %u,\n", props.limits.maxStorageBufferRange);
  printf("    \"max_memory_allocation_size\": %" PRIu64 ",\n", (uint64_t)maint3.maxMemoryAllocationSize);
  printf("    \"max_memory_allocation_count\": %u,\n", props.limits.maxMemoryAllocationCount);
  printf("    \"non_coherent_atom_size\": %" PRIu64 ",\n", (uint64_t)props.limits.nonCoherentAtomSize);
  printf("    \"subgroup_size\": %u,\n", subgrp_props.subgroupSize);
  printf("    \"subgroup_supported_stages_mask\": %u,\n", (unsigned)subgrp_props.supportedStages);
  printf("    \"subgroup_supported_operations_mask\": %u,\n", (unsigned)subgrp_props.supportedOperations);
  printf("    \"subgroup_quad_operations_in_all_stages\": %s,\n", subgrp_props.quadOperationsInAllStages ? "true" : "false");
  printf("    \"max_descriptor_set_storage_buffers\": %u,\n", props.limits.maxDescriptorSetStorageBuffers);
  printf("    \"max_per_stage_descriptor_storage_buffers\": %u,\n", props.limits.maxPerStageDescriptorStorageBuffers);
  printf("    \"max_descriptor_set_storage_buffers_dynamic\": %u,\n", props.limits.maxDescriptorSetStorageBuffersDynamic);
  printf("    \"sparse_address_space_size\": %" PRIu64 ",\n", (uint64_t)props.limits.sparseAddressSpaceSize);
  printf("    \"buffer_image_granularity\": %" PRIu64 ",\n", (uint64_t)props.limits.bufferImageGranularity);
  printf("    \"memory_types_count\": %u,\n", mp.memoryTypeCount);
  printf("    \"memory_heaps_count\": %u\n", mp.memoryHeapCount);
  printf("  },\n");
  printf("  \"instance_extensions\": [");
  for (size_t i = 0; i < inst_exts.size(); ++i) printf("%s\"%s\"", i ? "," : "", inst_exts[i].extensionName);
  printf("],\n");
  printf("  \"instance_layers\": [");
  for (size_t i = 0; i < layers.size(); ++i) printf("%s\"%s\"", i ? "," : "", layers[i].layerName);
  printf("],\n");
  printf("  \"device_extensions_count\": %u,\n", ext_n);
  printf("  \"feature_extensions\": {\n");
  printf("    \"VK_KHR_cooperative_matrix\": %s,\n", ext_coop ? "true" : "false");
  printf("    \"VK_KHR_shader_bfloat16\": %s,\n", ext_bf16 ? "true" : "false");
  printf("    \"VK_EXT_shader_float8\": %s,\n", ext_fp8 ? "true" : "false");
  printf("    \"VK_EXT_memory_budget\": %s,\n", ext_budget ? "true" : "false");
  printf("    \"VK_EXT_subgroup_size_control\": %s,\n", ext_subgrp_ctl ? "true" : "false");
  printf("    \"VK_KHR_shader_float16_int8\": %s,\n", ext_f16_i8 ? "true" : "false");
  printf("    \"VK_KHR_16bit_storage\": %s,\n", ext_16bit ? "true" : "false");
  printf("    \"VK_KHR_8bit_storage\": %s,\n", ext_8bit ? "true" : "false");
  printf("    \"VK_KHR_maintenance4\": %s\n", ext_maint4 ? "true" : "false");
  printf("  },\n");
  printf("  \"device_extensions\": [");
  for (uint32_t i = 0; i < ext_n; ++i) printf("%s\"%s\"", i ? "," : "", dev_exts[i].extensionName);
  printf("],\n");
  printf("  \"features\": {\n");
  printf("    \"shaderFloat16\": %s,\n", f_f16i8.shaderFloat16 ? "true" : "false");
  printf("    \"shaderInt8\": %s,\n", f_f16i8.shaderInt8 ? "true" : "false");
  printf("    \"storageBuffer16BitAccess\": %s,\n", f_16.storageBuffer16BitAccess ? "true" : "false");
  printf("    \"uniformAndStorageBuffer16BitAccess\": %s,\n", f_16.uniformAndStorageBuffer16BitAccess ? "true" : "false");
  printf("    \"storageBuffer8BitAccess\": %s,\n", f_8.storageBuffer8BitAccess ? "true" : "false");
  printf("    \"uniformAndStorageBuffer8BitAccess\": %s,\n", f_8.uniformAndStorageBuffer8BitAccess ? "true" : "false");
  printf("    \"bufferDeviceAddress\": %s,\n", f_v12.bufferDeviceAddress ? "true" : "false");
  printf("    \"shaderSubgroupExtendedTypes\": %s,\n", f_v12.shaderSubgroupExtendedTypes ? "true" : "false");
  printf("    \"cooperativeMatrix\": %s,\n", f_coop.cooperativeMatrix ? "true" : "false");
  printf("    \"cooperativeMatrixRobustBufferAccess\": %s,\n", f_coop.cooperativeMatrixRobustBufferAccess ? "true" : "false");
  printf("    \"shaderBFloat16Type\": %s,\n", f_bf16.shaderBFloat16Type ? "true" : "false");
  printf("    \"shaderBFloat16DotProduct\": %s,\n", f_bf16.shaderBFloat16DotProduct ? "true" : "false");
  printf("    \"shaderBFloat16CooperativeMatrix\": %s,\n", f_bf16.shaderBFloat16CooperativeMatrix ? "true" : "false");
  printf("    \"shaderFloat8\": %s,\n", f_fp8.shaderFloat8 ? "true" : "false");
  printf("    \"shaderFloat8CooperativeMatrix\": %s,\n", f_fp8.shaderFloat8CooperativeMatrix ? "true" : "false");
  printf("    \"subgroupSizeControl\": %s,\n", f_subctl.subgroupSizeControl ? "true" : "false");
  printf("    \"computeFullSubgroups\": %s\n", f_subctl.computeFullSubgroups ? "true" : "false");
  printf("  },\n");
  printf("  \"memory_types\": [\n");
  for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
    printf("    {\"index\": %u, \"heap\": %u, \"flags\": %u, \"device_local\": %s, \"host_visible\": %s, \"host_coherent\": %s, \"host_cached\": %s}%s\n",
      i, mp.memoryTypes[i].heapIndex, (unsigned)mp.memoryTypes[i].propertyFlags,
      (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? "true" : "false",
      (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? "true" : "false",
      (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? "true" : "false",
      (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? "true" : "false",
      i + 1 < mp.memoryTypeCount ? "," : "");
  }
  printf("  ],\n");
  printf("  \"memory_heaps\": [\n");
  for (uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
    printf("    {\"index\": %u, \"size\": %" PRIu64 ", \"device_local\": %s, \"multi_instance\": %s",
      i, (uint64_t)mp.memoryHeaps[i].size,
      (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? "true" : "false",
      (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_MULTI_INSTANCE_BIT) ? "true" : "false");
    if (ext_budget && i < VK_MAX_MEMORY_HEAPS) {
      printf(", \"budget_before\": %" PRIu64 ", \"usage_before\": %" PRIu64 ", \"budget_after\": %" PRIu64 ", \"usage_after\": %" PRIu64,
        (uint64_t)budget.heapBudget[i], (uint64_t)budget.heapUsage[i],
        (uint64_t)budget_after.heapBudget[i], (uint64_t)budget_after.heapUsage[i]);
    }
    printf("}%s\n", i + 1 < mp.memoryHeapCount ? "," : "");
  }
  printf("  ],\n");
  printf("  \"queue_families\": [\n");
  for (uint32_t i = 0; i < qf_n; ++i) {
    printf("    {\"index\": %u, \"flags\": %u, \"queue_count\": %u, \"timestamp_valid_bits\": %u, \"min_image_transfer_granularity\": [%u,%u,%u]}%s\n",
      i, (unsigned)qfs[i].queueFlags, qfs[i].queueCount, qfs[i].timestampValidBits,
      qfs[i].minImageTransferGranularity.width, qfs[i].minImageTransferGranularity.height, qfs[i].minImageTransferGranularity.depth,
      i + 1 < qf_n ? "," : "");
  }
  printf("  ],\n");
  auto cstr_for_type = [](VkComponentTypeKHR t) -> const char* {
    switch (t) {
      case VK_COMPONENT_TYPE_FLOAT16_KHR: return "FLOAT16";
      case VK_COMPONENT_TYPE_FLOAT32_KHR: return "FLOAT32";
      case VK_COMPONENT_TYPE_FLOAT64_KHR: return "FLOAT64";
      case VK_COMPONENT_TYPE_SINT8_KHR: return "SINT8";
      case VK_COMPONENT_TYPE_UINT8_KHR: return "UINT8";
      case VK_COMPONENT_TYPE_SINT16_KHR: return "SINT16";
      case VK_COMPONENT_TYPE_UINT16_KHR: return "UINT16";
      case VK_COMPONENT_TYPE_SINT32_KHR: return "SINT32";
      case VK_COMPONENT_TYPE_UINT32_KHR: return "UINT32";
      case VK_COMPONENT_TYPE_SINT64_KHR: return "SINT64";
      case VK_COMPONENT_TYPE_UINT64_KHR: return "UINT64";
      case VK_COMPONENT_TYPE_BFLOAT16_KHR: return "BFLOAT16";
      case VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT: return "FLOAT8_E4M3";
      case VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT: return "FLOAT8_E5M2";
      default: return "OTHER";
    }
  };
  printf("  \"cooperative_matrix_properties\": [\n");
  for (size_t i = 0; i < coop_props.size(); ++i) {
    auto& c = coop_props[i];
    printf("    {\"M\": %u, \"N\": %u, \"K\": %u, \"A\": \"%s\", \"B\": \"%s\", \"C\": \"%s\", \"Result\": \"%s\", \"saturating\": %s, \"scope\": %u}%s\n",
      c.MSize, c.NSize, c.KSize, cstr_for_type(c.AType), cstr_for_type(c.BType), cstr_for_type(c.CType), cstr_for_type(c.ResultType),
      c.saturatingAccumulation ? "true" : "false", (unsigned)c.scope,
      i + 1 < coop_props.size() ? "," : "");
  }
  printf("  ],\n");
  printf("  \"cooperative_matrix_supported_stages_mask\": %u,\n", ext_coop ? (unsigned)coop_dev_props.cooperativeMatrixSupportedStages : 0u);
  printf("  \"allocation\": {\n");
  printf("    \"host_staging_bytes\": %" PRIu64 ", \"host_type\": %u, \"host_props\": %u,\n", (uint64_t)halloc.size, halloc.typeIndex, (unsigned)halloc.props);
  printf("    \"device_bytes\": %" PRIu64 ", \"device_type\": %u, \"device_props\": %u,\n", (uint64_t)dalloc.size, dalloc.typeIndex, (unsigned)dalloc.props);
  printf("    \"device_mapped\": %s,\n", dptr ? "true" : "false");
  printf("    \"bar_256mib_allocated\": %s, \"bar_type\": %u, \"bar_props\": %u\n", ok_bar ? "true" : "false", baralloc.typeIndex, (unsigned)baralloc.props);
  printf("  },\n");
  printf("  \"copy_bandwidth\": [\n");
  for (size_t i = 0; i < results.size(); ++i) {
    auto& r = results[i];
    printf("    {\"label\": \"%s\", \"direction\": \"%s\", \"chunk_bytes\": %" PRIu64 ", \"total_bytes\": %" PRIu64 ", \"gpu_ms\": %.4f, \"wall_ms\": %.4f, \"gbps_gpu\": %.3f, \"gbps_wall\": %.3f}%s\n",
      r.dir, strncmp(r.dir, "H2D", 3) == 0 ? "H2D" : (strncmp(r.dir, "D2H", 3) == 0 ? "D2H" : "D2D"),
      (uint64_t)r.chunk, (uint64_t)r.total, r.gpu_ms, r.wall_ms,
      (double)r.total / (r.gpu_ms / 1e3) / 1e9, (double)r.total / (r.wall_ms / 1e3) / 1e9,
      i + 1 < results.size() ? "," : "");
  }
  printf("  ],\n");
  printf("  \"single_copy_latency\": [\n");
  for (size_t i = 0; i < lats.size(); ++i) {
    printf("    {\"bytes\": %" PRIu64 ", \"gpu_us\": %.3f, \"wall_us\": %.3f}%s\n", (uint64_t)lats[i].bytes, lats[i].gpu_us, lats[i].wall_us, i + 1 < lats.size() ? "," : "");
  }
  printf("  ],\n");
  printf("  \"bar_mapped_cpu_write\": {\"ok\": %s, \"size_bytes\": %" PRIu64 ", \"ms\": %.4f, \"gbps\": %.3f}\n",
    mapwrite.ok ? "true" : "false", (uint64_t)64 * 1024 * 1024, mapwrite.ms, mapwrite.gbps);
  printf("}\n");

  // Cleanup
  p_vkDeviceWaitIdle(dev);
  if (hptr) p_vkUnmapMemory(dev, halloc.mem);
  if (dptr) p_vkUnmapMemory(dev, dalloc.mem);
  if (barptr) p_vkUnmapMemory(dev, baralloc.mem);
  if (barbuf) p_vkDestroyBuffer(dev, barbuf, nullptr);
  if (baralloc.mem) p_vkFreeMemory(dev, baralloc.mem, nullptr);
  p_vkDestroyBuffer(dev, hbuf, nullptr);
  p_vkDestroyBuffer(dev, dbuf, nullptr);
  p_vkDestroyBuffer(dev, dbuf2, nullptr);
  p_vkFreeMemory(dev, halloc.mem, nullptr);
  p_vkFreeMemory(dev, dalloc.mem, nullptr);
  p_vkFreeMemory(dev, dalloc2.mem, nullptr);
  p_vkDestroyQueryPool(dev, qpool, nullptr);
  p_vkDestroyFence(dev, fence, nullptr);
  p_vkDestroyCommandPool(dev, cmd_pool, nullptr);
  p_vkDestroyDevice(dev, nullptr);
  {
    PFN_vkDestroyInstance p_destroy_instance = (PFN_vkDestroyInstance)p_vkGetInstanceProcAddr(inst, "vkDestroyInstance");
    if (p_destroy_instance) p_destroy_instance(inst, nullptr);
  }
  return 0;
}
