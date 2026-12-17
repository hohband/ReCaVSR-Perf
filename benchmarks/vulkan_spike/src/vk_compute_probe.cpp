// Cooperative-matrix correctness + throughput probe for RX 9060 XT (RDNA4).
// Dynamic vulkan-1.dll loading, VK_NO_PROTOTYPES, no Vulkan import library.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr = nullptr;

static const char* vk_res(VkResult r) {
  switch (r) {
    case VK_SUCCESS: return "SUCCESS";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "DEVICE_LOST";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "FEATURE_NOT_PRESENT";
    default: return "OTHER";
  }
}

static double qpc_seconds() {
  static LARGE_INTEGER freq = {};
  if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
  LARGE_INTEGER c;
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)freq.QuadPart;
}

static uint16_t f32_to_f16_bits(float v) {
  uint32_t x;
  memcpy(&x, &v, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = (int32_t)((x >> 23) & 0xff) - 127 + 15;
  uint32_t mant = x & 0x007fffffu;
  if (exp <= 0) return (uint16_t)sign;
  if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
  uint16_t h = (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
  return h;
}

static uint16_t f32_to_bf16_bits(float v) {
  uint32_t x;
  memcpy(&x, &v, 4);
  uint32_t lsb = (x >> 16) & 1u;
  x += 0x7fffu + lsb;
  return (uint16_t)(x >> 16);
}

struct Buffer {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  void* mapped = nullptr;
};

int main(int argc, char** argv) {
  const char* shader_dir = (argc > 1) ? argv[1] : ".";
  uint32_t bench_iters = (argc > 2) ? (uint32_t)strtoul(argv[2], nullptr, 10) : 100000u;

  HMODULE h = LoadLibraryA("vulkan-1.dll");
  if (!h) { fprintf(stderr, "LoadLibrary(vulkan-1.dll) failed\n"); return 1; }
  p_vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)GetProcAddress(h, "vkGetInstanceProcAddr");
  if (!p_vkGetInstanceProcAddr) { fprintf(stderr, "vkGetInstanceProcAddr missing\n"); return 1; }
  PFN_vkCreateInstance p_create_instance = (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
  if (!p_create_instance) { fprintf(stderr, "vkCreateInstance missing\n"); return 1; }

  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "recavsr-vk-compute-probe";
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  VkInstance inst = VK_NULL_HANDLE;
  VkResult res = p_create_instance(&ici, nullptr, &inst);
  if (res != VK_SUCCESS) { fprintf(stderr, "vkCreateInstance failed: %s\n", vk_res(res)); return 1; }

  auto gip = [&](const char* name) { return p_vkGetInstanceProcAddr(inst, name); };
  PFN_vkEnumeratePhysicalDevices p_enum_pd = (PFN_vkEnumeratePhysicalDevices)gip("vkEnumeratePhysicalDevices");
  PFN_vkGetPhysicalDeviceProperties p_pd_props = (PFN_vkGetPhysicalDeviceProperties)gip("vkGetPhysicalDeviceProperties");
  PFN_vkGetPhysicalDeviceFeatures2 p_pd_feats2 = (PFN_vkGetPhysicalDeviceFeatures2)gip("vkGetPhysicalDeviceFeatures2");
  PFN_vkGetPhysicalDeviceQueueFamilyProperties p_pd_qf = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gip("vkGetPhysicalDeviceQueueFamilyProperties");
  PFN_vkEnumerateDeviceExtensionProperties p_enum_ext = (PFN_vkEnumerateDeviceExtensionProperties)gip("vkEnumerateDeviceExtensionProperties");
  PFN_vkCreateDevice p_create_device = (PFN_vkCreateDevice)gip("vkCreateDevice");

  uint32_t pd_count = 0;
  p_enum_pd(inst, &pd_count, nullptr);
  std::vector<VkPhysicalDevice> pds(pd_count);
  p_enum_pd(inst, &pd_count, pds.data());
  if (!pd_count) { fprintf(stderr, "no physical device\n"); return 1; }
  VkPhysicalDevice pd = pds[0];
  for (auto cand : pds) {
    VkPhysicalDeviceProperties p{};
    p_pd_props(cand, &p);
    if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { pd = cand; break; }
  }
  VkPhysicalDeviceProperties props{};
  p_pd_props(pd, &props);

  // Extensions present?
  uint32_t ext_n = 0;
  p_enum_ext(pd, nullptr, &ext_n, nullptr);
  std::vector<VkExtensionProperties> exts(ext_n);
  p_enum_ext(pd, nullptr, &ext_n, exts.data());
  auto has_ext = [&](const char* name) {
    for (auto& e : exts) if (strcmp(e.extensionName, name) == 0) return true;
    return false;
  };
  bool ext_coop = has_ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
  bool ext_bf16 = has_ext(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);

  // Query features
  VkPhysicalDeviceVulkan11Features q11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceVulkan12Features q12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR qcoop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  VkPhysicalDeviceShaderBfloat16FeaturesKHR qbf16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
  VkPhysicalDeviceFeatures2 qf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  q11.pNext = &q12; q12.pNext = ext_coop ? (void*)&qcoop : nullptr;
  if (ext_coop) qcoop.pNext = ext_bf16 ? (void*)&qbf16 : nullptr;
  qf.pNext = &q11;
  p_pd_feats2(pd, &qf);

  // Queue family
  uint32_t qf_n = 0;
  p_pd_qf(pd, &qf_n, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(qf_n);
  p_pd_qf(pd, &qf_n, qfs.data());
  int qf_idx = -1;
  for (uint32_t i = 0; i < qf_n; ++i) {
    if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT)) { qf_idx = (int)i; break; }
  }
  if (qf_idx < 0) { fprintf(stderr, "no compute queue\n"); return 1; }

  // Enable features and extensions
  VkPhysicalDeviceVulkan11Features en11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceVulkan12Features en12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR encoop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  VkPhysicalDeviceShaderBfloat16FeaturesKHR enbf16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
  en11.storageBuffer16BitAccess = q11.storageBuffer16BitAccess ? VK_TRUE : VK_FALSE;
  en11.uniformAndStorageBuffer16BitAccess = q11.uniformAndStorageBuffer16BitAccess ? VK_TRUE : VK_FALSE;
  en12.storageBuffer8BitAccess = q12.storageBuffer8BitAccess ? VK_TRUE : VK_FALSE;
  en12.uniformAndStorageBuffer8BitAccess = q12.uniformAndStorageBuffer8BitAccess ? VK_TRUE : VK_FALSE;
  en12.shaderFloat16 = q12.shaderFloat16 ? VK_TRUE : VK_FALSE;
  en12.shaderInt8 = q12.shaderInt8 ? VK_TRUE : VK_FALSE;
  encoop.cooperativeMatrix = qcoop.cooperativeMatrix ? VK_TRUE : VK_FALSE;
  enbf16.shaderBFloat16Type = qbf16.shaderBFloat16Type ? VK_TRUE : VK_FALSE;
  enbf16.shaderBFloat16DotProduct = qbf16.shaderBFloat16DotProduct ? VK_TRUE : VK_FALSE;
  enbf16.shaderBFloat16CooperativeMatrix = qbf16.shaderBFloat16CooperativeMatrix ? VK_TRUE : VK_FALSE;
  en11.pNext = &en12;
  en12.pNext = ext_coop ? (void*)&encoop : nullptr;
  if (ext_coop) encoop.pNext = ext_bf16 ? (void*)&enbf16 : nullptr;
  VkPhysicalDeviceFeatures2 enf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  enf.pNext = &en11;

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = (uint32_t)qf_idx;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  std::vector<const char*> enable_exts;
  if (ext_coop) enable_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
  if (ext_bf16) enable_exts.push_back(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext = &enf;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = (uint32_t)enable_exts.size();
  dci.ppEnabledExtensionNames = enable_exts.empty() ? nullptr : enable_exts.data();
  VkDevice dev = VK_NULL_HANDLE;
  res = p_create_device(pd, &dci, nullptr, &dev);
  if (res != VK_SUCCESS) { fprintf(stderr, "vkCreateDevice failed: %s\n", vk_res(res)); return 1; }

  PFN_vkGetDeviceProcAddr p_gdpa = (PFN_vkGetDeviceProcAddr)gip("vkGetDeviceProcAddr");
  auto gdp = [&](const char* name) { return p_gdpa(dev, name); };
  PFN_vkGetDeviceQueue p_get_queue = (PFN_vkGetDeviceQueue)gdp("vkGetDeviceQueue");
  PFN_vkCreateBuffer p_create_buffer = (PFN_vkCreateBuffer)gdp("vkCreateBuffer");
  PFN_vkDestroyBuffer p_destroy_buffer = (PFN_vkDestroyBuffer)gdp("vkDestroyBuffer");
  PFN_vkGetBufferMemoryRequirements p_buf_req = (PFN_vkGetBufferMemoryRequirements)gdp("vkGetBufferMemoryRequirements");
  PFN_vkAllocateMemory p_alloc_mem = (PFN_vkAllocateMemory)gdp("vkAllocateMemory");
  PFN_vkFreeMemory p_free_mem = (PFN_vkFreeMemory)gdp("vkFreeMemory");
  PFN_vkBindBufferMemory p_bind = (PFN_vkBindBufferMemory)gdp("vkBindBufferMemory");
  PFN_vkMapMemory p_map = (PFN_vkMapMemory)gdp("vkMapMemory");
  PFN_vkUnmapMemory p_unmap = (PFN_vkUnmapMemory)gdp("vkUnmapMemory");
  PFN_vkCreateCommandPool p_create_cp = (PFN_vkCreateCommandPool)gdp("vkCreateCommandPool");
  PFN_vkDestroyCommandPool p_destroy_cp = (PFN_vkDestroyCommandPool)gdp("vkDestroyCommandPool");
  PFN_vkAllocateCommandBuffers p_alloc_cb = (PFN_vkAllocateCommandBuffers)gdp("vkAllocateCommandBuffers");
  PFN_vkBeginCommandBuffer p_begin_cb = (PFN_vkBeginCommandBuffer)gdp("vkBeginCommandBuffer");
  PFN_vkEndCommandBuffer p_end_cb = (PFN_vkEndCommandBuffer)gdp("vkEndCommandBuffer");
  PFN_vkResetCommandBuffer p_reset_cb = (PFN_vkResetCommandBuffer)gdp("vkResetCommandBuffer");
  PFN_vkCmdWriteTimestamp p_write_ts = (PFN_vkCmdWriteTimestamp)gdp("vkCmdWriteTimestamp");
  PFN_vkCmdResetQueryPool p_reset_qp = (PFN_vkCmdResetQueryPool)gdp("vkCmdResetQueryPool");
  PFN_vkCreateQueryPool p_create_qp = (PFN_vkCreateQueryPool)gdp("vkCreateQueryPool");
  PFN_vkDestroyQueryPool p_destroy_qp = (PFN_vkDestroyQueryPool)gdp("vkDestroyQueryPool");
  PFN_vkGetQueryPoolResults p_qp_results = (PFN_vkGetQueryPoolResults)gdp("vkGetQueryPoolResults");
  PFN_vkQueueSubmit p_submit = (PFN_vkQueueSubmit)gdp("vkQueueSubmit");
  PFN_vkCreateFence p_create_fence = (PFN_vkCreateFence)gdp("vkCreateFence");
  PFN_vkDestroyFence p_destroy_fence = (PFN_vkDestroyFence)gdp("vkDestroyFence");
  PFN_vkWaitForFences p_wait_fence = (PFN_vkWaitForFences)gdp("vkWaitForFences");
  PFN_vkResetFences p_reset_fence = (PFN_vkResetFences)gdp("vkResetFences");
  PFN_vkDeviceWaitIdle p_dev_idle = (PFN_vkDeviceWaitIdle)gdp("vkDeviceWaitIdle");
  PFN_vkDestroyDevice p_destroy_dev = (PFN_vkDestroyDevice)gdp("vkDestroyDevice");
  PFN_vkCreateShaderModule p_create_sm = (PFN_vkCreateShaderModule)gdp("vkCreateShaderModule");
  PFN_vkDestroyShaderModule p_destroy_sm = (PFN_vkDestroyShaderModule)gdp("vkDestroyShaderModule");
  PFN_vkCreateDescriptorSetLayout p_create_dsl = (PFN_vkCreateDescriptorSetLayout)gdp("vkCreateDescriptorSetLayout");
  PFN_vkDestroyDescriptorSetLayout p_destroy_dsl = (PFN_vkDestroyDescriptorSetLayout)gdp("vkDestroyDescriptorSetLayout");
  PFN_vkCreatePipelineLayout p_create_pl = (PFN_vkCreatePipelineLayout)gdp("vkCreatePipelineLayout");
  PFN_vkDestroyPipelineLayout p_destroy_pl = (PFN_vkDestroyPipelineLayout)gdp("vkDestroyPipelineLayout");
  PFN_vkCreateComputePipelines p_create_pipe = (PFN_vkCreateComputePipelines)gdp("vkCreateComputePipelines");
  PFN_vkDestroyPipeline p_destroy_pipe = (PFN_vkDestroyPipeline)gdp("vkDestroyPipeline");
  PFN_vkCreateDescriptorPool p_create_dp = (PFN_vkCreateDescriptorPool)gdp("vkCreateDescriptorPool");
  PFN_vkDestroyDescriptorPool p_destroy_dp = (PFN_vkDestroyDescriptorPool)gdp("vkDestroyDescriptorPool");
  PFN_vkAllocateDescriptorSets p_alloc_ds = (PFN_vkAllocateDescriptorSets)gdp("vkAllocateDescriptorSets");
  PFN_vkUpdateDescriptorSets p_update_ds = (PFN_vkUpdateDescriptorSets)gdp("vkUpdateDescriptorSets");
  PFN_vkCmdBindPipeline p_bind_pipe = (PFN_vkCmdBindPipeline)gdp("vkCmdBindPipeline");
  PFN_vkCmdBindDescriptorSets p_bind_ds = (PFN_vkCmdBindDescriptorSets)gdp("vkCmdBindDescriptorSets");
  PFN_vkCmdPushConstants p_push_const = (PFN_vkCmdPushConstants)gdp("vkCmdPushConstants");
  PFN_vkCmdDispatch p_dispatch = (PFN_vkCmdDispatch)gdp("vkCmdDispatch");

  VkPhysicalDeviceMemoryProperties mp{};
  {
    PFN_vkGetPhysicalDeviceMemoryProperties p_gpmp = (PFN_vkGetPhysicalDeviceMemoryProperties)gip("vkGetPhysicalDeviceMemoryProperties");
    p_gpmp(pd, &mp);
  }
  auto find_mem = [&](uint32_t bits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags pref) -> int {
    int best = -1, best_score = -1;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
      if (!(bits & (1u << i))) continue;
      VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
      if ((f & req) != req) continue;
      int score = 0;
      VkMemoryPropertyFlags hit = f & pref;
      while (hit) { score += (hit & 1u) ? 1 : 0; hit >>= 1; }
      if (score > best_score) { best_score = score; best = (int)i; }
    }
    return best;
  };
  auto make_buffer = [&](VkDeviceSize size, VkBufferUsageFlags usage, Buffer* out) -> bool {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (p_create_buffer(dev, &bci, nullptr, &out->buf) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    p_buf_req(dev, out->buf, &req);
    int mt = find_mem(req.memoryTypeBits,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (mt < 0) return false;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = (uint32_t)mt;
    if (p_alloc_mem(dev, &mai, nullptr, &out->mem) != VK_SUCCESS) return false;
    if (p_bind(dev, out->buf, out->mem, 0) != VK_SUCCESS) return false;
    out->size = size;
    if (p_map(dev, out->mem, 0, VK_WHOLE_SIZE, 0, &out->mapped) != VK_SUCCESS) return false;
    memset(out->mapped, 0, (size_t)size);
    return true;
  };
  auto destroy_buffer = [&](Buffer& b) {
    if (b.mapped) { p_unmap(dev, b.mem); b.mapped = nullptr; }
    if (b.buf) { p_destroy_buffer(dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
    if (b.mem) { p_free_mem(dev, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
  };

  VkQueue queue = VK_NULL_HANDLE;
  p_get_queue(dev, (uint32_t)qf_idx, 0, &queue);
  VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpci.queueFamilyIndex = (uint32_t)qf_idx;
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  VkCommandPool cmd_pool = VK_NULL_HANDLE;
  p_create_cp(dev, &cpci, nullptr, &cmd_pool);
  VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cbai.commandPool = cmd_pool;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  p_alloc_cb(dev, &cbai, &cmd);
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence = VK_NULL_HANDLE;
  p_create_fence(dev, &fci, nullptr, &fence);
  VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qpci.queryCount = 2;
  VkQueryPool qpool = VK_NULL_HANDLE;
  p_create_qp(dev, &qpci, nullptr, &qpool);

  // Descriptor set layout: 3 storage buffers
  VkDescriptorSetLayoutBinding bindings[3]{};
  for (int i = 0; i < 3; ++i) {
    bindings[i].binding = (uint32_t)i;
    bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dslci.bindingCount = 3;
  dslci.pBindings = bindings;
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  p_create_dsl(dev, &dslci, nullptr, &dsl);
  VkPushConstantRange pcr{};
  pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  pcr.offset = 0;
  pcr.size = 4;
  VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  plci.setLayoutCount = 1;
  plci.pSetLayouts = &dsl;
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;
  VkPipelineLayout pl = VK_NULL_HANDLE;
  p_create_pl(dev, &plci, nullptr, &pl);

  VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
  VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpci.maxSets = 1;
  dpci.poolSizeCount = 1;
  dpci.pPoolSizes = &dps;
  VkDescriptorPool dpool = VK_NULL_HANDLE;
  p_create_dp(dev, &dpci, nullptr, &dpool);
  VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  dsai.descriptorPool = dpool;
  dsai.descriptorSetCount = 1;
  dsai.pSetLayouts = &dsl;
  VkDescriptorSet dset = VK_NULL_HANDLE;
  p_alloc_ds(dev, &dsai, &dset);

  auto load_file = [](const std::string& path, std::vector<uint8_t>* out) -> bool {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    out->resize((size_t)sz);
    size_t got = fread(out->data(), 1, (size_t)sz, f);
    fclose(f);
    return got == (size_t)sz;
  };

  auto create_pipeline = [&](const std::string& spv_path, VkPipeline* out_pipe, std::string* err) -> bool {
    std::vector<uint8_t> code;
    if (!load_file(spv_path, &code)) { *err = "cannot_read_spv"; return false; }
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = code.size();
    smci.pCode = (const uint32_t*)code.data();
    VkShaderModule sm = VK_NULL_HANDLE;
    VkResult r = p_create_sm(dev, &smci, nullptr, &sm);
    if (r != VK_SUCCESS) { *err = std::string("vkCreateShaderModule:") + vk_res(r); return false; }
    VkComputePipelineCreateInfo cpci2{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci2.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci2.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci2.stage.module = sm;
    cpci2.stage.pName = "main";
    cpci2.layout = pl;
    r = p_create_pipe(dev, VK_NULL_HANDLE, 1, &cpci2, nullptr, out_pipe);
    p_destroy_sm(dev, sm, nullptr);
    if (r != VK_SUCCESS) { *err = std::string("vkCreateComputePipelines:") + vk_res(r); return false; }
    return true;
  };

  auto update_descriptors = [&](VkBuffer a, VkBuffer b, VkBuffer c) {
    VkDescriptorBufferInfo dbi[3]{};
    dbi[0] = {a, 0, VK_WHOLE_SIZE};
    dbi[1] = {b, 0, VK_WHOLE_SIZE};
    dbi[2] = {c, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet writes[3]{};
    for (int i = 0; i < 3; ++i) {
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = dset;
      writes[i].dstBinding = (uint32_t)i;
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &dbi[i];
    }
    p_update_ds(dev, 3, writes, 0, nullptr);
  };

  auto run_dispatch = [&](VkPipeline pipe, uint32_t wg_count, uint32_t iters,
                          double* gpu_ms_out, double* wall_ms_out, VkResult* dispatch_res) -> bool {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    p_reset_cb(cmd, 0);
    p_begin_cb(cmd, &bi);
    p_reset_qp(cmd, qpool, 0, 2);
    p_write_ts(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
    p_bind_pipe(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    p_bind_ds(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, nullptr);
    p_push_const(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &iters);
    p_dispatch(cmd, wg_count, 1, 1);
    p_write_ts(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
    p_end_cb(cmd);
    p_reset_fence(dev, 1, &fence);
    double t0 = qpc_seconds();
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VkResult r = p_submit(queue, 1, &si, fence);
    if (r != VK_SUCCESS) { *dispatch_res = r; return false; }
    p_wait_fence(dev, 1, &fence, VK_TRUE, UINT64_MAX);
    double t1 = qpc_seconds();
    uint64_t ts[2] = {0, 0};
    p_qp_results(dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    *gpu_ms_out = (double)(ts[1] - ts[0]) * (double)props.limits.timestampPeriod / 1e6;
    *wall_ms_out = (t1 - t0) * 1e3;
    *dispatch_res = VK_SUCCESS;
    return true;
  };

  struct TestResult {
    std::string type;
    bool pipeline_ok = false;
    std::string error;
    bool verify_ok = false;
    double max_abs_err = 0;
    double sample_got = 0;
  };
  struct BenchResult {
    std::string type;
    uint32_t wgsize = 0;
    uint32_t wg_count = 0;
    uint32_t iters = 0;
    bool ok = false;
    std::string error;
    double gpu_ms = 0;
    double wall_ms = 0;
    double tflops = 0;
    double gbps_output_write = 0;
  };
  std::vector<TestResult> tests;
  std::vector<BenchResult> benches;
  const char* types[3] = {"f16", "bf16", "i8"};

  // Custom small integer matrix values (exact in all three formats)
  auto aval = [](int i, int j) -> int { return ((i * 7 + j * 3) % 5) - 2; };
  auto bval = [](int i, int j) -> int { return ((i * 2 + j * 5) % 5) - 2; };

  for (int ti = 0; ti < 3; ++ti) {
    const char* tname = types[ti];
    TestResult tr;
    tr.type = tname;
    std::string test_spv = std::string(shader_dir) + "/test_" + tname + ".spv";
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!create_pipeline(test_spv, &pipe, &tr.error)) {
      tests.push_back(tr);
      continue;
    }
    tr.pipeline_ok = true;
    int elemSize = (ti == 2) ? 1 : 2;
    int outElemSize = (ti == 2) ? 4 : 4;
    Buffer A, B, C;
    if (!make_buffer((VkDeviceSize)256 * elemSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &A) ||
        !make_buffer((VkDeviceSize)256 * elemSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &B) ||
        !make_buffer((VkDeviceSize)256 * outElemSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &C)) {
      tr.error = "buffer_alloc_failed";
      tests.push_back(tr);
      continue;
    }
    for (int i = 0; i < 256; ++i) {
      int a = aval(i / 16, i % 16);
      int b = bval(i / 16, i % 16);
      if (ti == 0) {
        ((uint16_t*)A.mapped)[i] = f32_to_f16_bits((float)a);
        ((uint16_t*)B.mapped)[i] = f32_to_f16_bits((float)b);
      } else if (ti == 1) {
        ((uint16_t*)A.mapped)[i] = f32_to_bf16_bits((float)a);
        ((uint16_t*)B.mapped)[i] = f32_to_bf16_bits((float)b);
      } else {
        ((int8_t*)A.mapped)[i] = (int8_t)a;
        ((int8_t*)B.mapped)[i] = (int8_t)b;
      }
    }
    update_descriptors(A.buf, B.buf, C.buf);
    double gm = 0, wm = 0;
    VkResult dr = VK_SUCCESS;
    bool ok = run_dispatch(pipe, 1, 0, &gm, &wm, &dr);
    if (!ok) { tr.error = std::string("dispatch:") + vk_res(dr); }
    else {
      p_dev_idle(dev);
      double max_err = 0;
      double got0 = 0;
      for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
          int expected = 0;
          for (int k = 0; k < 16; ++k) expected += aval(i, k) * bval(k, j);
          double got = (ti == 2) ? (double)((int32_t*)C.mapped)[i * 16 + j] : (double)((float*)C.mapped)[i * 16 + j];
          if (i == 0 && j == 0) got0 = got;
          double e = fabs(got - (double)expected);
          if (e > max_err) max_err = e;
        }
      }
      tr.max_abs_err = max_err;
      tr.sample_got = got0;
      tr.verify_ok = (max_err <= 1e-3);
    }
    tests.push_back(tr);
    p_destroy_pipe(dev, pipe, nullptr);
    destroy_buffer(A); destroy_buffer(B); destroy_buffer(C);
  }

  // Throughput benchmarks: WG_SIZE=256 compiled into bench_*.spv (4 subgroups per WG)
  const uint32_t WGSIZE = 256;
  const uint32_t SUBGROUPS_PER_WG = WGSIZE / 64;
  const uint32_t wg_counts[3] = {64, 256, 1024};
  for (int ti = 0; ti < 3; ++ti) {
    const char* tname = types[ti];
    std::string bench_spv = std::string(shader_dir) + "/bench_" + tname + ".spv";
    VkPipeline pipe = VK_NULL_HANDLE;
    std::string err;
    if (!create_pipeline(bench_spv, &pipe, &err)) {
      BenchResult br; br.type = tname; br.error = err; benches.push_back(br);
      continue;
    }
    int elemSize = (ti == 2) ? 1 : 2;
    for (uint32_t wgc : wg_counts) {
      BenchResult br;
      br.type = tname; br.wgsize = WGSIZE; br.wg_count = wgc; br.iters = bench_iters;
      Buffer A, B, C;
      VkDeviceSize inBytes = (VkDeviceSize)SUBGROUPS_PER_WG * 256 * elemSize;
      VkDeviceSize outElems = (VkDeviceSize)wgc * SUBGROUPS_PER_WG * 4u * 256u;
      VkDeviceSize outBytes = outElems * 4u;
      if (!make_buffer(inBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &A) ||
          !make_buffer(inBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &B) ||
          !make_buffer(outBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &C)) {
        br.error = "buffer_alloc_failed";
        benches.push_back(br);
        destroy_buffer(A); destroy_buffer(B); destroy_buffer(C);
        continue;
      }
      // Fill A/B with 1.0 (or 1) to keep execution defined.
      for (uint32_t i = 0; i < SUBGROUPS_PER_WG * 256; ++i) {
        if (ti == 0) { ((uint16_t*)A.mapped)[i] = f32_to_f16_bits(1.0f); ((uint16_t*)B.mapped)[i] = f32_to_f16_bits(1.0f); }
        else if (ti == 1) { ((uint16_t*)A.mapped)[i] = f32_to_bf16_bits(1.0f); ((uint16_t*)B.mapped)[i] = f32_to_bf16_bits(1.0f); }
        else { ((int8_t*)A.mapped)[i] = 1; ((int8_t*)B.mapped)[i] = 1; }
      }
      update_descriptors(A.buf, B.buf, C.buf);
      std::vector<double> gpu_times, wall_times;
      bool all_ok = true;
      VkResult last_r = VK_SUCCESS;
      const int reps = 5;
      for (int r = 0; r < reps; ++r) {
        double gm = 0, wm = 0;
        VkResult dr = VK_SUCCESS;
        if (!run_dispatch(pipe, wgc, bench_iters, &gm, &wm, &dr)) { all_ok = false; last_r = dr; break; }
        if (r > 0) { gpu_times.push_back(gm); wall_times.push_back(wm); }
      }
      if (!all_ok) {
        br.error = std::string("dispatch:") + vk_res(last_r);
      } else {
        std::sort(gpu_times.begin(), gpu_times.end());
        std::sort(wall_times.begin(), wall_times.end());
        br.ok = true;
        br.gpu_ms = gpu_times[gpu_times.size() / 2];
        br.wall_ms = wall_times[wall_times.size() / 2];
        double subgroups_total = (double)wgc * SUBGROUPS_PER_WG;
        double ops = (double)bench_iters * 4.0 * 8192.0 * subgroups_total; // 4 MMAs/iter * 2*16*16*16
        br.tflops = ops / (br.gpu_ms / 1e3) / 1e12;
        br.gbps_output_write = 0.0;
      }
      benches.push_back(br);
      destroy_buffer(A); destroy_buffer(B); destroy_buffer(C);
    }
    p_destroy_pipe(dev, pipe, nullptr);
  }

  // JSON output
  printf("{\n");
  printf("  \"device\": \"%s\",\n", props.deviceName);
  printf("  \"api_version\": \"%u.%u.%u\",\n", VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion));
  printf("  \"extensions_enabled\": {\"VK_KHR_cooperative_matrix\": %s, \"VK_KHR_shader_bfloat16\": %s},\n", ext_coop ? "true" : "false", ext_bf16 ? "true" : "false");
  printf("  \"features_enabled\": {\"cooperativeMatrix\": %s, \"shaderBFloat16Type\": %s, \"shaderBFloat16CooperativeMatrix\": %s, \"shaderFloat16\": %s, \"shaderInt8\": %s, \"storageBuffer16BitAccess\": %s, \"storageBuffer8BitAccess\": %s},\n",
    encoop.cooperativeMatrix ? "true" : "false", enbf16.shaderBFloat16Type ? "true" : "false", enbf16.shaderBFloat16CooperativeMatrix ? "true" : "false",
    en12.shaderFloat16 ? "true" : "false", en12.shaderInt8 ? "true" : "false", en11.storageBuffer16BitAccess ? "true" : "false", en12.storageBuffer8BitAccess ? "true" : "false");
  printf("  \"correctness_tests\": [\n");
  for (size_t i = 0; i < tests.size(); ++i) {
    auto& t = tests[i];
    printf("    {\"type\": \"%s\", \"pipeline_ok\": %s, \"error\": \"%s\", \"verify_ok\": %s, \"max_abs_err\": %.6g, \"sample_got_0_0\": %.6g}%s\n",
      t.type.c_str(), t.pipeline_ok ? "true" : "false", t.error.c_str(), t.verify_ok ? "true" : "false", t.max_abs_err, t.sample_got,
      i + 1 < tests.size() ? "," : "");
  }
  printf("  ],\n");
  printf("  \"throughput_benchmarks\": [\n");
  for (size_t i = 0; i < benches.size(); ++i) {
    auto& b = benches[i];
    printf("    {\"type\": \"%s\", \"wgsize\": %u, \"wg_count\": %u, \"iters\": %u, \"ok\": %s, \"error\": \"%s\", \"gpu_ms\": %.4f, \"wall_ms\": %.4f, \"tflops\": %.3f}%s\n",
      b.type.c_str(), b.wgsize, b.wg_count, b.iters, b.ok ? "true" : "false", b.error.c_str(), b.gpu_ms, b.wall_ms, b.tflops,
      i + 1 < benches.size() ? "," : "");
  }
  printf("  ]\n}\n");

  p_dev_idle(dev);
  p_destroy_dp(dev, dpool, nullptr);
  p_destroy_pl(dev, pl, nullptr);
  p_destroy_dsl(dev, dsl, nullptr);
  p_destroy_qp(dev, qpool, nullptr);
  p_destroy_fence(dev, fence, nullptr);
  p_destroy_cp(dev, cmd_pool, nullptr);
  p_destroy_dev(dev, nullptr);
  {
    PFN_vkDestroyInstance p_di = (PFN_vkDestroyInstance)gip("vkDestroyInstance");
    if (p_di) p_di(inst, nullptr);
  }
  return 0;
}
