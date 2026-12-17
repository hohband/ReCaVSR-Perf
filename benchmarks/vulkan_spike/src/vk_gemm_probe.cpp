// Realistic cooperative-matrix GEMM microprobe for ReCaVSR DiT/decoder shapes.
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
  return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static float f16_bits_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x3ffu;
  uint32_t x;
  if (exp == 0) {
    if (mant == 0) x = sign;
    else {
      exp = 127 - 14;
      while (!(mant & 0x400u)) { mant <<= 1; --exp; }
      mant &= 0x3ffu;
      x = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    x = sign | 0x7f800000u | (mant << 13);
  } else {
    x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f;
  memcpy(&f, &x, 4);
  return f;
}

struct Buffer {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  void* mapped = nullptr;
  bool device_local = false;
};

struct Shape {
  const char* name;
  uint32_t M, N, K;
};

int main(int argc, char** argv) {
  const char* spv_path = (argc > 1) ? argv[1] : "gemm_f16.spv";
  int reps = (argc > 2) ? atoi(argv[2]) : 5;
  if (reps < 2) reps = 2;
  bool direct_kn = (argc > 3 && strcmp(argv[3], "kn") == 0);

  HMODULE h = LoadLibraryA("vulkan-1.dll");
  if (!h) { fprintf(stderr, "LoadLibrary(vulkan-1.dll) failed\n"); return 1; }
  p_vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)GetProcAddress(h, "vkGetInstanceProcAddr");
  PFN_vkCreateInstance p_create_instance = (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "recavsr-vk-gemm-probe";
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  VkInstance inst = VK_NULL_HANDLE;
  if (p_create_instance(&ici, nullptr, &inst) != VK_SUCCESS) { fprintf(stderr, "vkCreateInstance failed\n"); return 1; }
  auto gip = [&](const char* name) { return p_vkGetInstanceProcAddr(inst, name); };

  PFN_vkEnumeratePhysicalDevices p_enum_pd = (PFN_vkEnumeratePhysicalDevices)gip("vkEnumeratePhysicalDevices");
  PFN_vkGetPhysicalDeviceProperties p_pd_props = (PFN_vkGetPhysicalDeviceProperties)gip("vkGetPhysicalDeviceProperties");
  PFN_vkGetPhysicalDeviceFeatures2 p_pd_feats2 = (PFN_vkGetPhysicalDeviceFeatures2)gip("vkGetPhysicalDeviceFeatures2");
  PFN_vkGetPhysicalDeviceQueueFamilyProperties p_pd_qf = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gip("vkGetPhysicalDeviceQueueFamilyProperties");
  PFN_vkEnumerateDeviceExtensionProperties p_enum_ext = (PFN_vkEnumerateDeviceExtensionProperties)gip("vkEnumerateDeviceExtensionProperties");
  PFN_vkCreateDevice p_create_device = (PFN_vkCreateDevice)gip("vkCreateDevice");
  PFN_vkGetPhysicalDeviceMemoryProperties p_gpmp = (PFN_vkGetPhysicalDeviceMemoryProperties)gip("vkGetPhysicalDeviceMemoryProperties");

  uint32_t pd_count = 0;
  p_enum_pd(inst, &pd_count, nullptr);
  std::vector<VkPhysicalDevice> pds(pd_count);
  p_enum_pd(inst, &pd_count, pds.data());
  VkPhysicalDevice pd = pds[0];
  for (auto cand : pds) {
    VkPhysicalDeviceProperties p{};
    p_pd_props(cand, &p);
    if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { pd = cand; break; }
  }
  VkPhysicalDeviceProperties props{};
  p_pd_props(pd, &props);

  uint32_t ext_n = 0;
  p_enum_ext(pd, nullptr, &ext_n, nullptr);
  std::vector<VkExtensionProperties> exts(ext_n);
  p_enum_ext(pd, nullptr, &ext_n, exts.data());
  bool ext_coop = false;
  for (auto& e : exts) if (strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) ext_coop = true;

  VkPhysicalDeviceVulkan11Features q11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceVulkan12Features q12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR qcoop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  q11.pNext = &q12; q12.pNext = ext_coop ? (void*)&qcoop : nullptr;
  VkPhysicalDeviceFeatures2 qf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  qf.pNext = &q11;
  p_pd_feats2(pd, &qf);

  uint32_t qf_n = 0;
  p_pd_qf(pd, &qf_n, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(qf_n);
  p_pd_qf(pd, &qf_n, qfs.data());
  int qf_idx = -1;
  for (uint32_t i = 0; i < qf_n; ++i) if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT)) { qf_idx = (int)i; break; }
  if (qf_idx < 0) { fprintf(stderr, "no queue\n"); return 1; }

  VkPhysicalDeviceVulkan11Features en11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceVulkan12Features en12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR encoop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  en11.storageBuffer16BitAccess = q11.storageBuffer16BitAccess ? VK_TRUE : VK_FALSE;
  en11.uniformAndStorageBuffer16BitAccess = q11.uniformAndStorageBuffer16BitAccess ? VK_TRUE : VK_FALSE;
  en12.storageBuffer8BitAccess = q12.storageBuffer8BitAccess ? VK_TRUE : VK_FALSE;
  en12.uniformAndStorageBuffer8BitAccess = q12.uniformAndStorageBuffer8BitAccess ? VK_TRUE : VK_FALSE;
  en12.shaderFloat16 = q12.shaderFloat16 ? VK_TRUE : VK_FALSE;
  en12.shaderInt8 = q12.shaderInt8 ? VK_TRUE : VK_FALSE;
  encoop.cooperativeMatrix = qcoop.cooperativeMatrix ? VK_TRUE : VK_FALSE;
  en11.pNext = &en12; en12.pNext = ext_coop ? (void*)&encoop : nullptr;
  VkPhysicalDeviceFeatures2 enf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  enf.pNext = &en11;

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = (uint32_t)qf_idx;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  const char* enable_ext[1] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext = &enf;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = ext_coop ? 1 : 0;
  dci.ppEnabledExtensionNames = ext_coop ? enable_ext : nullptr;
  VkDevice dev = VK_NULL_HANDLE;
  if (p_create_device(pd, &dci, nullptr, &dev) != VK_SUCCESS) { fprintf(stderr, "vkCreateDevice failed\n"); return 1; }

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
  PFN_vkCmdCopyBuffer p_copy_buffer = (PFN_vkCmdCopyBuffer)gdp("vkCmdCopyBuffer");
  PFN_vkCmdPipelineBarrier p_barrier = (PFN_vkCmdPipelineBarrier)gdp("vkCmdPipelineBarrier");
  PFN_vkCmdWriteTimestamp p_write_ts = (PFN_vkCmdWriteTimestamp)gdp("vkCmdWriteTimestamp");
  PFN_vkCmdResetQueryPool p_reset_qp = (PFN_vkCmdResetQueryPool)gdp("vkCmdResetQueryPool");
  PFN_vkCreateQueryPool p_create_qp = (PFN_vkCreateQueryPool)gdp("vkCreateQueryPool");
  PFN_vkDestroyQueryPool p_destroy_qp = (PFN_vkDestroyQueryPool)gdp("vkDestroyQueryPool");
  PFN_vkGetQueryPoolResults p_qp_results = (PFN_vkGetQueryPoolResults)gdp("vkGetQueryPoolResults");
  PFN_vkQueueSubmit p_submit = (PFN_vkQueueSubmit)gdp("vkQueueSubmit");
  PFN_vkQueueWaitIdle p_queue_wait = (PFN_vkQueueWaitIdle)gdp("vkQueueWaitIdle");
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
  p_gpmp(pd, &mp);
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
  auto make_buffer = [&](VkDeviceSize size, VkBufferUsageFlags usage, bool device_local, Buffer* out) -> bool {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (p_create_buffer(dev, &bci, nullptr, &out->buf) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    p_buf_req(dev, out->buf, &req);
    int mt;
    if (device_local) mt = find_mem(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    else mt = find_mem(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (mt < 0) return false;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = (uint32_t)mt;
    if (p_alloc_mem(dev, &mai, nullptr, &out->mem) != VK_SUCCESS) return false;
    if (p_bind(dev, out->buf, out->mem, 0) != VK_SUCCESS) return false;
    out->size = size;
    out->device_local = device_local;
    if (!device_local) {
      if (p_map(dev, out->mem, 0, VK_WHOLE_SIZE, 0, &out->mapped) != VK_SUCCESS) return false;
      memset(out->mapped, 0, (size_t)size);
    }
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

  // descriptor layout / pipeline layout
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
  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 12};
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

  auto update_desc = [&](VkBuffer a, VkBuffer b, VkBuffer c) {
    VkDescriptorBufferInfo dbi[3] = {{a, 0, VK_WHOLE_SIZE}, {b, 0, VK_WHOLE_SIZE}, {c, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet w[3]{};
    for (int i = 0; i < 3; ++i) {
      w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      w[i].dstSet = dset;
      w[i].dstBinding = (uint32_t)i;
      w[i].descriptorCount = 1;
      w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      w[i].pBufferInfo = &dbi[i];
    }
    p_update_ds(dev, 3, w, 0, nullptr);
  };

  // Load shader + create pipeline
  std::vector<uint8_t> spv;
  {
    FILE* f = fopen(spv_path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", spv_path); return 1; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    spv.resize((size_t)sz);
    size_t got = fread(spv.data(), 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) { fprintf(stderr, "read failed\n"); return 1; }
  }
  VkShaderModule sm = VK_NULL_HANDLE;
  VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  smci.codeSize = spv.size();
  smci.pCode = (const uint32_t*)spv.data();
  VkResult r = p_create_sm(dev, &smci, nullptr, &sm);
  if (r != VK_SUCCESS) { fprintf(stderr, "vkCreateShaderModule failed: %s\n", vk_res(r)); return 1; }
  VkComputePipelineCreateInfo cpci2{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpci2.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpci2.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpci2.stage.module = sm;
  cpci2.stage.pName = "main";
  cpci2.layout = pl;
  VkPipeline pipe = VK_NULL_HANDLE;
  r = p_create_pipe(dev, VK_NULL_HANDLE, 1, &cpci2, nullptr, &pipe);
  p_destroy_sm(dev, sm, nullptr);
  if (r != VK_SUCCESS) { fprintf(stderr, "vkCreateComputePipelines failed: %s\n", vk_res(r)); return 1; }

  auto submit_and_wait = [&]() -> bool {
    p_reset_fence(dev, 1, &fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    if (p_submit(queue, 1, &si, fence) != VK_SUCCESS) return false;
    p_wait_fence(dev, 1, &fence, VK_TRUE, UINT64_MAX);
    return true;
  };

  auto upload = [&](Buffer& dst, const void* data, VkDeviceSize bytes) -> bool {
    Buffer st;
    if (!make_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false, &st)) return false;
    memcpy(st.mapped, data, (size_t)bytes);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    p_reset_cb(cmd, 0);
    p_begin_cb(cmd, &bi);
    VkBufferCopy c{0, 0, bytes};
    p_copy_buffer(cmd, st.buf, dst.buf, 1, &c);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    p_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    p_end_cb(cmd);
    bool ok = submit_and_wait();
    destroy_buffer(st);
    return ok;
  };
  auto readback = [&](Buffer& src, void* data, VkDeviceSize bytes) -> bool {
    Buffer st;
    if (!make_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, &st)) return false;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    p_reset_cb(cmd, 0);
    p_begin_cb(cmd, &bi);
    VkBufferCopy c{0, 0, bytes};
    p_copy_buffer(cmd, src.buf, st.buf, 1, &c);
    p_end_cb(cmd);
    bool ok = submit_and_wait();
    if (ok) p_dev_idle(dev);
    memcpy(data, st.mapped, (size_t)bytes);
    destroy_buffer(st);
    return ok;
  };

  auto dispatch_gemm = [&](uint32_t M, uint32_t N, uint32_t K, double* gpu_ms, double* wall_ms, bool* ok) {
    uint32_t gridM = (M + 63) / 64, gridN = (N + 63) / 64;
    uint32_t G = 8;
    uint32_t groupsM = (gridM + G - 1) / G;
    uint32_t groupsN = (gridN + G - 1) / G;
    uint32_t wg_count = groupsM * groupsN * G * G;
    struct { uint32_t M, N, K; } pc{M, N, K};
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    p_reset_cb(cmd, 0);
    p_begin_cb(cmd, &bi);
    p_reset_qp(cmd, qpool, 0, 2);
    p_write_ts(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
    p_bind_pipe(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    p_bind_ds(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, nullptr);
    p_push_const(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    p_dispatch(cmd, wg_count, 1, 1);
    p_write_ts(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
    p_end_cb(cmd);
    p_reset_fence(dev, 1, &fence);
    double t0 = qpc_seconds();
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VkResult rr = p_submit(queue, 1, &si, fence);
    if (rr != VK_SUCCESS) { *ok = false; return; }
    p_wait_fence(dev, 1, &fence, VK_TRUE, UINT64_MAX);
    double t1 = qpc_seconds();
    uint64_t ts[2] = {0, 0};
    p_qp_results(dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    *gpu_ms = (double)(ts[1] - ts[0]) * (double)props.limits.timestampPeriod / 1e6;
    *wall_ms = (t1 - t0) * 1e3;
    *ok = true;
  };

  // Correctness check on 64x64x64
  double verify_max_err = -1;
  {
    const uint32_t M = 64, N = 64, K = 64;
    std::vector<uint16_t> A(M * K), B(N * K);
    for (uint32_t i = 0; i < M * K; ++i) {
      int v = (int)((i * 7u + 3u) % 9u) - 4;
      A[i] = f32_to_f16_bits((float)v / 4.0f);
    }
    for (uint32_t i = 0; i < N * K; ++i) {
      int v = (int)((i * 5u + 1u) % 9u) - 4;
      B[i] = f32_to_f16_bits((float)v / 4.0f);
    }
    uint32_t Mpad = (M + 63) & ~63u;
    uint32_t Npad = (N + 63) & ~63u;
    std::vector<uint16_t> Apack, Bpack;
    if (direct_kn) {
      Apack.assign((size_t)Mpad * K, 0);
      memcpy(Apack.data(), A.data(), (size_t)M * K * 2);
      Bpack.assign((size_t)K * Npad, 0);
      for (uint32_t n = 0; n < N; ++n)
        for (uint32_t k = 0; k < K; ++k)
          Bpack[(size_t)k * Npad + n] = B[(size_t)n * K + k];
    } else {
      Apack = A;
      Bpack = B;
    }
    Buffer dA, dB, dC;
    make_buffer((VkDeviceSize)Mpad * K * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &dA);
    make_buffer((VkDeviceSize)K * Npad * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &dB);
    make_buffer((VkDeviceSize)Mpad * Npad * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, &dC);
    upload(dA, Apack.data(), (VkDeviceSize)Apack.size() * 2);
    upload(dB, Bpack.data(), (VkDeviceSize)Bpack.size() * 2);
    update_desc(dA.buf, dB.buf, dC.buf);
    double gm = 0, wm = 0; bool ok = false;
    dispatch_gemm(M, N, K, &gm, &wm, &ok);
    if (ok) {
      std::vector<float> C((size_t)Mpad * Npad);
      readback(dC, C.data(), (VkDeviceSize)Mpad * Npad * 4);
      double max_err = 0;
      for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
          double ref = 0;
          for (uint32_t k = 0; k < K; ++k) ref += (double)f16_bits_to_f32(A[i * K + k]) * (double)f16_bits_to_f32(B[j * K + k]);
          double got = C[(size_t)i * Npad + j];
          double e = fabs(got - ref);
          if (e > max_err) max_err = e;
        }
      }
      verify_max_err = max_err;
    }
    destroy_buffer(dA); destroy_buffer(dB); destroy_buffer(dC);
  }

  std::vector<Shape> shapes = {
    {"square_4096", 4096, 4096, 4096},
    {"dit_prefix_ffn_up", 7200, 14336, 3072},
    {"dit_body_ffn_up", 2400, 14336, 3072},
    {"dit_prefix_attn_qkv_fused", 7200, 9216, 3072},
    {"dit_body_attn_out", 2400, 3072, 3072},
    {"decoder_style_4800x2048x512", 4800, 2048, 512},
  };
  printf("{\n");
  printf("  \"device\": \"%s\",\n", props.deviceName);
  printf("  \"shader_layout\": \"%s\",\n", direct_kn ? "B_T[K,Npad] direct-global" : "B[N,K] shared-memory");
  printf("  \"verify_64x64x64_max_abs_err\": %.6g,\n", verify_max_err);
  printf("  \"shapes\": [\n");
  for (size_t si = 0; si < shapes.size(); ++si) {
    auto& s = shapes[si];
    uint32_t Npad = (s.N + 63) & ~63u;
    uint32_t Mpad = (s.M + 63) & ~63u;
    std::vector<uint16_t> Apack((size_t)Mpad * s.K, 0), Bpack;
    std::vector<uint16_t> A((size_t)s.M * s.K), B((size_t)s.N * s.K);
    // deterministic small values; fill cost not timed
    for (size_t i = 0; i < A.size(); ++i) A[i] = f32_to_f16_bits((float)((int)((i * 13u + 7u) % 17u) - 8) / 16.0f);
    for (size_t i = 0; i < B.size(); ++i) B[i] = f32_to_f16_bits((float)((int)((i * 11u + 5u) % 17u) - 8) / 16.0f);
    memcpy(Apack.data(), A.data(), A.size() * 2);
    if (direct_kn) {
      Bpack.assign((size_t)s.K * Npad, 0);
      for (uint32_t n = 0; n < s.N; ++n)
        for (uint32_t k = 0; k < s.K; ++k)
          Bpack[(size_t)k * Npad + n] = B[(size_t)n * s.K + k];
    } else {
      Bpack = B;
    }
    Buffer dA, dB, dC;
    bool alloc_ok =
        make_buffer((VkDeviceSize)Apack.size() * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &dA) &&
        make_buffer((VkDeviceSize)(direct_kn ? (size_t)s.K * Npad : Bpack.size()) * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &dB) &&
        make_buffer((VkDeviceSize)Mpad * Npad * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, &dC);
    bool ok = alloc_ok;
    std::vector<double> gpu_times, wall_times;
    if (ok) {
      ok = upload(dA, Apack.data(), (VkDeviceSize)Apack.size() * 2) && upload(dB, Bpack.data(), (VkDeviceSize)Bpack.size() * 2);
      update_desc(dA.buf, dB.buf, dC.buf);
    }
    if (ok) {
      for (int rep = 0; rep < reps; ++rep) {
        double gm = 0, wm = 0; bool d_ok = false;
        dispatch_gemm(s.M, s.N, s.K, &gm, &wm, &d_ok);
        if (!d_ok) { ok = false; break; }
        if (rep > 0) { gpu_times.push_back(gm); wall_times.push_back(wm); }
      }
    }
    std::sort(gpu_times.begin(), gpu_times.end());
    std::sort(wall_times.begin(), wall_times.end());
    double gpu_ms = gpu_times.empty() ? 0 : gpu_times[gpu_times.size() / 2];
    double wall_ms = wall_times.empty() ? 0 : wall_times[wall_times.size() / 2];
    double flops = 2.0 * (double)s.M * (double)s.N * (double)s.K;
    double tflops = gpu_ms > 0 ? flops / (gpu_ms / 1e3) / 1e12 : 0;
    printf("    {\"name\": \"%s\", \"M\": %u, \"N\": %u, \"K\": %u, \"reps\": %d, \"ok\": %s, \"gpu_ms\": %.4f, \"wall_ms\": %.4f, \"flops\": %.6g, \"effective_tflops\": %.3f}%s\n",
      s.name, s.M, s.N, s.K, reps, ok ? "true" : "false", gpu_ms, wall_ms, flops, tflops, si + 1 < shapes.size() ? "," : "");
    destroy_buffer(dA); destroy_buffer(dB); destroy_buffer(dC);
  }
  printf("  ]\n}\n");

  p_dev_idle(dev);
  p_destroy_pipe(dev, pipe, nullptr);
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
