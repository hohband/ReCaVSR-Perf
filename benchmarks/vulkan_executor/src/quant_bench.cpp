// Standalone benchmark/verification harness for gemm_bf16_96x128.spv on target.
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

static PFN_vkGetInstanceProcAddr p_gipa = nullptr;
static const char* vkr(VkResult r) {
  switch (r) {
    case VK_SUCCESS: return "SUCCESS";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_DEVICE_LOST: return "DEVICE_LOST";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "FEATURE_NOT_PRESENT";
    default: return "OTHER";
  }
}
static double now_s() {
  static LARGE_INTEGER f = {};
  if (!f.QuadPart) QueryPerformanceFrequency(&f);
  LARGE_INTEGER c; QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)f.QuadPart;
}
static uint16_t f2bf(float v) {
  uint32_t x; memcpy(&x, &v, 4);
  uint32_t lsb = (x >> 16) & 1u;
  x += 0x7fffu + lsb;
  return (uint16_t)(x >> 16);
}
static float bf2f(uint16_t h) {
  uint32_t x = (uint32_t)h << 16;
  float f; memcpy(&f, &x, 4); return f;
}

struct Buf { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; VkDeviceSize size = 0; void* mapped = nullptr; };

const bool bcol = getenv("GEMM_BCOL") != nullptr;
static uint32_t tileM = 96u, tileN = 128u;
int main(int argc, char** argv) {
  if (const char* e = getenv("GEMM_TILE")) { int tv = atoi(e); if (tv == 128) { tileM = 128u; tileN = 128u; } else if (tv == 192) { tileM = 192u; tileN = 128u; } else if (tv == 64) { tileM = 64u; tileN = 64u; } else if (tv == 256) { tileM = 256u; tileN = 128u; } }
  if (const char* e = getenv("GEMM_TILEN")) { int tv = atoi(e); if (tv > 0) tileN = (uint32_t)tv; }
  const char* spv_path = argc > 1 ? argv[1] : "gemm_bf16_96x128.spv";
  int reps = argc > 2 ? atoi(argv[2]) : 5;
  const int padA = getenv("GEMM_PADA") ? atoi(getenv("GEMM_PADA")) : 0;
  const int padB = getenv("GEMM_PADB") ? atoi(getenv("GEMM_PADB")) : 0;
  if (reps < 2) reps = 2;
  HMODULE hmod = LoadLibraryA("vulkan-1.dll");
  if (!hmod) { fprintf(stderr, "no vulkan-1.dll\n"); return 1; }
  p_gipa = (PFN_vkGetInstanceProcAddr)GetProcAddress(hmod, "vkGetInstanceProcAddr");
  auto ci = (PFN_vkCreateInstance)p_gipa(VK_NULL_HANDLE, "vkCreateInstance");
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  VkInstance inst = VK_NULL_HANDLE;
  if (ci(&ici, nullptr, &inst) != VK_SUCCESS) { fprintf(stderr, "instance failed\n"); return 1; }
  auto gip = [&](const char* n) { return p_gipa(inst, n); };
  auto epd = (PFN_vkEnumeratePhysicalDevices)gip("vkEnumeratePhysicalDevices");
  auto gpp = (PFN_vkGetPhysicalDeviceProperties)gip("vkGetPhysicalDeviceProperties");
  auto gpf2 = (PFN_vkGetPhysicalDeviceFeatures2)gip("vkGetPhysicalDeviceFeatures2");
  auto gqf = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gip("vkGetPhysicalDeviceQueueFamilyProperties");
  auto eep = (PFN_vkEnumerateDeviceExtensionProperties)gip("vkEnumerateDeviceExtensionProperties");
  auto cd = (PFN_vkCreateDevice)gip("vkCreateDevice");
  auto gpmp = (PFN_vkGetPhysicalDeviceMemoryProperties)gip("vkGetPhysicalDeviceMemoryProperties");
  uint32_t npd = 0; epd(inst, &npd, nullptr);
  std::vector<VkPhysicalDevice> pds(npd); epd(inst, &npd, pds.data());
  VkPhysicalDevice pd = pds[0];
  for (auto c : pds) { VkPhysicalDeviceProperties p{}; gpp(c, &p); if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { pd = c; break; } }
  VkPhysicalDeviceProperties props{}; gpp(pd, &props);
  uint32_t ne = 0; eep(pd, nullptr, &ne, nullptr);
  std::vector<VkExtensionProperties> exts(ne); eep(pd, nullptr, &ne, exts.data());
  bool have_coop = false, have_bf16 = false;
  for (auto& e : exts) {
    if (!strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) have_coop = true;
    if (!strcmp(e.extensionName, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME)) have_bf16 = true;
  }
  VkPhysicalDeviceVulkan11Features q11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceVulkan12Features q12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR qc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  VkPhysicalDeviceShaderBfloat16FeaturesKHR qb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
  q11.pNext = &q12; q12.pNext = have_coop ? (void*)&qc : nullptr;
  if (have_coop) qc.pNext = have_bf16 ? (void*)&qb : nullptr;
  VkPhysicalDeviceFeatures2 qfv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; qfv.pNext = &q11;
  gpf2(pd, &qfv);
  uint32_t nqf = 0; gqf(pd, &nqf, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(nqf); gqf(pd, &nqf, qfs.data());
  int qfi = 0;
  for (uint32_t i = 0; i < nqf; ++i) if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT)) { qfi = (int)i; break; }
  VkPhysicalDeviceVulkan11Features e11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceVulkan12Features e12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR ec{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  VkPhysicalDeviceShaderBfloat16FeaturesKHR eb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
  e11.storageBuffer16BitAccess = q11.storageBuffer16BitAccess;
  e11.uniformAndStorageBuffer16BitAccess = q11.uniformAndStorageBuffer16BitAccess;
  e12.shaderFloat16 = q12.shaderFloat16; e12.shaderInt8 = q12.shaderInt8;
  e12.storageBuffer8BitAccess = q12.storageBuffer8BitAccess;
  e12.uniformAndStorageBuffer8BitAccess = q12.uniformAndStorageBuffer8BitAccess;
  ec.cooperativeMatrix = qc.cooperativeMatrix;
  eb.shaderBFloat16Type = qb.shaderBFloat16Type;
  eb.shaderBFloat16DotProduct = qb.shaderBFloat16DotProduct;
  eb.shaderBFloat16CooperativeMatrix = qb.shaderBFloat16CooperativeMatrix;
  e11.pNext = &e12; e12.pNext = have_coop ? (void*)&ec : nullptr;
  if (have_coop) ec.pNext = have_bf16 ? (void*)&eb : nullptr;
  VkPhysicalDeviceFeatures2 ef{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; ef.pNext = &e11;
  float prio = 1.f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = (uint32_t)qfi; qci.queueCount = 1; qci.pQueuePriorities = &prio;
  const char* exts_en[2] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME};
  uint32_t nexts = (have_coop ? 1u : 0u) + (have_bf16 ? 1u : 0u);
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext = &ef; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = nexts; dci.ppEnabledExtensionNames = exts_en;
  VkDevice dev = VK_NULL_HANDLE;
  VkResult r = cd(pd, &dci, nullptr, &dev);
  if (r != VK_SUCCESS) { fprintf(stderr, "device failed %s\n", vkr(r)); return 1; }
  auto gdpa = (PFN_vkGetDeviceProcAddr)gip("vkGetDeviceProcAddr");
  auto gdp = [&](const char* n) { return gdpa(dev, n); };
  auto getq = (PFN_vkGetDeviceQueue)gdp("vkGetDeviceQueue");
  auto crbuf = (PFN_vkCreateBuffer)gdp("vkCreateBuffer");
  auto dsbuf = (PFN_vkDestroyBuffer)gdp("vkDestroyBuffer");
  auto breq = (PFN_vkGetBufferMemoryRequirements)gdp("vkGetBufferMemoryRequirements");
  auto amem = (PFN_vkAllocateMemory)gdp("vkAllocateMemory");
  auto fmem = (PFN_vkFreeMemory)gdp("vkFreeMemory");
  auto bind = (PFN_vkBindBufferMemory)gdp("vkBindBufferMemory");
  auto mmap = (PFN_vkMapMemory)gdp("vkMapMemory");
  auto unmap = (PFN_vkUnmapMemory)gdp("vkUnmapMemory");
  auto ccp = (PFN_vkCreateCommandPool)gdp("vkCreateCommandPool");
  auto acb = (PFN_vkAllocateCommandBuffers)gdp("vkAllocateCommandBuffers");
  auto bcb = (PFN_vkBeginCommandBuffer)gdp("vkBeginCommandBuffer");
  auto ecb = (PFN_vkEndCommandBuffer)gdp("vkEndCommandBuffer");
  auto rcb = (PFN_vkResetCommandBuffer)gdp("vkResetCommandBuffer");
  auto cpy = (PFN_vkCmdCopyBuffer)gdp("vkCmdCopyBuffer");
  auto bar = (PFN_vkCmdPipelineBarrier)gdp("vkCmdPipelineBarrier");
  auto wts = (PFN_vkCmdWriteTimestamp)gdp("vkCmdWriteTimestamp");
  auto rqp = (PFN_vkCmdResetQueryPool)gdp("vkCmdResetQueryPool");
  auto cqp = (PFN_vkCreateQueryPool)gdp("vkCreateQueryPool");
  auto gqpr = (PFN_vkGetQueryPoolResults)gdp("vkGetQueryPoolResults");
  auto sub = (PFN_vkQueueSubmit)gdp("vkQueueSubmit");
  auto cf = (PFN_vkCreateFence)gdp("vkCreateFence");
  auto wf = (PFN_vkWaitForFences)gdp("vkWaitForFences");
  auto rf = (PFN_vkResetFences)gdp("vkResetFences");
  auto csm = (PFN_vkCreateShaderModule)gdp("vkCreateShaderModule");
  auto dsm = (PFN_vkDestroyShaderModule)gdp("vkDestroyShaderModule");
  auto cdsl = (PFN_vkCreateDescriptorSetLayout)gdp("vkCreateDescriptorSetLayout");
  auto cpl = (PFN_vkCreatePipelineLayout)gdp("vkCreatePipelineLayout");
  auto cpipe = (PFN_vkCreateComputePipelines)gdp("vkCreateComputePipelines");
  auto cdp = (PFN_vkCreateDescriptorPool)gdp("vkCreateDescriptorPool");
  auto ads = (PFN_vkAllocateDescriptorSets)gdp("vkAllocateDescriptorSets");
  auto uds = (PFN_vkUpdateDescriptorSets)gdp("vkUpdateDescriptorSets");
  auto bp = (PFN_vkCmdBindPipeline)gdp("vkCmdBindPipeline");
  auto bds = (PFN_vkCmdBindDescriptorSets)gdp("vkCmdBindDescriptorSets");
  auto bpc = (PFN_vkCmdPushConstants)gdp("vkCmdPushConstants");
  auto disp = (PFN_vkCmdDispatch)gdp("vkCmdDispatch");
  auto didle = (PFN_vkDeviceWaitIdle)gdp("vkDeviceWaitIdle");
  VkPhysicalDeviceMemoryProperties mp{}; gpmp(pd, &mp);
  auto find_mem = [&](uint32_t bits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags pref) -> int {
    int best = -1, bs = -1;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
      if (!(bits & (1u << i))) continue;
      VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
      if ((f & req) != req) continue;
      int sc = 0; VkMemoryPropertyFlags t = f & pref;
      while (t) { sc += (t & 1u) ? 1 : 0; t >>= 1; }
      if (sc > bs) { bs = sc; best = (int)i; }
    }
    return best;
  };
  auto mk = [&](VkDeviceSize sz, VkBufferUsageFlags usage, bool devlocal, Buf* o) -> bool {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = sz; bci.usage = usage; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (crbuf(dev, &bci, nullptr, &o->buf) != VK_SUCCESS) return false;
    VkMemoryRequirements req{}; breq(dev, o->buf, &req);
    int mt = devlocal ? find_mem(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)
                      : find_mem(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (mt < 0) return false;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size; mai.memoryTypeIndex = (uint32_t)mt;
    if (amem(dev, &mai, nullptr, &o->mem) != VK_SUCCESS) return false;
    if (bind(dev, o->buf, o->mem, 0) != VK_SUCCESS) return false;
    o->size = sz;
    if (!devlocal) { if (mmap(dev, o->mem, 0, VK_WHOLE_SIZE, 0, &o->mapped) != VK_SUCCESS) return false; memset(o->mapped, 0, (size_t)sz); }
    return true;
  };
  auto rmbuf = [&](Buf& b) { if (b.mapped) { unmap(dev, b.mem); b.mapped = nullptr; } if (b.buf) { dsbuf(dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; } if (b.mem) { fmem(dev, b.mem, nullptr); b.mem = VK_NULL_HANDLE; } };
  VkQueue q = VK_NULL_HANDLE; getq(dev, (uint32_t)qfi, 0, &q);
  VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpci.queueFamilyIndex = (uint32_t)qfi; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  VkCommandPool cp = VK_NULL_HANDLE; ccp(dev, &cpci, nullptr, &cp);
  VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cbai.commandPool = cp; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
  VkCommandBuffer cb = VK_NULL_HANDLE; acb(dev, &cbai, &cb);
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence = VK_NULL_HANDLE; cf(dev, &fci, nullptr, &fence);
  VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = 2;
  VkQueryPool qp = VK_NULL_HANDLE; cqp(dev, &qpci, nullptr, &qp);
  VkDescriptorSetLayoutBinding bnd[5]{};
  for (int i = 0; i < 5; ++i) { bnd[i].binding = i; bnd[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; bnd[i].descriptorCount = 1; bnd[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
  VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dslci.bindingCount = 5; dslci.pBindings = bnd;
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE; cdsl(dev, &dslci, nullptr, &dsl);
  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
  VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  plci.setLayoutCount = 1; plci.pSetLayouts = &dsl; plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
  VkPipelineLayout pl = VK_NULL_HANDLE; cpl(dev, &plci, nullptr, &pl);
  VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5};
  VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
  VkDescriptorPool dpool = VK_NULL_HANDLE; cdp(dev, &dpci, nullptr, &dpool);
  VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  dsai.descriptorPool = dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
  VkDescriptorSet dset = VK_NULL_HANDLE; ads(dev, &dsai, &dset);
  std::vector<uint8_t> spv;
  { FILE* f = fopen(spv_path, "rb"); if (!f) { fprintf(stderr, "open spv failed\n"); return 1; } fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET); spv.resize(sz); fread(spv.data(), 1, sz, f); fclose(f); }
  VkShaderModule sm = VK_NULL_HANDLE;
  VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  smci.codeSize = spv.size(); smci.pCode = (const uint32_t*)spv.data();
  if (csm(dev, &smci, nullptr, &sm) != VK_SUCCESS) { fprintf(stderr, "sm failed\n"); return 1; }
  VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sm; cpi.stage.pName = "main"; cpi.layout = pl;
  VkPipeline pipe = VK_NULL_HANDLE;
  r = cpipe(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe);
  if (r != VK_SUCCESS) { fprintf(stderr, "pipeline failed %s\n", vkr(r)); return 1; }
  auto submit_wait = [&]() {
    rf(dev, 1, &fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    sub(q, 1, &si, fence); wf(dev, 1, &fence, VK_TRUE, UINT64_MAX);
  };
  auto upload = [&](Buf& dst, const void* src, VkDeviceSize bytes) {
    Buf st; mk(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false, &st); memcpy(st.mapped, src, (size_t)bytes);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    rcb(cb, 0); bcb(cb, &bi);
    VkBufferCopy bc{0, 0, bytes}; cpy(cb, st.buf, dst.buf, 1, &bc);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    bar(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    ecb(cb); submit_wait(); rmbuf(st);
  };
  auto readback = [&](Buf& src, void* dst, VkDeviceSize bytes) {
    Buf st; mk(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, &st);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    rcb(cb, 0); bcb(cb, &bi);
    VkBufferCopy bc{0, 0, bytes}; cpy(cb, src.buf, st.buf, 1, &bc); ecb(cb); submit_wait(); didle(dev);
    memcpy(dst, st.mapped, (size_t)bytes); rmbuf(st);
  };
  struct PC { uint32_t M, N, K, lda, ldb, ldc, biasBase, hasBias, G, qGroup; } pc;
  uint32_t qGroupG = getenv("GEMM_QGROUP") ? (uint32_t)atoi(getenv("GEMM_QGROUP")) : 128u;
  auto bind_desc = [&](VkBuffer a, VkBuffer b, VkBuffer c, VkBuffer bias, VkBuffer sc) {
    VkDescriptorBufferInfo d[5] = {{a, 0, VK_WHOLE_SIZE}, {b, 0, VK_WHOLE_SIZE}, {c, 0, VK_WHOLE_SIZE}, {bias, 0, VK_WHOLE_SIZE}, {sc, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet w[5]{};
    for (int i = 0; i < 5; ++i) { w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[i].dstSet = dset; w[i].dstBinding = i; w[i].descriptorCount = 1; w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[i].pBufferInfo = &d[i]; }
    uds(dev, 5, w, 0, nullptr);
  };
  auto run_gemm = [&](uint32_t M, uint32_t N, uint32_t K, uint32_t lda, uint32_t ldb, uint32_t ldc, uint32_t biasBase, uint32_t hasBias, double* gpu_ms, double* wall_ms, bool* ok) {
    uint32_t G = 8u;
    if (K > 4096u) G = (M / tileM <= 16u) ? 1u : 2u;
    else if (K <= 1024u) G = (N / tileN <= 1u || M <= 4800u) ? 1u : 2u;
    else if (M / tileM >= 24u && N / tileN >= 64u) G = 16u;
    if (const char* ge = getenv("GEMM_G")) { int gv = atoi(ge); if (gv > 0) G = (uint32_t)gv; }
    uint32_t gridM = M / tileM, gridN = N / tileN;
    uint32_t mGroups = (gridM + G - 1u) / G, nGroups = (gridN + G - 1u) / G;
    uint32_t wgs = mGroups * nGroups * G * G;
    pc = {M, N, K, lda, ldb, ldc, biasBase, hasBias, G, qGroupG};
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    rcb(cb, 0); bcb(cb, &bi);
    rqp(cb, qp, 0, 2);
    wts(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    bp(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    bds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, nullptr);
    bpc(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    disp(cb, wgs, 1, 1);
    wts(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    ecb(cb);
    rf(dev, 1, &fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    double t0 = now_s(); VkResult rr = sub(q, 1, &si, fence);
    if (rr != VK_SUCCESS) { *ok = false; return; }
    wf(dev, 1, &fence, VK_TRUE, UINT64_MAX); double t1 = now_s();
    uint64_t ts[2] = {0, 0}; gqpr(dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    *gpu_ms = (double)(ts[1] - ts[0]) * (double)props.limits.timestampPeriod / 1e6;
    *wall_ms = (t1 - t0) * 1e3; *ok = true;
  };

  // Correctness test: A bf16 [M,K], B int8 [K,N] with per-group f32 scales.
  double verify_err = -1;
  {
    uint32_t M = tileM, N = tileN, K = 256;
    uint32_t ng = (K + qGroupG - 1u) / qGroupG;
    std::vector<uint16_t> Ap((size_t)M * K), bias(N), Cp((size_t)M * N);
    std::vector<int8_t> Bq((size_t)K * N);
    std::vector<float> Bs((size_t)ng * N), Bf((size_t)K * N);
    for (size_t i = 0; i < Ap.size(); ++i) Ap[i] = f2bf((float)((int)((i * 7u + 3u) % 9u) - 4) / 8.0f);
    for (uint32_t n = 0; n < N; ++n) for (uint32_t g = 0; g < ng; ++g) Bs[(size_t)g * N + n] = 0.001f * (float)((n * 3u + g * 5u) % 17u + 1u);
    for (uint32_t k = 0; k < K; ++k) for (uint32_t n = 0; n < N; ++n) {
      int qv = (int)((k * 3u + n * 5u + 1u) % 200u) - 100;
      Bq[(size_t)k * N + n] = (int8_t)qv;
      float sc = Bs[(size_t)(k / qGroupG) * N + n];
      Bf[(size_t)k * N + n] = bf2f(f2bf((float)qv * sc));
    }
    for (uint32_t n = 0; n < N; ++n) bias[n] = f2bf((float)((int)(n % 7u) - 3) / 16.0f);
    Buf dA, dB, dC, dBias, dS;
    mk((size_t)M * K * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &dA);
    mk((size_t)K * N, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &dB);
    mk((size_t)M * N * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, &dC);
    mk((size_t)N * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &dBias);
    mk((size_t)ng * N * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &dS);
    upload(dA, Ap.data(), Ap.size() * 2); upload(dB, Bq.data(), Bq.size()); upload(dBias, bias.data(), bias.size() * 2); upload(dS, Bs.data(), Bs.size() * 4);
    bind_desc(dA.buf, dB.buf, dC.buf, dBias.buf, dS.buf);
    double gm = 0, wm = 0; bool ok = false;
    run_gemm(M, N, K, K, N, N, 0, 1, &gm, &wm, &ok);
    if (ok) {
      readback(dC, Cp.data(), Cp.size() * 2);
      double mx = 0;
      for (uint32_t m = 0; m < M; ++m) for (uint32_t n = 0; n < N; ++n) {
        double ref = bf2f(bias[n]);
        for (uint32_t k = 0; k < K; ++k) ref += (double)bf2f(Ap[(size_t)m * K + k]) * (double)Bf[(size_t)k * N + n];
        double got = bf2f(Cp[(size_t)m * N + n]);
        double e = fabs(got - ref);
        if (e > mx) {
          mx = e;
          if (e > 1e-1 && m < 2 && n < 2)
            fprintf(stderr, "dbg m=%u n=%u got=%f ref=%f\\n", m, n, got, ref);
        }
      }
      verify_err = mx;
      fprintf(stderr, "verify M=%u N=%u K=%u max_abs_err=%g\\n", M, N, K, mx);
    }
    rmbuf(dA); rmbuf(dB); rmbuf(dC); rmbuf(dBias); rmbuf(dS);
  }

  struct Shape { const char* name; uint32_t M, N, K; };
  std::vector<Shape> shapes = {
    {"square_3840x4096x4096", 3840, 4096, 4096},
    {"dit_prefix_ffn_down", 7200, 3072, 14336},
    {"dit_prefix_ffn_up", 7200, 14336, 3072},
    {"dit_body_ffn_up", 2400, 14336, 3072},
    {"dit_body_ffn_down", 2400, 3072, 14336},
    {"dit_prefix_attn_qkv_plus_out", 7200, 3072, 3072},
    {"decoder_style_4800x2048x512", 4800, 2048, 512},
    {"decoder_refine_19200x512x512", 19200, 512, 512},
    {"decoder_spatial_19200x2048x512", 19200, 2048, 512},
    {"decoder_qkv_4800x512x512", 4800, 512, 512},
    {"decoder_kv_4800x128x512", 4800, 128, 512},
    {"decoder_lr_4800x512x192", 4800, 512, 192},
    {"decoder_down_4800x512x2048", 4800, 512, 2048},
  };
  printf("{\n  \"device\": \"%s\",\n  \"verify_96x128x64_max_abs_err\": %.6g,\n  \"shapes\": [\n", props.deviceName, verify_err);
  for (size_t si = 0; si < shapes.size(); ++si) {
    auto& s = shapes[si];
    uint32_t Mpad = ((s.M + tileM - 1) / tileM) * tileM;
    uint32_t Npad = ((s.N + tileN - 1) / tileN) * tileN;
    uint32_t ldaS = s.K + (uint32_t)padA, ldbS = Npad + (uint32_t)padB;
    uint32_t ng = (s.K + qGroupG - 1u) / qGroupG;
    std::vector<uint16_t> A((size_t)Mpad * ldaS, 0), bias(Npad, 0);
    std::vector<int8_t> B((size_t)s.K * ldbS, 0);
    std::vector<float> Bs((size_t)ng * ldbS, 0.001f);
    for (uint32_t m = 0; m < s.M; ++m) for (uint32_t k = 0; k < s.K; ++k) {
      size_t i = (size_t)m * s.K + k;
      A[(size_t)m * ldaS + k] = f2bf((float)((int)((i * 13u + 7u) % 17u) - 8) / 16.0f);
    }
    for (uint32_t k = 0; k < s.K; ++k) for (uint32_t n = 0; n < s.N; ++n) B[(size_t)k * ldbS + n] = (int8_t)((int)((k * 3u + n * 5u + 1u) % 200u) - 100);
    for (uint32_t n = 0; n < s.N; ++n) bias[n] = f2bf((float)((int)(n % 9u) - 4) / 32.0f);
    Buf dA, dB, dC, dBias, dS;
    bool ok = mk((size_t)A.size() * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &dA) &&
              mk((size_t)B.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &dB) &&
              mk((size_t)Mpad * Npad * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, &dC) &&
              mk((size_t)bias.size() * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &dBias) &&
              mk((size_t)Bs.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &dS);
    std::vector<double> gts, wts_l;
    if (ok) {
      upload(dA, A.data(), A.size() * 2); upload(dB, B.data(), B.size()); upload(dBias, bias.data(), bias.size() * 2); upload(dS, Bs.data(), Bs.size() * 4);
      bind_desc(dA.buf, dB.buf, dC.buf, dBias.buf, dS.buf);
      for (int rep = 0; rep < reps; ++rep) {
        double gm = 0, wm = 0; bool dok = false;
        run_gemm(Mpad, Npad, s.K, ldaS, ldbS, Npad, 0, 1, &gm, &wm, &dok);
        if (!dok) { ok = false; break; }
        if (rep > 0) { gts.push_back(gm); wts_l.push_back(wm); }
      }
    }
    std::sort(gts.begin(), gts.end()); std::sort(wts_l.begin(), wts_l.end());
    double gm = gts.empty() ? 0 : gts[gts.size() / 2], wm = wts_l.empty() ? 0 : wts_l[wts_l.size() / 2];
    double flops = 2.0 * s.M * s.N * s.K;
    double tflops = gm > 0 ? flops / (gm / 1e3) / 1e12 : 0;
    printf("    {\"name\": \"%s\", \"M\": %u, \"N\": %u, \"K\": %u, \"ok\": %s, \"gpu_ms\": %.4f, \"wall_ms\": %.4f, \"effective_tflops\": %.3f}%s\n",
           s.name, s.M, s.N, s.K, ok ? "true" : "false", gm, wm, tflops, si + 1 < shapes.size() ? "," : "");
    rmbuf(dA); rmbuf(dB); rmbuf(dC); rmbuf(dBias); rmbuf(dS);
  }
  printf("  ]\n}\n");
  didle(dev);
  return 0;
}
