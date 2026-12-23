// Shared minimal Vulkan 1.3 host layer for native B1 model executor and shader unit tests.
// Loads only vulkan-1.dll dynamically. Storage-buffer based 10-slot descriptor layout, 96-byte push constants.
#pragma once
#define NOMINMAX
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <fstream>
#include <string>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <unordered_map>

#define MVDEF(name) static PFN_##name name = nullptr;
MVDEF(vkEnumerateInstanceVersion)
MVDEF(vkEnumeratePhysicalDevices) MVDEF(vkGetPhysicalDeviceProperties) MVDEF(vkGetPhysicalDeviceProperties2)
MVDEF(vkGetPhysicalDeviceMemoryProperties) MVDEF(vkGetPhysicalDeviceQueueFamilyProperties)
MVDEF(vkEnumerateDeviceExtensionProperties) MVDEF(vkGetPhysicalDeviceFeatures2) MVDEF(vkCreateDevice)
MVDEF(vkDestroyInstance) MVDEF(vkGetPhysicalDeviceMemoryProperties2) MVDEF(vkDestroyDevice) MVDEF(vkGetDeviceProcAddr) MVDEF(vkDeviceWaitIdle)
MVDEF(vkGetDeviceQueue) MVDEF(vkCreateBuffer) MVDEF(vkGetBufferMemoryRequirements) MVDEF(vkAllocateMemory)
MVDEF(vkBindBufferMemory) MVDEF(vkMapMemory) MVDEF(vkUnmapMemory) MVDEF(vkFlushMappedMemoryRanges) MVDEF(vkInvalidateMappedMemoryRanges)
MVDEF(vkFreeMemory) MVDEF(vkDestroyBuffer) MVDEF(vkCreateShaderModule) MVDEF(vkDestroyShaderModule)
MVDEF(vkCreateComputePipelines) MVDEF(vkDestroyPipeline) MVDEF(vkCreateDescriptorSetLayout) MVDEF(vkDestroyDescriptorSetLayout)
MVDEF(vkCreatePipelineLayout) MVDEF(vkDestroyPipelineLayout) MVDEF(vkCreateDescriptorPool) MVDEF(vkDestroyDescriptorPool)
MVDEF(vkAllocateDescriptorSets) MVDEF(vkUpdateDescriptorSets) MVDEF(vkCreateCommandPool) MVDEF(vkDestroyCommandPool)
MVDEF(vkAllocateCommandBuffers) MVDEF(vkFreeCommandBuffers) MVDEF(vkBeginCommandBuffer) MVDEF(vkEndCommandBuffer)
MVDEF(vkResetCommandPool) MVDEF(vkResetCommandBuffer) MVDEF(vkCmdBindPipeline) MVDEF(vkCmdBindDescriptorSets)
MVDEF(vkCmdPushConstants) MVDEF(vkCmdDispatch) MVDEF(vkCmdCopyBuffer) MVDEF(vkCmdPipelineBarrier) MVDEF(vkCmdWriteTimestamp)
MVDEF(vkCmdResetQueryPool) MVDEF(vkCmdExecuteCommands)
MVDEF(vkCreateQueryPool) MVDEF(vkDestroyQueryPool) MVDEF(vkGetQueryPoolResults) MVDEF(vkResetQueryPool)
MVDEF(vkCreateFence) MVDEF(vkDestroyFence) MVDEF(vkResetFences) MVDEF(vkWaitForFences) MVDEF(vkGetFenceStatus)
MVDEF(vkQueueSubmit) MVDEF(vkQueueWaitIdle) MVDEF(vkCreateSemaphore) MVDEF(vkDestroySemaphore)

static PFN_vkGetInstanceProcAddr m_gipa = nullptr;
#define MVK(x) do { VkResult r__ = (x); if (r__ != VK_SUCCESS) throw std::runtime_error(std::string("VkResult ") + std::to_string((int)r__) + " line " + std::to_string(__LINE__)); } while (0)

static double mv_now_s() {
    LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
static std::vector<uint8_t> mv_read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary); if (!f) throw std::runtime_error("Cannot open file: " + p);
    f.seekg(0, std::ios::end); long long n = f.tellg(); f.seekg(0, std::ios::beg);
    std::vector<uint8_t> v((size_t)n); if (n > 0 && !f.read((char*)v.data(), n)) throw std::runtime_error("Short read: " + p);
    return v;
}
static uint64_t mv_align256(uint64_t x) { return (x + 255ULL) & ~255ULL; }

struct MBuf {
    VkBuffer b = VK_NULL_HANDLE; VkDeviceMemory m = VK_NULL_HANDLE;
    VkDeviceSize size = 0, alloc_size = 0; bool host = false; void* mapped = nullptr;
};

struct MVContext {
    HMODULE loader = nullptr; VkInstance inst = VK_NULL_HANDLE; VkPhysicalDevice pdev = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{}; VkPhysicalDeviceMemoryProperties mem{};
    VkDevice dev = VK_NULL_HANDLE; VkQueue queue = VK_NULL_HANDLE; uint32_t qfamily = 0; uint32_t timestamp_bits = 0;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE; VkPipelineLayout pl = VK_NULL_HANDLE;
    std::vector<VkDescriptorPool> pools; size_t cur_pool_idx = 0; uint32_t sets_in_cur = 0;
    uint64_t dev_bytes_cur = 0, dev_bytes_peak = 0, host_bytes_cur = 0;
    MBuf dummy;

    void init(const std::string& device_match = "") {
        loader = LoadLibraryA("vulkan-1.dll"); if (!loader) throw std::runtime_error("vulkan-1.dll not found");
        m_gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(loader, "vkGetInstanceProcAddr"));
        if (!m_gipa) throw std::runtime_error("vkGetInstanceProcAddr missing");
        auto createI = reinterpret_cast<PFN_vkCreateInstance>(m_gipa(nullptr, "vkCreateInstance"));
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.pApplicationName = "recavsr-native-vk-b1"; app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
        MVK(createI(&ici, nullptr, &inst));
        #define ILOAD(n) do { n = reinterpret_cast<PFN_##n>(m_gipa(inst, #n)); if (!n) throw std::runtime_error("Missing inst fn " #n); } while (0)
        ILOAD(vkEnumeratePhysicalDevices); ILOAD(vkGetPhysicalDeviceProperties); ILOAD(vkGetPhysicalDeviceProperties2);
        ILOAD(vkGetPhysicalDeviceMemoryProperties); ILOAD(vkGetPhysicalDeviceQueueFamilyProperties);
        ILOAD(vkEnumerateDeviceExtensionProperties); ILOAD(vkGetPhysicalDeviceFeatures2); ILOAD(vkCreateDevice); ILOAD(vkDestroyInstance); ILOAD(vkGetPhysicalDeviceMemoryProperties2);
        #undef ILOAD

        uint32_t nd = 0; vkEnumeratePhysicalDevices(inst, &nd, nullptr);
        if (!nd) throw std::runtime_error("No Vulkan physical device");
        std::vector<VkPhysicalDevice> pds(nd); vkEnumeratePhysicalDevices(inst, &nd, pds.data());
        int chosen = -1;
        for (uint32_t i = 0; i < nd; ++i) {
            VkPhysicalDeviceProperties p{}; vkGetPhysicalDeviceProperties(pds[i], &p);
            if (device_match.empty()) { if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { chosen = (int)i; break; } }
            else if (strstr(p.deviceName, device_match.c_str())) { chosen = (int)i; break; }
        }
        if (chosen < 0) chosen = 0;
        pdev = pds[chosen]; vkGetPhysicalDeviceProperties(pdev, &props); vkGetPhysicalDeviceMemoryProperties(pdev, &mem);
        uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pdev, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qps(nq); vkGetPhysicalDeviceQueueFamilyProperties(pdev, &nq, qps.data());
        qfamily = UINT32_MAX;
        for (uint32_t i = 0; i < nq; ++i) if ((qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qps[i].timestampValidBits) { qfamily = i; timestamp_bits = qps[i].timestampValidBits; break; }
        if (qfamily == UINT32_MAX) for (uint32_t i = 0; i < nq; ++i) if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfamily = i; break; }

        uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(pdev, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> exts(ne); vkEnumerateDeviceExtensionProperties(pdev, nullptr, &ne, exts.data());
        std::vector<const char*> extv;
        const char* want[] = {"VK_KHR_cooperative_matrix", "VK_KHR_shader_float16_int8", "VK_KHR_16bit_storage", "VK_EXT_memory_budget"};
        for (const char* w : want) { bool found = false; for (auto& e : exts) if (!strcmp(e.extensionName, w)) found = true; if (found) extv.push_back(w); }
        VkPhysicalDeviceShaderFloat16Int8Features cf16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES}; cf16.shaderFloat16 = VK_TRUE;
        VkPhysicalDevice16BitStorageFeatures c16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES}; c16.storageBuffer16BitAccess = VK_TRUE; c16.uniformAndStorageBuffer16BitAccess = VK_TRUE;
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR}; cmf.cooperativeMatrix = VK_TRUE;
        cf16.pNext = &c16; c16.pNext = &cmf;
        float prio = 1.0f; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex = qfamily; qci.queueCount = 1; qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.pNext = &cf16; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci; dci.enabledExtensionCount = (uint32_t)extv.size(); dci.ppEnabledExtensionNames = extv.data();
        MVK(vkCreateDevice(pdev, &dci, nullptr, &dev));

        // Use function pointer variable without macro self reference:
        auto getd = reinterpret_cast<PFN_vkGetDeviceProcAddr>(m_gipa(inst, "vkGetDeviceProcAddr"));
        #define G(n) n = reinterpret_cast<PFN_##n>(getd(dev, #n)); if (!n) throw std::runtime_error("Missing dev fn " #n)
        G(vkDestroyDevice); G(vkGetDeviceProcAddr); G(vkDeviceWaitIdle); G(vkGetDeviceQueue);
        G(vkCreateBuffer); G(vkGetBufferMemoryRequirements); G(vkAllocateMemory); G(vkBindBufferMemory); G(vkMapMemory);
        G(vkUnmapMemory); G(vkFlushMappedMemoryRanges); G(vkInvalidateMappedMemoryRanges); G(vkFreeMemory); G(vkDestroyBuffer);
        G(vkCreateShaderModule); G(vkDestroyShaderModule); G(vkCreateComputePipelines); G(vkDestroyPipeline);
        G(vkCreateDescriptorSetLayout); G(vkDestroyDescriptorSetLayout); G(vkCreatePipelineLayout); G(vkDestroyPipelineLayout);
        G(vkCreateDescriptorPool); G(vkDestroyDescriptorPool); G(vkAllocateDescriptorSets); G(vkUpdateDescriptorSets);
        G(vkCreateCommandPool); G(vkDestroyCommandPool); G(vkAllocateCommandBuffers); G(vkFreeCommandBuffers);
        G(vkBeginCommandBuffer); G(vkEndCommandBuffer); G(vkResetCommandPool); G(vkResetCommandBuffer);
        G(vkCmdBindPipeline); G(vkCmdBindDescriptorSets); G(vkCmdPushConstants); G(vkCmdDispatch); G(vkCmdCopyBuffer);
        G(vkCmdPipelineBarrier); G(vkCmdWriteTimestamp); G(vkCmdResetQueryPool); G(vkCmdExecuteCommands);
        G(vkCreateQueryPool); G(vkDestroyQueryPool); G(vkGetQueryPoolResults); G(vkResetQueryPool);
        G(vkCreateFence); G(vkDestroyFence); G(vkResetFences); G(vkWaitForFences); G(vkGetFenceStatus);
        G(vkQueueSubmit); G(vkQueueWaitIdle); G(vkCreateSemaphore); G(vkDestroySemaphore);
        #undef G
        vkGetDeviceQueue(dev, qfamily, 0, &queue);

        VkDescriptorSetLayoutBinding binds[10]{};
        for (int i = 0; i < 10; ++i) { binds[i].binding = i; binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; binds[i].descriptorCount = 1; binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
        VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dli.bindingCount = 10; dli.pBindings = binds;
        MVK(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 24 * sizeof(uint32_t)};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
        MVK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));
        dummy = alloc(256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    }

    MBuf alloc(uint64_t size, VkBufferUsageFlags usage, bool host) {
        if (size == 0) size = 16;
        MBuf o; o.size = size; o.host = host;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bci.size = size; bci.usage = usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        MVK(vkCreateBuffer(dev, &bci, nullptr, &o.b));
        VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, o.b, &mr); o.alloc_size = mr.size;
        uint32_t best = UINT32_MAX; uint32_t want = host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        int best_score = -100000;
        for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
            if (!(mr.memoryTypeBits & (1u << i))) continue;
            auto fl = mem.memoryTypes[i].propertyFlags; if ((fl & want) != want) continue;
            uint32_t hi = mem.memoryTypes[i].heapIndex; bool heap_dev = (mem.memoryHeaps[hi].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
            int score = host ? (heap_dev ? 1 : 1000) : (heap_dev ? 1000 : 0);
            if (score > best_score) { best_score = score; best = i; }
        }
        if (best == UINT32_MAX) throw std::runtime_error("No suitable memory type for strict allocation");
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize = mr.size; mai.memoryTypeIndex = best;
        VkResult ar = VK_SUCCESS;
        for (int a = 0; a < 300; ++a) {
            ar = vkAllocateMemory(dev, &mai, nullptr, &o.m);
            if (ar != VK_ERROR_OUT_OF_DEVICE_MEMORY && ar != VK_NOT_READY) break;
            if (a % 50 == 0) fprintf(stderr, "[vk] transient vkAllocateMemory result=%d waiting budget size=%llu MiB attempt=%d...\n", (int)ar, (unsigned long long)(mr.size>>20), a);
            Sleep(100);
        }
        if (ar != VK_SUCCESS) {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT mb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT}; VkPhysicalDeviceMemoryProperties2 mp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2}; mp.pNext=&mb; vkGetPhysicalDeviceMemoryProperties2(pdev,&mp);
            fprintf(stderr, "[vk] ALLOC FAIL host=%d type=%u heap=%u size=%.1f MiB tracked_dev_sum=%.1f MiB | driver heap0 budget=%llu MiB usage=%llu MiB\n", host?1:0, best, mem.memoryTypes[best].heapIndex, (double)mr.size/1048576.0, (double)dev_bytes_cur/1048576.0, (unsigned long long)(mb.heapBudget[0]>>20), (unsigned long long)(mb.heapUsage[0]>>20));
        }
        MVK(ar); MVK(vkBindBufferMemory(dev, o.b, o.m, 0));
        if (host) MVK(vkMapMemory(dev, o.m, 0, VK_WHOLE_SIZE, 0, &o.mapped));
        if (host) host_bytes_cur += o.alloc_size; else { dev_bytes_cur += o.alloc_size; dev_bytes_peak = std::max(dev_bytes_peak, dev_bytes_cur); }
        return o;
    }
    void free_buf(MBuf& b) {
        if (!b.b) return;
        if (b.mapped) vkUnmapMemory(dev, b.m);
        vkDestroyBuffer(dev, b.b, nullptr); vkFreeMemory(dev, b.m, nullptr);
        if (b.host) host_bytes_cur -= std::min<uint64_t>(host_bytes_cur, b.alloc_size); else dev_bytes_cur -= std::min<uint64_t>(dev_bytes_cur, b.alloc_size);
        b = MBuf{};
    }
    static void barrier(VkCommandBuffer c, VkPipelineStageFlags ss = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VkPipelineStageFlags ds = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VkAccessFlags sa = VK_ACCESS_SHADER_WRITE_BIT, VkAccessFlags da = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = sa; mb.dstAccessMask = da;
        vkCmdPipelineBarrier(c, ss, ds, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    VkCommandPool make_cmd_pool() const {
        VkCommandPool p{}; VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; pci.queueFamilyIndex = qfamily; pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        // const_cast not needed for static ptr call
        MVK(vkCreateCommandPool(dev, &pci, nullptr, &p)); return p;
    }
    VkCommandBuffer alloc_cmd(VkCommandPool pool, bool simultaneous = true) {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ai.commandPool = pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VkCommandBuffer cb{}; MVK(vkAllocateCommandBuffers(dev, &ai, &cb));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = simultaneous ? VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT : 0u;
        MVK(vkBeginCommandBuffer(cb, &bi)); return cb;
    }
    void end_cmd(VkCommandBuffer cb) { MVK(vkEndCommandBuffer(cb)); }
    void submit_wait(VkCommandBuffer cb) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        MVK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE)); MVK(vkQueueWaitIdle(queue));
    }
    void upload(MBuf& dst, const void* data, size_t n) {
        MBuf st = alloc(n, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
        memcpy(st.mapped, data, n); VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; mr.memory = st.m; mr.size = VK_WHOLE_SIZE; vkFlushMappedMemoryRanges(dev, 1, &mr);
        VkCommandPool cp = make_cmd_pool(); VkCommandBuffer cb = alloc_cmd(cp, false);
        VkBufferCopy bc{0, 0, (VkDeviceSize)n}; vkCmdCopyBuffer(cb, st.b, dst.b, 1, &bc);
        barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        end_cmd(cb); submit_wait(cb);
        vkDestroyCommandPool(dev, cp, nullptr); free_buf(st);
    }
    void download(MBuf& src, void* out, size_t n) {
        MBuf st = alloc(n, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
        VkCommandPool cp = make_cmd_pool(); VkCommandBuffer cb = alloc_cmd(cp, false);
        VkBufferCopy bc{0, 0, (VkDeviceSize)n}; vkCmdCopyBuffer(cb, src.b, st.b, 1, &bc);
        end_cmd(cb); submit_wait(cb);
        VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; mr.memory = st.m; mr.size = VK_WHOLE_SIZE; vkInvalidateMappedMemoryRanges(dev, 1, &mr);
        memcpy(out, st.mapped, n); vkDestroyCommandPool(dev, cp, nullptr); free_buf(st);
    }
    VkPipeline make_pipeline(const std::string& spv_path) {
        auto raw = mv_read_file(spv_path);
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize = raw.size(); smi.pCode = reinterpret_cast<const uint32_t*>(raw.data());
        VkShaderModule sm{}; MVK(vkCreateShaderModule(dev, &smi, nullptr, &sm));
        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}; st.stage = VK_SHADER_STAGE_COMPUTE_BIT; st.module = sm; st.pName = "main";
        VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; pci.stage = st; pci.layout = pl;
        VkPipeline p{}; VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &p);
        vkDestroyShaderModule(dev, sm, nullptr); MVK(r); return p;
    }
    VkDescriptorSet alloc_set() {
        while (true) {
            if (cur_pool_idx >= pools.size()) {
                VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8192 * 10};
                VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 8192; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
                VkDescriptorPool dp{}; MVK(vkCreateDescriptorPool(dev, &dpi, nullptr, &dp)); pools.push_back(dp);
            }
            VkDescriptorPool dp = pools[cur_pool_idx];
            if (sets_in_cur < 8192) {
                VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; ai.descriptorPool = dp; ai.descriptorSetCount = 1; ai.pSetLayouts = &dsl;
                VkDescriptorSet ds{}; VkResult r = vkAllocateDescriptorSets(dev, &ai, &ds);
                if (r == VK_SUCCESS) { ++sets_in_cur; return ds; }
                if (r != VK_ERROR_OUT_OF_POOL_MEMORY && r != VK_ERROR_FRAGMENTED_POOL) MVK(r);
            }
            ++cur_pool_idx; sets_in_cur = 0;
        }
    }
    // Record a single compute dispatch with 10 buffers (VK_NULL_HANDLE replaced by dummy) and barrier after.
    void rec_dispatch(VkCommandBuffer cb, VkPipeline pipe, const MBuf bufs[10], const uint32_t pcv[24], uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
        if (gx == 0 || gy == 0 || gz == 0) return;
        VkDescriptorSet ds = alloc_set();
        VkDescriptorBufferInfo bi[10]; VkWriteDescriptorSet w[10]{};
        for (int i = 0; i < 10; ++i) {
            VkBuffer vb = bufs[i].b ? bufs[i].b : dummy.b;
            bi[i] = {vb, 0, VK_WHOLE_SIZE};
            w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; w[i].dstSet = ds; w[i].dstBinding = i; w[i].descriptorCount = 1; w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(dev, 10, w, 0, nullptr);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 24 * sizeof(uint32_t), pcv);
        vkCmdDispatch(cb, gx, gy, gz);
        barrier(cb);
    }
};
