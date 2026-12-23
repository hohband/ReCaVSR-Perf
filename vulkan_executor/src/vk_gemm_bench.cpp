// Native Vulkan cooperative-matrix GEMM / 8GB weight-streaming benchmark.
// Only dynamically loads vulkan-1.dll (plus OS system DLLs); no external inference/math libraries.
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
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>

#define DEF(name) static PFN_##name name = nullptr;
DEF(vkEnumeratePhysicalDevices) DEF(vkGetPhysicalDeviceProperties)
DEF(vkGetPhysicalDeviceProperties2) DEF(vkGetPhysicalDeviceMemoryProperties)
DEF(vkGetPhysicalDeviceQueueFamilyProperties) DEF(vkEnumerateDeviceExtensionProperties)
DEF(vkGetPhysicalDeviceFeatures2) DEF(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
DEF(vkDestroyDevice) DEF(vkGetDeviceQueue) DEF(vkDeviceWaitIdle)
DEF(vkCreateBuffer) DEF(vkGetBufferMemoryRequirements) DEF(vkAllocateMemory)
DEF(vkBindBufferMemory) DEF(vkMapMemory) DEF(vkUnmapMemory) DEF(vkFlushMappedMemoryRanges)
DEF(vkInvalidateMappedMemoryRanges) DEF(vkFreeMemory) DEF(vkDestroyBuffer)
DEF(vkCreateShaderModule) DEF(vkDestroyShaderModule) DEF(vkCreateComputePipelines)
DEF(vkDestroyPipeline) DEF(vkCreateDescriptorSetLayout) DEF(vkDestroyDescriptorSetLayout)
DEF(vkCreatePipelineLayout) DEF(vkDestroyPipelineLayout) DEF(vkCreateDescriptorPool)
DEF(vkDestroyDescriptorPool) DEF(vkAllocateDescriptorSets) DEF(vkUpdateDescriptorSets)
DEF(vkCreateCommandPool) DEF(vkDestroyCommandPool) DEF(vkAllocateCommandBuffers)
DEF(vkFreeCommandBuffers) DEF(vkBeginCommandBuffer) DEF(vkEndCommandBuffer)
DEF(vkCmdBindPipeline) DEF(vkCmdBindDescriptorSets) DEF(vkCmdPushConstants)
DEF(vkCmdDispatch) DEF(vkCmdCopyBuffer) DEF(vkCmdPipelineBarrier) DEF(vkCmdWriteTimestamp)
DEF(vkCreateQueryPool) DEF(vkDestroyQueryPool) DEF(vkGetQueryPoolResults)
DEF(vkResetQueryPool) DEF(vkCmdResetQueryPool) DEF(vkQueueSubmit) DEF(vkQueueWaitIdle)
DEF(vkCreateSemaphore) DEF(vkDestroySemaphore) DEF(vkSignalSemaphore) DEF(vkWaitSemaphores) DEF(vkGetSemaphoreCounterValue) DEF(vkCreateFence) DEF(vkDestroyFence) DEF(vkGetFenceStatus) DEF(vkWaitForFences) DEF(vkResetFences) DEF(vkResetCommandPool)

#define LOAD_I(n) do { n = reinterpret_cast<PFN_##n>(gipa(inst, #n)); if (!(n)) throw std::runtime_error("Missing instance function " #n); } while (0)

static std::string resstr(VkResult r) { return std::to_string((int)r); }
#define VKC(x) do { VkResult r__ = (x); if (r__ != VK_SUCCESS) throw std::runtime_error(std::string("VkResult ") + resstr(r__) + " line " + std::to_string(__LINE__)); } while (0)

static double now_s() {
    LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

struct PC { uint32_t M, N, K, sg_per_wg, a_offset, b_offset, c_offset; };
struct Buf {
    VkBuffer b = VK_NULL_HANDLE; VkDeviceMemory m = VK_NULL_HANDLE;
    VkDeviceSize size = 0, alloc_size = 0; uint32_t type_idx = 0, heap_idx = 0;
    uint32_t heap_flags = 0; void* mapped = nullptr;
};
struct OpMeta { int slot = 0, N = 0, K = 0; uint64_t rel = 0, bytes = 0; };
struct LayerMeta { uint64_t file_off = 0, bytes = 0; std::vector<OpMeta> ops; };

static std::vector<uint8_t> read_file(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb"); if (!f) throw std::runtime_error("Cannot open file: " + p);
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> v((size_t)n); if (fread(v.data(), 1, (size_t)n, f) != (size_t)n) throw std::runtime_error("Short read: " + p);
    fclose(f); return v;
}

class Bench {
public:
    HMODULE loader = nullptr; PFN_vkGetInstanceProcAddr gipa = nullptr;
    VkInstance inst = VK_NULL_HANDLE; VkDevice dev = VK_NULL_HANDLE; VkPhysicalDevice pdev = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{}; VkPhysicalDeviceMemoryProperties mem{};
    VkQueue queue = VK_NULL_HANDLE; uint32_t qfamily = 0;
    VkQueue xqueue = VK_NULL_HANDLE; uint32_t xfamily = 0;
    VkCommandPool cmdpool = VK_NULL_HANDLE; VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE; VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE; VkDescriptorSet dset = VK_NULL_HANDLE;
    VkQueryPool qpool = VK_NULL_HANDLE;
    uint32_t subgroup_size = 64, sg_per_wg = 4, req_sg = 0, sg_min = 0, sg_max = 0, sg_stages = 0, tile_n = 64, tile_m = 64;
    uint64_t cur_alloc = 0, peak_alloc = 0;
    uint64_t heap_cur[32] = {0}, heap_peak[32] = {0};
    std::vector<VkCooperativeMatrixPropertiesKHR> coop_props;

    void init(const std::string& match, int device_index) {
        loader = LoadLibraryA("vulkan-1.dll"); if (!loader) throw std::runtime_error("vulkan-1.dll missing");
        gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(loader, "vkGetInstanceProcAddr"));
        PFN_vkCreateInstance createI = reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.pApplicationName = "recavsr-vk-gemm"; app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
        VKC(createI(&ici, nullptr, &inst));
        LOAD_I(vkEnumeratePhysicalDevices); LOAD_I(vkGetPhysicalDeviceProperties); LOAD_I(vkGetPhysicalDeviceProperties2);
        LOAD_I(vkGetPhysicalDeviceMemoryProperties); LOAD_I(vkGetPhysicalDeviceQueueFamilyProperties);
        LOAD_I(vkEnumerateDeviceExtensionProperties); LOAD_I(vkGetPhysicalDeviceFeatures2);
        vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(gipa(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        PFN_vkCreateDevice createD = reinterpret_cast<PFN_vkCreateDevice>(gipa(inst, "vkCreateDevice"));

        uint32_t nd = 0; VKC(vkEnumeratePhysicalDevices(inst, &nd, nullptr));
        std::vector<VkPhysicalDevice> devs(nd); VKC(vkEnumeratePhysicalDevices(inst, &nd, devs.data()));
        int chosen = device_index;
        if (chosen < 0) {
            for (uint32_t i = 0; i < nd; ++i) {
                VkPhysicalDeviceProperties p{}; vkGetPhysicalDeviceProperties(devs[i], &p);
                if (match == "discrete" && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { chosen = (int)i; break; }
                if (match != "discrete" && !match.empty() && strstr(p.deviceName, match.c_str())) { chosen = (int)i; break; }
            }
        }
        if (chosen < 0 || chosen >= (int)nd) throw std::runtime_error("Physical device not found");
        pdev = devs[chosen]; vkGetPhysicalDeviceProperties(pdev, &props); vkGetPhysicalDeviceMemoryProperties(pdev, &mem);
        uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pdev, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qps(nq); vkGetPhysicalDeviceQueueFamilyProperties(pdev, &nq, qps.data());
        int qf = -1; for (uint32_t i = 0; i < nq; ++i) if ((qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qps[i].timestampValidBits) { qf = (int)i; break; }
        if (qf < 0) throw std::runtime_error("No compute queue with timestamps"); qfamily = (uint32_t)qf;

        uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(pdev, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> exts(ne); vkEnumerateDeviceExtensionProperties(pdev, nullptr, &ne, exts.data());
        bool has_coop = false; for (auto& e : exts) if (!strcmp(e.extensionName, "VK_KHR_cooperative_matrix")) has_coop = true;
        if (!has_coop) throw std::runtime_error("VK_KHR_cooperative_matrix unavailable");
        if (vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) {
            uint32_t nc = 0; vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(pdev, &nc, nullptr);
            coop_props.resize(nc); for (auto& c : coop_props) { c.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR; c.pNext = nullptr; }
            vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(pdev, &nc, coop_props.data());
        }

        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; f2.pNext = &f11; f11.pNext = &f12; f12.pNext = &cmf;
        VkPhysicalDeviceSubgroupSizeControlFeatures fsg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES}; cmf.pNext = &fsg;
        vkGetPhysicalDeviceFeatures2(pdev, &f2);
        if (!f12.shaderFloat16 || !f11.storageBuffer16BitAccess || !cmf.cooperativeMatrix) throw std::runtime_error("Missing float16/coopmat features");
        VkPhysicalDeviceSubgroupProperties sub{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceSubgroupSizeControlProperties sgcp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2}; p2.pNext = &sub; sub.pNext = &sgcp; vkGetPhysicalDeviceProperties2(pdev, &p2);
        sg_min = sgcp.minSubgroupSize; sg_max = sgcp.maxSubgroupSize; sg_stages = sgcp.requiredSubgroupSizeStages;
        subgroup_size = sub.subgroupSize; sg_per_wg = 256u / subgroup_size;

        VkPhysicalDeviceShaderFloat16Int8Features cf16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES}; cf16.shaderFloat16 = VK_TRUE;
        VkPhysicalDevice16BitStorageFeatures cs16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES}; cs16.storageBuffer16BitAccess = VK_TRUE; cs16.uniformAndStorageBuffer16BitAccess = VK_TRUE;
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR ccmf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR}; ccmf.cooperativeMatrix = VK_TRUE;
        VkPhysicalDeviceSubgroupSizeControlFeatures csgs{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
        cf16.pNext = &cs16; cs16.pNext = &ccmf; ccmf.pNext = &csgs;
        std::vector<const char*> extv;
        for (const char* en : {"VK_KHR_cooperative_matrix", "VK_KHR_shader_float16_int8", "VK_KHR_16bit_storage", "VK_EXT_subgroup_size_control"}) {
            for (auto& e : exts) if (!strcmp(e.extensionName, en)) extv.push_back(e.extensionName);
        }
        float prio = 1.0f; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex = qfamily; qci.queueCount = 1; qci.pQueuePriorities = &prio;
        xfamily = qfamily;
        for (uint32_t i = 0; i < nq; ++i) {
            if (i != (uint32_t)qfamily && (qps[i].queueFlags & VK_QUEUE_TRANSFER_BIT) && (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) { xfamily = i; break; }
        }
        VkDeviceQueueCreateInfo qci2{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci2.queueFamilyIndex = xfamily; qci2.queueCount = 1; qci2.pQueuePriorities = &prio;
        VkDeviceQueueCreateInfo qcis[2] = {qci, qci2};
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.pNext = &cf16; dci.queueCreateInfoCount = (xfamily != (uint32_t)qfamily) ? 2 : 1; dci.pQueueCreateInfos = qcis; dci.enabledExtensionCount = (uint32_t)extv.size(); dci.ppEnabledExtensionNames = extv.data();
        if (req_sg) {
            bool has_ext = false; for (auto& e : exts) if (!strcmp(e.extensionName, "VK_EXT_subgroup_size_control")) has_ext = true;
            if (!has_ext || !fsg.subgroupSizeControl || req_sg < sg_min || req_sg > sg_max || !(sg_stages & VK_SHADER_STAGE_COMPUTE_BIT))
                throw std::runtime_error("Requested requiredSubgroupSize unsupported");
            csgs.subgroupSizeControl = VK_TRUE;
        }
        VKC(createD(pdev, &dci, nullptr, &dev));

        PFN_vkGetDeviceProcAddr getD = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(inst, "vkGetDeviceProcAddr"));
        #define DADDR(n) n = reinterpret_cast<PFN_##n>(getD(dev, #n)); if (!n) throw std::runtime_error("Missing device function " #n)
        DADDR(vkDestroyDevice); DADDR(vkGetDeviceQueue); DADDR(vkDeviceWaitIdle); DADDR(vkCreateBuffer); DADDR(vkGetBufferMemoryRequirements);
        DADDR(vkAllocateMemory); DADDR(vkBindBufferMemory); DADDR(vkMapMemory); DADDR(vkUnmapMemory); DADDR(vkFlushMappedMemoryRanges);
        DADDR(vkInvalidateMappedMemoryRanges); DADDR(vkFreeMemory); DADDR(vkDestroyBuffer); DADDR(vkCreateShaderModule); DADDR(vkDestroyShaderModule);
        DADDR(vkCreateComputePipelines); DADDR(vkDestroyPipeline); DADDR(vkCreateDescriptorSetLayout); DADDR(vkDestroyDescriptorSetLayout);
        DADDR(vkCreatePipelineLayout); DADDR(vkDestroyPipelineLayout); DADDR(vkCreateDescriptorPool); DADDR(vkDestroyDescriptorPool);
        DADDR(vkAllocateDescriptorSets); DADDR(vkUpdateDescriptorSets); DADDR(vkCreateCommandPool); DADDR(vkDestroyCommandPool);
        DADDR(vkAllocateCommandBuffers); DADDR(vkFreeCommandBuffers); DADDR(vkBeginCommandBuffer); DADDR(vkEndCommandBuffer);
        DADDR(vkCmdBindPipeline); DADDR(vkCmdBindDescriptorSets); DADDR(vkCmdPushConstants); DADDR(vkCmdDispatch); DADDR(vkCmdCopyBuffer);
        DADDR(vkCmdPipelineBarrier); DADDR(vkCmdWriteTimestamp); DADDR(vkCreateQueryPool); DADDR(vkDestroyQueryPool); DADDR(vkGetQueryPoolResults);
        DADDR(vkResetQueryPool); DADDR(vkCmdResetQueryPool); DADDR(vkQueueSubmit); DADDR(vkQueueWaitIdle);
        DADDR(vkCreateSemaphore); DADDR(vkDestroySemaphore); DADDR(vkSignalSemaphore); DADDR(vkWaitSemaphores); DADDR(vkGetSemaphoreCounterValue); DADDR(vkCreateFence); DADDR(vkDestroyFence); DADDR(vkGetFenceStatus); DADDR(vkWaitForFences); DADDR(vkResetFences);
        #undef DADDR

        vkGetDeviceQueue(dev, qfamily, 0, &queue);
        if (xfamily != (uint32_t)qfamily) vkGetDeviceQueue(dev, xfamily, 0, &xqueue); else xqueue = queue;
        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpi.queueFamilyIndex = qfamily; VKC(vkCreateCommandPool(dev, &cpi, nullptr, &cmdpool));
        VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = 16; VKC(vkCreateQueryPool(dev, &qpi, nullptr, &qpool));
    }

    void make_pipeline(const std::string& spv_path) {
        auto raw = read_file(spv_path);
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize = raw.size(); smi.pCode = reinterpret_cast<const uint32_t*>(raw.data());
        VkShaderModule sm; VKC(vkCreateShaderModule(dev, &smi, nullptr, &sm));
        VkDescriptorSetLayoutBinding binds[4]{};
        for (int i = 0; i < 4; ++i) { binds[i].binding = i; binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; binds[i].descriptorCount = 1; binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
        VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dli.bindingCount = 4; dli.pBindings = binds;
        VKC(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC)};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
        VKC(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rsg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO}; rsg.requiredSubgroupSize = req_sg;
        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}; st.stage = VK_SHADER_STAGE_COMPUTE_BIT; st.module = sm; st.pName = "main";
        if (req_sg) st.pNext = &rsg;
        VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; pci.stage = st; pci.layout = pl;
        VKC(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe));
        vkDestroyShaderModule(dev, sm, nullptr);
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
        VKC(vkCreateDescriptorPool(dev, &dpi, nullptr, &dpool));
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dai.descriptorPool = dpool; dai.descriptorSetCount = 1; dai.pSetLayouts = &dsl;
        VKC(vkAllocateDescriptorSets(dev, &dai, &dset));
    }

    VkSemaphore make_timeline_semaphore(uint64_t init_val = 0) {
        VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO}; ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE; ti.initialValue = init_val;
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO}; sci.pNext = &ti;
        VkSemaphore sem{}; VKC(vkCreateSemaphore(dev, &sci, nullptr, &sem)); return sem;
    }

    void bind(VkBuffer A, VkBuffer B, VkBuffer C, VkBuffer D = VK_NULL_HANDLE) {
        VkBuffer arr[4] = {A, B, C, D ? D : C}; VkDescriptorBufferInfo bi[4]; VkWriteDescriptorSet w[4]{};
        for (int i = 0; i < 4; ++i) { bi[i] = {arr[i], 0, VK_WHOLE_SIZE}; w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; w[i].dstSet = dset; w[i].dstBinding = i; w[i].descriptorCount = 1; w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[i].pBufferInfo = &bi[i]; }
        vkUpdateDescriptorSets(dev, 4, w, 0, nullptr);
    }

    Buf alloc(VkDeviceSize size, VkBufferUsageFlags usage, bool host) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bci.size = size; bci.usage = usage;
        Buf o; o.size = size; VKC(vkCreateBuffer(dev, &bci, nullptr, &o.b));
        VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, o.b, &mr); o.alloc_size = mr.size;
        uint32_t best = 0xFFFFFFFFu; int best_score = -100000;
        for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
            if (!(mr.memoryTypeBits & (1u << i))) continue;
            auto fl = mem.memoryTypes[i].propertyFlags; uint32_t hi = mem.memoryTypes[i].heapIndex;
            bool heap_dev = (mem.memoryHeaps[hi].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
            if (host) {
                if (!(fl & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) || !(fl & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) continue;
                int score = heap_dev ? 1 : 1000; // strongly prefer system RAM heap over VRAM heap
                if (score > best_score) { best_score = score; best = i; }
            } else {
                if (fl & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) continue;
                int score = heap_dev ? 1000 : 10;
                if (score > best_score) { best_score = score; best = i; }
            }
        }
        if (best == 0xFFFFFFFFu) {
            for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) if ((mr.memoryTypeBits & (1u << i)) && (!host || (mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) && (host || !(mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))) { best = i; break; }
        }
        if (best == 0xFFFFFFFFu) throw std::runtime_error("No compatible Vulkan memory type");
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize = mr.size; mai.memoryTypeIndex = best;
        VkResult ares = VK_SUCCESS;
        for (int attempt = 0; attempt < 20; ++attempt) {
            ares = vkAllocateMemory(dev, &mai, nullptr, &o.m);
            if (ares != VK_NOT_READY) break;
            Sleep(25);
        }
        VKC(ares); VKC(vkBindBufferMemory(dev, o.b, o.m, 0));
        o.type_idx = best; o.heap_idx = mem.memoryTypes[best].heapIndex; o.heap_flags = mem.memoryHeaps[o.heap_idx].flags;
        cur_alloc += mr.size; peak_alloc = std::max(peak_alloc, cur_alloc);
        heap_cur[o.heap_idx] += mr.size; heap_peak[o.heap_idx] = std::max(heap_peak[o.heap_idx], heap_cur[o.heap_idx]);
        if (host) { VKC(vkMapMemory(dev, o.m, 0, VK_WHOLE_SIZE, 0, &o.mapped)); }
        return o;
    }

    void freebuf(Buf& b) {
        if (b.mapped) { vkUnmapMemory(dev, b.m); b.mapped = nullptr; }
        if (b.b) vkDestroyBuffer(dev, b.b, nullptr); if (b.m) vkFreeMemory(dev, b.m, nullptr);
        if (b.alloc_size) {
            cur_alloc -= std::min<uint64_t>(cur_alloc, b.alloc_size);
            uint64_t& hc = heap_cur[b.heap_idx]; hc -= std::min<uint64_t>(hc, b.alloc_size);
        }
        b.b = VK_NULL_HANDLE; b.m = VK_NULL_HANDLE; b.alloc_size = 0;
    }

    VkCommandBuffer begin() {
        VkCommandBuffer c; VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ai.commandPool = cmdpool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VKC(vkAllocateCommandBuffers(dev, &ai, &c)); VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; VKC(vkBeginCommandBuffer(c, &bi)); return c;
    }
    void submit_wait(VkCommandBuffer c) {
        VKC(vkEndCommandBuffer(c)); VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &c;
        VKC(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE)); VKC(vkQueueWaitIdle(queue));
    }
    void upload(const Buf& dst, const void* p, size_t n) {
        Buf st = alloc((VkDeviceSize)n, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
        memcpy(st.mapped, p, n); VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; mr.memory = st.m; mr.size = VK_WHOLE_SIZE; vkFlushMappedMemoryRanges(dev, 1, &mr);
        VkCommandBuffer c = begin(); VkBufferCopy bc{0, 0, (VkDeviceSize)n}; vkCmdCopyBuffer(c, st.b, dst.b, 1, &bc);
        barrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        submit_wait(c); vkFreeCommandBuffers(dev, cmdpool, 1, &c); freebuf(st);
    }
    void download(const Buf& src, void* p, size_t n) {
        Buf st = alloc((VkDeviceSize)n, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
        VkCommandBuffer c = begin(); barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy bc{0, 0, (VkDeviceSize)n}; vkCmdCopyBuffer(c, src.b, st.b, 1, &bc); submit_wait(c);
        VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; mr.memory = st.m; mr.size = VK_WHOLE_SIZE; vkInvalidateMappedMemoryRanges(dev, 1, &mr);
        memcpy(p, st.mapped, n); vkFreeCommandBuffers(dev, cmdpool, 1, &c); freebuf(st);
    }
    static void barrier(VkCommandBuffer c, VkPipelineStageFlags ss, VkPipelineStageFlags ds, VkAccessFlags sa, VkAccessFlags da) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = sa; mb.dstAccessMask = da;
        vkCmdPipelineBarrier(c, ss, ds, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    void gemm(VkCommandBuffer c, uint32_t M, uint32_t N, uint32_t K) {
        PC pc{M, N, K, sg_per_wg, 0, 0, 0}; vkCmdPushConstants(c, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
        vkCmdDispatch(c, (N + tile_n - 1u) / tile_n, (M + tile_m - 1u) / tile_m, 1);
    }
    VkCommandBuffer record_single(uint32_t M, uint32_t N, uint32_t K, int reps, uint32_t q0) {
        (void)q0;
        VkCommandBuffer c = begin();
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, nullptr);
        for (int i = 0; i < reps; ++i) {
            if (i) barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            gemm(c, M, N, K);
        }
        VKC(vkEndCommandBuffer(c));
        return c;
    }
    static uint32_t q1_of(uint32_t q0) { return q0 + 1; }
    double run_timed(VkCommandBuffer c, uint32_t q0, double* wall_ms_out = nullptr) {
        (void)q0;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &c;
        double t0 = now_s(); VKC(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE)); VKC(vkQueueWaitIdle(queue));
        double wms = (now_s() - t0) * 1000.0;
        if (wall_ms_out) *wall_ms_out = wms;
        return wms;
    }
    uint64_t device_local_current_bytes() const {
        uint64_t s = 0; for (uint32_t h = 0; h < mem.memoryHeapCount; ++h) if (mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) s += heap_cur[h]; return s;
    }
    uint64_t device_local_peak_bytes() const {
        uint64_t s = 0; for (uint32_t h = 0; h < mem.memoryHeapCount; ++h) if (mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) s += heap_peak[h]; return s;
    }
    std::string coop_json() const {
        std::ostringstream os; os << "[";
        for (size_t i = 0; i < coop_props.size(); ++i) { const auto& c = coop_props[i]; if (i) os << ","; os << "{\"M\":" << c.MSize << ",\"N\":" << c.NSize << ",\"K\":" << c.KSize << ",\"scope\":" << (int)c.scope << ",\"atype\":" << (int)c.AType << ",\"btype\":" << (int)c.BType << ",\"ctype\":" << (int)c.CType << ",\"rtype\":" << (int)c.ResultType << "}"; }
        return os.str() + "]";
    }
    std::string heap_json() const {
        std::ostringstream os; os << "[";
        for (uint32_t h = 0; h < mem.memoryHeapCount; ++h) { if (h) os << ","; os << "{\"heap\":" << h << ",\"flags\":" << mem.memoryHeaps[h].flags << ",\"heap_size_bytes\":" << (uint64_t)mem.memoryHeaps[h].size << ",\"current_alloc_bytes\":" << heap_cur[h] << ",\"peak_alloc_bytes\":" << heap_peak[h] << "}"; }
        return os.str() + "]";
    }
};

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : (v.size() % 2 ? v[v.size()/2] : 0.5*(v[v.size()/2-1]+v[v.size()/2])); }
static std::string jarr(const std::vector<double>& v) { std::ostringstream o; o.precision(8); o << std::fixed << "["; for (size_t i=0;i<v.size();++i){if(i)o<<",";o<<v[i];} return o.str()+"]"; }

int main(int argc, char** argv) {
    std::string mode = "single", spv = "gemm_fp16.spv", json_out = "vk_bench.json", match = "discrete", a_path, b_path, out_path, weight_file, manifest_path, scale_file;
    int req_sg_cli = 0, tile_n_cli = 64, tile_m_cli = 64, wg_cli = 512, mma_per_wg_cli = 32;
    int device_index = -1, reps = 20, warmups = 2, runs = 5, M = 7200, N = 3072, K = 3072, active_layers = 30;
    long long budget_bytes = 8LL * 1024 * 1024 * 1024;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i]; auto nx = [&]() -> std::string { return argv[++i]; };
        if (a == "--mode") mode = nx(); else if (a == "--spv") spv = nx(); else if (a == "--json") json_out = nx();
        else if (a == "--device-match") match = nx(); else if (a == "--device-index") device_index = std::stoi(nx());
        else if (a == "--scale-file") scale_file = nx(); else if (a == "--a") a_path = nx(); else if (a == "--b") b_path = nx(); else if (a == "--out") out_path = nx();
        else if (a == "--M") M = std::stoi(nx()); else if (a == "--N") N = std::stoi(nx()); else if (a == "--K") K = std::stoi(nx());
        else if (a == "--reps") reps = std::stoi(nx()); else if (a == "--warmups") warmups = std::stoi(nx()); else if (a == "--runs") runs = std::stoi(nx());
        else if (a == "--weight-file") weight_file = nx(); else if (a == "--manifest") manifest_path = nx(); else if (a == "--budget-bytes") budget_bytes = std::stoll(nx()); else if (a == "--active-layers") active_layers = std::stoi(nx()); else if (a == "--subgroup-size") req_sg_cli = std::stoi(nx()); else if (a == "--tile-n") tile_n_cli = std::stoi(nx()); else if (a == "--workgroups") wg_cli = std::stoi(nx()); else if (a == "--tile-m") tile_m_cli = std::stoi(nx()); else if (a == "--mma-per-wg") mma_per_wg_cli = std::stoi(nx());
    }
    try {
        Bench b; b.req_sg = (uint32_t)req_sg_cli; b.tile_n = (uint32_t)tile_n_cli; b.tile_m = (uint32_t)tile_m_cli; b.init(match, device_index); if (b.tile_n == 128 && b.subgroup_size != 64) throw std::runtime_error("wide tile shader requires subgroup_size=64"); b.make_pipeline(spv);
        VkPhysicalDeviceProperties prop{}; vkGetPhysicalDeviceProperties(b.pdev, &prop);
        std::ostringstream extra;
        // Cooperative matrix capability list (diagnostic JSON).
        extra << ",\"cooperative_matrix_properties\":[";
        for (size_t i = 0; i < b.coop_props.size(); ++i) {
            const auto& c = b.coop_props[i]; if (i) extra << ",";
            extra << "{\"M\":" << c.MSize << ",\"N\":" << c.NSize << ",\"K\":" << c.KSize << ",\"scope\":" << c.scope << ",\"atype\":" << c.AType << ",\"btype\":" << c.BType << ",\"ctype\":" << c.CType << ",\"rtype\":" << c.ResultType << "}";
        }
        extra << "]";

        if (mode == "mma-peak") {
            // M iterations per dispatch, wg_cli workgroups, 32 16x16x16 MMA tiles/WG/iter.
            uint32_t iters = (uint32_t)M;
            VkBufferUsageFlags use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            Buf dA = b.alloc(4096, use, false), dB = b.alloc(4096, use, false), dC = b.alloc((uint64_t)wg_cli * 16384ULL * 4ULL, use, false);
            std::vector<uint16_t> z(2048, 0x3c00); b.upload(dA, z.data(), z.size()*2); b.upload(dB, z.data(), z.size()*2); b.bind(dA.b, dB.b, dC.b);
            VkCommandBuffer c = b.begin();
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, b.pipe); vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, b.pl, 0, 1, &b.dset, 0, nullptr);
            for (int i = 0; i < reps; ++i) { if (i) Bench::barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT); PC pc{iters,0,0,0,0,0,0}; vkCmdPushConstants(c, b.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc); vkCmdDispatch(c, (uint32_t)wg_cli, 1, 1); }
            VKC(vkEndCommandBuffer(c));
            std::vector<double> ms;
            for (int i = 0; i < warmups; ++i) { double w; b.run_timed(c, 0, &w); }
            for (int i = 0; i < runs; ++i) { double w; b.run_timed(c, 0, &w); ms.push_back(w / reps); }
            double med = median(ms); double flops = (double)wg_cli * (double)mma_per_wg_cli * iters * (2.0*16*16*16);
            std::ofstream o(json_out); o.precision(8); o << "{\"mode\":\"mma_peak\",\"device\":\"" << prop.deviceName << "\",\"workgroups\":" << wg_cli << ",\"iters\":" << iters << ",\"ms_values\":" << jarr(ms) << ",\"median_ms\":" << med << ",\"tflops\":" << (flops/(med*1e-3)/1e12) << "}\n";
            return 0;
        }
        if (mode == "fill") {
            Buf dC = b.alloc(64 * 64 * 4ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false);
            b.bind(dC.b, dC.b, dC.b);
            VkCommandBuffer c = b.begin(); vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, b.pipe); vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, b.pl, 0, 1, &b.dset, 0, nullptr);
            PC pc{64,64,16,4,0,0,0}; vkCmdPushConstants(c, b.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc); vkCmdDispatch(c, 64, 1, 1); b.submit_wait(c);
            std::vector<uint8_t> outc(64*64*4); b.download(dC, outc.data(), outc.size()); float* f=(float*)outc.data();
            std::ofstream o(json_out); o << "{\"device\":\"" << prop.deviceName << "\",\"c0\":" << f[0] << ",\"c1\":" << f[1] << ",\"c100\":" << f[100] << "}\n"; return 0;
        }
        if (mode == "info") {
            std::ofstream o(json_out); o << "{\"device\":\"" << prop.deviceName << "\",\"subgroup_size\":" << b.subgroup_size << ",\"coop_props\":" << b.coop_json() << ",\"heaps\":" << b.heap_json() << "}\n";
            std::cout << "info written\n"; return 0;
        }
        if (mode == "int8-single") {
            if (K % 16) throw std::runtime_error("K must be a multiple of 16");
            auto A = read_file(a_path), B = read_file(b_path), S = read_file(scale_file);
            if (A.size() != (size_t)M * K * 2 || B.size() != (size_t)K * N) throw std::runtime_error("A/int8-B file byte size mismatch");
            VkBufferUsageFlags use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            Buf dA = b.alloc(M * K * 2ULL, use, false), dB = b.alloc(K * N, use, false), dC = b.alloc((uint64_t)M * N * 4ULL, use, false), dS = b.alloc(S.size(), use, false);
            b.upload(dA, A.data(), A.size()); b.upload(dB, B.data(), B.size()); b.upload(dS, S.data(), S.size());
            b.bind(dA.b, dB.b, dC.b, dS.b);
            VkCommandBuffer cmd = b.record_single(M, N, K, reps, 0);
            std::vector<double> gms, wms;
            for (int i = 0; i < warmups; ++i) { double wm; b.run_timed(cmd, 0, &wm); }
            for (int i = 0; i < runs; ++i) { double wm; double gm = b.run_timed(cmd, 0, &wm); gms.push_back(gm / reps); wms.push_back(wm / reps); }
            double med = median(gms);
            double flops = 2.0 * M * N * K;
            uint64_t dl_cur = b.device_local_current_bytes(), dl_peak = b.device_local_peak_bytes();
            std::ofstream o(json_out); o.precision(8);
            o << "{\n  \"mode\":\"int8_single_gemm\",\"device\":\"" << prop.deviceName << "\",\"subgroup_size\":" << b.subgroup_size
              << ",\"M\":" << M << ",\"N\":" << N << ",\"K\":" << K << ",\"reps\":" << reps
              << ",\"per_gemm_wall_batch_ms\":{\"median\":" << med << ",\"values\":" << jarr(gms) << "}"
              << ",\"per_gemm_wall_ms\":" << jarr(wms) << ",\"tflops_median\":" << (flops / (med * 1e-3) / 1e12)
              << ",\"device_local_allocated_current_bytes\":" << dl_cur << ",\"device_local_allocated_peak_bytes\":" << dl_peak << "\n}\n";
            if (!out_path.empty()) { std::vector<uint8_t> outc((size_t)M * N * 4); b.download(dC, outc.data(), outc.size()); std::ofstream f(out_path, std::ios::binary); f.write((const char*)outc.data(), outc.size()); }
            std::cout << "int8-single median ms " << med << " TFLOPS " << (flops / (med * 1e-3) / 1e12) << "\n";
            return 0;
        }
        if (mode == "single") {
            if (K % 16) throw std::runtime_error("K must be a multiple of 16");
            auto A = read_file(a_path), B = read_file(b_path);
            if (A.size() != (size_t)M * K * 2 || B.size() != (size_t)K * N * 2) throw std::runtime_error("A/B file byte size mismatch");
            VkBufferUsageFlags use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            Buf dA = b.alloc(M * K * 2ULL, use, false), dB = b.alloc(K * N * 2ULL, use, false), dC = b.alloc((uint64_t)M * N * 4ULL, use, false);
            b.upload(dA, A.data(), A.size()); b.upload(dB, B.data(), B.size()); b.bind(dA.b, dB.b, dC.b);
            VkCommandBuffer cmd = b.record_single(M, N, K, reps, 0);
            std::vector<double> gms, wms;
            for (int i = 0; i < warmups; ++i) { double wm; b.run_timed(cmd, 0, &wm); }
            for (int i = 0; i < runs; ++i) { double wm; double gm = b.run_timed(cmd, 0, &wm); gms.push_back(gm / reps); wms.push_back(wm / reps); }
            double med = median(gms);
            double flops = 2.0 * M * N * K;
            std::vector<uint8_t> outc((size_t)M * N * 4); b.download(dC, outc.data(), outc.size());
            if (!out_path.empty()) { FILE* f = fopen(out_path.c_str(), "wb"); fwrite(outc.data(), 1, outc.size(), f); fclose(f); }
            uint64_t dl_cur = b.device_local_current_bytes(), dl_peak = b.device_local_peak_bytes();
            std::ofstream o(json_out); o.precision(8);
            o << "{\n  \"mode\":\"single_gemm\",\"device\":\"" << prop.deviceName << "\",\"subgroup_size\":" << b.subgroup_size
              << ",\"M\":" << M << ",\"N\":" << N << ",\"K\":" << K << ",\"reps\":" << reps << ",\"per_gemm_wall_batch_ms\":{\"median\":" << med << ",\"values\":" << jarr(gms) << "}"
              << ",\"per_gemm_wall_ms\":" << jarr(wms) << ",\"tflops_median\":" << (flops / (med * 1e-3) / 1e12)
              << ",\"device_local_allocated_current_bytes\":" << dl_cur << ",\"device_local_allocated_peak_bytes\":" << dl_peak
              << ",\"heap_budget_bytes\":" << budget_bytes << ",\"heap_budget_pass\":" << (dl_peak <= (uint64_t)budget_bytes ? "true" : "false")
              << ",\"heaps\":" << b.heap_json() << extra.str() << "\n}\n";
            std::cout << "single median ms " << med << " TFLOPS " << (flops / (med * 1e-3) / 1e12) << "\n";
        } else if (mode == "stream") {
            std::ifstream mf(manifest_path); std::string magic; int nl = 0; mf >> magic >> nl; if (magic != "VKDIT1") throw std::runtime_error("Bad manifest");
            std::vector<LayerMeta> layers(nl);
            char kind; while (mf >> kind) {
                if (kind == 'L') { int i; mf >> i >> layers[i].file_off >> layers[i].bytes; }
                else if (kind == 'O') { int li; OpMeta o; mf >> li >> o.slot >> o.N >> o.K >> o.rel >> o.bytes; layers[li].ops.push_back(o); }
            }
            for (int i = 0; i < nl; ++i) { if (layers[i].ops.size() != 6) throw std::runtime_error("Layer op count != 6"); std::sort(layers[i].ops.begin(), layers[i].ops.end(), [](const OpMeta& a, const OpMeta& b){ return a.slot < b.slot; }); }
            // Create host-visible source buffers in system RAM heap (not device-local heap).
            std::vector<Buf> hsrc(nl);
            FILE* wf = fopen(weight_file.c_str(), "rb"); if (!wf) throw std::runtime_error("Cannot open weight file");
            for (int i = 0; i < nl; ++i) {
                hsrc[i] = b.alloc(layers[i].bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
                _fseeki64(wf, (__int64)layers[i].file_off, SEEK_SET);
                if (fread(hsrc[i].mapped, 1, (size_t)layers[i].bytes, wf) != (size_t)layers[i].bytes) throw std::runtime_error("Weight layer read failed");
                VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; mr.memory = hsrc[i].m; mr.size = VK_WHOLE_SIZE; vkFlushMappedMemoryRanges(b.dev, 1, &mr);
            }
            fclose(wf);
            uint64_t maxAB = 0, maxC = 0, maxW = 0; double total_flops = 0, total_dma_bytes = 0;
            for (int step = 0; step < 6; ++step) {
                uint32_t m = step == 0 ? 7200 : 2400;
                for (int l = 0; l < active_layers; ++l) for (auto& o : layers[l % nl].ops) {
                    maxAB = std::max<uint64_t>(maxAB, (uint64_t)m * o.K * 2); maxC = std::max<uint64_t>(maxC, (uint64_t)m * o.N * 4); maxW = std::max<uint64_t>(maxW, o.bytes);
                    total_flops += 2.0 * m * o.N * o.K; total_dma_bytes += o.bytes;
                }
            }
            VkBufferUsageFlags use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            Buf dA = b.alloc(maxAB, use, false), dB = b.alloc(maxW, use, false), dC = b.alloc(maxC, use, false);
            std::vector<uint16_t> rnd(maxAB / 2);
            uint32_t seed = 12345; for (auto& x : rnd) { seed = seed * 1664525u + 1013904223u; uint32_t mant = (seed >> 8) & 1023u, ex = 1u + (seed % 14u); x = (uint16_t)((ex << 10) | mant); }
            b.upload(dA, rnd.data(), rnd.size() * 2); b.upload(dB, rnd.data(), std::min<size_t>(rnd.size() * 2, maxW)); b.bind(dA.b, dB.b, dC.b);

            auto record_chunk = [&](bool do_stream, int step, int l0, int l1, uint32_t q0) {
                (void)q0;
                VkCommandBuffer c = b.begin();
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, b.pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, b.pl, 0, 1, &b.dset, 0, nullptr);
                uint32_t m = step == 0 ? 7200 : 2400;
                bool first = true;
                for (int l = l0; l < l1; ++l) for (auto& o : layers[l % nl].ops) {
                    if (do_stream) {
                        if (!first) Bench::barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                        VkBufferCopy bc{o.rel, 0, o.bytes};
                        vkCmdCopyBuffer(c, hsrc[l % nl].b, dB.b, 1, &bc);
                        Bench::barrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
                    } else if (!first) {
                        Bench::barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                    }
                    b.gemm(c, m, o.N, o.K);
                    first = false;
                }
                VKC(vkEndCommandBuffer(c));
                return c;
            };
            // Small host-scheduled chunks (5 logical layers per submit) stay well below Windows TDR limits.
            std::vector<VkCommandBuffer> cc, sc;
            for (int st = 0; st < 6; ++st) {
                for (int l0 = 0; l0 < active_layers; l0 += 5) {
                    int l1 = std::min(active_layers, l0 + 5);
                    cc.push_back(record_chunk(false, st, l0, l1, 2));
                    sc.push_back(record_chunk(true, st, l0, l1, 0));
                }
            }
            auto run_steps = [&](std::vector<VkCommandBuffer>& cmds) {
                double t0 = now_s();
                for (auto c : cmds) {
                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &c;
                    VKC(vkQueueSubmit(b.queue, 1, &si, VK_NULL_HANDLE)); VKC(vkQueueWaitIdle(b.queue));
                }
                return (now_s() - t0) * 1000.0;
            };
            std::vector<double> cg, sw;
            for (int i = 0; i < warmups; ++i) { run_steps(cc); }
            for (int i = 0; i < runs; ++i) { cg.push_back(run_steps(cc)); }
            for (int i = 0; i < warmups; ++i) { run_steps(sc); }
            for (int i = 0; i < runs; ++i) { sw.push_back(run_steps(sc)); }
            double cmed = median(cg), smed = median(sw); uint64_t host_unique_bytes = 0; for (int i=0;i<nl;++i) host_unique_bytes += layers[i].bytes;
            uint64_t dl_cur = b.device_local_current_bytes(), dl_peak = b.device_local_peak_bytes();
            std::ofstream o(json_out); o.precision(8);
            o << "{\n  \"mode\":\"dit_linear_6step_schedule\",\"device\":\"" << prop.deviceName << "\",\"subgroup_size\":" << b.subgroup_size
              << ",\"dit_gemm_ops_per_6steps\":" << (active_layers * 36) << ",\"logical_layers\":" << active_layers << ",\"unique_source_layers\":" << nl << ",\"prefix_M\":7200,\"body_M\":2400"
              << ",\"compute_only_synthetic_weights\":{\"wall_ms_median\":" << cmed << ",\"wall_ms_values\":" << jarr(cg) << ",\"tflops\":" << (total_flops/(cmed*1e-3)/1e12) << "}"
              << ",\"weight_streamed_from_host_pool\":{\"wall_ms_median\":" << smed << ",\"wall_ms_values\":" << jarr(sw) << ",\"tflops\":" << (total_flops/(smed*1e-3)/1e12) << ",\"host_to_device_bytes\":" << (uint64_t)total_dma_bytes << ",\"effective_dma_gbps\":" << (total_dma_bytes/(smed*1e-3)/1e9) << "}"
              << ",\"host_source_unique_weight_bytes\":" << host_unique_bytes
              << ",\"device_local_allocated_current_bytes\":" << dl_cur << ",\"device_local_allocated_peak_bytes\":" << dl_peak
              << ",\"heap_budget_bytes\":" << budget_bytes << ",\"heap_budget_pass\":" << (dl_peak <= (uint64_t)budget_bytes ? "true" : "false")
              << ",\"timing_basis\":\"CPU wall sum of 5-layer chunk submissions with queueWaitIdle each\""
              << ",\"scope_note\":\"Linear GEMM schedule only: excludes LQ conv, attention, norms, residuals, FlashDecoder; compute-only reuses synthetic weights. Not a full B1 inference result.\""
              << ",\"heaps\":" << b.heap_json() << extra.str() << "\n}\n";
            std::cout << "compute 6step ms " << cmed << " stream 6step ms " << smed << " DL peak MiB " << dl_peak / 1048576.0 << "\n";
        }
        vkDeviceWaitIdle(b.dev); return 0;
    } catch (const std::exception& e) {
        std::ofstream o(json_out); o << "{\"error\":\"" << e.what() << "\",\"mode\":\"" << mode << "\"}\n";
        fprintf(stderr, "FATAL: %s\n", e.what()); return 2;
    }
}
