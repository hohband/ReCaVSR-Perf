// Minimal Vulkan 1.3 runtime for the ReCaVSR executor: dynamic vulkan-1.dll loading, device and
// queue setup, device-local + host-pinned memory, SPIR-V pipelines, push constants, timestamps.
#pragma once
#define VK_NO_PROTOTYPES
#define NOMINMAX
#include <windows.h>
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define VKCHK(x)                                                                        \
    do {                                                                                \
        VkResult r_ = (x);                                                              \
        if (r_ != VK_SUCCESS) {                                                         \
            fprintf(stderr, "Vulkan error %d at %s:%d\n", (int)r_, __FILE__, __LINE__);  \
            exit(2);                                                                    \
        }                                                                               \
    } while (0)

struct VkApi {
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
    PFN_vkCreateInstance vkCreateInstance;
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceProperties2 vkGetPhysicalDeviceProperties2;
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties;
    PFN_vkGetPhysicalDeviceFeatures2 vkGetPhysicalDeviceFeatures2;
    PFN_vkCreateDevice vkCreateDevice;
    PFN_vkDestroyDevice vkDestroyDevice;
    PFN_vkDestroyInstance vkDestroyInstance;
    PFN_vkGetDeviceQueue vkGetDeviceQueue;
    PFN_vkCreateCommandPool vkCreateCommandPool;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer;
    PFN_vkEndCommandBuffer vkEndCommandBuffer;
    PFN_vkQueueSubmit vkQueueSubmit;
    PFN_vkQueueSubmit2 vkQueueSubmit2;
    PFN_vkResetCommandBuffer vkResetCommandBuffer;
    PFN_vkCreateBuffer vkCreateBuffer;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements;
    PFN_vkAllocateMemory vkAllocateMemory;
    PFN_vkBindBufferMemory vkBindBufferMemory;
    PFN_vkGetBufferDeviceAddress vkGetBufferDeviceAddress;
    PFN_vkMapMemory vkMapMemory;
    PFN_vkUnmapMemory vkUnmapMemory;
    PFN_vkFreeMemory vkFreeMemory;
    PFN_vkDestroyBuffer vkDestroyBuffer;
    PFN_vkCreateShaderModule vkCreateShaderModule;
    PFN_vkDestroyShaderModule vkDestroyShaderModule;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout;
    PFN_vkCreateComputePipelines vkCreateComputePipelines;
    PFN_vkDestroyPipeline vkDestroyPipeline;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout;
    PFN_vkCmdBindPipeline vkCmdBindPipeline;
    PFN_vkCmdPushConstants vkCmdPushConstants;
    PFN_vkCmdDispatch vkCmdDispatch;
    PFN_vkCmdCopyBuffer vkCmdCopyBuffer;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets;
    PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier;
    PFN_vkCreateQueryPool vkCreateQueryPool;
    PFN_vkDestroyQueryPool vkDestroyQueryPool;
    PFN_vkCmdResetQueryPool vkCmdResetQueryPool;
    PFN_vkCmdWriteTimestamp vkCmdWriteTimestamp;
    PFN_vkGetQueryPoolResults vkGetQueryPoolResults;
    PFN_vkCreateFence vkCreateFence;
    PFN_vkDestroyFence vkDestroyFence;
    PFN_vkWaitForFences vkWaitForFences;
    PFN_vkResetFences vkResetFences;
    PFN_vkCreateSemaphore vkCreateSemaphore;
    PFN_vkDestroySemaphore vkDestroySemaphore;
    PFN_vkDeviceWaitIdle vkDeviceWaitIdle;
    PFN_vkQueueWaitIdle vkQueueWaitIdle;
    PFN_vkFreeCommandBuffers vkFreeCommandBuffers;
    PFN_vkDestroyCommandPool vkDestroyCommandPool;
    PFN_vkEnumerateInstanceExtensionProperties vkEnumerateInstanceExtensionProperties;
    PFN_vkEnumerateDeviceExtensionProperties vkEnumerateDeviceExtensionProperties;
    PFN_vkCmdFillBuffer vkCmdFillBuffer;
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout;
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool;
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout;
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool;

    template <class T>
    T proc(const char* name) {
        return reinterpret_cast<T>(vkGetInstanceProcAddr(VK_NULL_HANDLE, name));
    }
    void loadInstance(VkInstance inst) {
#define L(x) x = reinterpret_cast<PFN_##x>(vkGetInstanceProcAddr(inst, #x))
        L(vkEnumeratePhysicalDevices); L(vkGetPhysicalDeviceProperties);
        L(vkGetPhysicalDeviceProperties2); L(vkGetPhysicalDeviceMemoryProperties);
        L(vkGetPhysicalDeviceQueueFamilyProperties); L(vkGetPhysicalDeviceFeatures2);
        L(vkCreateDevice); L(vkDestroyInstance); L(vkEnumerateDeviceExtensionProperties); L(vkEnumerateInstanceExtensionProperties);
        vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
#undef L
    }
    template <class T>
    T dproc(VkDevice dev, const char* name) {
        return reinterpret_cast<T>(vkGetInstanceProcAddr(reinterpret_cast<VkInstance>(dev), name));
    }

    bool load() {
        HMODULE lib = LoadLibraryA("vulkan-1.dll");
        if (!lib) { fprintf(stderr, "vulkan-1.dll not found\n"); return false; }
        vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
            reinterpret_cast<void*>(GetProcAddress(lib, "vkGetInstanceProcAddr")));
        if (!vkGetInstanceProcAddr) return false;
#define L(x) x = proc<PFN_##x>(#x)
        L(vkCreateInstance);
#undef L
        return true;
    }
    void loadDevice(VkDevice dev, VkInstance inst) {
        auto gpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(vkGetInstanceProcAddr(inst, "vkGetDeviceProcAddr"));
        if (!gpa) { fprintf(stderr, "vkGetDeviceProcAddr unavailable\n"); exit(2); }
#define L(x) x = reinterpret_cast<PFN_##x>(gpa(dev, #x))
        L(vkDestroyDevice); L(vkGetDeviceQueue); L(vkCreateCommandPool); L(vkAllocateCommandBuffers);
        L(vkBeginCommandBuffer); L(vkEndCommandBuffer); L(vkQueueSubmit); L(vkQueueSubmit2);
        L(vkResetCommandBuffer); L(vkCreateBuffer); L(vkGetBufferMemoryRequirements);
        L(vkAllocateMemory); L(vkBindBufferMemory); L(vkGetBufferDeviceAddress); L(vkMapMemory);
        L(vkUnmapMemory); L(vkFreeMemory); L(vkDestroyBuffer); L(vkCreateShaderModule);
        L(vkDestroyShaderModule); L(vkCreatePipelineLayout); L(vkCreateComputePipelines);
        L(vkDestroyPipeline); L(vkDestroyPipelineLayout); L(vkCmdBindPipeline); L(vkCmdPushConstants);
        L(vkCmdDispatch); L(vkCmdCopyBuffer); L(vkCmdPipelineBarrier); L(vkCreateQueryPool);
        L(vkDestroyQueryPool); L(vkCmdResetQueryPool); L(vkCmdWriteTimestamp); L(vkGetQueryPoolResults);
        L(vkCreateFence); L(vkDestroyFence); L(vkWaitForFences); L(vkResetFences);
        L(vkCreateSemaphore); L(vkDestroySemaphore); L(vkDeviceWaitIdle); L(vkQueueWaitIdle);
        L(vkFreeCommandBuffers); L(vkDestroyCommandPool);
        L(vkCmdFillBuffer);
L(vkCmdBindDescriptorSets); L(vkEnumerateInstanceExtensionProperties); L(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR);
        L(vkCreateDescriptorSetLayout); L(vkCreateDescriptorPool); L(vkAllocateDescriptorSets);
        L(vkUpdateDescriptorSets); L(vkDestroyDescriptorSetLayout); L(vkDestroyDescriptorPool);
#undef L
    }
};

struct Pipeline;
struct VkContext {
    VkApi api;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties memProps{};
    VkPhysicalDeviceDriverProperties driverProps{};
    std::vector<VkQueueFamilyProperties> qf;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue computeQueue = VK_NULL_HANDLE, transferQueue = VK_NULL_HANDLE;
    uint32_t computeFamily = 0, transferFamily = 0;
    float timestampPeriodNs = 0;
    bool coopmat = false, timeline = false;
    VkPhysicalDeviceVulkan11Properties subgroups{};
    VkPhysicalDeviceVulkan12Properties props12{};

    std::vector<const char*> deviceExtensions;
    std::vector<const char*> layers;

    bool init(bool preferDiscrete = true, const char* deviceNameSubstr = nullptr) {
        if (!api.load()) return false;
        std::vector<const char*> instExt;
        // Only VK_KHR_get_physical_device_properties2 is needed for Vulkan 1.0; with 1.3 it is core.
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "recavsr_vk";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo = &app;
        VKCHK(api.vkCreateInstance(&ci, nullptr, &instance));
        api.loadInstance(instance);
        uint32_t nd = 0;
        VKCHK(api.vkEnumeratePhysicalDevices(instance, &nd, nullptr));
        std::vector<VkPhysicalDevice> devs(nd);
        VKCHK(api.vkEnumeratePhysicalDevices(instance, &nd, devs.data()));
        for (size_t di = 0; di < devs.size(); di++) {
            VkPhysicalDevice d = devs[di];
            VkPhysicalDeviceProperties p;
            api.vkGetPhysicalDeviceProperties(d, &p);
            printf("[vk] device %d: %s (api %u.%u.%u, driver 0x%x, type %u)\n", di,
                   p.deviceName, VK_VERSION_MAJOR(p.apiVersion), VK_VERSION_MINOR(p.apiVersion),
                   VK_VERSION_PATCH(p.apiVersion), p.driverVersion, (int)p.deviceType);
            if (deviceNameSubstr && !strstr(p.deviceName, deviceNameSubstr)) continue;
            if (physical == VK_NULL_HANDLE) physical = d;
            else if (preferDiscrete && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) physical = d;
        }
        if (physical == VK_NULL_HANDLE) return false;
        api.vkGetPhysicalDeviceProperties(physical, &props);
        api.vkGetPhysicalDeviceMemoryProperties(physical, &memProps);
        uint32_t nq = 0;
        api.vkGetPhysicalDeviceQueueFamilyProperties(physical, &nq, nullptr);
        qf.resize(nq);
        api.vkGetPhysicalDeviceQueueFamilyProperties(physical, &nq, qf.data());
        for (uint32_t i = 0; i < nq; i++)
            printf("[vk] queue family %u: flags=0x%x count=%u\n", i, qf[i].queueFlags, qf[i].queueCount);
        for (uint32_t i = 0; i < memProps.memoryHeapCount; i++)
            printf("[vk] heap %u: %.2f GiB flags=0x%x\n", i, memProps.memoryHeaps[i].size / 1073741824.0,
                   memProps.memoryHeaps[i].flags);
        for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
            printf("[vk] memory type %u: flags=0x%x heap=%u\n", i, memProps.memoryTypes[i].propertyFlags,
                   memProps.memoryTypes[i].heapIndex);
        // features
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        f2.pNext = &f11; f11.pNext = &f12; f12.pNext = &f13; f13.pNext = &cm; cm.pNext = &drv;
        VkPhysicalDeviceProperties2 pp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        VkPhysicalDeviceVulkan11Properties p11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
        VkPhysicalDeviceVulkan12Properties p12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
        pp2.pNext = &p11;
        p11.pNext = &p12;
        api.vkGetPhysicalDeviceProperties2(physical, &pp2);
        props12 = p12;
        api.vkGetPhysicalDeviceFeatures2(physical, &f2);
        driverProps = drv;
        subgroups = p11;
        timestampPeriodNs = props.limits.timestampPeriod;
        printf("[vk] driver %s %s | timelineSemaphore=%d bufferDeviceAddress=%d coopmat=%d coopmatRobust=%d "
               "shaderFloat16=%d shaderInt64=%d shaderInt8=%d maxPushConstants=%u maxStorageBufferRange=%u "
               "maxComputeSharedMemorySize=%u maxWorkGroupInvocations=%u subgroupSize=%u "
               "supportedOperations=0x%x maxMemoryAllocCount=%u\n",
               drv.driverName, drv.driverInfo, (int)f12.timelineSemaphore, (int)f12.bufferDeviceAddress,
               (int)cm.cooperativeMatrix, (int)cm.cooperativeMatrixRobustBufferAccess, (int)f12.shaderFloat16,
               (int)f2.features.shaderInt64, (int)f12.shaderInt8, props.limits.maxPushConstantsSize,
               props.limits.maxStorageBufferRange, props.limits.maxComputeSharedMemorySize,
               props.limits.maxComputeWorkGroupInvocations, subgroups.subgroupSize,
               (unsigned)subgroups.subgroupSupportedOperations, props.limits.maxMemoryAllocationCount);
        printf("[vk] maxComputeWorkGroupSize=%u,%u,%u maxPerStageStorageBuffers=%u timestampPeriod=%g ns "
               "maxStorageBufferRange=%u maxMemoryAllocationSize=%zu MiB\n",
               props.limits.maxComputeWorkGroupSize[0], props.limits.maxComputeWorkGroupSize[1],
               props.limits.maxComputeWorkGroupSize[2], props.limits.maxPerStageDescriptorStorageBuffers,
               timestampPeriodNs, props.limits.maxStorageBufferRange, (size_t)(subgroups.maxMemoryAllocationSize >> 20));
        // cooperative matrix properties
        if (cm.cooperativeMatrix) {
                uint32_t nc = 0;
            auto getProps = api.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR;
            if (getProps) {
                        getProps(physical, &nc, nullptr);
                std::vector<VkCooperativeMatrixPropertiesKHR> cps(nc, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
                getProps(physical, &nc, cps.data());
                for (auto& c : cps)
                    printf("[vk] coopmat: Atype=%d Btype=%d Ctype=%d Rtype=%d M=%u N=%u K=%u scope=%u saturating=%d\n",
                           (int)c.AType, (int)c.BType, (int)c.CType, (int)c.ResultType, c.MSize, c.NSize, c.KSize,
                           (int)c.scope, (int)c.saturatingAccumulation);
            }
        }
        coopmat = cm.cooperativeMatrix != 0;
        timeline = f12.timelineSemaphore != 0;
        // queue families: compute (first with COMPUTE), transfer-only if exists
        computeFamily = 0;
        for (uint32_t i = 0; i < nq; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { computeFamily = i; break; }
        transferFamily = computeFamily;
        for (uint32_t i = 0; i < nq; i++)
            if ((qf[i].queueFlags & VK_QUEUE_TRANSFER_BIT) && !(qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) { transferFamily = i; break; }
        printf("[vk] compute family %u, transfer family %u\n", computeFamily, transferFamily);
        // device
        std::vector<const char*> exts;
        uint32_t next = 0;
        VKCHK(api.vkEnumerateDeviceExtensionProperties(physical, nullptr, &next, nullptr));
        std::vector<VkExtensionProperties> dext(next);
        VKCHK(api.vkEnumerateDeviceExtensionProperties(physical, nullptr, &next, dext.data()));
        auto hasExt = [&](const char* n) { for (auto& e : dext) if (!strcmp(e.extensionName, n)) return true; return false; };
        if (cm.cooperativeMatrix && hasExt("VK_KHR_cooperative_matrix")) exts.push_back("VK_KHR_cooperative_matrix");
        else if (cm.cooperativeMatrix) { fprintf(stderr, "cooperative matrix extension name not listed\n"); }
        if (hasExt("VK_EXT_memory_budget")) printf("[vk] VK_EXT_memory_budget present\n");
        printf("[vk] extensions enabled: %zu\n", exts.size());
        VkDeviceQueueCreateInfo qcis[2];
        float prio = 1.f;
        qcis[0] = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qcis[0].queueFamilyIndex = computeFamily; qcis[0].queueCount = 1; qcis[0].pQueuePriorities = &prio;
        qcis[1] = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qcis[1].queueFamilyIndex = transferFamily; qcis[1].queueCount = 1; qcis[1].pQueuePriorities = &prio;
        uint32_t nqci = (transferFamily != computeFamily) ? 2 : 1;
        VkPhysicalDeviceFeatures2 df2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        VkPhysicalDeviceVulkan11Features df11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceVulkan12Features df12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        df12.shaderFloat16 = VK_TRUE;
        df2.features.shaderInt64 = VK_TRUE;
        df12.shaderInt8 = VK_TRUE;
        VkPhysicalDeviceVulkan13Features df13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR dcm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        dcm.cooperativeMatrix = cm.cooperativeMatrix ? VK_TRUE : VK_FALSE;
        df12.timelineSemaphore = timeline ? VK_TRUE : VK_FALSE;
        df12.bufferDeviceAddress = VK_TRUE;
        df13.synchronization2 = VK_TRUE;
        df2.pNext = &df11; df11.pNext = &df12; df12.pNext = &df13; df13.pNext = &dcm;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = nqci; dci.pQueueCreateInfos = qcis;
        dci.enabledExtensionCount = (uint32_t)exts.size(); dci.ppEnabledExtensionNames = exts.data();
        dci.pNext = &df2;
        VKCHK(api.vkCreateDevice(physical, &dci, nullptr, &device));
        api.loadDevice(device, instance);
        api.vkGetDeviceQueue(device, computeFamily, 0, &computeQueue);
        if (nqci == 2) api.vkGetDeviceQueue(device, transferFamily, 0, &transferQueue);
        return true;
    }

    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    static constexpr int NBIND = 10;
    void createDescriptors() {
        VkDescriptorSetLayoutBinding b[NBIND];
        for (int i = 0; i < NBIND; i++) {
            b[i] = {uint32_t(i), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo sli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sli.bindingCount = NBIND; sli.pBindings = b;
        VKCHK(api.vkCreateDescriptorSetLayout(device, &sli, nullptr, &setLayout));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NBIND * 8};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 8; pi.poolSizeCount = 1; pi.pPoolSizes = &ps;
        VKCHK(api.vkCreateDescriptorPool(device, &pi, nullptr, &descPool));
    }
    VkDescriptorSet makeSet(std::vector<VkBuffer> bufs) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = descPool; ai.descriptorSetCount = 1; ai.pSetLayouts = &setLayout;
        VkDescriptorSet set;
        VKCHK(api.vkAllocateDescriptorSets(device, &ai, &set));
        std::vector<VkWriteDescriptorSet> writes;
        std::vector<VkDescriptorBufferInfo> infos(bufs.size());
        for (size_t i = 0; i < bufs.size(); i++) {
            if (!bufs[i]) continue;
            infos[i] = {bufs[i], 0, VK_WHOLE_SIZE};
            writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET});
            writes.back().dstSet = set;
            writes.back().dstBinding = (uint32_t)i;
            writes.back().descriptorCount = 1;
            writes.back().descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes.back().pBufferInfo = &infos[i];
        }
        api.vkUpdateDescriptorSets(device, (uint32_t)writes.size(), writes.data(), 0, nullptr);
        return set;
    }

    VkCommandBuffer scratchCb = VK_NULL_HANDLE;
    VkFence scratchFence = VK_NULL_HANDLE;
    VkCommandPool scratchPool = VK_NULL_HANDLE;
    void initScratch();
    void oneShot(Pipeline* p, VkDescriptorSet set, const void* push, size_t pushSize, uint32_t x, uint32_t y, uint32_t z);
    void copyOnce(VkBuffer src, VkBuffer dst, VkDeviceSize srcOff, VkDeviceSize dstOff, VkDeviceSize bytes);
    uint32_t findMemory(uint32_t flags, uint32_t heapMask = 0xFFFFFFFF) const {
        for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
            if ((memProps.memoryTypes[i].propertyFlags & flags) == flags &&
                (heapMask & (1u << memProps.memoryTypes[i].heapIndex)))
                return i;
        return UINT32_MAX;
    }

    struct Buffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        void* mapped = nullptr;
        uint64_t addr = 0;
        size_t size = 0;
    };

    Buffer createBuffer(size_t size, VkBufferUsageFlags usage, uint32_t memFlags, bool bindAddr = true) {
        Buffer b;
        b.size = size;
        if (getenv("VK_TRACE_ALLOC")) fprintf(stderr, "[alloc] %.1f MiB flags 0x%x usage 0x%x\n", size / 1048576.0, memFlags, (unsigned)usage);
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = size;
        bi.usage = usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (bindAddr) bi.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VKCHK(api.vkCreateBuffer(device, &bi, nullptr, &b.buffer));
        VkMemoryRequirements req;
        api.vkGetBufferMemoryRequirements(device, b.buffer, &req);
        uint32_t type = findMemory(memFlags | (req.memoryTypeBits ? 0 : 0));
        // find a type matching both the requested flags and the buffer's bits
        uint32_t chosen = UINT32_MAX;
        for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
            if ((req.memoryTypeBits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & memFlags) == memFlags) { chosen = i; break; }
        if (chosen == UINT32_MAX) { fprintf(stderr, "no memory type for flags 0x%x\n", memFlags); exit(2); }
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = chosen;
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        if (bindAddr) ai.pNext = &afi;
        VkResult ar = api.vkAllocateMemory(device, &ai, nullptr, &b.memory);
        if (ar != VK_SUCCESS) {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT bud{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
            VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
            mp2.pNext = &bud;
            auto fnMp2 = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(api.vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceMemoryProperties2"));
            if (fnMp2) fnMp2(physical, &mp2); else bud.heapUsage[0] = bud.heapBudget[0] = 0;
            fprintf(stderr, "[vk] vkAllocateMemory failed (%d) for %.1f MiB (flags 0x%x, type %u); heap usage %.2f / budget %.2f GiB\n", (int)ar,
                    req.size / 1048576.0, memFlags, chosen, bud.heapUsage[0] / 1073741824.0, bud.heapBudget[0] / 1073741824.0);
            exit(2);
        }
        VKCHK(api.vkBindBufferMemory(device, b.buffer, b.memory, 0));
        if (memFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
            VKCHK(api.vkMapMemory(device, b.memory, 0, size, 0, &b.mapped));
        }
        if (bindAddr) {
            VkBufferDeviceAddressInfo bi2{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            bi2.buffer = b.buffer;
            b.addr = api.vkGetBufferDeviceAddress(device, &bi2);
        }
        return b;
    }
};

struct Shader {
    VkShaderModule module = VK_NULL_HANDLE;
    static std::vector<uint32_t> loadSpirv(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(2); }
        size_t n = f.tellg();
        std::vector<uint32_t> spv(n / 4);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(spv.data()), n);
        return spv;
    }
};

struct Pipeline {
    VkShaderModule module = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    Pipeline() = default;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    std::string name;  // shader file stem (diagnostics)
    Pipeline(VkContext& c, VkDescriptorSetLayout sl, const std::string& spvPath, size_t pushSize,
             const std::vector<VkSpecializationMapEntry>& entries = {}, const std::vector<uint32_t>& data = {}) {
        setLayout = sl;
        name = spvPath.substr(spvPath.find_last_of("/\\") + 1);
        auto spv = Shader::loadSpirv(spvPath);
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        si.codeSize = spv.size() * 4;
        si.pCode = spv.data();
        VKCHK(c.api.vkCreateShaderModule(c.device, &si, nullptr, &module));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)pushSize};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.pushConstantRangeCount = pushSize ? 1 : 0;
        pli.pPushConstantRanges = pushSize ? &pcr : nullptr;
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &sl;
        VKCHK(c.api.vkCreatePipelineLayout(c.device, &pli, nullptr, &layout));
        VkSpecializationInfo sinfo{};
        sinfo.mapEntryCount = (uint32_t)entries.size();
        sinfo.pMapEntries = entries.data();
        sinfo.dataSize = data.size() * 4;
        sinfo.pData = data.data();
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = module;
        ci.stage.pName = "main";
        ci.stage.pSpecializationInfo = entries.size() ? &sinfo : nullptr;
        ci.layout = layout;
        VKCHK(c.api.vkCreateComputePipelines(c.device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline));
    }
};


void VkContext::initScratch() {
    VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    ci.queueFamilyIndex = computeFamily;
    VKCHK(api.vkCreateCommandPool(device, &ci, nullptr, &scratchPool));
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = scratchPool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
    VKCHK(api.vkAllocateCommandBuffers(device, &ai, &scratchCb));
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VKCHK(api.vkCreateFence(device, &fi, nullptr, &scratchFence));
}
void VkContext::oneShot(Pipeline* p, VkDescriptorSet set, const void* push, size_t pushSize, uint32_t x, uint32_t y, uint32_t z) {
    if (!scratchCb) initScratch();
    VKCHK(api.vkResetCommandBuffer(scratchCb, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VKCHK(api.vkBeginCommandBuffer(scratchCb, &bi));
    api.vkCmdBindPipeline(scratchCb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeline);
    api.vkCmdBindDescriptorSets(scratchCb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &set, 0, nullptr);
    if (pushSize) api.vkCmdPushConstants(scratchCb, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)pushSize, push);
    api.vkCmdDispatch(scratchCb, x, y, z);
    VKCHK(api.vkEndCommandBuffer(scratchCb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &scratchCb;
    VKCHK(api.vkQueueSubmit(computeQueue, 1, &si, scratchFence));
    VKCHK(api.vkWaitForFences(device, 1, &scratchFence, VK_TRUE, UINT64_MAX));
    VKCHK(api.vkResetFences(device, 1, &scratchFence));
}
void VkContext::copyOnce(VkBuffer src, VkBuffer dst, VkDeviceSize srcOff, VkDeviceSize dstOff, VkDeviceSize bytes) {
    if (!scratchCb) initScratch();
    VKCHK(api.vkResetCommandBuffer(scratchCb, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VKCHK(api.vkBeginCommandBuffer(scratchCb, &bi));
    VkBufferCopy cp{srcOff, dstOff, bytes};
    api.vkCmdCopyBuffer(scratchCb, src, dst, 1, &cp);
    VKCHK(api.vkEndCommandBuffer(scratchCb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &scratchCb;
    VKCHK(api.vkQueueSubmit(computeQueue, 1, &si, scratchFence));
    VKCHK(api.vkWaitForFences(device, 1, &scratchFence, VK_TRUE, UINT64_MAX));
    VKCHK(api.vkResetFences(device, 1, &scratchFence));
}
inline void vk_init_descriptors(VkContext& vk) { vk.createDescriptors(); }
