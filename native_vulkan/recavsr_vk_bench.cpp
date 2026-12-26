// =============================================================================
// ReCaVSR Native AMD Vulkan Compute Executor (RDNA4 RX 9060 XT 8 GB)
// ZERO external runtime inference libraries:
//   - Dynamically loads only vulkan-1.dll (VK_NO_PROTOTYPES)
//   - Static MSVC CRT (/MT)
//   - Uses precompiled SPIR-V 1.6 shaders with RDNA4 Cooperative Matrix
//     (16x16x16 Wave32: FP16->FP32 and INT8->INT32!)
// =============================================================================

#include "vulkan_mini.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#define VK_CHECK(x)                                                             \
    do {                                                                        \
        VkResult _r = (x);                                                      \
        if (_r != VK_SUCCESS) {                                                 \
            fprintf(stderr, "Vulkan error %d at %s:%d\n", (int)_r, __FILE__, __LINE__); \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

struct VkApi {
    HMODULE lib = nullptr;
    VkInstance inst = nullptr;
    VkPhysicalDevice pd = nullptr;
    VkDevice dev = nullptr;
    VkQueue queue = nullptr;
    uint32_t qfam = 0;
    VkCommandPool pool = nullptr;
    VkCommandBuffer cmd = nullptr;
    VkFence fence = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props = {};

    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties2 get_mem2 = nullptr;
    PFN_vkCreateBuffer create_buf = nullptr;
    PFN_vkDestroyBuffer destroy_buf = nullptr;
    PFN_vkGetBufferMemoryRequirements get_buf_req = nullptr;
    PFN_vkAllocateMemory alloc_mem = nullptr;
    PFN_vkFreeMemory free_mem = nullptr;
    PFN_vkBindBufferMemory bind_buf = nullptr;
    PFN_vkMapMemory map_mem = nullptr;
    PFN_vkUnmapMemory unmap_mem = nullptr;
    PFN_vkCreateShaderModule create_sm = nullptr;
    PFN_vkCreateDescriptorSetLayout create_dsl = nullptr;
    PFN_vkCreatePipelineLayout create_pl = nullptr;
    PFN_vkCreateComputePipelines create_cp = nullptr;
    PFN_vkCreateDescriptorPool create_dp = nullptr;
    PFN_vkAllocateDescriptorSets alloc_ds = nullptr;
    PFN_vkUpdateDescriptorSets update_ds = nullptr;
    PFN_vkCreateCommandPool create_cpool = nullptr;
    PFN_vkAllocateCommandBuffers alloc_cb = nullptr;
    PFN_vkResetCommandBuffer reset_cb = nullptr;
    PFN_vkBeginCommandBuffer begin_cb = nullptr;
    PFN_vkEndCommandBuffer end_cb = nullptr;
    PFN_vkCmdBindPipeline cmd_bind_pipe = nullptr;
    PFN_vkCmdBindDescriptorSets cmd_bind_ds = nullptr;
    PFN_vkCmdPushConstants cmd_push = nullptr;
    PFN_vkCmdDispatch cmd_dispatch = nullptr;
    PFN_vkCmdPipelineBarrier cmd_barrier = nullptr;
    PFN_vkCmdCopyBuffer cmd_copy = nullptr;
    PFN_vkQueueSubmit queue_submit = nullptr;
    PFN_vkQueueWaitIdle queue_wait = nullptr;
    PFN_vkCreateFence create_fence = nullptr;
    PFN_vkWaitForFences wait_fences = nullptr;
    PFN_vkResetFences reset_fences = nullptr;

    VkDeviceSize allocated_device_bytes = 0;

    void init() {
        lib = LoadLibraryA("vulkan-1.dll");
        if (!lib) { fprintf(stderr, "Cannot load vulkan-1.dll\n"); exit(1); }
        gipa = (PFN_vkGetInstanceProcAddr)GetProcAddress(lib, "vkGetInstanceProcAddr");
        auto create_inst = (PFN_vkCreateInstance)gipa(nullptr, "vkCreateInstance");
        VkApplicationInfo app = {};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "recavsr_vk";
        app.apiVersion = VK_MAKE_API_VERSION(0, 1, 3, 0);
        VkInstanceCreateInfo ici = {};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(create_inst(&ici, nullptr, &inst));

        auto enum_pd = (PFN_vkEnumeratePhysicalDevices)gipa(inst, "vkEnumeratePhysicalDevices");
        auto get_props = (PFN_vkGetPhysicalDeviceProperties)gipa(inst, "vkGetPhysicalDeviceProperties");
        auto get_mem = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(inst, "vkGetPhysicalDeviceMemoryProperties");
        get_mem2 = (PFN_vkGetPhysicalDeviceMemoryProperties2)gipa(inst, "vkGetPhysicalDeviceMemoryProperties2");
        auto get_qf = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gipa(inst, "vkGetPhysicalDeviceQueueFamilyProperties");
        auto create_dev = (PFN_vkCreateDevice)gipa(inst, "vkCreateDevice");

        uint32_t pdc = 0;
        enum_pd(inst, &pdc, nullptr);
        std::vector<VkPhysicalDevice> pds(pdc);
        enum_pd(inst, &pdc, pds.data());
        pd = pds[0];
        VkPhysicalDeviceProperties props = {};
        get_props(pd, &props);
        get_mem(pd, &mem_props);
        printf("[vk] GPU: %s (api %u.%u.%u)\n", props.deviceName,
               (props.apiVersion >> 22) & 0x7f, (props.apiVersion >> 12) & 0x3ff, props.apiVersion & 0xfff);

        uint32_t qfc = 0;
        get_qf(pd, &qfc, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qfc);
        get_qf(pd, &qfc, qfs.data());
        for (uint32_t i = 0; i < qfc; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
        }
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci = {};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = qfam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkPhysicalDevice16BitStorageFeatures f16s = {};
        f16s.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        f16s.storageBuffer16BitAccess = VK_TRUE;
        f16s.uniformAndStorageBuffer16BitAccess = VK_TRUE;

        VkPhysicalDevice8BitStorageFeatures f8s = {};
        f8s.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
        f8s.pNext = &f16s;
        f8s.storageBuffer8BitAccess = VK_TRUE;
        f8s.uniformAndStorageBuffer8BitAccess = VK_TRUE;

        VkPhysicalDeviceShaderFloat16Int8Features f16i8 = {};
        f16i8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
        f16i8.pNext = &f8s;
        f16i8.shaderFloat16 = VK_TRUE;
        f16i8.shaderInt8 = VK_TRUE;

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm = {};
        fcm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        fcm.pNext = &f16i8;
        fcm.cooperativeMatrix = VK_TRUE;

        const char* exts[] = {
            "VK_KHR_16bit_storage",
            "VK_KHR_8bit_storage",
            "VK_KHR_shader_float16_int8",
            "VK_KHR_cooperative_matrix",
            "VK_EXT_memory_budget",
        };
        VkDeviceCreateInfo dci = {};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &fcm;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 5;
        dci.ppEnabledExtensionNames = exts;
        VK_CHECK(create_dev(pd, &dci, nullptr, &dev));

        auto get_q = (PFN_vkGetDeviceQueue)gipa(inst, "vkGetDeviceQueue");
        get_q(dev, qfam, 0, &queue);

        #define LOAD(field, sym) field = (decltype(field))gipa(inst, sym)
        LOAD(create_buf, "vkCreateBuffer");
        LOAD(destroy_buf, "vkDestroyBuffer");
        LOAD(get_buf_req, "vkGetBufferMemoryRequirements");
        LOAD(alloc_mem, "vkAllocateMemory");
        LOAD(free_mem, "vkFreeMemory");
        LOAD(bind_buf, "vkBindBufferMemory");
        LOAD(map_mem, "vkMapMemory");
        LOAD(unmap_mem, "vkUnmapMemory");
        LOAD(create_sm, "vkCreateShaderModule");
        LOAD(create_dsl, "vkCreateDescriptorSetLayout");
        LOAD(create_pl, "vkCreatePipelineLayout");
        LOAD(create_cp, "vkCreateComputePipelines");
        LOAD(create_dp, "vkCreateDescriptorPool");
        LOAD(alloc_ds, "vkAllocateDescriptorSets");
        LOAD(update_ds, "vkUpdateDescriptorSets");
        LOAD(create_cpool, "vkCreateCommandPool");
        LOAD(alloc_cb, "vkAllocateCommandBuffers");
        LOAD(reset_cb, "vkResetCommandBuffer");
        LOAD(begin_cb, "vkBeginCommandBuffer");
        LOAD(end_cb, "vkEndCommandBuffer");
        LOAD(cmd_bind_pipe, "vkCmdBindPipeline");
        LOAD(cmd_bind_ds, "vkCmdBindDescriptorSets");
        LOAD(cmd_push, "vkCmdPushConstants");
        LOAD(cmd_dispatch, "vkCmdDispatch");
        LOAD(cmd_barrier, "vkCmdPipelineBarrier");
        LOAD(cmd_copy, "vkCmdCopyBuffer");
        LOAD(queue_submit, "vkQueueSubmit");
        LOAD(queue_wait, "vkQueueWaitIdle");
        LOAD(create_fence, "vkCreateFence");
        LOAD(wait_fences, "vkWaitForFences");
        LOAD(reset_fences, "vkResetFences");
        #undef LOAD

        VkCommandPoolCreateInfo cpci = {};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = qfam;
        VK_CHECK(create_cpool(dev, &cpci, nullptr, &pool));

        VkCommandBufferAllocateInfo cbai = {};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VK_CHECK(alloc_cb(dev, &cbai, &cmd));

        VkFenceCreateInfo fci = {};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VK_CHECK(create_fence(dev, &fci, nullptr, &fence));

        VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4096 };
        VkDescriptorPoolCreateInfo dpci = {};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1024;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        VK_CHECK(create_dp(dev, &dpci, nullptr, &dpool));
    }

    uint32_t find_mem(uint32_t bits, VkFlags req) {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && (mem_props.memoryTypes[i].propertyFlags & req) == req)
                return i;
        }
        // Fallback: allow without HOST_CACHED
        fprintf(stderr, "No matching memory type for req=0x%x bits=0x%x\n", req, bits);
        exit(1);
    }

    void print_budget(const char* tag) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT b = {};
        b.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 mp2 = {};
        mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        mp2.pNext = &b;
        get_mem2(pd, &mp2);
        printf("[mem:%s] alloc=%.1f MiB | heap0 usage=%.1f MiB / budget=%.1f MiB (free=%.1f MiB)\n",
               tag, allocated_device_bytes / 1048576.0,
               b.heapUsage[0] / 1048576.0, b.heapBudget[0] / 1048576.0,
               (b.heapBudget[0] > b.heapUsage[0] ? (b.heapBudget[0] - b.heapUsage[0]) : 0) / 1048576.0);
    }

    struct Buffer {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        void* mapped = nullptr;
    };

    Buffer create_buffer(VkDeviceSize sz, VkFlags usage, VkFlags mem_flags) {
        Buffer b; b.size = sz;
        VkBufferCreateInfo bci = {};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = sz; bci.usage = usage; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(create_buf(dev, &bci, nullptr, &b.buf));
        VkMemoryRequirements mr = {};
        get_buf_req(dev, b.buf, &mr);
        VkMemoryAllocateInfo mai = {};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mr.memoryTypeBits, mem_flags);
        VK_CHECK(alloc_mem(dev, &mai, nullptr, &b.mem));
        VK_CHECK(bind_buf(dev, b.buf, b.mem, 0));
        if (mem_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) allocated_device_bytes += mr.size;
        if (mem_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
            VK_CHECK(map_mem(dev, b.mem, 0, sz, 0, &b.mapped));
        }
        return b;
    }

    void barrier(VkCommandBuffer cb) {
        VkMemoryBarrier mb = {};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        cmd_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void submit_and_wait() {
        VkSubmitInfo si = {};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(reset_fences(dev, 1, &fence));
        VK_CHECK(queue_submit(queue, 1, &si, fence));
        VK_CHECK(wait_fences(dev, 1, &fence, VK_TRUE, ~0ULL));
    }

    struct Pipeline {
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        VkDescriptorSet ds = VK_NULL_HANDLE;
    };

    Pipeline create_pipeline(const std::string& spv_path, uint32_t num_bindings, uint32_t pc_bytes) {
        std::ifstream f(spv_path, std::ios::binary | std::ios::ate);
        if (!f) { fprintf(stderr, "Cannot open SPV %s\n", spv_path.c_str()); exit(1); }
        size_t sz = (size_t)f.tellg(); f.seekg(0);
        std::vector<uint32_t> code(sz / 4);
        f.read((char*)code.data(), sz);
        VkShaderModule sm = VK_NULL_HANDLE;
        VkShaderModuleCreateInfo smci = {};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = sz; smci.pCode = code.data();
        VK_CHECK(create_sm(dev, &smci, nullptr, &sm));

        std::vector<VkDescriptorSetLayoutBinding> b(num_bindings);
        for (uint32_t i = 0; i < num_bindings; ++i) {
            b[i] = { i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
        }
        Pipeline p;
        VkDescriptorSetLayoutCreateInfo dslci = {};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = num_bindings; dslci.pBindings = b.data();
        VK_CHECK(create_dsl(dev, &dslci, nullptr, &p.dsl));

        VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes };
        VkPipelineLayoutCreateInfo plci = {};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1; plci.pSetLayouts = &p.dsl;
        plci.pushConstantRangeCount = pc_bytes ? 1 : 0;
        plci.pPushConstantRanges = pc_bytes ? &pcr : nullptr;
        VK_CHECK(create_pl(dev, &plci, nullptr, &p.pl));

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg32 = {};
        sg32.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        sg32.requiredSubgroupSize = 32;
        VkComputePipelineCreateInfo cpci = {};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &sg32, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr };
        cpci.layout = p.pl;
        VK_CHECK(create_cp(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipe));

        VkDescriptorSetAllocateInfo dsai = {};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &p.dsl;
        VK_CHECK(alloc_ds(dev, &dsai, &p.ds));
        return p;
    }

    void bind_bufs(VkDescriptorSet ds, const std::vector<VkDescriptorBufferInfo>& infos) {
        std::vector<VkWriteDescriptorSet> ws(infos.size());
        for (size_t i = 0; i < infos.size(); ++i) {
            ws[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, (uint32_t)i, 0, 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[i], nullptr };
        }
        update_ds(dev, (uint32_t)ws.size(), ws.data(), 0, nullptr);
    }
};

// Simple smoke benchmark for RDNA4 Cooperative Matrix FP16 & INT8 GEMM throughput!
int main(int argc, char** argv) {
    std::string spv_dir = (argc > 1) ? argv[1] : "shaders";
    VkApi vk;
    vk.init();
    vk.print_budget("start");

    // Verify INT8 and FP16 coopmat GEMM on B1 DiT FFN shape: M=7200, N=14336, K=3072 (or smaller self-test)
    const int M = 2400, N = 3072, K = 3072; // B1 body QKV / O shape!
    auto bufA16 = vk.create_buffer((VkDeviceSize)M * K * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto bufB16 = vk.create_buffer((VkDeviceSize)N * K * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto bufC16 = vk.create_buffer((VkDeviceSize)M * N * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto bufA8  = vk.create_buffer((VkDeviceSize)M * K,     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto bufB8  = vk.create_buffer((VkDeviceSize)N * K,     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto bufSA  = vk.create_buffer((VkDeviceSize)M * 4,     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto bufSB  = vk.create_buffer((VkDeviceSize)N * 4,     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto bufBias= vk.create_buffer((VkDeviceSize)N * 4,     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    auto bufGate= vk.create_buffer((VkDeviceSize)N * 4,     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    auto p16 = vk.create_pipeline(spv_dir + "/gemm_fp16_fast.spv", 5, 16);
    auto p8  = vk.create_pipeline(spv_dir + "/gemm_i8_fast.spv", 7, 16);
    vk.bind_bufs(p16.ds, {{bufA16.buf,0,bufA16.size},{bufB16.buf,0,bufB16.size},{bufBias.buf,0,bufBias.size},{bufGate.buf,0,bufGate.size},{bufC16.buf,0,bufC16.size}});
    vk.bind_bufs(p8.ds,  {{bufA8.buf,0,bufA8.size},{bufB8.buf,0,bufB8.size},{bufSA.buf,0,bufSA.size},{bufSB.buf,0,bufSB.size},{bufBias.buf,0,bufBias.size},{bufGate.buf,0,bufGate.size},{bufC16.buf,0,bufC16.size}});

    struct { int M, N, K, epi; } pc = { M, N, K, 1 };
    auto bench = [&](const char* name, VkApi::Pipeline& p) {
        for (int it = 0; it < 6; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
            VK_CHECK(vk.reset_cb(vk.cmd, 0));
            VK_CHECK(vk.begin_cb(vk.cmd, &bi));
            vk.cmd_bind_pipe(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
            vk.cmd_bind_ds(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &p.ds, 0, nullptr);
            vk.cmd_push(vk.cmd, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc);
            vk.cmd_dispatch(vk.cmd, (N + 127) / 128, (M + 63) / 64, 1);
            VK_CHECK(vk.end_cb(vk.cmd));
            vk.submit_and_wait();
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (it >= 2) {
                double tflops = (2.0 * M * N * K) / (ms * 1e9);
                printf("[bench:%s] %dx%dx%d: %.2f ms (%.1f TFLOPs/TOPS)\n", name, M, N, K, ms, tflops);
            }
        }
    };
    bench("FP16_COOPMAT", p16);
    bench("INT8_COOPMAT", p8);

    // Quick numeric self-test of gemm_fp16_fast.spv (128x128x64)
    {
        const int SM = 128, SN = 128, SK = 64;
        auto to_f16 = [](float x) -> uint16_t {
            uint32_t f; memcpy(&f, &x, 4);
            uint32_t sign = (f >> 16) & 0x8000u;
            int exp = ((f >> 23) & 0xff) - 127 + 15;
            uint32_t mant = f & 0x7fffffu;
            if (exp <= 0) return (uint16_t)sign;
            if (exp >= 31) return (uint16_t)(sign | 0x7bffu);
            return (uint16_t)(sign | (exp << 10) | (mant >> 13));
        };
        auto from_f16 = [](uint16_t h) -> float {
            uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
            uint32_t exp = (h >> 10) & 0x1fu;
            uint32_t mant = h & 0x3ffu;
            if (exp == 0) return 0.0f;
            uint32_t f = sign | ((exp - 15 + 127) << 23) | (mant << 13);
            float out; memcpy(&out, &f, 4); return out;
        };
        const VkFlags STG = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkFlags US = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        auto hA = vk.create_buffer(SM * SK * 2, US, STG);
        auto hB = vk.create_buffer(SN * SK * 2, US, STG);
        auto hBias = vk.create_buffer(SN * 4, US, STG);
        auto hGate = vk.create_buffer(SN * 4, US, STG);
        auto hC = vk.create_buffer(SM * SN * 2, US, STG);
        uint16_t* pA = (uint16_t*)hA.mapped;
        uint16_t* pB = (uint16_t*)hB.mapped;
        float* pBi = (float*)hBias.mapped;
        srand(42);
        for (int i = 0; i < SM * SK; ++i) pA[i] = to_f16(((float)rand() / RAND_MAX - 0.5f) * 2.0f);
        for (int i = 0; i < SN * SK; ++i) pB[i] = to_f16(((float)rand() / RAND_MAX - 0.5f) * 2.0f);
        for (int i = 0; i < SN; ++i) pBi[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.2f;
        vk.bind_bufs(p16.ds, {{hA.buf,0,hA.size},{hB.buf,0,hB.size},{hBias.buf,0,hBias.size},{hGate.buf,0,hGate.size},{hC.buf,0,hC.size}});
        struct { int M, N, K, epi; } spc = { SM, SN, SK, 1 };
        auto p16_ref = vk.create_pipeline(spv_dir + "/gemm_fp16.spv", 5, 16);
        vk.bind_bufs(p16_ref.ds, {{hA.buf,0,hA.size},{hB.buf,0,hB.size},{hBias.buf,0,hBias.size},{hGate.buf,0,hGate.size},{hC.buf,0,hC.size}});
        for (int pass = 0; pass < 2; ++pass) {
            auto& pp = (pass == 0) ? p16 : p16_ref;
            uint32_t gx = (pass == 0) ? 1u : 2u;
            uint32_t gy = (pass == 0) ? 2u : 4u;
            VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
            VK_CHECK(vk.reset_cb(vk.cmd, 0));
            VK_CHECK(vk.begin_cb(vk.cmd, &bi));
            vk.cmd_bind_pipe(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pp.pipe);
            vk.cmd_bind_ds(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pp.pl, 0, 1, &pp.ds, 0, nullptr);
            vk.cmd_push(vk.cmd, pp.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &spc);
            vk.cmd_dispatch(vk.cmd, gx, gy, 1);
            VK_CHECK(vk.end_cb(vk.cmd));
            vk.submit_and_wait();
            uint16_t* pC = (uint16_t*)hC.mapped;
            double max_e = 0.0, sum_e = 0.0;
            for (int m = 0; m < SM; ++m) for (int n = 0; n < SN; ++n) {
                float ref = pBi[n];
                for (int k = 0; k < SK; ++k) ref += from_f16(pA[m * SK + k]) * from_f16(pB[n * SK + k]);
                double e = fabs((double)from_f16(pC[m * SN + n]) - (double)ref);
                if (e > max_e) max_e = e; sum_e += e;
            }
            float r0 = pBi[0], r1 = pBi[1];
            for (int k = 0; k < SK; ++k) {
                r0 += from_f16(pA[0 * SK + k]) * from_f16(pB[0 * SK + k]);
                r1 += from_f16(pA[0 * SK + k]) * from_f16(pB[1 * SK + k]);
            }
            printf("[selftest:%s] mean_abs=%.6f max_abs=%.6f c0=%.4f(ref=%.4f) c1=%.4f(ref=%.4f)\n",
                   pass == 0 ? "gemm_fp16_fast" : "gemm_fp16", sum_e / (SM * SN), max_e,
                   from_f16(pC[0]), r0, from_f16(pC[1]), r1);
            if (pass == 0) {
                for (int ty = 0; ty < 4; ++ty) {
                    for (int tx = 0; tx < 4; ++tx) {
                        double se = 0;
                        for (int m = ty*32; m < ty*32+32; ++m) for (int n = tx*32; n < tx*32+32; ++n) {
                            float ref = pBi[n];
                            for (int k = 0; k < SK; ++k) ref += from_f16(pA[m * SK + k]) * from_f16(pB[n * SK + k]);
                            se += fabs((double)from_f16(pC[m * SN + n]) - (double)ref);
                        }
                        printf(" %.3f", se / 1024.0);
                    }
                    printf("\n");
                }
            }
        }
    }
    vk.print_budget("end");
    return 0;
}
