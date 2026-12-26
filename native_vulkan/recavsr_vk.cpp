// =============================================================================
// ReCaVSR Native AMD Vulkan Compute Executor (RDNA4 RX 9060 XT 8 GB)
//   - W8A16 execution: INT8 weights (4.97 GB) stay resident in 8 GB VRAM;
//     per-matrix dequantize -> RDNA4 FP16 Cooperative Matrix (16x16x16 Wave32)!
//   - ZERO external runtime libraries (loads only vulkan-1.dll dynamically)
//   - Real VK_EXT_memory_budget reporting on every phase
// =============================================================================

#include "vulkan_mini.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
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

struct TensorEntry {
    std::string name;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    int dtype_code = 0;
};

static std::string read_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); exit(1); }
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static bool jstr(const std::string& s, size_t pos, const char* key, std::string& out) {
    size_t k = s.find(key, pos); if (k == std::string::npos) return false;
    size_t q1 = s.find('"', k + strlen(key)); if (q1 == std::string::npos) return false;
    size_t q2 = s.find('"', q1 + 1); if (q2 == std::string::npos) return false;
    out = s.substr(q1 + 1, q2 - q1 - 1); return true;
}

static bool ji64(const std::string& s, size_t pos, const char* key, int64_t& out) {
    size_t k = s.find(key, pos); if (k == std::string::npos) return false;
    size_t c = s.find(':', k + strlen(key)); if (c == std::string::npos) return false;
    out = std::strtoll(s.c_str() + c + 1, nullptr, 10); return true;
}

static std::map<std::string, TensorEntry> parse_manifest(
    const std::string& path, std::string& out_mode, int64_t& out_total,
    std::vector<int>& out_caps, int& out_ai, int& out_as, int& out_ac,
    std::vector<std::string>& out_actions)
{
    std::string txt = read_text(path);
    jstr(txt, 0, "\"mode\"", out_mode);
    ji64(txt, 0, "\"total_bytes\"", out_total);
    int64_t ai = 5, as = 6, ac = 2;
    size_t ap = txt.find("\"anchor\"");
    if (ap != std::string::npos) {
        ji64(txt, ap, "\"initial_index\"", ai);
        ji64(txt, ap, "\"stride_latents\"", as);
        ji64(txt, ap, "\"capacity_latents\"", ac);
    }
    out_ai = (int)ai; out_as = (int)as; out_ac = (int)ac;

    size_t cp = txt.find("\"kv_caps\"");
    if (cp != std::string::npos) {
        size_t b1 = txt.find('[', cp), b2 = txt.find(']', b1);
        const char* p = txt.c_str() + b1 + 1;
        const char* end = txt.c_str() + b2;
        while (p < end) {
            while (p < end && (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
            if (p >= end) break;
            char* nxt = nullptr; long v = std::strtol(p, &nxt, 10);
            if (nxt == p) break;
            out_caps.push_back((int)v); p = nxt;
        }
    }
    size_t lp = txt.find("\"layer_actions\"");
    if (lp != std::string::npos) {
        size_t b1 = txt.find('[', lp), b2 = txt.find(']', b1);
        size_t cur = b1 + 1;
        while (cur < b2) {
            size_t q1 = txt.find('"', cur); if (q1 == std::string::npos || q1 >= b2) break;
            size_t q2 = txt.find('"', q1 + 1);
            out_actions.push_back(txt.substr(q1 + 1, q2 - q1 - 1));
            cur = q2 + 1;
        }
    }
    std::map<std::string, TensorEntry> m;
    size_t ep = txt.find("\"entries\"");
    size_t cur = txt.find('[', ep);
    while (true) {
        size_t o1 = txt.find('{', cur); if (o1 == std::string::npos) break;
        size_t o2 = txt.find('}', o1); if (o2 == std::string::npos) break;
        std::string obj = txt.substr(o1, o2 - o1 + 1);
        TensorEntry e; int64_t off = 0, by = 0, dc = 0;
        jstr(obj, 0, "\"name\"", e.name);
        ji64(obj, 0, "\"offset\"", off);
        ji64(obj, 0, "\"bytes\"", by);
        ji64(obj, 0, "\"dtype_code\"", dc);
        e.offset = (uint64_t)off; e.bytes = (uint64_t)by; e.dtype_code = (int)dc;
        m[e.name] = e;
        cur = o2 + 1;
    }
    return m;
}

struct VkCtx {
    HMODULE lib = nullptr;
    VkInstance inst = nullptr;
    VkPhysicalDevice pd = nullptr;
    VkDevice dev = nullptr;
    VkQueue queue = nullptr;
    uint32_t qfam = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = nullptr;
    VkFence fence = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props = {};
    VkDeviceSize dev_alloc = 0;
    VkDeviceSize peak_heap0 = 0;

    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties2 get_mem2 = nullptr;
    PFN_vkCreateBuffer create_buf = nullptr;
    PFN_vkGetBufferMemoryRequirements get_buf_req = nullptr;
    PFN_vkAllocateMemory alloc_mem = nullptr;
    PFN_vkBindBufferMemory bind_buf = nullptr;
    PFN_vkMapMemory map_mem = nullptr;
    PFN_vkCreateShaderModule create_sm = nullptr;
    PFN_vkCreateDescriptorSetLayout create_dsl = nullptr;
    PFN_vkCreatePipelineLayout create_pl = nullptr;
    PFN_vkCreateComputePipelines create_cp = nullptr;
    PFN_vkCreateDescriptorPool create_dp = nullptr;
    PFN_vkResetDescriptorPool reset_dp = nullptr;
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
    PFN_vkCreateFence create_fence = nullptr;
    PFN_vkWaitForFences wait_fences = nullptr;
    PFN_vkResetFences reset_fences = nullptr;
    PFN_vkCreateQueryPool create_qp = nullptr;
    PFN_vkCmdResetQueryPool cmd_reset_qp = nullptr;
    PFN_vkCmdWriteTimestamp cmd_ts = nullptr;
    PFN_vkGetQueryPoolResults get_qpr = nullptr;
    float ts_period = 1.0f;
    VkQueryPool qp = VK_NULL_HANDLE;
    uint32_t q_count = 0;
    std::vector<int> q_tag; // tag for each [start, end] pair
    double prof_ms[12] = {};
    bool do_prof = false;

    void init() {
        lib = LoadLibraryA("vulkan-1.dll");
        if (!lib) { fprintf(stderr, "Cannot load vulkan-1.dll\n"); exit(1); }
        gipa = (PFN_vkGetInstanceProcAddr)GetProcAddress(lib, "vkGetInstanceProcAddr");
        auto create_inst = (PFN_vkCreateInstance)gipa(nullptr, "vkCreateInstance");
        VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "recavsr_vk", 1, "helium", 1, VK_MAKE_API_VERSION(0, 1, 3, 0) };
        VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app, 0, nullptr, 0, nullptr };
        VK_CHECK(create_inst(&ici, nullptr, &inst));

        auto enum_pd = (PFN_vkEnumeratePhysicalDevices)gipa(inst, "vkEnumeratePhysicalDevices");
        auto get_props = (PFN_vkGetPhysicalDeviceProperties)gipa(inst, "vkGetPhysicalDeviceProperties");
        auto get_mem = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(inst, "vkGetPhysicalDeviceMemoryProperties");
        get_mem2 = (PFN_vkGetPhysicalDeviceMemoryProperties2)gipa(inst, "vkGetPhysicalDeviceMemoryProperties2");
        auto get_qf = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gipa(inst, "vkGetPhysicalDeviceQueueFamilyProperties");
        auto create_dev = (PFN_vkCreateDevice)gipa(inst, "vkCreateDevice");

        uint32_t pdc = 0; enum_pd(inst, &pdc, nullptr);
        std::vector<VkPhysicalDevice> pds(pdc); enum_pd(inst, &pdc, pds.data());
        pd = pds[0];
        VkPhysicalDeviceProperties props = {}; get_props(pd, &props);
        get_mem(pd, &mem_props);
        ts_period = 1.0f; // normalized against wall time or exact AMD 10ns tick below
        printf("[vk] GPU: %s (api %u.%u.%u)\n", props.deviceName,
               (props.apiVersion >> 22) & 0x7f, (props.apiVersion >> 12) & 0x3ff, props.apiVersion & 0xfff);

        uint32_t qfc = 0; get_qf(pd, &qfc, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qfc); get_qf(pd, &qfc, qfs.data());
        for (uint32_t i = 0; i < qfc; ++i) if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qfam, 1, &prio };

        VkPhysicalDevice16BitStorageFeatures f16s = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, nullptr, VK_TRUE, VK_TRUE, VK_FALSE, VK_FALSE };
        VkPhysicalDevice8BitStorageFeatures f8s = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES, &f16s, VK_TRUE, VK_TRUE, VK_FALSE };
        VkPhysicalDeviceShaderFloat16Int8Features f16i8 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, &f8s, VK_TRUE, VK_TRUE };
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &f16i8, VK_TRUE, VK_FALSE };
        const char* exts[] = { "VK_KHR_16bit_storage", "VK_KHR_8bit_storage", "VK_KHR_shader_float16_int8", "VK_KHR_cooperative_matrix", "VK_EXT_memory_budget" };
        VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &fcm, 0, 1, &qci, 0, nullptr, 5, exts, nullptr };
        VK_CHECK(create_dev(pd, &dci, nullptr, &dev));
        ((PFN_vkGetDeviceQueue)gipa(inst, "vkGetDeviceQueue"))(dev, qfam, 0, &queue);

        #define L(f, s) f = (decltype(f))gipa(inst, s)
        L(create_buf, "vkCreateBuffer"); L(get_buf_req, "vkGetBufferMemoryRequirements");
        L(alloc_mem, "vkAllocateMemory"); L(bind_buf, "vkBindBufferMemory");
        L(map_mem, "vkMapMemory"); L(create_sm, "vkCreateShaderModule");
        L(create_dsl, "vkCreateDescriptorSetLayout"); L(create_pl, "vkCreatePipelineLayout");
        L(create_cp, "vkCreateComputePipelines"); L(create_dp, "vkCreateDescriptorPool");
        L(reset_dp, "vkResetDescriptorPool");
        L(alloc_ds, "vkAllocateDescriptorSets"); L(update_ds, "vkUpdateDescriptorSets");
        L(create_cpool, "vkCreateCommandPool"); L(alloc_cb, "vkAllocateCommandBuffers");
        L(reset_cb, "vkResetCommandBuffer"); L(begin_cb, "vkBeginCommandBuffer");
        L(end_cb, "vkEndCommandBuffer"); L(cmd_bind_pipe, "vkCmdBindPipeline");
        L(cmd_bind_ds, "vkCmdBindDescriptorSets"); L(cmd_push, "vkCmdPushConstants");
        L(cmd_dispatch, "vkCmdDispatch"); L(cmd_barrier, "vkCmdPipelineBarrier");
        L(cmd_copy, "vkCmdCopyBuffer"); L(queue_submit, "vkQueueSubmit");
        L(create_fence, "vkCreateFence"); L(wait_fences, "vkWaitForFences");
        L(reset_fences, "vkResetFences");
        L(create_qp, "vkCreateQueryPool"); L(cmd_reset_qp, "vkCmdResetQueryPool");
        L(cmd_ts, "vkCmdWriteTimestamp"); L(get_qpr, "vkGetQueryPoolResults");
        #undef L
        VkQueryPoolCreateInfo qpci = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 4096, 0 };
        VK_CHECK(create_qp(dev, &qpci, nullptr, &qp));

        VkCommandPoolCreateInfo cpci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qfam };
        VK_CHECK(create_cpool(dev, &cpci, nullptr, &pool));
        VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
        VK_CHECK(alloc_cb(dev, &cbai, &cmd));
        VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0 };
        VK_CHECK(create_fence(dev, &fci, nullptr, &fence));
        VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 65536 };
        VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 8192, 1, &dps };
        VK_CHECK(create_dp(dev, &dpci, nullptr, &dpool));
    }

    uint32_t find_mem(uint32_t bits, VkFlags req) {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (mem_props.memoryTypes[i].propertyFlags & req) == req) return i;
        fprintf(stderr, "No memory type for req=0x%x\n", req); exit(1);
    }

    struct Buf { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; VkDeviceSize size = 0; void* mapped = nullptr; };

    Buf alloc_buf(VkDeviceSize sz, VkFlags usage, VkFlags mflags) {
        Buf b; b.size = sz;
        VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr };
        VK_CHECK(create_buf(dev, &bci, nullptr, &b.buf));
        VkMemoryRequirements mr = {}; get_buf_req(dev, b.buf, &mr);
        VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, find_mem(mr.memoryTypeBits, mflags) };
        VK_CHECK(alloc_mem(dev, &mai, nullptr, &b.mem));
        VK_CHECK(bind_buf(dev, b.buf, b.mem, 0));
        if (mflags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) dev_alloc += mr.size;
        if (mflags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) VK_CHECK(map_mem(dev, b.mem, 0, sz, 0, &b.mapped));
        return b;
    }

    void report_mem(const char* tag) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT b = {}; b.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 mp2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &b, {} };
        get_mem2(pd, &mp2);
        if (b.heapUsage[0] > peak_heap0) peak_heap0 = b.heapUsage[0];
        printf("[mem:%s] alloc=%.1f MiB | heap0 usage=%.1f MiB / budget=%.1f MiB (free=%.1f MiB)\n",
               tag, dev_alloc / 1048576.0, b.heapUsage[0] / 1048576.0, b.heapBudget[0] / 1048576.0,
               (b.heapBudget[0] > b.heapUsage[0] ? b.heapBudget[0] - b.heapUsage[0] : 0) / 1048576.0);
    }

    struct Pipe { VkDescriptorSetLayout dsl = VK_NULL_HANDLE; VkPipelineLayout pl = VK_NULL_HANDLE; VkPipeline pipe = VK_NULL_HANDLE; };

    Pipe load_pipe(const std::string& path, uint32_t nb, uint32_t pc_bytes) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { fprintf(stderr, "Missing SPV: %s\n", path.c_str()); exit(1); }
        size_t sz = (size_t)f.tellg(); f.seekg(0);
        std::vector<uint32_t> code(sz / 4); f.read((char*)code.data(), sz);
        VkShaderModule sm = VK_NULL_HANDLE;
        VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sz, code.data() };
        VK_CHECK(create_sm(dev, &smci, nullptr, &sm));
        std::vector<VkDescriptorSetLayoutBinding> b(nb);
        for (uint32_t i = 0; i < nb; ++i) b[i] = { i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
        Pipe p;
        VkDescriptorSetLayoutCreateInfo dslci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, nb, b.data() };
        VK_CHECK(create_dsl(dev, &dslci, nullptr, &p.dsl));
        VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes };
        VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &p.dsl, pc_bytes ? 1u : 0u, pc_bytes ? &pcr : nullptr };
        VK_CHECK(create_pl(dev, &plci, nullptr, &p.pl));
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg32 = {};
        sg32.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        sg32.requiredSubgroupSize = 32;
        VkComputePipelineCreateInfo cpci = {}; cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &sg32, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr };
        cpci.layout = p.pl;
        VK_CHECK(create_cp(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipe));
        return p;
    }

    VkDescriptorSet make_ds(const Pipe& p, const std::vector<VkDescriptorBufferInfo>& infos) {
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &p.dsl };
        VK_CHECK(alloc_ds(dev, &dsai, &ds));
        std::vector<VkWriteDescriptorSet> ws(infos.size());
        for (size_t i = 0; i < infos.size(); ++i)
            ws[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, (uint32_t)i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[i], nullptr };
        update_ds(dev, (uint32_t)ws.size(), ws.data(), 0, nullptr);
        return ds;
    }

    void begin_cmd() {
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
        VK_CHECK(reset_cb(cmd, 0));
        VK_CHECK(begin_cb(cmd, &bi));
        if (do_prof) {
            q_count = 0; q_tag.clear();
            cmd_reset_qp(cmd, qp, 0, 4096);
        }
    }
    void ts_mark(int tag) {
        if (!do_prof || q_count + 2 > 4096) return;
        cmd_ts(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, qp, q_count);
        q_count++;
    }
    void ts_end(int tag) {
        if (!do_prof || q_count == 0 || q_count + 1 > 4096) return;
        cmd_ts(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, qp, q_count);
        q_count++;
        q_tag.push_back(tag);
    }
    void barrier() {
        VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT };
        cmd_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    void dispatch(const Pipe& p, VkDescriptorSet ds, const void* pc, uint32_t pc_sz, uint32_t gx, uint32_t gy, uint32_t gz) {
        cmd_bind_pipe(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        cmd_bind_ds(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &ds, 0, nullptr);
        if (pc_sz) cmd_push(cmd, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz, pc);
        cmd_dispatch(cmd, gx, gy, gz);
        barrier();
    }
    void reset_ds_pool() { VK_CHECK(reset_dp(dev, dpool, 0)); }
    void submit_wait() {
        VK_CHECK(end_cb(cmd));
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr };
        VK_CHECK(reset_fences(dev, 1, &fence));
        VK_CHECK(queue_submit(queue, 1, &si, fence));
        VK_CHECK(wait_fences(dev, 1, &fence, VK_TRUE, ~0ULL));
        if (do_prof && q_count > 0) {
            std::vector<uint64_t> ts(q_count);
            VK_CHECK(get_qpr(dev, qp, 0, q_count, q_count * 8, ts.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            for (size_t i = 0; i < q_tag.size() && (2 * i + 1) < q_count; ++i) {
                int tag = q_tag[i];
                if (tag >= 0 && tag < 12) prof_ms[tag] += (double)(ts[2 * i + 1] - ts[2 * i]) * (double)ts_period * 1e-6;
            }
            q_count = 0; q_tag.clear();
        }
    }
};

struct KVLayer {
    std::string action;
    int recent = 0, capacity = 0, ai = 5, as = 6, ac = 2, next_frame = 0;
    bool use_anchor = false;
    VkCtx::Buf k, v, slots, ppos;
    std::vector<std::pair<int, int>> f2s;

    void init(const std::string& act, int cap, int a_i, int a_s, int a_c) {
        action = act; capacity = cap; ai = a_i; as = a_s; ac = a_c;
        if (act == "recent_1") recent = 1;
        else if (act == "recent_2") recent = 2;
        else if (act == "recent_4") recent = 4;
        else if (act == "anchor") use_anchor = true;
        else if (act == "recent_2_anchor") { recent = 2; use_anchor = true; }
        else if (act == "recent_4_anchor") { recent = 4; use_anchor = true; }
    }
    void reset() { f2s.clear(); next_frame = 0; }
    void upload(int origin) {
        if (capacity == 0) return;
        int32_t* s = (int32_t*)slots.mapped;
        int32_t* p = (int32_t*)ppos.mapped;
        for (int i = 0; i < capacity; ++i) { s[i] = -1; p[i] = 0; }
        for (size_t i = 0; i < f2s.size(); ++i) { s[i] = f2s[i].second; p[i] = f2s[i].first - origin; }
    }
    void commit(VkCtx& vk, VkBuffer ck, VkBuffer cv, int frames, int start, int span) {
        std::vector<int> cand;
        for (auto& kv : f2s) cand.push_back(kv.first);
        for (int f = 0; f < frames; ++f) cand.push_back(start + f);
        std::vector<int> keep;
        if (recent > 0) for (int i = std::max(0, (int)cand.size() - recent); i < (int)cand.size(); ++i) keep.push_back(cand[i]);
        if (use_anchor) {
            std::vector<int> anc;
            for (int id : cand) if (id >= ai && ((id - ai) % as == 0)) anc.push_back(id);
            for (int i = std::max(0, (int)anc.size() - ac); i < (int)anc.size(); ++i) keep.push_back(anc[i]);
        }
        auto kept = [&](int id) { return std::find(keep.begin(), keep.end(), id) != keep.end(); };
        next_frame += frames;
        if (capacity == 0) return;
        std::vector<std::pair<int, int>> nm;
        std::vector<bool> used(capacity, false);
        for (auto& kv : f2s) if (kept(kv.first)) { nm.push_back(kv); used[kv.second] = true; }
        VkDeviceSize plane_bytes = (VkDeviceSize)span * 3072 * 2;
        bool need_cmd = false;
        std::vector<std::pair<int, int>> copies;
        for (int id : cand) {
            if (!kept(id)) continue;
            bool exists = false;
            for (auto& kv : nm) if (kv.first == id) { exists = true; break; }
            if (exists) continue;
            int sl = 0; while (used[sl]) ++sl;
            used[sl] = true;
            copies.push_back({ sl, id - start });
            nm.push_back({ id, sl });
            need_cmd = true;
        }
        if (need_cmd) {
            for (auto& c : copies) {
                VkBufferCopy bc = { (VkDeviceSize)c.second * plane_bytes, (VkDeviceSize)c.first * plane_bytes, plane_bytes };
                vk.cmd_copy(vk.cmd, ck, k.buf, 1, &bc);
                vk.cmd_copy(vk.cmd, cv, v.buf, 1, &bc);
            }
            vk.barrier();
        }
        std::sort(nm.begin(), nm.end());
        f2s = nm;
    }
};

int main(int argc, char** argv) {
    std::string wbin, manifest, spv_dir, lr_up, noise_dir, out_bin, gemm_spv = "gemm_w8a16_cm.spv", sa_spv = "dit_self_attn_cm.spv", fa_spv = "flash_local_attn_cm.spv";
    int warmups = 1, runs = 2, gemm_bm = 128, sa_rows = 1, fa_rows = 1;
    bool prof_flag = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights-bin" && i + 1 < argc) wbin = argv[++i];
        else if (a == "--manifest" && i + 1 < argc) manifest = argv[++i];
        else if (a == "--shaders" && i + 1 < argc) spv_dir = argv[++i];
        else if (a == "--lr-up" && i + 1 < argc) lr_up = argv[++i];
        else if (a == "--noise-dir" && i + 1 < argc) noise_dir = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_bin = argv[++i];
        else if (a == "--gemm" && i + 1 < argc) gemm_spv = argv[++i];
        else if (a == "--bm" && i + 1 < argc) gemm_bm = atoi(argv[++i]);
        else if (a == "--sa" && i + 1 < argc) sa_spv = argv[++i];
        else if (a == "--sa-rows" && i + 1 < argc) sa_rows = atoi(argv[++i]);
        else if (a == "--fa" && i + 1 < argc) fa_spv = argv[++i];
        else if (a == "--fa-rows" && i + 1 < argc) fa_rows = atoi(argv[++i]);
        else if (a == "--profile") prof_flag = true;
        else if (a == "--warmups" && i + 1 < argc) warmups = atoi(argv[++i]);
        else if (a == "--runs" && i + 1 < argc) runs = atoi(argv[++i]);
    }
    if (wbin.empty() || manifest.empty() || spv_dir.empty()) {
        fprintf(stderr, "Usage: %s --weights-bin X --manifest Y --shaders S --lr-up L --noise-dir N --out O\n", argv[0]);
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::string mode; int64_t total_wb = 0; std::vector<int> caps; std::vector<std::string> actions;
    int ai = 5, as = 6, ac = 2;
    auto entries = parse_manifest(manifest, mode, total_wb, caps, ai, as, ac, actions);
    printf("[init] mode=%s weights=%.3f GB (%zu tensors)\n", mode.c_str(), total_wb / 1e9, entries.size());

    VkCtx vk; vk.init();
    vk.report_mem("start");

    const VkFlags STG_FLAGS = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkFlags DEV_FLAGS = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const VkFlags US = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    // Upload weights_int8.bin (4.97 GB) into single DEVICE_LOCAL buffer via 64 MB staging!
    auto d_weights = vk.alloc_buf((VkDeviceSize)total_wb, US, DEV_FLAGS);
    const VkDeviceSize STG_SZ = 64ULL * 1024 * 1024;
    auto staging = vk.alloc_buf(STG_SZ, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, STG_FLAGS);
    {
        std::ifstream wf(wbin, std::ios::binary);
        if (!wf) { fprintf(stderr, "Cannot open %s\n", wbin.c_str()); return 1; }
        VkDeviceSize off = 0;
        while (off < (VkDeviceSize)total_wb) {
            VkDeviceSize chunk = std::min(STG_SZ, (VkDeviceSize)total_wb - off);
            wf.read((char*)staging.mapped, chunk);
            vk.begin_cmd();
            VkBufferCopy bc = { 0, off, chunk };
            vk.cmd_copy(vk.cmd, staging.buf, d_weights.buf, 1, &bc);
            vk.submit_wait();
            off += chunk;
        }
    }
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[init] weights uploaded to VRAM in %.2f s\n", load_s);
    vk.report_mem("after_weights");

    auto bi = [&](const std::string& name) -> VkDescriptorBufferInfo {
        auto it = entries.find(name);
        if (it == entries.end()) { fprintf(stderr, "Missing tensor %s\n", name.c_str()); exit(1); }
        return { d_weights.buf, it->second.offset, it->second.bytes };
    };
    auto bi_sub = [&](const std::string& name, VkDeviceSize extra_off, VkDeviceSize sz) -> VkDescriptorBufferInfo {
        auto it = entries.find(name);
        if (it == entries.end()) { fprintf(stderr, "Missing tensor %s\n", name.c_str()); exit(1); }
        return { d_weights.buf, it->second.offset + extra_off, sz };
    };

    // Geometry B1
    const int H = 960, W = 1280, LH = 60, LW = 80, TH = 30, TW = 40;
    const int SPAN = TH * TW, FD_SPAN = LH * LW, D = 3072, FFN = 14336, HEADS = 24, MAX_T = 6, MAX_M = MAX_T * SPAN;
    const int FD_DIM = 512, FD_HID = 2048, FD_KV = 128, FD_MAX_TOK = 4 * FD_SPAN;
    const int block_rgb[6] = { 21, 8, 8, 8, 8, 8 };
    const int block_lat[6] = { 6, 2, 2, 2, 2, 2 };

    // Load host LR + noise
    std::vector<uint8_t> h_lr((size_t)61 * H * W * 3);
    { std::ifstream f(lr_up, std::ios::binary); f.read((char*)h_lr.data(), h_lr.size()); }
    std::vector<VkCtx::Buf> d_noise(6);
    for (int s = 0; s < 6; ++s) {
        size_t nb = (size_t)48 * block_lat[s] * LH * LW * 4;
        std::vector<char> hn(nb);
        char p[512]; snprintf(p, sizeof(p), "%s/B1_noise_%02d.bin", noise_dir.c_str(), s);
        std::ifstream nf(p, std::ios::binary); nf.read(hn.data(), nb);
        d_noise[s] = vk.alloc_buf(nb, US, STG_FLAGS);
        memcpy(d_noise[s].mapped, hn.data(), nb);
    }

    // Exact-sized KV caches (928 MiB total)
    std::vector<KVLayer> kv(30);
    for (int i = 0; i < 30; ++i) {
        kv[i].init(actions[i], caps[i], ai, as, ac);
        if (kv[i].capacity > 0) {
            VkDeviceSize b = (VkDeviceSize)kv[i].capacity * SPAN * D * 2;
            kv[i].k = vk.alloc_buf(b, US, DEV_FLAGS);
            kv[i].v = vk.alloc_buf(b, US, DEV_FLAGS);
            kv[i].slots = vk.alloc_buf(kv[i].capacity * 4, US, STG_FLAGS);
            kv[i].ppos = vk.alloc_buf(kv[i].capacity * 4, US, STG_FLAGS);
        }
    }

    // Reusable DiT workspace (shared with FlashDecoder — they never run concurrently!)
    // Note: Fused W8A16 GEMM eliminates the 84 MiB d_w_stage buffer!
    auto d_hidden   = vk.alloc_buf((VkDeviceSize)MAX_M * D * 2, US, DEV_FLAGS);          // 42.2 MiB
    auto d_norm     = vk.alloc_buf((VkDeviceSize)MAX_M * D * 2, US, DEV_FLAGS);          // 42.2 MiB
    // Allocate d_lq_u (147.7 MiB) and alias d_qkv (126.6 MiB) onto it — saves 126.6 MiB cleanly!
    auto d_lq_u     = vk.alloc_buf((VkDeviceSize)21 * FD_SPAN * 768 * 2, US, DEV_FLAGS); // 147.7 MiB
    VkCtx::Buf d_qkv = { d_lq_u.buf, d_lq_u.mem, (VkDeviceSize)MAX_M * D * 3 * 2 };      // 126.6 MiB (aliased!)
    auto d_q        = vk.alloc_buf((VkDeviceSize)MAX_M * D * 2, US, DEV_FLAGS);          // 42.2 MiB
    auto d_k        = vk.alloc_buf((VkDeviceSize)MAX_M * D * 2, US, DEV_FLAGS);          // 42.2 MiB
    auto d_v        = vk.alloc_buf((VkDeviceSize)MAX_M * D * 2, US, DEV_FLAGS);          // 42.2 MiB
    auto d_attn_out = vk.alloc_buf((VkDeviceSize)MAX_M * D * 2, US, DEV_FLAGS);          // 42.2 MiB
    auto d_ffn_mid  = vk.alloc_buf((VkDeviceSize)MAX_M * FFN * 2, US, DEV_FLAGS);        // 196.9 MiB
    auto d_patch_in = vk.alloc_buf((VkDeviceSize)MAX_M * 192 * 2, US, DEV_FLAGS);        // 2.6 MiB
    auto d_recycle  = vk.alloc_buf((VkDeviceSize)48 * 2 * LH * LW * 2, US, DEV_FLAGS);   // 0.9 MiB
    auto d_res_lat  = vk.alloc_buf((VkDeviceSize)48 * MAX_T * LH * LW * 4, US, DEV_FLAGS);// 5.3 MiB
    auto d_qpos     = vk.alloc_buf(MAX_T * 4, US, STG_FLAGS);
    auto d_dummy_f  = vk.alloc_buf(D * 4, US, STG_FLAGS); memset(d_dummy_f.mapped, 0, D * 4);
    auto d_lr_chunk = vk.alloc_buf((VkDeviceSize)21 * H * W * 3, US, STG_FLAGS);
    auto d_lq_c1    = vk.alloc_buf((VkDeviceSize)11 * FD_SPAN * 2048 * 2, US, DEV_FLAGS);// 206.3 MiB
    auto d_lq_h1    = vk.alloc_buf((VkDeviceSize)3 * FD_SPAN * 768 * 2, US, DEV_FLAGS);  // 21.1 MiB
    auto d_lq_h2    = vk.alloc_buf((VkDeviceSize)3 * FD_SPAN * 2048 * 2, US, DEV_FLAGS); // 56.3 MiB
    // Alias FlashDecoder activations onto already-allocated DiT scratch buffers (saves >350 MiB!)
    VkCtx::Buf d_fd_h   = { d_hidden.buf,   d_hidden.mem,   (VkDeviceSize)FD_MAX_TOK * FD_DIM * 2 };
    VkCtx::Buf d_fd_n   = { d_norm.buf,     d_norm.mem,     (VkDeviceSize)FD_MAX_TOK * FD_DIM * 2 };
    VkCtx::Buf d_fd_q   = { d_q.buf,        d_q.mem,        (VkDeviceSize)FD_MAX_TOK * FD_DIM * 2 };
    VkCtx::Buf d_fd_ao  = { d_attn_out.buf, d_attn_out.mem, (VkDeviceSize)FD_MAX_TOK * FD_DIM * 2 };
    VkCtx::Buf d_fd_g   = { d_ffn_mid.buf,  d_ffn_mid.mem,  (VkDeviceSize)FD_MAX_TOK * FD_HID * 2 };
    VkCtx::Buf d_fd_u   = { d_qkv.buf,      d_qkv.mem,      (VkDeviceSize)FD_MAX_TOK * FD_HID * 2 };
    VkCtx::Buf d_fd_tp  = { d_k.buf,        d_k.mem,        (VkDeviceSize)FD_SPAN * FD_HID * 2 };
    VkCtx::Buf d_fd_lat = { d_patch_in.buf, d_patch_in.mem, (VkDeviceSize)FD_SPAN * 48 * 2 };
    VkCtx::Buf d_fd_lrp = { d_v.buf,        d_v.mem,        (VkDeviceSize)4 * FD_SPAN * 768 * 2 };
    auto d_fd_lrf = vk.alloc_buf((VkDeviceSize)4 * FD_SPAN * 48 * 2, US, DEV_FLAGS); // 1.8 MiB dedicated (d_lq_u reused by d_qkv/d_fd_u)
    VkCtx::Buf d_fd_lre = { d_attn_out.buf, d_attn_out.mem, (VkDeviceSize)FD_SPAN * 192 * 2 };
    VkCtx::Buf d_fd_lrl = { d_v.buf,        d_v.mem,        (VkDeviceSize)4 * FD_SPAN * FD_DIM * 2 };
    VkCtx::Buf d_fd_pix = { d_qkv.buf,      d_qkv.mem,      (VkDeviceSize)4 * FD_SPAN * 768 * 2 };
    auto d_fd_rgb = vk.alloc_buf((VkDeviceSize)4 * H * W * 3, US, STG_FLAGS);
    auto d_lq_c2  = d_norm; // alias [MAX_M, D] (only used before DiT blocks!)
    const int IM2COL_ROWS = 256;
    std::vector<VkCtx::Buf> d_bb_k(12), d_bb_v(12), d_rf_k(2), d_rf_v(2);
    for (int i = 0; i < 12; ++i) {
        d_bb_k[i] = vk.alloc_buf((VkDeviceSize)2 * FD_SPAN * FD_KV * 2, US, DEV_FLAGS);
        d_bb_v[i] = vk.alloc_buf((VkDeviceSize)2 * FD_SPAN * FD_KV * 2, US, DEV_FLAGS);
    }
    for (int i = 0; i < 2; ++i) {
        d_rf_k[i] = vk.alloc_buf((VkDeviceSize)8 * FD_SPAN * FD_KV * 2, US, DEV_FLAGS);
        d_rf_v[i] = vk.alloc_buf((VkDeviceSize)8 * FD_SPAN * FD_KV * 2, US, DEV_FLAGS);
    }
    auto d_dummy_kv = vk.alloc_buf(1024, US, DEV_FLAGS);
    vk.report_mem("after_all_alloc");

    // Load SPIR-V pipelines
    auto p_w8a16 = vk.load_pipe(spv_dir + "/" + gemm_spv, 6, 16);
    auto p_gemm  = vk.load_pipe(spv_dir + "/gemm_fp16_fast.spv", 5, 16);
    auto p_norm  = vk.load_pipe(spv_dir + "/norm.spv", 4, 24);
    auto p_rope  = vk.load_pipe(spv_dir + "/rmsnorm_rope.spv", 5, 32);
    auto p_copy  = vk.load_pipe(spv_dir + "/copy_strided.spv", 2, 16);
    auto p_sa    = vk.load_pipe(spv_dir + "/" + sa_spv, 11, 32);
    auto p_ca    = vk.load_pipe(spv_dir + "/dit_cross_attn_cm.spv", 4, 12);
    auto p_fa    = vk.load_pipe(spv_dir + "/" + fa_spv, 4, 24);
    auto p_ew    = vk.load_pipe(spv_dir + "/ewise.spv", 4, 12);
    auto p_io    = vk.load_pipe(spv_dir + "/ops_io.spv", 4, 24);
    auto p_im2   = vk.load_pipe(spv_dir + "/im2col_conv3d.spv", 3, 44);
    auto p_po    = vk.load_pipe(spv_dir + "/proj_out_unpatch.spv", 6, 16);
    auto p_fdio  = vk.load_pipe(spv_dir + "/fd_io.spv", 6, 28);
    printf("[init] loaded 13 SPIR-V pipelines cleanly (w8a16=%s, batched cmd buffers)!\n", gemm_spv.c_str());

    // Record-only helpers (caller brackets with begin_cmd() / submit_wait() + reset_ds_pool()!)
    // Tags: 0=w8a16, 1=fp16_lin, 2=norm, 3=rope, 4=self_attn, 5=cross_attn, 6=flash_attn, 7=other
    auto rec_w8a16 = [&](VkBuffer A, const std::string& wname, const VkDescriptorBufferInfo& bias_bi,
                         const VkDescriptorBufferInfo& gate_bi, VkBuffer C, int M, int N, int K, int epi,
                         VkDeviceSize c_off = 0, VkDeviceSize w_n_off = 0) {
        auto ds_g = vk.make_ds(p_w8a16, {
            { A, 0, VK_WHOLE_SIZE },
            bi_sub(wname, w_n_off * (VkDeviceSize)K, (VkDeviceSize)N * K),
            bi_sub(wname + ".scale", w_n_off * 4, (VkDeviceSize)N * 4),
            bias_bi, gate_bi, { C, c_off, VK_WHOLE_SIZE }
        });
        struct { int M, N, K, epi; } gpc = { M, N, K, epi };
        vk.ts_mark(0);
        vk.dispatch(p_w8a16, ds_g, &gpc, 16, (N + 127) / 128, (M + gemm_bm - 1) / gemm_bm, 1);
        vk.ts_end(0);
    };
    auto rec_fp16_lin = [&](VkBuffer A, const std::string& wname, const VkDescriptorBufferInfo& bias_bi,
                            VkBuffer C, int M, int N, int K, int epi, VkDeviceSize a_off = 0, VkDeviceSize c_off = 0) {
        auto ds_g = vk.make_ds(p_gemm, { { A, a_off, VK_WHOLE_SIZE }, bi(wname), bias_bi,
                                         { d_dummy_f.buf, 0, d_dummy_f.size }, { C, c_off, VK_WHOLE_SIZE } });
        struct { int M, N, K, epi; } gpc = { M, N, K, epi };
        vk.ts_mark(1);
        vk.dispatch(p_gemm, ds_g, &gpc, 16, (N + 127) / 128, (M + 127) / 128, 1);
        vk.ts_end(1);
    };
    auto rec_norm = [&](VkBuffer src, const VkDescriptorBufferInfo& pA, const VkDescriptorBufferInfo& pB,
                        VkBuffer dst, int rows, int dim, int src_stride, int src_off, int mode_n, float eps,
                        VkDeviceSize s_byte_off = 0, VkDeviceSize d_byte_off = 0) {
        auto ds = vk.make_ds(p_norm, { { src, s_byte_off, VK_WHOLE_SIZE }, pA, pB, { dst, d_byte_off, VK_WHOLE_SIZE } });
        struct { int rows, D, src_stride, src_off, mode; float eps; } pc = { rows, dim, src_stride, src_off, mode_n, eps };
        vk.ts_mark(2);
        vk.dispatch(p_norm, ds, &pc, 24, (uint32_t)rows, 1, 1);
        vk.ts_end(2);
    };
    auto rec_rope = [&](VkBuffer src, const VkDescriptorBufferInfo& w_bi, VkBuffer dst,
                        int rows, int dim, int src_stride, int src_off, int do_rope) {
        auto ds = vk.make_ds(p_rope, { { src, 0, VK_WHOLE_SIZE }, w_bi, bi("rope.spatial_cos"), bi("rope.spatial_sin"), { dst, 0, VK_WHOLE_SIZE } });
        struct { int rows, D, src_stride, src_off, head_dim, span, do_rope; float eps; } pc = { rows, dim, src_stride, src_off, 128, SPAN, do_rope, 1e-6f };
        vk.ts_mark(3);
        vk.dispatch(p_rope, ds, &pc, 32, (uint32_t)rows, 1, 1);
        vk.ts_end(3);
    };
    auto dummy_bi = VkDescriptorBufferInfo{ d_dummy_f.buf, 0, d_dummy_f.size };
    auto dummy_kv = VkDescriptorBufferInfo{ d_dummy_kv.buf, 0, d_dummy_kv.size };

    std::vector<uint8_t> h_out((size_t)61 * H * W * 3);
    auto run_once = [&](double& out_loop_s, double& out_dit_s, double& out_dec_s) {
        vk.do_prof = prof_flag;
        memset(vk.prof_ms, 0, sizeof(vk.prof_ms));
        for (int i = 0; i < 30; ++i) kv[i].reset();
        int latent_offset = 0, lq_seen1 = 0, lq_h1_len = 0, lq_seen2 = 0, lq_h2_len = 0;
        int fd_idx = 0, rgb_written = 0, rgb_cur = 0;
        out_dit_s = 0.0; out_dec_s = 0.0;
        auto tl0 = std::chrono::steady_clock::now();

        for (int step = 0; step < 6; ++step) {
            int T_rgb = block_rgb[step], T_lat = block_lat[step], M = T_lat * SPAN;
            auto td0 = std::chrono::steady_clock::now();

            // 1. Upload LR chunk
            memcpy(d_lr_chunk.mapped, h_lr.data() + (size_t)rgb_cur * H * W * 3, (size_t)T_rgb * H * W * 3);
            if (step == 0) memset(staging.mapped, 0, (size_t)M * 192 * 2);

            // 2+3. Batch Patch Embed + LQ4xProj into ONE submit!
            vk.begin_cmd();
            {
                auto ds_p = vk.make_ds(p_io, { { d_lr_chunk.buf, 0, 16 }, { d_noise[step].buf, 0, d_noise[step].size },
                                               { d_recycle.buf, 0, d_recycle.size }, { d_patch_in.buf, 0, d_patch_in.size } });
                struct { uint32_t total; int p0, p1, p2, p3, mode; } ppc = { (uint32_t)M * 192u, T_lat, LH, LW, 0, 1 };
                vk.dispatch(p_io, ds_p, &ppc, 24, ((uint32_t)M * 192u + 255) / 256, 1, 1);
                rec_fp16_lin(d_patch_in.buf, "dit.patch_embedding.weight", bi("dit.patch_embedding.bias"), d_hidden.buf, M, D, 192, 1);
                if (step == 0) {
                    size_t zbytes = (size_t)M * 192 * 2;
                    VkBufferCopy zbc = { 0, 0, zbytes };
                    vk.cmd_copy(vk.cmd, staging.buf, d_patch_in.buf, 1, &zbc);
                    vk.barrier();
                } else {
                    auto ds_p2 = vk.make_ds(p_io, { { d_lr_chunk.buf, 0, 16 }, { d_noise[step].buf, 0, d_noise[step].size },
                                                    { d_recycle.buf, 0, d_recycle.size }, { d_patch_in.buf, 0, d_patch_in.size } });
                    struct { uint32_t total; int p0, p1, p2, p3, mode; } ppc2 = { (uint32_t)M * 192u, T_lat, LH, LW, 0, 2 };
                    vk.dispatch(p_io, ds_p2, &ppc2, 24, ((uint32_t)M * 192u + 255) / 256, 1, 1);
                }
                rec_fp16_lin(d_patch_in.buf, "dit.patch_embedding.weight", bi("dit.patch_embedding.bias"), d_norm.buf, M, D, 192, 1);
                rec_fp16_lin(d_norm.buf, "dit.sr_proj.weight", bi("dit.sr_proj.bias"), d_hidden.buf, M, D, D, 3);
            }
            {
                auto ds_u = vk.make_ds(p_io, { { d_lr_chunk.buf, 0, (VkDeviceSize)T_rgb * H * W * 3 }, { d_dummy_f.buf, 0, 16 },
                                               { d_dummy_kv.buf, 0, 16 }, { d_lq_u.buf, 0, (VkDeviceSize)T_rgb * FD_SPAN * 768 * 2 } });
                struct { uint32_t total; int p0, p1, p2, p3, mode; } upc = { (uint32_t)T_rgb * FD_SPAN * 768u, H, W, 0, 0, 0 };
                vk.dispatch(p_io, ds_u, &upc, 24, ((uint32_t)T_rgb * FD_SPAN * 768u + 255) / 256, 1, 1);

                int T_c1 = (step == 0) ? 11 : 4;
                int tot_c1 = T_c1 * FD_SPAN;
                for (int r0 = 0; r0 < tot_c1; r0 += IM2COL_ROWS) {
                    int rc = std::min(IM2COL_ROWS, tot_c1 - r0);
                    auto ds_i = vk.make_ds(p_im2, { { d_lq_u.buf, 0, VK_WHOLE_SIZE }, { d_lq_h1.buf, 0, VK_WHOLE_SIZE }, { d_ffn_mid.buf, 0, VK_WHOLE_SIZE } });
                    struct { int ro, hl, sf, tc, H, W, cin, ts, ss, OH, OW; } ipc = { r0, lq_h1_len, lq_seen1, T_rgb, LH, LW, 768, 2, 1, LH, LW };
                    vk.dispatch(p_im2, ds_i, &ipc, 44, (uint32_t)rc, 1, 1);
                    for (int n0 = 0; n0 < 2048; n0 += 512) {
                        int nc = std::min(512, 2048 - n0);
                        rec_w8a16(d_ffn_mid.buf, "lq.conv1.weight", bi_sub("lq.conv1.bias", n0 * 4, nc * 4), dummy_bi,
                                  d_attn_out.buf, rc, nc, 768 * 36, 1, 0, n0);
                        std::vector<VkBufferCopy> bcs(rc);
                        for (int rr = 0; rr < rc; ++rr)
                            bcs[rr] = { (VkDeviceSize)rr * nc * 2, (VkDeviceSize)(r0 + rr) * 2048 * 2 + n0 * 2, (VkDeviceSize)nc * 2 };
                        vk.cmd_copy(vk.cmd, d_attn_out.buf, d_lq_c1.buf, (uint32_t)rc, bcs.data());
                        vk.barrier();
                    }
                    if ((r0 / IM2COL_ROWS) % 16 == 15) {
                        vk.submit_wait(); vk.reset_ds_pool(); vk.begin_cmd();
                    }
                }
                rec_norm(d_lq_c1.buf, bi("lq.norm1.weight"), dummy_bi, d_lq_c1.buf, tot_c1, 2048, 2048, 0, 3, 1e-6f);
                VkBufferCopy h1c = { (VkDeviceSize)(T_rgb - 3) * FD_SPAN * 768 * 2, 0, (VkDeviceSize)3 * FD_SPAN * 768 * 2 };
                vk.cmd_copy(vk.cmd, d_lq_u.buf, d_lq_h1.buf, 1, &h1c);
                vk.barrier();
                lq_seen1 += T_rgb; lq_h1_len = 3;
                vk.submit_wait(); vk.reset_ds_pool(); vk.begin_cmd();

                for (int r0 = 0; r0 < M; r0 += IM2COL_ROWS) {
                    int rc = std::min(IM2COL_ROWS, M - r0);
                    auto ds_i = vk.make_ds(p_im2, { { d_lq_c1.buf, 0, VK_WHOLE_SIZE }, { d_lq_h2.buf, 0, VK_WHOLE_SIZE }, { d_ffn_mid.buf, 0, VK_WHOLE_SIZE } });
                    struct { int ro, hl, sf, tc, H, W, cin, ts, ss, OH, OW; } ipc = { r0, lq_h2_len, lq_seen2, T_c1, LH, LW, 2048, 2, 2, TH, TW };
                    vk.dispatch(p_im2, ds_i, &ipc, 44, (uint32_t)rc, 1, 1);
                    for (int n0 = 0; n0 < 3072; n0 += 512) {
                        int nc = std::min(512, 3072 - n0);
                        rec_w8a16(d_ffn_mid.buf, "lq.conv2.weight", bi_sub("lq.conv2.bias", n0 * 4, nc * 4), dummy_bi,
                                  d_attn_out.buf, rc, nc, 2048 * 36, 1, 0, n0);
                        std::vector<VkBufferCopy> bcs(rc);
                        for (int rr = 0; rr < rc; ++rr)
                            bcs[rr] = { (VkDeviceSize)rr * nc * 2, (VkDeviceSize)(r0 + rr) * 3072 * 2 + n0 * 2, (VkDeviceSize)nc * 2 };
                        vk.cmd_copy(vk.cmd, d_attn_out.buf, d_lq_c2.buf, (uint32_t)rc, bcs.data());
                        vk.barrier();
                    }
                }
                rec_norm(d_lq_c2.buf, bi("lq.norm2.weight"), dummy_bi, d_lq_c2.buf, M, 3072, 3072, 0, 3, 1e-6f);
                VkBufferCopy h2c = { (VkDeviceSize)(T_c1 - 3) * FD_SPAN * 2048 * 2, 0, (VkDeviceSize)3 * FD_SPAN * 2048 * 2 };
                vk.cmd_copy(vk.cmd, d_lq_c1.buf, d_lq_h2.buf, 1, &h2c);
                vk.barrier();
                lq_seen2 += T_c1; lq_h2_len = 3;
                rec_w8a16(d_lq_c2.buf, "lq.out_proj.weight", bi("lq.out_proj.bias"), dummy_bi, d_hidden.buf, M, D, D, 3);
            }
            vk.submit_wait();
            vk.reset_ds_pool();

            // 4. Rolling RoPE qpos + upload ALL 30 layers' KV metadata BEFORE recording DiT command buffer!
            int origin = std::max(0, latent_offset + T_lat - 22);
            int32_t* qp = (int32_t*)d_qpos.mapped;
            for (int f = 0; f < T_lat; ++f) qp[f] = latent_offset - origin + f;
            for (int l = 0; l < 30; ++l) kv[l].upload(origin);

            // 5+6. Batch 1 DiT block per submit (TDR-safe on WDDM, cuts submits from ~2880 -> 180!)
            for (int l = 0; l < 30; ++l) {
                vk.begin_cmd();
                std::string pfx = "b" + std::to_string(l);
                auto m_shift  = bi_sub(pfx + ".mod", 0 * D * 4, D * 4);
                auto m_scale  = bi_sub(pfx + ".mod", 1 * D * 4, D * 4);
                auto m_gate   = bi_sub(pfx + ".mod", 2 * D * 4, D * 4);
                auto m_cshift = bi_sub(pfx + ".mod", 3 * D * 4, D * 4);
                auto m_cscale = bi_sub(pfx + ".mod", 4 * D * 4, D * 4);
                auto m_cgate  = bi_sub(pfx + ".mod", 5 * D * 4, D * 4);

                rec_norm(d_hidden.buf, m_shift, m_scale, d_norm.buf, M, D, D, 0, 0, 1e-6f);
                rec_w8a16(d_norm.buf, pfx + ".a1.qkv_w", bi(pfx + ".a1.qkv_b"), dummy_bi, d_qkv.buf, M, D * 3, D, 1);
                rec_rope(d_qkv.buf, bi(pfx + ".a1.norm_q"), d_q.buf, M, D, D * 3, 0, 1);
                rec_rope(d_qkv.buf, bi(pfx + ".a1.norm_k"), d_k.buf, M, D, D * 3, D, 1);
                {
                    auto ds_c = vk.make_ds(p_copy, { { d_qkv.buf, 0, VK_WHOLE_SIZE }, { d_v.buf, 0, VK_WHOLE_SIZE } });
                    struct { int M, D, ss, so; } cpc = { M, D, D * 3, 2 * D };
                    vk.dispatch(p_copy, ds_c, &cpc, 16, ((uint32_t)M * D + 255) / 256, 1, 1);
                }
                {
                    VkDescriptorBufferInfo pk_bi = kv[l].capacity ? VkDescriptorBufferInfo{ kv[l].k.buf, 0, kv[l].k.size } : dummy_kv;
                    VkDescriptorBufferInfo pv_bi = kv[l].capacity ? VkDescriptorBufferInfo{ kv[l].v.buf, 0, kv[l].v.size } : dummy_kv;
                    VkDescriptorBufferInfo sl_bi = kv[l].capacity ? VkDescriptorBufferInfo{ kv[l].slots.buf, 0, kv[l].slots.size } : dummy_bi;
                    VkDescriptorBufferInfo pp_bi = kv[l].capacity ? VkDescriptorBufferInfo{ kv[l].ppos.buf, 0, kv[l].ppos.size } : dummy_bi;
                    auto ds_sa = vk.make_ds(p_sa, {
                        { d_q.buf, 0, VK_WHOLE_SIZE }, { d_k.buf, 0, VK_WHOLE_SIZE }, { d_v.buf, 0, VK_WHOLE_SIZE },
                        pk_bi, pv_bi, sl_bi, pp_bi, { d_qpos.buf, 0, d_qpos.size },
                        bi("rope.temporal_cos"), bi("rope.temporal_sin"), { d_attn_out.buf, 0, VK_WHOLE_SIZE }
                    });
                    struct { int H, W, QT, CAP, HEADS, WH, WW, TDIM; } sapc = { TH, TW, T_lat, kv[l].capacity, HEADS, 22, 40, 44 };
                    vk.ts_mark(4);
                    vk.dispatch(p_sa, ds_sa, &sapc, 32, 1, ((TH + sa_rows - 1) / sa_rows) * T_lat, HEADS);
                    vk.ts_end(4);
                }
                rec_w8a16(d_attn_out.buf, pfx + ".a1.o_w", bi(pfx + ".a1.o_b"), m_gate, d_hidden.buf, M, D, D, 4);
                kv[l].commit(vk, d_k.buf, d_v.buf, T_lat, latent_offset, SPAN);

                rec_norm(d_hidden.buf, bi(pfx + ".norm2.w"), bi(pfx + ".norm2.b"), d_norm.buf, M, D, D, 0, 1, 1e-6f);
                rec_w8a16(d_norm.buf, pfx + ".a2.q_w", bi(pfx + ".a2.q_b"), dummy_bi, d_qkv.buf, M, D, D, 1);
                rec_rope(d_qkv.buf, bi(pfx + ".a2.norm_q"), d_q.buf, M, D, D, 0, 0);
                {
                    auto ds_ca = vk.make_ds(p_ca, { { d_q.buf, 0, VK_WHOLE_SIZE }, bi(pfx + ".cross_k"), bi(pfx + ".cross_v"), { d_attn_out.buf, 0, VK_WHOLE_SIZE } });
                    struct { int M, KLEN, HEADS; } capc = { M, 512, HEADS };
                    vk.ts_mark(5);
                    vk.dispatch(p_ca, ds_ca, &capc, 12, (M + 63) / 64, HEADS, 1);
                    vk.ts_end(5);
                }
                rec_w8a16(d_attn_out.buf, pfx + ".a2.o_w", bi(pfx + ".a2.o_b"), dummy_bi, d_hidden.buf, M, D, D, 3);

                rec_norm(d_hidden.buf, m_cshift, m_cscale, d_norm.buf, M, D, D, 0, 0, 1e-6f);
                rec_w8a16(d_norm.buf, pfx + ".ffn.w1", bi(pfx + ".ffn.b1"), dummy_bi, d_ffn_mid.buf, M, FFN, D, 2);
                rec_w8a16(d_ffn_mid.buf, pfx + ".ffn.w2", bi(pfx + ".ffn.b2"), m_cgate, d_hidden.buf, M, D, FFN, 4);
                vk.submit_wait();
                vk.reset_ds_pool();
            }

            vk.begin_cmd();
            rec_norm(d_hidden.buf, bi("dit.out_shift"), bi("dit.out_scale"), d_norm.buf, M, D, D, 0, 0, 1e-6f);
            {
                auto ds_po = vk.make_ds(p_po, {
                    { d_norm.buf, 0, VK_WHOLE_SIZE }, bi("dit.proj_out.weight"), bi("dit.proj_out.bias"),
                    { d_noise[step].buf, 0, d_noise[step].size }, { d_res_lat.buf, 0, VK_WHOLE_SIZE }, { d_recycle.buf, 0, VK_WHOLE_SIZE }
                });
                struct { int M, T, LH, LW; } popc = { M, T_lat, LH, LW };
                vk.dispatch(p_po, ds_po, &popc, 16, (uint32_t)M, 3, 1);
            }
            vk.submit_wait();
            vk.reset_ds_pool();
            out_dit_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();

            // 7. FlashDecoder step(s) — ONE SINGLE submit per latent frame!
            auto tf0 = std::chrono::steady_clock::now();
            int lr_off = 0;
            for (int f = 0; f < T_lat; ++f) {
                int take = (fd_idx == 0) ? 1 : 4;
                memcpy(d_lr_chunk.mapped, h_lr.data() + (size_t)(rgb_cur + lr_off) * H * W * 3, (size_t)take * H * W * 3);
                vk.begin_cmd();
                {
                    auto ds_l = vk.make_ds(p_io, { { d_lr_chunk.buf, 0, (VkDeviceSize)take * H * W * 3 }, dummy_bi, dummy_kv, { d_fd_lrp.buf, 0, VK_WHOLE_SIZE } });
                    struct { uint32_t total; int p0, p1, p2, p3, mode; } lpc = { (uint32_t)take * FD_SPAN * 768u, H, W, 0, 0, 0 };
                    vk.dispatch(p_io, ds_l, &lpc, 24, ((uint32_t)take * FD_SPAN * 768u + 255) / 256, 1, 1);
                }
                rec_fp16_lin(d_fd_lrp.buf, "fd.lr_stem.weight", bi("fd.lr_stem.bias"), d_fd_lrf.buf, take * FD_SPAN, 48, 768, 1);
                if (fd_idx == 0) {
                    VkDeviceSize f0b = (VkDeviceSize)FD_SPAN * 48 * 2;
                    for (int rep = 1; rep < 4; ++rep) {
                        VkBufferCopy bc = { 0, (VkDeviceSize)rep * f0b, f0b };
                        vk.cmd_copy(vk.cmd, d_fd_lrf.buf, d_fd_lrf.buf, 1, &bc);
                    }
                    vk.barrier();
                }
                {
                    auto ds_ge = vk.make_ds(p_io, { { d_lr_chunk.buf, 0, 16 }, dummy_bi, { d_fd_lrf.buf, 0, VK_WHOLE_SIZE }, { d_fd_lre.buf, 0, VK_WHOLE_SIZE } });
                    struct { uint32_t total; int p0, p1, p2, p3, mode; } gepc = { (uint32_t)FD_SPAN * 192u, FD_SPAN, 0, 0, 0, 3 };
                    vk.dispatch(p_io, ds_ge, &gepc, 24, ((uint32_t)FD_SPAN * 192u + 255) / 256, 1, 1);
                    auto ds_dn = vk.make_ds(p_fdio, { { d_res_lat.buf, 0, VK_WHOLE_SIZE }, bi("vae.latents_mean"), bi("vae.latents_std"),
                                                     { d_fd_pix.buf, 0, VK_WHOLE_SIZE }, { d_fd_lat.buf, 0, VK_WHOLE_SIZE }, { d_fd_rgb.buf, 0, d_fd_rgb.size } });
                    struct { uint32_t total; int LH, LW, Tb, ti, first, mode; } dnpc = { (uint32_t)FD_SPAN * 48u, LH, LW, T_lat, f, 0, 0 };
                    vk.dispatch(p_fdio, ds_dn, &dnpc, 28, ((uint32_t)FD_SPAN * 48u + 255) / 256, 1, 1);
                }

                rec_fp16_lin(d_fd_lat.buf, "fd.latent_projection.weight", bi("fd.latent_projection.bias"), d_fd_h.buf, FD_SPAN, FD_DIM, 48, 1);
                rec_fp16_lin(d_fd_lre.buf, "fd.lr_early_projection.weight", dummy_bi, d_fd_h.buf, FD_SPAN, FD_DIM, 192, 3);

                // Backbone 12 layers
                int bb_prev = (fd_idx == 0) ? 0 : 1, bb_nf = bb_prev + 1;
                for (int bi_l = 0; bi_l < 12; ++bi_l) {
                    std::string bp = "fd.backbone.blocks." + std::to_string(bi_l);
                    rec_norm(d_fd_h.buf, bi(bp + ".attention_norm.weight"), dummy_bi, d_fd_n.buf, FD_SPAN, FD_DIM, FD_DIM, 0, 2, 1e-5f);
                    rec_fp16_lin(d_fd_n.buf, bp + ".attention.query.weight", bi(bp + ".attention.query.bias"), d_fd_q.buf, FD_SPAN, FD_DIM, FD_DIM, 1);
                    VkDeviceSize k_off = (VkDeviceSize)bb_prev * FD_SPAN * FD_KV * 2;
                    rec_fp16_lin(d_fd_n.buf, bp + ".attention.key.weight", bi(bp + ".attention.key.bias"), d_bb_k[bi_l].buf, FD_SPAN, FD_KV, FD_DIM, 1, 0, k_off);
                    rec_fp16_lin(d_fd_n.buf, bp + ".attention.value.weight", bi(bp + ".attention.value.bias"), d_bb_v[bi_l].buf, FD_SPAN, FD_KV, FD_DIM, 1, 0, k_off);
                    rec_norm(d_bb_k[bi_l].buf, bi(bp + ".attention.key_norm.weight"), dummy_bi, d_bb_k[bi_l].buf, FD_SPAN * 2, 64, 64, 0, 2, 1e-5f, k_off, k_off);
                    rec_norm(d_bb_v[bi_l].buf, bi(bp + ".attention.value_norm.weight"), dummy_bi, d_bb_v[bi_l].buf, FD_SPAN * 2, 64, 64, 0, 2, 1e-5f, k_off, k_off);
                    {
                        auto ds_fa = vk.make_ds(p_fa, { { d_fd_q.buf, 0, VK_WHOLE_SIZE }, { d_bb_k[bi_l].buf, 0, d_bb_k[bi_l].size }, { d_bb_v[bi_l].buf, 0, d_bb_v[bi_l].size }, { d_fd_ao.buf, 0, VK_WHOLE_SIZE } });
                        struct { int H, W, QF, NF, WH, WW; } fapc = { LH, LW, 1, bb_nf, 24, 24 };
                        vk.ts_mark(6);
                        vk.dispatch(p_fa, ds_fa, &fapc, 24, (LW + 15) / 16, (LH + fa_rows - 1) / fa_rows, 2);
                        vk.ts_end(6);
                    }
                    rec_fp16_lin(d_fd_ao.buf, bp + ".attention.output.weight", bi(bp + ".attention.output.bias"), d_fd_h.buf, FD_SPAN, FD_DIM, FD_DIM, 3);
                    if (bb_prev == 1) {
                        VkBufferCopy bc = { k_off, 0, (VkDeviceSize)FD_SPAN * FD_KV * 2 };
                        vk.cmd_copy(vk.cmd, d_bb_k[bi_l].buf, d_bb_k[bi_l].buf, 1, &bc);
                        vk.cmd_copy(vk.cmd, d_bb_v[bi_l].buf, d_bb_v[bi_l].buf, 1, &bc);
                        vk.barrier();
                    }
                    rec_norm(d_fd_h.buf, bi(bp + ".feed_forward_norm.weight"), dummy_bi, d_fd_n.buf, FD_SPAN, FD_DIM, FD_DIM, 0, 2, 1e-5f);
                    rec_fp16_lin(d_fd_n.buf, bp + ".feed_forward.gate.weight", bi(bp + ".feed_forward.gate.bias"), d_fd_g.buf, FD_SPAN, FD_HID, FD_DIM, 1);
                    rec_fp16_lin(d_fd_n.buf, bp + ".feed_forward.up.weight", bi(bp + ".feed_forward.up.bias"), d_fd_u.buf, FD_SPAN, FD_HID, FD_DIM, 1);
                    {
                        auto ds_sw = vk.make_ds(p_ew, { { d_fd_g.buf, 0, VK_WHOLE_SIZE }, { d_fd_u.buf, 0, VK_WHOLE_SIZE }, dummy_bi, { d_fd_g.buf, 0, VK_WHOLE_SIZE } });
                        struct { uint32_t n, D; int mode; } swpc = { (uint32_t)FD_SPAN * FD_HID, 1, 0 };
                        vk.dispatch(p_ew, ds_sw, &swpc, 12, ((uint32_t)FD_SPAN * FD_HID + 255) / 256, 1, 1);
                    }
                    rec_fp16_lin(d_fd_g.buf, bp + ".feed_forward.down.weight", bi(bp + ".feed_forward.down.bias"), d_fd_h.buf, FD_SPAN, FD_DIM, FD_HID, 3);
                }

                // Temporal projection + permute + lr_late_projection
                rec_fp16_lin(d_fd_h.buf, "fd.temporal_projection.weight", bi("fd.temporal_projection.bias"), d_fd_tp.buf, FD_SPAN, 4 * FD_DIM, FD_DIM, 1);
                {
                    auto ds_tp = vk.make_ds(p_io, { { d_lr_chunk.buf, 0, 16 }, dummy_bi, { d_fd_tp.buf, 0, VK_WHOLE_SIZE }, { d_fd_h.buf, 0, VK_WHOLE_SIZE } });
                    struct { uint32_t total; int p0, p1, p2, p3, mode; } tppc = { (uint32_t)4 * FD_SPAN * FD_DIM, FD_SPAN, FD_DIM, 0, 0, 4 };
                    vk.dispatch(p_io, ds_tp, &tppc, 24, ((uint32_t)4 * FD_SPAN * FD_DIM + 255) / 256, 1, 1);
                }
                rec_fp16_lin(d_fd_lrf.buf, "fd.lr_late_projection.weight", dummy_bi, d_fd_lrl.buf, 4 * FD_SPAN, FD_DIM, 48, 0);
                {
                    auto ds_add = vk.make_ds(p_ew, { { d_fd_h.buf, 0, VK_WHOLE_SIZE }, { d_fd_lrl.buf, 0, VK_WHOLE_SIZE }, dummy_bi, { d_fd_h.buf, 0, VK_WHOLE_SIZE } });
                    struct { uint32_t n, D; int mode; } apc = { (uint32_t)4 * FD_SPAN * FD_DIM, 1, 1 };
                    vk.dispatch(p_ew, ds_add, &apc, 12, ((uint32_t)4 * FD_SPAN * FD_DIM + 255) / 256, 1, 1);
                }

                // Temporal refinement 2 layers
                int rf_prev = (fd_idx == 0) ? 0 : 4, rf_nf = rf_prev + 4, rf_tok = 4 * FD_SPAN;
                for (int ri = 0; ri < 2; ++ri) {
                    std::string rp = "fd.temporal_refinement.blocks." + std::to_string(ri);
                    rec_norm(d_fd_h.buf, bi(rp + ".attention_norm.weight"), dummy_bi, d_fd_n.buf, rf_tok, FD_DIM, FD_DIM, 0, 2, 1e-5f);
                    rec_fp16_lin(d_fd_n.buf, rp + ".attention.query.weight", bi(rp + ".attention.query.bias"), d_fd_q.buf, rf_tok, FD_DIM, FD_DIM, 1);
                    VkDeviceSize k_off = (VkDeviceSize)rf_prev * FD_SPAN * FD_KV * 2;
                    rec_fp16_lin(d_fd_n.buf, rp + ".attention.key.weight", bi(rp + ".attention.key.bias"), d_rf_k[ri].buf, rf_tok, FD_KV, FD_DIM, 1, 0, k_off);
                    rec_fp16_lin(d_fd_n.buf, rp + ".attention.value.weight", bi(rp + ".attention.value.bias"), d_rf_v[ri].buf, rf_tok, FD_KV, FD_DIM, 1, 0, k_off);
                    rec_norm(d_rf_k[ri].buf, bi(rp + ".attention.key_norm.weight"), dummy_bi, d_rf_k[ri].buf, rf_tok * 2, 64, 64, 0, 2, 1e-5f, k_off, k_off);
                    rec_norm(d_rf_v[ri].buf, bi(rp + ".attention.value_norm.weight"), dummy_bi, d_rf_v[ri].buf, rf_tok * 2, 64, 64, 0, 2, 1e-5f, k_off, k_off);
                    {
                        auto ds_fa = vk.make_ds(p_fa, { { d_fd_q.buf, 0, VK_WHOLE_SIZE }, { d_rf_k[ri].buf, 0, d_rf_k[ri].size }, { d_rf_v[ri].buf, 0, d_rf_v[ri].size }, { d_fd_ao.buf, 0, VK_WHOLE_SIZE } });
                        struct { int H, W, QF, NF, WH, WW; } fapc = { LH, LW, 4, rf_nf, 24, 24 };
                        vk.ts_mark(6);
                        vk.dispatch(p_fa, ds_fa, &fapc, 24, (LW + 15) / 16, ((LH + fa_rows - 1) / fa_rows) * 4, 2);
                        vk.ts_end(6);
                    }
                    rec_fp16_lin(d_fd_ao.buf, rp + ".attention.output.weight", bi(rp + ".attention.output.bias"), d_fd_h.buf, rf_tok, FD_DIM, FD_DIM, 3);
                    if (rf_prev == 4) {
                        VkBufferCopy bc = { k_off, 0, (VkDeviceSize)rf_tok * FD_KV * 2 };
                        vk.cmd_copy(vk.cmd, d_rf_k[ri].buf, d_rf_k[ri].buf, 1, &bc);
                        vk.cmd_copy(vk.cmd, d_rf_v[ri].buf, d_rf_v[ri].buf, 1, &bc);
                        vk.barrier();
                    }
                    rec_norm(d_fd_h.buf, bi(rp + ".feed_forward_norm.weight"), dummy_bi, d_fd_n.buf, rf_tok, FD_DIM, FD_DIM, 0, 2, 1e-5f);
                    rec_fp16_lin(d_fd_n.buf, rp + ".feed_forward.gate.weight", bi(rp + ".feed_forward.gate.bias"), d_fd_g.buf, rf_tok, FD_HID, FD_DIM, 1);
                    rec_fp16_lin(d_fd_n.buf, rp + ".feed_forward.up.weight", bi(rp + ".feed_forward.up.bias"), d_fd_u.buf, rf_tok, FD_HID, FD_DIM, 1);
                    {
                        auto ds_sw = vk.make_ds(p_ew, { { d_fd_g.buf, 0, VK_WHOLE_SIZE }, { d_fd_u.buf, 0, VK_WHOLE_SIZE }, dummy_bi, { d_fd_g.buf, 0, VK_WHOLE_SIZE } });
                        struct { uint32_t n, D; int mode; } swpc = { (uint32_t)rf_tok * FD_HID, 1, 0 };
                        vk.dispatch(p_ew, ds_sw, &swpc, 12, ((uint32_t)rf_tok * FD_HID + 255) / 256, 1, 1);
                    }
                    rec_fp16_lin(d_fd_g.buf, rp + ".feed_forward.down.weight", bi(rp + ".feed_forward.down.bias"), d_fd_h.buf, rf_tok, FD_DIM, FD_HID, 3);
                }

                // Spatial projection (Linear -> SiLU -> Linear) + pixel_shuffle(16) -> uint8 RGB
                rec_fp16_lin(d_fd_h.buf, "fd.spatial_projection.0.weight", bi("fd.spatial_projection.0.bias"), d_fd_g.buf, rf_tok, FD_HID, FD_DIM, 1);
                {
                    auto ds_si = vk.make_ds(p_io, { { d_lr_chunk.buf, 0, 16 }, dummy_bi, { d_fd_g.buf, 0, VK_WHOLE_SIZE }, { d_fd_ao.buf, 0, 16 } });
                    struct { uint32_t total; int p0, p1, p2, p3, mode; } sipc = { (uint32_t)rf_tok * FD_HID, 0, 0, 0, 0, 5 };
                    vk.dispatch(p_io, ds_si, &sipc, 24, ((uint32_t)rf_tok * FD_HID + 255) / 256, 1, 1);
                }
                rec_fp16_lin(d_fd_g.buf, "fd.spatial_projection.2.weight", bi("fd.spatial_projection.2.bias"), d_fd_pix.buf, rf_tok, 768, FD_HID, 1);
                {
                    auto ds_ps = vk.make_ds(p_fdio, { { d_res_lat.buf, 0, 16 }, dummy_bi, dummy_bi,
                                                     { d_fd_pix.buf, 0, VK_WHOLE_SIZE }, { d_fd_lat.buf, 0, 16 }, { d_fd_rgb.buf, 0, d_fd_rgb.size } });
                    struct { uint32_t total; int LH, LW, Tb, ti, first, mode; } pspc = { (uint32_t)take * H * W * 3u, LH, LW, 0, 0, fd_idx == 0 ? 1 : 0, 1 };
                    vk.dispatch(p_fdio, ds_ps, &pspc, 28, ((uint32_t)take * H * W * 3u + 255) / 256, 1, 1);
                }
                vk.submit_wait();
                vk.reset_ds_pool();
                memcpy(h_out.data() + (size_t)rgb_written * H * W * 3, d_fd_rgb.mapped, (size_t)take * H * W * 3);
                rgb_written += take; lr_off += take; fd_idx++;
            }
            out_dec_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();
            latent_offset += T_lat; rgb_cur += T_rgb;
            printf("[step %d/6] dit=%.2f s dec=%.2f s\n", step + 1, out_dit_s, out_dec_s);
        }
        out_loop_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
        printf("[profile] batched: dit=%.2f s | dec=%.2f s | total=%.2f s\n", out_dit_s, out_dec_s, out_loop_s);
        if (prof_flag) {
            double s = 0; for (int i = 0; i < 7; ++i) s += vk.prof_ms[i];
            double k = (s > 0) ? (100.0 / s) : 0.0;
            printf("[gpu_pct] w8a16=%.1f%% | fp16_lin=%.1f%% | norm=%.1f%% | rope=%.1f%% | self_attn=%.1f%% | cross_attn=%.1f%% | flash_attn=%.1f%%\n",
                   vk.prof_ms[0]*k, vk.prof_ms[1]*k, vk.prof_ms[2]*k, vk.prof_ms[3]*k, vk.prof_ms[4]*k, vk.prof_ms[5]*k, vk.prof_ms[6]*k);
            printf("[gpu_est_s] w8a16=%.2f | fp16_lin=%.2f | norm=%.2f | rope=%.2f | self_attn=%.2f | cross_attn=%.2f | flash_attn=%.2f\n",
                   vk.prof_ms[0]*k*out_loop_s*0.01, vk.prof_ms[1]*k*out_loop_s*0.01, vk.prof_ms[2]*k*out_loop_s*0.01,
                   vk.prof_ms[3]*k*out_loop_s*0.01, vk.prof_ms[4]*k*out_loop_s*0.01, vk.prof_ms[5]*k*out_loop_s*0.01, vk.prof_ms[6]*k*out_loop_s*0.01);
        }
    };

    for (int w = 0; w < warmups; ++w) {
        double ls, ds, fs; run_once(ls, ds, fs);
        printf("[warmup %d/%d] loop=%.3f s (dit=%.3f s, dec=%.3f s)\n", w + 1, warmups, ls, ds, fs);
    }
    for (int r = 0; r < runs; ++r) {
        double ls, ds, fs; run_once(ls, ds, fs);
        uint64_t hh = 14695981039346656037ULL;
        for (uint8_t b : h_out) { hh ^= b; hh *= 1099511628211ULL; }
        printf("[steady %d/%d] loop=%.3f s (%.3f fps) dit=%.3f s dec=%.3f s fnv64=%016llx\n",
               r + 1, runs, ls, 61.0 / ls, ds, fs, (unsigned long long)hh);
    }
    vk.report_mem("end");
    if (!out_bin.empty()) {
        std::ofstream of(out_bin, std::ios::binary);
        of.write((const char*)h_out.data(), h_out.size());
        printf("[out] wrote %s (%zu bytes)\n", out_bin.c_str(), h_out.size());
    }
    return 0;
}
