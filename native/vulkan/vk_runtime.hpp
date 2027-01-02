#pragma once

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace rvk {

inline std::string last_operation = "initialization";

inline void check(VkResult result, const char* operation) {
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(result));
}

struct API {
    HMODULE loader = nullptr;
    PFN_vkGetInstanceProcAddr instance_proc = nullptr;
    PFN_vkGetDeviceProcAddr device_proc = nullptr;
    PFN_vkCreateInstance CreateInstance = nullptr;
    PFN_vkDestroyInstance DestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices = nullptr;
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 GetPhysicalDeviceFeatures2 = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties = nullptr;
    PFN_vkCreateDevice CreateDevice = nullptr;
    PFN_vkDestroyDevice DestroyDevice = nullptr;
    PFN_vkGetDeviceQueue GetDeviceQueue = nullptr;
    PFN_vkCreateBuffer CreateBuffer = nullptr;
    PFN_vkDestroyBuffer DestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements = nullptr;
    PFN_vkAllocateMemory AllocateMemory = nullptr;
    PFN_vkFreeMemory FreeMemory = nullptr;
    PFN_vkBindBufferMemory BindBufferMemory = nullptr;
    PFN_vkMapMemory MapMemory = nullptr;
    PFN_vkUnmapMemory UnmapMemory = nullptr;
    PFN_vkCreateShaderModule CreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule DestroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout = nullptr;
    PFN_vkCreatePipelineLayout CreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout DestroyPipelineLayout = nullptr;
    PFN_vkCreateDescriptorPool CreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool DestroyDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets AllocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets UpdateDescriptorSets = nullptr;
    PFN_vkCreateComputePipelines CreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline DestroyPipeline = nullptr;
    PFN_vkCreateCommandPool CreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool DestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer BeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer EndCommandBuffer = nullptr;
    PFN_vkCmdBindPipeline CmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants CmdPushConstants = nullptr;
    PFN_vkCmdDispatch CmdDispatch = nullptr;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;
    PFN_vkCmdCopyBuffer CmdCopyBuffer = nullptr;
    PFN_vkQueueSubmit QueueSubmit = nullptr;
    PFN_vkQueueWaitIdle QueueWaitIdle = nullptr;

    API() {
        loader = LoadLibraryA("vulkan-1.dll");
        if (!loader) throw std::runtime_error("vulkan-1.dll not found");
        instance_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
            GetProcAddress(loader, "vkGetInstanceProcAddr"));
        CreateInstance = iproc<PFN_vkCreateInstance>(nullptr, "vkCreateInstance");
    }
    ~API() { if (loader) FreeLibrary(loader); }
    template <typename T> T iproc(VkInstance instance, const char* name) {
        return reinterpret_cast<T>(instance_proc(instance, name));
    }
    template <typename T> T dproc(VkDevice device, const char* name) {
        return reinterpret_cast<T>(device_proc(device, name));
    }
    void load_instance(VkInstance instance) {
        DestroyInstance = iproc<PFN_vkDestroyInstance>(instance, "vkDestroyInstance");
        EnumeratePhysicalDevices = iproc<PFN_vkEnumeratePhysicalDevices>(instance, "vkEnumeratePhysicalDevices");
        GetPhysicalDeviceProperties = iproc<PFN_vkGetPhysicalDeviceProperties>(instance, "vkGetPhysicalDeviceProperties");
        GetPhysicalDeviceMemoryProperties = iproc<PFN_vkGetPhysicalDeviceMemoryProperties>(instance, "vkGetPhysicalDeviceMemoryProperties");
        GetPhysicalDeviceQueueFamilyProperties = iproc<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(instance, "vkGetPhysicalDeviceQueueFamilyProperties");
        GetPhysicalDeviceFeatures2 = iproc<PFN_vkGetPhysicalDeviceFeatures2>(instance, "vkGetPhysicalDeviceFeatures2");
        EnumerateDeviceExtensionProperties = iproc<PFN_vkEnumerateDeviceExtensionProperties>(instance, "vkEnumerateDeviceExtensionProperties");
        CreateDevice = iproc<PFN_vkCreateDevice>(instance, "vkCreateDevice");
        device_proc = iproc<PFN_vkGetDeviceProcAddr>(instance, "vkGetDeviceProcAddr");
    }
    void load_device(VkDevice device) {
        DestroyDevice = dproc<PFN_vkDestroyDevice>(device, "vkDestroyDevice");
        GetDeviceQueue = dproc<PFN_vkGetDeviceQueue>(device, "vkGetDeviceQueue");
        CreateBuffer = dproc<PFN_vkCreateBuffer>(device, "vkCreateBuffer");
        DestroyBuffer = dproc<PFN_vkDestroyBuffer>(device, "vkDestroyBuffer");
        GetBufferMemoryRequirements = dproc<PFN_vkGetBufferMemoryRequirements>(device, "vkGetBufferMemoryRequirements");
        AllocateMemory = dproc<PFN_vkAllocateMemory>(device, "vkAllocateMemory");
        FreeMemory = dproc<PFN_vkFreeMemory>(device, "vkFreeMemory");
        BindBufferMemory = dproc<PFN_vkBindBufferMemory>(device, "vkBindBufferMemory");
        MapMemory = dproc<PFN_vkMapMemory>(device, "vkMapMemory");
        UnmapMemory = dproc<PFN_vkUnmapMemory>(device, "vkUnmapMemory");
        CreateShaderModule = dproc<PFN_vkCreateShaderModule>(device, "vkCreateShaderModule");
        DestroyShaderModule = dproc<PFN_vkDestroyShaderModule>(device, "vkDestroyShaderModule");
        CreateDescriptorSetLayout = dproc<PFN_vkCreateDescriptorSetLayout>(device, "vkCreateDescriptorSetLayout");
        DestroyDescriptorSetLayout = dproc<PFN_vkDestroyDescriptorSetLayout>(device, "vkDestroyDescriptorSetLayout");
        CreatePipelineLayout = dproc<PFN_vkCreatePipelineLayout>(device, "vkCreatePipelineLayout");
        DestroyPipelineLayout = dproc<PFN_vkDestroyPipelineLayout>(device, "vkDestroyPipelineLayout");
        CreateDescriptorPool = dproc<PFN_vkCreateDescriptorPool>(device, "vkCreateDescriptorPool");
        DestroyDescriptorPool = dproc<PFN_vkDestroyDescriptorPool>(device, "vkDestroyDescriptorPool");
        AllocateDescriptorSets = dproc<PFN_vkAllocateDescriptorSets>(device, "vkAllocateDescriptorSets");
        UpdateDescriptorSets = dproc<PFN_vkUpdateDescriptorSets>(device, "vkUpdateDescriptorSets");
        CreateComputePipelines = dproc<PFN_vkCreateComputePipelines>(device, "vkCreateComputePipelines");
        DestroyPipeline = dproc<PFN_vkDestroyPipeline>(device, "vkDestroyPipeline");
        CreateCommandPool = dproc<PFN_vkCreateCommandPool>(device, "vkCreateCommandPool");
        DestroyCommandPool = dproc<PFN_vkDestroyCommandPool>(device, "vkDestroyCommandPool");
        AllocateCommandBuffers = dproc<PFN_vkAllocateCommandBuffers>(device, "vkAllocateCommandBuffers");
        BeginCommandBuffer = dproc<PFN_vkBeginCommandBuffer>(device, "vkBeginCommandBuffer");
        EndCommandBuffer = dproc<PFN_vkEndCommandBuffer>(device, "vkEndCommandBuffer");
        CmdBindPipeline = dproc<PFN_vkCmdBindPipeline>(device, "vkCmdBindPipeline");
        CmdBindDescriptorSets = dproc<PFN_vkCmdBindDescriptorSets>(device, "vkCmdBindDescriptorSets");
        CmdPushConstants = dproc<PFN_vkCmdPushConstants>(device, "vkCmdPushConstants");
        CmdDispatch = dproc<PFN_vkCmdDispatch>(device, "vkCmdDispatch");
        CmdPipelineBarrier = dproc<PFN_vkCmdPipelineBarrier>(device, "vkCmdPipelineBarrier");
        CmdCopyBuffer = dproc<PFN_vkCmdCopyBuffer>(device, "vkCmdCopyBuffer");
        QueueSubmit = dproc<PFN_vkQueueSubmit>(device, "vkQueueSubmit");
        QueueWaitIdle = dproc<PFN_vkQueueWaitIdle>(device, "vkQueueWaitIdle");
    }
};

struct Context {
    API api;
    VkInstance instance = nullptr;
    VkPhysicalDevice physical = nullptr;
    VkDevice device = nullptr;
    VkQueue queue = nullptr;
    VkCommandPool command_pool = nullptr;
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memory_properties{};
    uint32_t queue_family = 0;

    Context() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "ReCaVSR-kimi31";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        instance_info.pApplicationInfo = &app;
        check(api.CreateInstance(&instance_info, nullptr, &instance), "vkCreateInstance");
        api.load_instance(instance);
        uint32_t count = 0;
        check(api.EnumeratePhysicalDevices(instance, &count, nullptr), "vkEnumeratePhysicalDevices");
        if (!count) throw std::runtime_error("No Vulkan physical device");
        std::vector<VkPhysicalDevice> devices(count);
        check(api.EnumeratePhysicalDevices(instance, &count, devices.data()), "vkEnumeratePhysicalDevices data");
        physical = devices[0];
        api.GetPhysicalDeviceProperties(physical, &properties);
        api.GetPhysicalDeviceMemoryProperties(physical, &memory_properties);
        uint32_t family_count = 0;
        api.GetPhysicalDeviceQueueFamilyProperties(physical, &family_count, nullptr);
        std::vector<VkQueueFamilyProperties> families(family_count);
        api.GetPhysicalDeviceQueueFamilyProperties(physical, &family_count, families.data());
        bool found = false;
        for (uint32_t i = 0; i < family_count; ++i) {
            if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                queue_family = i;
                found = true;
                break;
            }
        }
        if (!found) throw std::runtime_error("No compute queue");
        VkPhysicalDeviceShaderBfloat16FeaturesKHR bf16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cooperative{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features.pNext = &v11;
        v11.pNext = &v12;
        v12.pNext = &cooperative;
        cooperative.pNext = &bf16;
        api.GetPhysicalDeviceFeatures2(physical, &features);
        if (!v11.storageBuffer16BitAccess || !v12.shaderFloat16 ||
            !cooperative.cooperativeMatrix || !bf16.shaderBFloat16Type)
            throw std::runtime_error("Required 16-bit/cooperative matrix features unavailable");
        uint32_t extension_count = 0;
        check(api.EnumerateDeviceExtensionProperties(physical, nullptr, &extension_count, nullptr), "vkEnumerateDeviceExtensionProperties");
        std::vector<VkExtensionProperties> extensions(extension_count);
        check(api.EnumerateDeviceExtensionProperties(physical, nullptr, &extension_count, extensions.data()), "vkEnumerateDeviceExtensionProperties data");
        const char* required[] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME};
        for (const char* name : required) {
            bool supported = false;
            for (const auto& extension : extensions)
                if (std::strcmp(extension.extensionName, name) == 0) supported = true;
            if (!supported) throw std::runtime_error(std::string("Missing device extension ") + name);
        }
        float priority = 1.0f;
        VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queue_info.queueFamilyIndex = queue_family;
        queue_info.queueCount = 1;
        queue_info.pQueuePriorities = &priority;
        VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        device_info.pNext = &features;
        device_info.queueCreateInfoCount = 1;
        device_info.pQueueCreateInfos = &queue_info;
        device_info.enabledExtensionCount = 2;
        device_info.ppEnabledExtensionNames = required;
        check(api.CreateDevice(physical, &device_info, nullptr, &device), "vkCreateDevice");
        api.load_device(device);
        api.GetDeviceQueue(device, queue_family, 0, &queue);
        VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool_info.queueFamilyIndex = queue_family;
        pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        check(api.CreateCommandPool(device, &pool_info, nullptr, &command_pool), "vkCreateCommandPool");
    }
    ~Context() {
        if (command_pool) api.DestroyCommandPool(device, command_pool, nullptr);
        if (device) api.DestroyDevice(device, nullptr);
        if (instance) api.DestroyInstance(instance, nullptr);
    }
    uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags flags) const {
        for (uint32_t i = 0; i < memory_properties.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) &&
                (memory_properties.memoryTypes[i].propertyFlags & flags) == flags)
                return i;
        }
        throw std::runtime_error("No compatible memory type");
    }
    VkCommandBuffer command() const {
        VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        info.commandPool = command_pool;
        info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        info.commandBufferCount = 1;
        VkCommandBuffer buffer = nullptr;
        check(api.AllocateCommandBuffers(device, &info, &buffer), "vkAllocateCommandBuffers");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(api.BeginCommandBuffer(buffer, &begin), "vkBeginCommandBuffer");
        return buffer;
    }
    void submit(VkCommandBuffer buffer) const {
        check(api.EndCommandBuffer(buffer), "vkEndCommandBuffer");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &buffer;
        VkResult submitted = api.QueueSubmit(queue, 1, &submit, nullptr);
        if (submitted != VK_SUCCESS) {
            std::cerr << "vkQueueSubmit operation=" << last_operation << " result=" << submitted << "\n";
            check(submitted, "vkQueueSubmit");
        }
        VkResult waited = api.QueueWaitIdle(queue);
        if (waited != VK_SUCCESS) {
            std::cerr << "vkQueueWaitIdle operation=" << last_operation << " result=" << waited << "\n";
            check(waited, "vkQueueWaitIdle");
        }
    }
};

struct Buffer {
    inline static uint64_t allocated_total = 0, peak_total = 0;
    Context* context = nullptr;
    VkBuffer handle = nullptr;
    VkDeviceMemory memory = nullptr;
    VkDeviceSize size = 0;
    VkDeviceSize allocated = 0;
    uint32_t memory_index = 0;
    Buffer() = default;
    Buffer(Context& ctx, VkDeviceSize bytes, VkMemoryPropertyFlags flags) : context(&ctx), size(bytes) {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = bytes;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(ctx.api.CreateBuffer(ctx.device, &info, nullptr, &handle), "vkCreateBuffer");
        VkMemoryRequirements requirements{};
        ctx.api.GetBufferMemoryRequirements(ctx.device, handle, &requirements);
        memory_index = ctx.memory_type(requirements.memoryTypeBits, flags);
        VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocate.allocationSize = requirements.size;
        allocate.memoryTypeIndex = memory_index;
        allocated = requirements.size;
        allocated_total += allocated;
        peak_total = std::max(peak_total, allocated_total);
        check(ctx.api.AllocateMemory(ctx.device, &allocate, nullptr, &memory), "vkAllocateMemory");
        check(ctx.api.BindBufferMemory(ctx.device, handle, memory, 0), "vkBindBufferMemory");
    }
    ~Buffer() {
        if (memory) { allocated_total -= allocated; context->api.FreeMemory(context->device, memory, nullptr); }
        if (handle) context->api.DestroyBuffer(context->device, handle, nullptr);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept { *this = std::move(other); }
    Buffer& operator=(Buffer&& other) noexcept {
        if (this != &other) {
            this->~Buffer();
            context = other.context; handle = other.handle; memory = other.memory;
            size = other.size; allocated = other.allocated; memory_index = other.memory_index;
            other.handle = nullptr; other.memory = nullptr;
        }
        return *this;
    }
    void upload(const void* data, VkDeviceSize bytes) const {
        void* mapped = nullptr;
        check(context->api.MapMemory(context->device, memory, 0, bytes, 0, &mapped), "vkMapMemory");
        std::memcpy(mapped, data, bytes);
        context->api.UnmapMemory(context->device, memory);
    }
    void download(void* data, VkDeviceSize bytes) const {
        void* mapped = nullptr;
        check(context->api.MapMemory(context->device, memory, 0, bytes, 0, &mapped), "vkMapMemory");
        std::memcpy(data, mapped, bytes);
        context->api.UnmapMemory(context->device, memory);
    }
    void upload_device(const void* data, VkDeviceSize bytes) const {
        const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        Buffer staging(*context, bytes, host);
        staging.upload(data, bytes);
        VkCommandBuffer command = context->command();
        VkBufferCopy region{0, 0, bytes};
        last_operation = "upload_device";
        context->api.CmdCopyBuffer(command, staging.handle, handle, 1, &region);
        context->submit(command);
    }
    void download_device(void* data, VkDeviceSize bytes) const {
        const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        Buffer staging(*context, bytes, host);
        VkCommandBuffer command = context->command();
        VkBufferCopy region{0, 0, bytes};
        last_operation = "download_device";
        context->api.CmdCopyBuffer(command, handle, staging.handle, 1, &region);
        context->submit(command);
        staging.download(data, bytes);
    }
};

struct Pipeline {
    Context* context = nullptr;
    std::string name;
    VkShaderModule shader = nullptr;
    VkDescriptorSetLayout set_layout = nullptr;
    VkPipelineLayout layout = nullptr;
    VkPipeline pipeline = nullptr;
    VkDescriptorPool pool = nullptr;
    VkDescriptorSet set = nullptr;
    Pipeline(Context& ctx, const std::string& path, uint32_t bindings, uint32_t push_bytes) : context(&ctx), name(path) {
        std::ifstream stream(path, std::ios::binary | std::ios::ate);
        if (!stream) throw std::runtime_error("Cannot open SPIR-V " + path);
        std::vector<uint8_t> code(stream.tellg());
        stream.seekg(0);
        stream.read(reinterpret_cast<char*>(code.data()), code.size());
        VkShaderModuleCreateInfo shader_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        shader_info.codeSize = code.size();
        shader_info.pCode = reinterpret_cast<const uint32_t*>(code.data());
        check(ctx.api.CreateShaderModule(ctx.device, &shader_info, nullptr, &shader), "vkCreateShaderModule");
        std::vector<VkDescriptorSetLayoutBinding> layout_bindings(bindings);
        for (uint32_t i = 0; i < bindings; ++i) {
            layout_bindings[i].binding = i;
            layout_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            layout_bindings[i].descriptorCount = 1;
            layout_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        set_info.bindingCount = bindings;
        set_info.pBindings = layout_bindings.data();
        check(ctx.api.CreateDescriptorSetLayout(ctx.device, &set_info, nullptr, &set_layout), "vkCreateDescriptorSetLayout");
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
        VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout_info.setLayoutCount = 1;
        layout_info.pSetLayouts = &set_layout;
        layout_info.pushConstantRangeCount = push_bytes ? 1 : 0;
        layout_info.pPushConstantRanges = push_bytes ? &range : nullptr;
        check(ctx.api.CreatePipelineLayout(ctx.device, &layout_info, nullptr, &layout), "vkCreatePipelineLayout");
        VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline_info.stage.module = shader;
        pipeline_info.stage.pName = "main";
        pipeline_info.layout = layout;
        check(ctx.api.CreateComputePipelines(ctx.device, nullptr, 1, &pipeline_info, nullptr, &pipeline), "vkCreateComputePipelines");
        VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, bindings};
        VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool_info.maxSets = 1;
        pool_info.poolSizeCount = 1;
        pool_info.pPoolSizes = &pool_size;
        check(ctx.api.CreateDescriptorPool(ctx.device, &pool_info, nullptr, &pool), "vkCreateDescriptorPool");
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = pool;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &set_layout;
        check(ctx.api.AllocateDescriptorSets(ctx.device, &allocate, &set), "vkAllocateDescriptorSets");
    }
    ~Pipeline() {
        if (pool) context->api.DestroyDescriptorPool(context->device, pool, nullptr);
        if (pipeline) context->api.DestroyPipeline(context->device, pipeline, nullptr);
        if (layout) context->api.DestroyPipelineLayout(context->device, layout, nullptr);
        if (set_layout) context->api.DestroyDescriptorSetLayout(context->device, set_layout, nullptr);
        if (shader) context->api.DestroyShaderModule(context->device, shader, nullptr);
    }
    void bind(const std::vector<Buffer*>& buffers, const std::vector<VkDeviceSize>& offsets = {}) const {
        std::vector<VkDescriptorBufferInfo> infos(buffers.size());
        std::vector<VkWriteDescriptorSet> writes(buffers.size());
        for (size_t i = 0; i < buffers.size(); ++i) {
            const VkDeviceSize offset = offsets.empty() ? 0 : offsets[i];
            infos[i] = {buffers[i]->handle, offset, buffers[i]->size - offset};
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        context->api.UpdateDescriptorSets(context->device, writes.size(), writes.data(), 0, nullptr);
    }
    void dispatch(VkCommandBuffer command, uint32_t x, uint32_t y, uint32_t z,
                  const void* push = nullptr, uint32_t push_bytes = 0) const {
        last_operation = name;
        context->api.CmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        context->api.CmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        if (push_bytes) context->api.CmdPushConstants(command, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
        context->api.CmdDispatch(command, x, y, z);
    }
};

}  // namespace rvk
