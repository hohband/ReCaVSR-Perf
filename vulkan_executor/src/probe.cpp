#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <windows.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <set>
#include <fstream>
#include <sstream>

static PFN_vkGetInstanceProcAddr gipa = nullptr;
#define ILOAD(h, name) PFN_##name name = reinterpret_cast<PFN_##name>(gipa(h, #name))

int main(int argc, char** argv) {
    std::string out = argc > 1 ? argv[1] : "vk_probe.json";
    HMODULE dll = LoadLibraryA("vulkan-1.dll");
    if (!dll) return 1;
    gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(dll, "vkGetInstanceProcAddr"));
    if (!gipa) return 1;
    PFN_vkCreateInstance createInstance = reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.pApplicationName = "recavsr-vk-probe"; app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    if (createInstance(&ici, nullptr, &inst) != VK_SUCCESS) return 3;
    ILOAD(inst, vkEnumeratePhysicalDevices);
    ILOAD(inst, vkGetPhysicalDeviceProperties);
    ILOAD(inst, vkGetPhysicalDeviceProperties2);
    ILOAD(inst, vkGetPhysicalDeviceMemoryProperties);
    ILOAD(inst, vkEnumerateDeviceExtensionProperties);
    ILOAD(inst, vkGetPhysicalDeviceFeatures2);
    ILOAD(inst, vkCreateDevice);
    ILOAD(inst, vkGetPhysicalDeviceQueueFamilyProperties);
    ILOAD(inst, vkGetDeviceQueue);
    ILOAD(inst, vkDeviceWaitIdle);
    ILOAD(inst, vkDestroyDevice);
    ILOAD(inst, vkDestroyInstance);

    uint32_t nd = 0; vkEnumeratePhysicalDevices(inst, &nd, nullptr);
    std::vector<VkPhysicalDevice> devs(nd); vkEnumeratePhysicalDevices(inst, &nd, devs.data());
    std::ofstream f(out);
    f << "{\n  \"instance_api_version\":\"1.3\",\n  \"physical_device_count\":" << nd << ",\n  \"devices\":[\n";
    for (uint32_t d = 0; d < nd; ++d) {
        VkPhysicalDeviceProperties props{}; vkGetPhysicalDeviceProperties(devs[d], &props);
        VkPhysicalDeviceMemoryProperties mem{}; vkGetPhysicalDeviceMemoryProperties(devs[d], &mem);
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        VkPhysicalDeviceSubgroupProperties sub{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES}; p2.pNext = &sub;
        vkGetPhysicalDeviceProperties2(devs[d], &p2);
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceShaderFloat8FeaturesEXT f8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
        f2.pNext = &f11; f11.pNext = &f12; f12.pNext = &f13; f13.pNext = &cmf; cmf.pNext = &f8;
        vkGetPhysicalDeviceFeatures2(devs[d], &f2);
        uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(devs[d], nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> exts(ne); vkEnumerateDeviceExtensionProperties(devs[d], nullptr, &ne, exts.data());
        std::set<std::string> enames; for (auto& e : exts) enames.insert(e.extensionName);
        bool coop = enames.count("VK_KHR_cooperative_matrix") && cmf.cooperativeMatrix;
        uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(devs[d], &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qprops(nq); vkGetPhysicalDeviceQueueFamilyProperties(devs[d], &nq, qprops.data());
        int qfamily = -1; for (uint32_t q = 0; q < nq; ++q) if (qprops[q].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfamily = (int)q; break; }
        int res = -1;
        if (qfamily >= 0) {
            std::vector<const char*> dev_exts;
            for (const char* en : {"VK_KHR_cooperative_matrix"}) if (enames.count(en)) dev_exts.push_back(en);
            VkPhysicalDeviceFeatures2 cf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            VkPhysicalDeviceVulkan11Features cf11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
            VkPhysicalDeviceVulkan12Features cf12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
            VkPhysicalDeviceVulkan13Features cf13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
            VkPhysicalDeviceCooperativeMatrixFeaturesKHR ccmf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
            cf.pNext = &cf11; cf11.pNext = &cf12; cf12.pNext = &cf13; cf13.pNext = &ccmf;
            cf12.shaderFloat16 = f12.shaderFloat16;
            cf11.storageBuffer16BitAccess = f11.storageBuffer16BitAccess;
            cf11.storageBuffer16BitAccess = f11.storageBuffer16BitAccess;
            cf13.maintenance4 = VK_FALSE;
            ccmf.cooperativeMatrix = coop ? VK_TRUE : VK_FALSE;
            float prio = 1.0f; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex = qfamily; qci.queueCount = 1; qci.pQueuePriorities = &prio;
            VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.pNext = &cf; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci; dci.ppEnabledExtensionNames = dev_exts.data(); dci.enabledExtensionCount = (uint32_t)dev_exts.size();
            VkDevice dev = VK_NULL_HANDLE; res = vkCreateDevice(devs[d], &dci, nullptr, &dev);
            if (res == VK_SUCCESS) { vkDeviceWaitIdle(dev); vkDestroyDevice(dev, nullptr); }
        }
        f << "    {\"name\":\"" << props.deviceName << "\",\"vendor_id\":" << props.vendorID << ",\"device_id\":" << props.deviceID
          << ",\"device_type\":" << props.deviceType << ",\"driver_version_raw\":" << props.driverVersion
          << ",\"api_version\":\"" << VK_API_VERSION_MAJOR(props.apiVersion) << "." << VK_API_VERSION_MINOR(props.apiVersion) << "." << VK_API_VERSION_PATCH(props.apiVersion) << "\""
          << ",\"subgroup_size\":" << sub.subgroupSize << ",\"max_subgroup_size\":" << sub.subgroupSize
          << ",\"max_compute_shared_memory_bytes\":" << props.limits.maxComputeSharedMemorySize
          << ",\"shader_float16\":" << (f12.shaderFloat16 ? "true" : "false")
          << ",\"storage_buffer_16bit\":" << (f11.storageBuffer16BitAccess ? "true" : "false")
          << ",\"cooperative_matrix_supported\":" << (coop ? "true" : "false")
          << ",\"logical_device_create_with_coop_result\":" << res
          << ",\"compute_queue_family\":" << qfamily
          << ",\"memory_heaps\":[{\"size\":" << mem.memoryHeaps[0].size << ",\"flags\":" << mem.memoryHeaps[0].flags << "}],\"memory_heaps_count\":" << mem.memoryHeapCount << ",\"memory_heaps_list\":[";
        for (uint32_t h = 0; h < mem.memoryHeapCount; ++h) { if (h) f << ","; f << "{\"size\":" << mem.memoryHeaps[h].size << ",\"flags\":" << mem.memoryHeaps[h].flags << "}"; }
        f << "],\"relevant_extensions\":["; bool first = true;
        for (auto& e : exts) if (strstr(e.extensionName, "cooperative") || strstr(e.extensionName, "float") || strstr(e.extensionName, "bf16") || strstr(e.extensionName, "bfloat") || strstr(e.extensionName, "int8") || strstr(e.extensionName, "subgroup")) { if (!first) f << ","; first = false; f << "\"" << e.extensionName << "\""; }
        f << "]}" << (d + 1 < nd ? "," : "") << "\n";
    }
    f << "  ]\n}\n"; f.close();
    vkDestroyInstance(inst, nullptr);
    return 0;
}
