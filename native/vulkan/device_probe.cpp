#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <windows.h>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

static HMODULE loader;
static PFN_vkGetInstanceProcAddr get_proc;

template <typename T>
static T proc(VkInstance instance, const char* name) {
    return reinterpret_cast<T>(get_proc(instance, name));
}

int main() {
    loader = LoadLibraryA("vulkan-1.dll");
    if (!loader) {
        std::cerr << "vulkan-1.dll not found\n";
        return 1;
    }
    get_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(loader, "vkGetInstanceProcAddr"));
    auto create_instance = proc<PFN_vkCreateInstance>(nullptr, "vkCreateInstance");
    if (!create_instance) {
        std::cerr << "vkCreateInstance is null\n";
        return 4;
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "recavsr-kimi31-probe";
    app.apiVersion = VK_API_VERSION_1_3;
    const char* extension = VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    ci.enabledExtensionCount = 1;
    ci.ppEnabledExtensionNames = &extension;
    VkInstance instance = nullptr;
    std::cerr << "stage=create_instance\n";
    if (create_instance(&ci, nullptr, &instance) != VK_SUCCESS) return 2;
    auto enumerate_devices = proc<PFN_vkEnumeratePhysicalDevices>(instance, "vkEnumeratePhysicalDevices");
    if (!enumerate_devices) {
        std::cerr << "vkEnumeratePhysicalDevices is null\n";
        return 5;
    }
    uint32_t count = 0;
    std::cerr << "stage=enumerate\n";
    VkResult enumerate_result = enumerate_devices(instance, &count, nullptr);
    std::cerr << "enumerate_result=" << enumerate_result << " count=" << count << "\n";
    if (count == 0 || count > 16) return 3;
    std::vector<VkPhysicalDevice> devices(count);
    std::cerr << "stage=enumerate_data capacity=" << devices.capacity() << "\n";
    enumerate_result = enumerate_devices(instance, &count, devices.data());
    std::cerr << "enumerate_data_result=" << enumerate_result << " count=" << count << "\n";
    auto get_properties = proc<PFN_vkGetPhysicalDeviceProperties2>(instance, "vkGetPhysicalDeviceProperties2");
    auto get_features = proc<PFN_vkGetPhysicalDeviceFeatures2>(instance, "vkGetPhysicalDeviceFeatures2");
    auto get_memory = proc<PFN_vkGetPhysicalDeviceMemoryProperties2>(instance, "vkGetPhysicalDeviceMemoryProperties2");
    auto get_coop = proc<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    auto destroy_instance = proc<PFN_vkDestroyInstance>(instance, "vkDestroyInstance");
    for (VkPhysicalDevice device : devices) {
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        std::cerr << "stage=properties\n";
        get_properties(device, &properties);
        std::cout << "device=" << properties.properties.deviceName
                  << " api=" << VK_API_VERSION_MAJOR(properties.properties.apiVersion)
                  << "." << VK_API_VERSION_MINOR(properties.properties.apiVersion)
                  << "." << VK_API_VERSION_PATCH(properties.properties.apiVersion)
                  << " driver=" << properties.properties.driverVersion << "\n";
        VkPhysicalDeviceShaderBfloat16FeaturesKHR bf16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
        VkPhysicalDeviceShaderFloat8FeaturesEXT fp8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features.pNext = &v12;
        v12.pNext = &coop;
        coop.pNext = &bf16;
        bf16.pNext = &fp8;
        std::cerr << "stage=features\n";
        get_features(device, &features);
        std::cout << "shaderFloat16=" << v12.shaderFloat16 << " shaderInt8=" << v12.shaderInt8
                  << " cooperativeMatrix=" << coop.cooperativeMatrix
                  << " bf16Type=" << bf16.shaderBFloat16Type
                  << " bf16Matrix=" << bf16.shaderBFloat16CooperativeMatrix
                  << " fp8Matrix=" << fp8.shaderFloat8CooperativeMatrix << "\n";
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 memory{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
        memory.pNext = &budget;
        std::cerr << "stage=memory\n";
        get_memory(device, &memory);
        for (uint32_t i = 0; i < memory.memoryProperties.memoryHeapCount; ++i) {
            std::cout << "heap=" << i << " size=" << memory.memoryProperties.memoryHeaps[i].size
                      << " budget=" << budget.heapBudget[i] << " usage=" << budget.heapUsage[i] << "\n";
        }
        std::cerr << "stage=coop\n";
        if (get_coop) {
            uint32_t stages = 0;
            get_coop(device, &stages, nullptr);
            std::vector<VkCooperativeMatrixPropertiesKHR> entries(stages, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
            get_coop(device, &stages, entries.data());
            std::cout << "cooperative_matrix_entries=" << stages << "\n";
            for (const auto& entry : entries) {
                std::cout << "M=" << entry.MSize << " N=" << entry.NSize << " K=" << entry.KSize
                          << " A=" << entry.AType << " B=" << entry.BType << " C=" << entry.CType
                          << " result=" << entry.ResultType << " saturating=" << entry.saturatingAccumulation << "\n";
            }
        }
    }
    destroy_instance(instance, nullptr);
    FreeLibrary(loader);
    return 0;
}
