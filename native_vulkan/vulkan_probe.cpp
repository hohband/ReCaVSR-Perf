// Probe AMD RX 9060 XT (RDNA4) Vulkan capabilities, memory heaps/budget, and cooperative matrix configs!
#include "vulkan_mini.h"
#include <cstdio>
#include <cstring>
#include <vector>

static const char* comp_name(VkComponentTypeKHR t) {
    switch (t) {
        case VK_COMPONENT_TYPE_FLOAT16_KHR: return "FP16";
        case VK_COMPONENT_TYPE_FLOAT32_KHR: return "FP32";
        case VK_COMPONENT_TYPE_SINT8_KHR:   return "INT8";
        case VK_COMPONENT_TYPE_UINT8_KHR:   return "UINT8";
        case VK_COMPONENT_TYPE_SINT32_KHR:  return "INT32";
        case VK_COMPONENT_TYPE_BFLOAT16_KHR:return "BF16";
        case VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT: return "FP8_E4M3";
        case VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT: return "FP8_E5M2";
        default: return "OTHER";
    }
}

int main() {
    HMODULE lib = LoadLibraryA("vulkan-1.dll");
    if (!lib) { fprintf(stderr, "Failed to load vulkan-1.dll\n"); return 1; }
    auto vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)GetProcAddress(lib, "vkGetInstanceProcAddr");
    auto vkCreateInstance = (PFN_vkCreateInstance)vkGetInstanceProcAddr(nullptr, "vkCreateInstance");

    VkApplicationInfo app = {};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "recavsr_vk_probe";
    app.apiVersion = VK_MAKE_API_VERSION(0, 1, 3, 0);
    VkInstanceCreateInfo ici = {};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance inst = nullptr;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) {
        fprintf(stderr, "vkCreateInstance failed\n"); return 1;
    }

    auto vkEnumPD = (PFN_vkEnumeratePhysicalDevices)vkGetInstanceProcAddr(inst, "vkEnumeratePhysicalDevices");
    auto vkGetProps = (PFN_vkGetPhysicalDeviceProperties)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties");
    auto vkGetMem2 = (PFN_vkGetPhysicalDeviceMemoryProperties2)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceMemoryProperties2");
    auto vkEnumExt = (PFN_vkEnumerateDeviceExtensionProperties)vkGetInstanceProcAddr(inst, "vkEnumerateDeviceExtensionProperties");
    auto vkGetCoop = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");

    uint32_t pdc = 0;
    vkEnumPD(inst, &pdc, nullptr);
    std::vector<VkPhysicalDevice> pds(pdc);
    vkEnumPD(inst, &pdc, pds.data());

    for (uint32_t i = 0; i < pdc; ++i) {
        VkPhysicalDeviceProperties props = {};
        vkGetProps(pds[i], &props);
        printf("GPU[%u]: %s (vendor=0x%04x device=0x%04x api=%u.%u.%u)\n",
               i, props.deviceName, props.vendorID, props.deviceID,
               (props.apiVersion >> 22) & 0x7f, (props.apiVersion >> 12) & 0x3ff, props.apiVersion & 0xfff);

        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {};
        budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 mp2 = {};
        mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        mp2.pNext = &budget;
        vkGetMem2(pds[i], &mp2);
        printf("  Memory Heaps (%u):\n", mp2.memoryProperties.memoryHeapCount);
        for (uint32_t h = 0; h < mp2.memoryProperties.memoryHeapCount; ++h) {
            printf("    heap[%u]: size=%.1f MiB flags=0x%x budget=%.1f MiB usage=%.1f MiB\n",
                   h, mp2.memoryProperties.memoryHeaps[h].size / (1024.0 * 1024.0),
                   mp2.memoryProperties.memoryHeaps[h].flags,
                   budget.heapBudget[h] / (1024.0 * 1024.0),
                   budget.heapUsage[h] / (1024.0 * 1024.0));
        }

        uint32_t ec = 0;
        vkEnumExt(pds[i], nullptr, &ec, nullptr);
        std::vector<VkExtensionProperties> exts(ec);
        vkEnumExt(pds[i], nullptr, &ec, exts.data());
        bool has_coop = false, has_fp8 = false, has_budget = false;
        for (auto& e : exts) {
            if (!strcmp(e.extensionName, "VK_KHR_cooperative_matrix")) has_coop = true;
            if (!strcmp(e.extensionName, "VK_EXT_shader_float8")) has_fp8 = true;
            if (!strcmp(e.extensionName, "VK_EXT_memory_budget")) has_budget = true;
        }
        printf("  Extensions: coop_matrix=%d float8=%d mem_budget=%d\n", has_coop, has_fp8, has_budget);

        if (has_coop && vkGetCoop) {
            uint32_t cc = 0;
            vkGetCoop(pds[i], &cc, nullptr);
            std::vector<VkCooperativeMatrixPropertiesKHR> cm(cc);
            for (auto& c : cm) c.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            vkGetCoop(pds[i], &cc, cm.data());
            printf("  Cooperative Matrix configs (%u):\n", cc);
            for (auto& c : cm) {
                printf("    %ux%ux%u  A=%-8s B=%-8s C=%-8s R=%-8s scope=%u\n",
                       c.MSize, c.NSize, c.KSize, comp_name(c.AType), comp_name(c.BType),
                       comp_name(c.CType), comp_name(c.ResultType), c.scope);
            }
        }
    }
    return 0;
}
