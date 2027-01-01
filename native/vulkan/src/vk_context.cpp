#include "rcsrvk/vk.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>

namespace rcsvk {

void vk_check(VkResult result, const char* what) {
  if (result == VK_SUCCESS) return;
  std::fprintf(stderr, "Vulkan error %d at %s\n", static_cast<int>(result), what);
  std::fflush(stderr);
  std::abort();
}

namespace {

const char* result_name(VkResult result) {
  switch (result) {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_NOT_READY: return "VK_NOT_READY";
    case VK_TIMEOUT: return "VK_TIMEOUT";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_FRAGMENTED_POOL: return "VK_ERROR_FRAGMENTED_POOL";
    default: return "VK_ERROR_UNKNOWN";
  }
}

void fail(std::string* error, const std::string& text) {
  if (error) *error = text;
  std::fprintf(stderr, "vulkan: %s\n", text.c_str());
}

}  // namespace

Device::~Device() { destroy(); }

bool Device::init(int physical_device_index, std::string* error) {
  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "recavsr_vulkan";
  app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
  app.pEngineName = "recavsr";
  app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
  // 1.3 is the floor for the cooperative matrix extension and for the 16 bit
  // storage features used by the weight buffers.
  app.apiVersion = VK_API_VERSION_1_3;

  VkInstanceCreateInfo instance_info{};
  instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  instance_info.pApplicationInfo = &app;
  RCSR_VK_CHECK(vkCreateInstance(&instance_info, nullptr, &instance_));

  uint32_t count = 0;
  RCSR_VK_CHECK(vkEnumeratePhysicalDevices(instance_, &count, nullptr));
  if (count == 0) {
    fail(error, "no Vulkan physical device");
    destroy();
    return false;
  }
  std::vector<VkPhysicalDevice> devices(count);
  RCSR_VK_CHECK(vkEnumeratePhysicalDevices(instance_, &count, devices.data()));

  auto device_local = [&](VkPhysicalDevice pd) {
    VkPhysicalDeviceMemoryProperties mem{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mem);
    uint64_t best = 0;
    for (uint32_t i = 0; i < mem.memoryHeapCount; ++i) {
      if (mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
        if (mem.memoryHeaps[i].size > best) best = mem.memoryHeaps[i].size;
      }
    }
    return best;
  };
  auto is_discrete = [&](VkPhysicalDevice pd) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(pd, &props);
    return props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
  };

  if (physical_device_index >= 0) {
    if (physical_device_index >= static_cast<int>(count)) {
      fail(error, "requested Vulkan device index out of range");
      destroy();
      return false;
    }
    physical_ = devices[physical_device_index];
  } else {
    // Prefer a discrete GPU, then the one with the largest local memory: the
    // weight resident budget is what decides whether the model fits.
    size_t best = 0;
    bool found = false;
    for (size_t i = 0; i < devices.size(); ++i) {
      if (!found || (is_discrete(devices[i]) && !is_discrete(devices[best])) ||
          (is_discrete(devices[i]) == is_discrete(devices[best]) &&
           device_local(devices[i]) > device_local(devices[best]))) {
        best = i;
        found = true;
      }
    }
    physical_ = devices[best];
  }

  VkPhysicalDeviceProperties props{};
  vkGetPhysicalDeviceProperties(physical_, &props);
  name_ = props.deviceName;
  api_version_ = props.apiVersion;
  driver_version_ = props.driverVersion;
  device_local_bytes_ = 0;
  max_storage_buffer_range_ = props.limits.maxStorageBufferRange;
  vkGetPhysicalDeviceMemoryProperties(physical_, &memory_properties_);
  for (uint32_t i = 0; i < memory_properties_.memoryHeapCount; ++i) {
    if (memory_properties_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
      if (memory_properties_.memoryHeaps[i].size > device_local_bytes_) {
        device_local_bytes_ = memory_properties_.memoryHeaps[i].size;
      }
    }
  }

  uint32_t family_count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(physical_, &family_count, nullptr);
  std::vector<VkQueueFamilyProperties> families(family_count);
  vkGetPhysicalDeviceQueueFamilyProperties(physical_, &family_count, families.data());
  bool found_family = false;
  for (uint32_t i = 0; i < family_count; ++i) {
    if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
      queue_family_ = i;
      found_family = true;
      break;
    }
  }
  if (!found_family) {
    fail(error, "no compute queue family");
    destroy();
    return false;
  }

  VkPhysicalDeviceVulkan12Features features12{};
  features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  VkPhysicalDeviceVulkan11Features features11{};
  features11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
  features11.pNext = &features12;
  VkPhysicalDeviceFeatures2 features{};
  features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  features.pNext = &features11;

  VkPhysicalDeviceBufferDeviceAddressFeatures bda{};
  bda.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
  bda.pNext = &features.pNext;

  VkPhysicalDeviceFeatures2 query{};
  query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  query.pNext = &bda;
  vkGetPhysicalDeviceFeatures2(physical_, &query);

  fp16_storage_ = features11.storageBuffer16BitAccess == VK_TRUE;
  const VkPhysicalDeviceSubgroupProperties subgroup_props = [&] {
    VkPhysicalDeviceSubgroupProperties p{};
    p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    return p;
  }();
  (void)subgroup_props;
  subgroup_size_ = 32;
  {
    // The subgroup size is reported through VkPhysicalDeviceSubgroupProperties
    // which needs its own query chain.
    VkPhysicalDeviceSubgroupProperties sp{};
    sp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &sp;
    vkGetPhysicalDeviceProperties2(physical_, &p2);
    subgroup_size_ = sp.subgroupSize;
  }
  {
    VkPhysicalDeviceDriverProperties driver{};
    driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &driver;
    vkGetPhysicalDeviceProperties2(physical_, &p2);
    driver_ = std::string(driver.driverName) + " " + driver.driverInfo;
  }

  // The optional features are enabled with a fallback chain: a driver that
  // advertises a feature it cannot actually enable makes vkCreateDevice fail,
  // and the executor has to run on whatever the driver really offers.
  struct FeatureSet {
    bool float16;
    bool storage16;
    bool storage8;
    bool bda;
  };
  const FeatureSet preferred[] = {
      {features12.shaderFloat16 == VK_TRUE,
       features11.storageBuffer16BitAccess == VK_TRUE,
       features12.storageBuffer8BitAccess == VK_TRUE,
       bda.bufferDeviceAddress == VK_TRUE},
      {false, features11.storageBuffer16BitAccess == VK_TRUE,
       features12.storageBuffer8BitAccess == VK_TRUE,
       bda.bufferDeviceAddress == VK_TRUE},
      {false, false, features12.storageBuffer8BitAccess == VK_TRUE,
       bda.bufferDeviceAddress == VK_TRUE},
      {false, false, false, bda.bufferDeviceAddress == VK_TRUE},
      {false, false, false, false},
  };

  float priority = 1.0f;
  VkDeviceQueueCreateInfo queue_info{};
  queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  queue_info.queueFamilyIndex = queue_family_;
  queue_info.queueCount = 1;
  queue_info.pQueuePriorities = &priority;

  bool created = false;
  for (const FeatureSet& set : preferred) {
    VkPhysicalDeviceVulkan12Features enable12{};
    enable12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    enable12.shaderFloat16 = set.float16 ? VK_TRUE : VK_FALSE;
    enable12.storageBuffer8BitAccess = set.storage8 ? VK_TRUE : VK_FALSE;
    enable12.uniformBufferStandardLayout = features12.uniformBufferStandardLayout;
    enable12.hostQueryReset = features12.hostQueryReset;
    VkPhysicalDeviceVulkan11Features enable11{};
    enable11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    enable11.pNext = &enable12;
    enable11.shaderDrawParameters = features11.shaderDrawParameters;
    enable11.multiview = features11.multiview;
    enable11.storageBuffer16BitAccess = set.storage16 ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceBufferDeviceAddressFeatures enable_bda{};
    enable_bda.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    enable_bda.pNext = &enable11;
    enable_bda.bufferDeviceAddress = set.bda ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceFeatures2 enable{};
    enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    enable.pNext = &enable_bda;
    enable.features = features.features;
    enable.features.shaderInt64 = features.features.shaderInt64;
    enable.features.shaderInt16 = features.features.shaderInt16;
    enable.features.shaderFloat64 = features.features.shaderFloat64;

    VkDeviceCreateInfo device_info{};
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.pNext = &enable;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    if (vkCreateDevice(physical_, &device_info, nullptr, &device_) == VK_SUCCESS) {
      fp16_storage_ = set.storage16;
      float16_arithmetic_ = set.float16;
      created = true;
      break;
    }
  }
  if (!created) {
    fail(error, "vkCreateDevice failed for every feature combination");
    destroy();
    return false;
  }
  vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

  if (!createCommandResources()) {
    destroy();
    return false;
  }
  return true;
}

bool Device::createCommandResources() {
  VkCommandPoolCreateInfo pool_info{};
  pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pool_info.queueFamilyIndex = queue_family_;
  RCSR_VK_CHECK(vkCreateCommandPool(device_, &pool_info, nullptr, &command_pool_));

  VkCommandBufferAllocateInfo alloc{};
  alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  alloc.commandPool = command_pool_;
  alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  alloc.commandBufferCount = 1;
  RCSR_VK_CHECK(vkAllocateCommandBuffers(device_, &alloc, &command_));

  VkFenceCreateInfo fence_info{};
  fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  RCSR_VK_CHECK(vkCreateFence(device_, &fence_info, nullptr, &fence_));
  return true;
}

void Device::destroy() {
  if (device_ != VK_NULL_HANDLE) {
    vkDeviceWaitIdle(device_);
    destroyBuffer(&upload_staging_);
    if (command_pool_ != VK_NULL_HANDLE) {
      vkDestroyCommandPool(device_, command_pool_, nullptr);
      command_pool_ = VK_NULL_HANDLE;
    }
    if (fence_ != VK_NULL_HANDLE) {
      vkDestroyFence(device_, fence_, nullptr);
      fence_ = VK_NULL_HANDLE;
    }
    vkDestroyDevice(device_, nullptr);
    device_ = VK_NULL_HANDLE;
  }
  if (instance_ != VK_NULL_HANDLE) {
    vkDestroyInstance(instance_, nullptr);
    instance_ = VK_NULL_HANDLE;
  }
  physical_ = VK_NULL_HANDLE;
  queue_ = VK_NULL_HANDLE;
  command_ = VK_NULL_HANDLE;
  recording_ = false;
  recording_started_ = false;
}

bool Device::allocateBufferMemory(Buffer* out, VkDeviceSize bytes,
                                  VkMemoryPropertyFlags flags) {
  VkMemoryRequirements requirements{};
  vkGetBufferMemoryRequirements(device_, out->handle, &requirements);

  // The candidate memory types, in preference order.  A discrete card often
  // exposes its host visible device local memory through a ReBAR aperture that
  // is much smaller than the card, so a large allocation has to fall back to
  // the plain device local heap - and a host visible request must never fall
  // back to a type that cannot be mapped, or the caller would write to a null
  // pointer.
  std::vector<uint32_t> candidates;
  const bool want_host_visible = (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
  if (want_host_visible) {
    const VkMemoryPropertyFlags with_coherent =
        flags | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags plain_visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    for (const VkMemoryPropertyFlags wanted : {with_coherent, flags, plain_visible}) {
      for (uint32_t i = 0; i < memory_properties_.memoryTypeCount; ++i) {
        if ((requirements.memoryTypeBits & (1u << i)) == 0) continue;
        const VkMemoryPropertyFlags have = memory_properties_.memoryTypes[i].propertyFlags;
        if ((have & wanted) == wanted) candidates.push_back(i);
      }
    }
  } else {
    for (uint32_t i = 0; i < memory_properties_.memoryTypeCount; ++i) {
      if ((requirements.memoryTypeBits & (1u << i)) == 0) continue;
      const VkMemoryPropertyFlags have = memory_properties_.memoryTypes[i].propertyFlags;
      if ((have & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) candidates.push_back(i);
    }
  }
  for (uint32_t i = 0; i < memory_properties_.memoryTypeCount; ++i) {
    if ((requirements.memoryTypeBits & (1u << i)) == 0) continue;
    const VkMemoryPropertyFlags have = memory_properties_.memoryTypes[i].propertyFlags;
    const bool host_visible = (have & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    if (host_visible == want_host_visible) candidates.push_back(i);
  }

  uint32_t chosen = UINT32_MAX;
  VkDeviceSize chosen_size = 0;
  for (uint32_t type : candidates) {
    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = requirements.size;
    alloc.memoryTypeIndex = type;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    const VkResult result = vkAllocateMemory(device_, &alloc, nullptr, &memory);
    if (result == VK_SUCCESS) {
      out->memory = memory;
      chosen = type;
      chosen_size = requirements.size;
      break;
    }
    // Out of memory or a fragmented pool: try the next candidate.
    if (result != VK_ERROR_OUT_OF_DEVICE_MEMORY && result != VK_ERROR_FRAGMENTED_POOL) {
      vk_check(result, "vkAllocateMemory");
    }
  }
  if (chosen == UINT32_MAX) {
    std::fprintf(stderr, "vulkan: no memory type could hold %llu bytes\n",
                 static_cast<unsigned long long>(requirements.size));
    return false;
  }
  RCSR_VK_CHECK(vkBindBufferMemory(device_, out->handle, out->memory, 0));
  const bool host_visible =
      (memory_properties_.memoryTypes[chosen].propertyFlags &
       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
  if (host_visible) {
    void* mapped = nullptr;
    RCSR_VK_CHECK(vkMapMemory(device_, out->memory, 0, VK_WHOLE_SIZE, 0, &mapped));
    out->mapped = mapped;
    out->coherent = (memory_properties_.memoryTypes[chosen].propertyFlags &
                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
  }
  if (memory_properties_.memoryTypes[chosen].propertyFlags &
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
    used_bytes_ += chosen_size;
    out->counted = chosen_size;
  }
  return true;
}

bool Device::createBuffer(Buffer* out, VkDeviceSize bytes, VkBufferUsageFlags usage,
                          bool host_visible) {
  memset(out, 0, sizeof(*out));
  if (bytes == 0) bytes = 4;
  VkBufferCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.size = bytes;
  info.usage = usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  RCSR_VK_CHECK(vkCreateBuffer(device_, &info, nullptr, &out->handle));
  out->size = bytes;
  const VkMemoryPropertyFlags flags =
      host_visible ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                   : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  if (!allocateBufferMemory(out, bytes, flags)) {
    vkDestroyBuffer(device_, out->handle, nullptr);
    out->handle = VK_NULL_HANDLE;
    return false;
  }
  return true;
}

void Device::destroyBuffer(Buffer* buffer) {
  if (buffer == nullptr) return;
  if (!buffer->owned) {
    buffer->handle = VK_NULL_HANDLE;
    buffer->memory = VK_NULL_HANDLE;
    buffer->size = 0;
    buffer->mapped = nullptr;
    buffer->offset = 0;
    return;
  }
  if (buffer->mapped != nullptr) {
    vkUnmapMemory(device_, buffer->memory);
    buffer->mapped = nullptr;
  }
  if (buffer->handle != VK_NULL_HANDLE) {
    vkDestroyBuffer(device_, buffer->handle, nullptr);
    buffer->handle = VK_NULL_HANDLE;
  }
  if (buffer->memory != VK_NULL_HANDLE) {
    vkFreeMemory(device_, buffer->memory, nullptr);
    buffer->memory = VK_NULL_HANDLE;
  }
  // The device local memory counter has to follow the free, otherwise the
  // report counts the staging buffers of the uploads as if they were still
  // resident.
  if (used_bytes_ >= buffer->counted) {
    used_bytes_ -= buffer->counted;
  } else {
    used_bytes_ = 0;
  }
  buffer->counted = 0;
  buffer->size = 0;
}

namespace {

// Submits a short command buffer and waits for it; used for one off uploads.
bool submit_and_wait(VkDevice device, VkQueue queue, VkCommandPool pool,
                      const std::function<void(VkCommandBuffer)>& record) {
  VkCommandBufferAllocateInfo alloc{};
  alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  alloc.commandPool = pool;
  alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  alloc.commandBufferCount = 1;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  RCSR_VK_CHECK(vkAllocateCommandBuffers(device, &alloc, &cmd));
  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  RCSR_VK_CHECK(vkBeginCommandBuffer(cmd, &begin));
  record(cmd);
  RCSR_VK_CHECK(vkEndCommandBuffer(cmd));
  VkSubmitInfo submit{};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  // The fence has to exist before the submission: a fence that is created
  // afterwards is never signalled, and the wait below would block forever.
  VkFenceCreateInfo fence_info{};
  fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  VkFence fence = VK_NULL_HANDLE;
  RCSR_VK_CHECK(vkCreateFence(device, &fence_info, nullptr, &fence));
  RCSR_VK_CHECK(vkQueueSubmit(queue, 1, &submit, fence));
  RCSR_VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
  vkDestroyFence(device, fence, nullptr);
  vkFreeCommandBuffers(device, pool, 1, &cmd);
  return true;
}

}  // namespace

bool Device::upload(const Buffer& dst, const void* src, VkDeviceSize bytes,
                     VkDeviceSize offset) {
  if (bytes == 0) return true;
  if (dst.mapped != nullptr) {
    std::memcpy(static_cast<uint8_t*>(dst.mapped) + offset, src,
                static_cast<size_t>(bytes));
    if (!dst.coherent) {
      // The allocation is not host coherent, so the write has to be made
      // visible to the device explicitly.
      VkMappedMemoryRange range{};
      range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
      range.memory = dst.memory;
      range.offset = offset;
      range.size = bytes;
      RCSR_VK_CHECK(vkFlushMappedMemoryRanges(device_, 1, &range));
    }
    return true;
  }
  Buffer staging{};
  if (upload_staging_.size < bytes) {
    // The staging buffer is cached: the streamed weights upload 44 MB
    // hundreds of times per run and an allocation per upload is expensive.
    destroyBuffer(&upload_staging_);
    if (!createBuffer(&upload_staging_, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true)) {
      return false;
    }
  }
  staging = upload_staging_;
  if (staging.mapped == nullptr) {
    std::fprintf(stderr, "vulkan: the staging buffer is not host visible\n");
    return false;
  }
  std::memcpy(staging.mapped, src, static_cast<size_t>(bytes));
  bool ok = true;
  submit_and_wait(device_, queue_, command_pool_, [&](VkCommandBuffer cmd) {
    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = offset;
    region.size = bytes;
    vkCmdCopyBuffer(cmd, staging.handle, dst.handle, 1, &region);
  });
  return ok;
}

bool Device::download(void* dst, const Buffer& src, VkDeviceSize bytes,
                      VkDeviceSize offset) {
  if (bytes == 0) return true;
  if (src.mapped != nullptr) {
    if (!src.coherent) {
      // The device wrote the buffer, so the host copy has to be refreshed
      // before it is read.
      VkMappedMemoryRange range{};
      range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
      range.memory = src.memory;
      range.offset = offset;
      range.size = bytes;
      RCSR_VK_CHECK(vkInvalidateMappedMemoryRanges(device_, 1, &range));
    }
    std::memcpy(dst, static_cast<const uint8_t*>(src.mapped) + offset,
                static_cast<size_t>(bytes));
    return true;
  }
  Buffer staging{};
  if (!createBuffer(&staging, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true)) return false;
  submit_and_wait(device_, queue_, command_pool_, [&](VkCommandBuffer cmd) {
    VkBufferCopy region{};
    region.srcOffset = offset;
    region.dstOffset = 0;
    region.size = bytes;
    vkCmdCopyBuffer(cmd, src.handle, staging.handle, 1, &region);
  });
  std::memcpy(dst, staging.mapped, static_cast<size_t>(bytes));
  destroyBuffer(&staging);
  return true;
}

bool Device::createPipeline(Pipeline* out, const uint32_t* spirv, size_t words,
                            uint32_t bindings, uint32_t push_bytes) {
  memset(out, 0, sizeof(*out));
  out->bindings = bindings;
  out->push_bytes = push_bytes;
  // The name of the shader module; the dispatch probe prints it.
  out->name = spirv_name(spirv);

  VkShaderModuleCreateInfo module_info{};
  module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  module_info.codeSize = words * sizeof(uint32_t);
  module_info.pCode = spirv;
  RCSR_VK_CHECK(vkCreateShaderModule(device_, &module_info, nullptr, &out->module));

  std::vector<VkDescriptorSetLayoutBinding> layout_bindings(bindings);
  std::vector<VkDescriptorBufferInfo> buffer_infos(bindings);
  for (uint32_t i = 0; i < bindings; ++i) {
    layout_bindings[i].binding = i;
    layout_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    layout_bindings[i].descriptorCount = 1;
    layout_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    buffer_infos[i].buffer = VK_NULL_HANDLE;
    buffer_infos[i].offset = 0;
    buffer_infos[i].range = VK_WHOLE_SIZE;
  }
  VkDescriptorSetLayoutCreateInfo set_layout_info{};
  set_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  set_layout_info.bindingCount = bindings;
  set_layout_info.pBindings = layout_bindings.data();
  RCSR_VK_CHECK(vkCreateDescriptorSetLayout(device_, &set_layout_info, nullptr,
                                            &out->set_layout));

  VkPushConstantRange push_range{};
  push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  push_range.offset = 0;
  push_range.size = push_bytes;
  VkPipelineLayoutCreateInfo pipeline_layout_info{};
  pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipeline_layout_info.setLayoutCount = 1;
  pipeline_layout_info.pSetLayouts = &out->set_layout;
  pipeline_layout_info.pushConstantRangeCount = push_bytes > 0 ? 1 : 0;
  pipeline_layout_info.pPushConstantRanges = push_bytes > 0 ? &push_range : nullptr;
  RCSR_VK_CHECK(vkCreatePipelineLayout(device_, &pipeline_layout_info, nullptr,
                                        &out->layout));

  VkComputePipelineCreateInfo pipeline_info{};
  pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pipeline_info.stage.module = out->module;
  pipeline_info.stage.pName = "main";
  pipeline_info.layout = out->layout;
  RCSR_VK_CHECK(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipeline_info,
                                         nullptr, &out->pipeline));

  // One descriptor set per dispatch: a descriptor set that a pending dispatch
  // still references must not be updated, because that is undefined behaviour
  // and makes the driver read a stale buffer descriptor.  A block records more
  // than a thousand dispatches, and the GEMM alone runs about 290 times, so the
  // sets have to cover that window.
  constexpr uint32_t kSetCount = 1024;
  VkDescriptorPoolSize pool_size{};
  pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  pool_size.descriptorCount = bindings * kSetCount * 2;
  VkDescriptorPoolCreateInfo pool_info{};
  pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pool_info.maxSets = kSetCount;
  pool_info.poolSizeCount = 1;
  pool_info.pPoolSizes = &pool_size;
  RCSR_VK_CHECK(vkCreateDescriptorPool(device_, &pool_info, nullptr, &out->pool));

  out->pending.assign(bindings, VkDescriptorBufferInfo{});
  out->sets.resize(kSetCount);
  VkDescriptorSetAllocateInfo set_alloc{};
  set_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  set_alloc.descriptorPool = out->pool;
  for (uint32_t count = kSetCount; count > 0; count /= 2) {
    // The layout array has one entry per set; every set uses the same layout.
    std::vector<VkDescriptorSetLayout> layouts(count, out->set_layout);
    set_alloc.descriptorSetCount = count;
    set_alloc.pSetLayouts = layouts.data();
    const VkResult result =
        vkAllocateDescriptorSets(device_, &set_alloc, out->sets.data());
    if (result == VK_SUCCESS) {
      out->sets.resize(count);
      return true;
    }
    if (result != VK_ERROR_OUT_OF_POOL_MEMORY && result != VK_ERROR_FRAGMENTED_POOL) {
      vk_check(result, "vkAllocateDescriptorSets");
    }
  }
  return true;
}

void Device::destroyPipeline(Pipeline* pipeline) {
  if (pipeline == nullptr) return;
  if (device_ == VK_NULL_HANDLE) return;
  pipeline->sets.clear();
  if (pipeline->pool != VK_NULL_HANDLE) {
    vkDestroyDescriptorPool(device_, pipeline->pool, nullptr);
    pipeline->pool = VK_NULL_HANDLE;
  }
  if (pipeline->pipeline != VK_NULL_HANDLE) {
    vkDestroyPipeline(device_, pipeline->pipeline, nullptr);
    pipeline->pipeline = VK_NULL_HANDLE;
  }
  if (pipeline->layout != VK_NULL_HANDLE) {
    vkDestroyPipelineLayout(device_, pipeline->layout, nullptr);
    pipeline->layout = VK_NULL_HANDLE;
  }
  if (pipeline->set_layout != VK_NULL_HANDLE) {
    vkDestroyDescriptorSetLayout(device_, pipeline->set_layout, nullptr);
    pipeline->set_layout = VK_NULL_HANDLE;
  }
  if (pipeline->module != VK_NULL_HANDLE) {
    vkDestroyShaderModule(device_, pipeline->module, nullptr);
    pipeline->module = VK_NULL_HANDLE;
  }
}

void Device::bind(Pipeline& pipeline, uint32_t binding, const Buffer& buffer) {
  bindOffset(pipeline, binding, buffer, 0);
}

void Device::bindOffset(Pipeline& pipeline, uint32_t binding, const Buffer& buffer,
                        VkDeviceSize offset) {
  if (binding >= pipeline.bindings) return;
  pipeline.pending[binding].buffer = buffer.handle;
  pipeline.pending[binding].offset = buffer.offset + offset;
  // The range is the number of bytes of the view that follow the offset.  The
  // length of the view is buffer.size and the offset is inside the view, so
  // the offset of the view inside its allocation must not be subtracted here:
  // the weights live in one 9.5 GB allocation and every tensor is a view of
  // it.  A range that is too small lets the shaders read past the
  // descriptor, and VK_WHOLE_SIZE would exceed the device's
  // maxStorageBufferRange.
  VkDeviceSize range = buffer.size > offset ? buffer.size - offset : 0;
  if (range > max_storage_buffer_range_) range = max_storage_buffer_range_;
  pipeline.pending[binding].range = range > 0 ? range : VK_WHOLE_SIZE;
}

bool Device::beginRecording() {
  if (recording_started_) return true;
  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  RCSR_VK_CHECK(vkBeginCommandBuffer(command_, &begin));
  recording_started_ = true;
  return true;
}

void Device::dispatch(Pipeline& pipeline, uint32_t groups_x, uint32_t groups_y,
                       uint32_t groups_z, const void* push, uint32_t push_bytes) {
  if (!recording_started_) beginRecording();
  vkCmdBindPipeline(command_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline);
  // Every dispatch gets its own descriptor set: a set that a pending dispatch
  // still references must not be overwritten.
  const uint32_t set_index = pipeline.next_set;
  pipeline.next_set = (pipeline.next_set + 1) % static_cast<uint32_t>(pipeline.sets.size());
  VkDescriptorSet set = pipeline.sets[set_index];
  std::vector<VkWriteDescriptorSet> writes(pipeline.bindings);
  for (uint32_t i = 0; i < pipeline.bindings; ++i) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = set;
    writes[i].dstBinding = i;
    writes[i].dstArrayElement = 0;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &pipeline.pending[i];
  }
  vkUpdateDescriptorSets(device_, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
  vkCmdBindDescriptorSets(command_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout, 0, 1, &set, 0,
                          nullptr);
  if (push != nullptr && push_bytes > 0) {
    vkCmdPushConstants(command_, pipeline.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       push_bytes, push);
  }
  vkCmdDispatch(command_, groups_x, groups_y, groups_z);

  // Vulkan has no implicit barrier between dispatches: the write of one
  // kernel must be made visible to the next one.
  VkMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(command_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0,
                       nullptr);

  // Every dispatch is submitted and waited for on its own.  The NVIDIA driver
  // loses the device when a single submission holds thousands of dispatches
  // (VK_ERROR_DEVICE_LOST, Xid 153), so the executor synchronises per
  // dispatch; the flag RCSR_VK_PROBE additionally prints the kernel name.
  static const bool trace = std::getenv("RCSR_VK_PROBE") != nullptr;
  if (trace) {
    std::fprintf(stderr, "[probe] %-24s groups=%u\n", pipeline.name ? pipeline.name : "?",
                 groups_x);
    std::fflush(stderr);
  }
  if (sync_every_dispatch_) {
    std::string error;
    if (!submitAndWait(&error)) {
      std::fprintf(stderr, "[vk] dispatch %s failed: %s\n", pipeline.name ? pipeline.name : "?",
                   error.c_str());
      std::fflush(stderr);
    }
  }
}

bool Device::submitAndWait(std::string* error) {
  if (!recording_started_) return true;
  RCSR_VK_CHECK(vkEndCommandBuffer(command_));
  VkSubmitInfo submit{};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &command_;
  // The fence is created unsignalled, so it has to be reset before every
  // submission; without the reset the second wait returns immediately and the
  // command buffer is reset while it is still in flight.
  vkResetFences(device_, 1, &fence_);
  VkResult result = vkQueueSubmit(queue_, 1, &submit, fence_);
  if (result != VK_SUCCESS) {
    fail(error, std::string("vkQueueSubmit failed: ") + result_name(result));
    recording_started_ = false;
    return false;
  }
  result = vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX);
  recording_started_ = false;
  if (result != VK_SUCCESS) {
    fail(error, std::string("vkWaitForFences failed: ") + result_name(result));
    return false;
  }
  RCSR_VK_CHECK(vkResetCommandBuffer(command_, 0));
  return true;
}

// -------------------------------------------------------------------- timing
bool Timer::init(Device& device, uint32_t count) {
  device_ = device.device();
  count_ = count;
  VkPhysicalDeviceProperties props{};
  vkGetPhysicalDeviceProperties(device.physical(), &props);
  period_ns_ = props.limits.timestampPeriod > 0.0f ? props.limits.timestampPeriod : 1.0;
  VkQueryPoolCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
  info.queryType = VK_QUERY_TYPE_TIMESTAMP;
  info.queryCount = count;
  RCSR_VK_CHECK(vkCreateQueryPool(device.device(), &info, nullptr, &pool_));
  return true;
}

void Timer::destroy() {
  if (pool_ != VK_NULL_HANDLE) {
    vkDestroyQueryPool(device_, pool_, nullptr);
    pool_ = VK_NULL_HANDLE;
  }
}

double Timer::elapsedMs(uint32_t begin, uint32_t end) {
  if (pool_ == VK_NULL_HANDLE) return -1.0;
  uint64_t stamps[2] = {0, 0};
  VkResult result = vkGetQueryPoolResults(device_, pool_, begin, 2,
                                          sizeof(stamps), stamps, sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
  if (result != VK_SUCCESS) return -1.0;
  return static_cast<double>(stamps[1] - stamps[0]) * period_ns_ / 1.0e6;
}

}  // namespace rcsvk
