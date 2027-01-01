#include "rcsrvk/vk.hpp"

#include <cstring>

#include "spirv.h"

namespace rcsvk {

const SpirvModule* find_spirv(const char* name) {
  for (size_t i = 0; i < kSpirvModuleCount; ++i) {
    if (std::strcmp(kSpirvModules[i].name, name) == 0) return &kSpirvModules[i];
  }
  return nullptr;
}

// The name of the module whose SPIR-V starts at the given address.
const char* spirv_name(const uint32_t* code) {
  for (size_t i = 0; i < kSpirvModuleCount; ++i) {
    if (kSpirvModules[i].code == code) return kSpirvModules[i].name;
  }
  return nullptr;
}

}  // namespace rcsvk
