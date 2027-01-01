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

}  // namespace rcsvk
