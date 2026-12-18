#pragma once

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif
#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninetoothed::hygon {

#ifndef NINETOOTHED_HYGON_VIEW_DEFINED
#define NINETOOTHED_HYGON_VIEW_DEFINED
struct View {
  const void* data;
  const int64_t* sizes;
  const int64_t* strides;
};
#endif

inline void check(hipError_t status, const char* op) {
  if (status != hipSuccess) {
    throw std::runtime_error(std::string(op) + ": " +
                             hipGetErrorString(status));
  }
}

// One instance per generated kernel. Module lifetime follows the active HIP
// device context.
class ModuleCache {
 public:
  void launch(const void* image, const char* symbol, uint64_t grid,
              unsigned threads, unsigned shared, void* stream, void** args) {
    if (grid == 0) {
      return;
    }
    if (grid > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error("grid exceeds HIP launch limit");
    }

    int device = 0;
    check(hipGetDevice(&device), "hipGetDevice");
    // DTK may report a null current context for the implicit primary context.
    // Keep that valid key and let hipModuleLoadData initialize on first use.
    hipCtx_t context = nullptr;
    check(hipCtxGetCurrent(&context), "hipCtxGetCurrent");

    Entry* entry = nullptr;
    {
      std::lock_guard<std::mutex> guard(mutex_);
      entry = &devices_[{device, context}];
    }

    std::call_once(entry->once, [&] {
      // Serialize cold module loads across concurrent first-use threads.
      static std::mutex load_mutex;
      std::lock_guard<std::mutex> load_guard(load_mutex);
      check(hipModuleLoadData(&entry->module, image), "hipModuleLoadData");
      hipError_t status =
          hipModuleGetFunction(&entry->function, entry->module, symbol);
      if (status != hipSuccess) {
        (void)hipModuleUnload(entry->module);
        entry->module = nullptr;
        check(status, "hipModuleGetFunction");
      }
    });

    check(hipModuleLaunchKernel(entry->function, static_cast<unsigned>(grid), 1,
                                1, threads, 1, 1, shared,
                                static_cast<hipStream_t>(stream), args,
                                nullptr),
          symbol);
  }

 private:
  struct Entry {
    std::once_flag once;
    hipModule_t module{};
    hipFunction_t function{};
  };

  std::mutex mutex_;
  std::map<std::pair<int, hipCtx_t>, Entry> devices_;
};

}  // namespace ninetoothed::hygon
