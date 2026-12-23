#pragma once

#include <musa.h>
#include <musa_runtime.h>

#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninetoothed::moore {

struct View {
  const void* data;
  const int64_t* sizes;
  const int64_t* strides;
};

inline void check(musaError_t status, const char* op) {
  if (status != musaSuccess) {
    throw std::runtime_error(std::string(op) + ": " +
                             musaGetErrorString(status));
  }
}

inline void check(MUresult status, const char* op) {
  if (status == MUSA_SUCCESS) {
    return;
  }
  const char* message = nullptr;
  muGetErrorString(status, &message);
  throw std::runtime_error(std::string(op) + ": " +
                           (message ? message : std::to_string(status)));
}

// One instance per generated kernel. Module lifetime follows the active MUSA
// device context.
class ModuleCache {
 public:
  void launch(const void* image, const char* symbol, uint64_t grid,
              unsigned threads, unsigned shared, void* stream, void** args) {
    if (grid == 0) {
      return;
    }
    if (grid > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error("grid exceeds MUSA launch limit");
    }

    MUcontext context = nullptr;
    check(muCtxGetCurrent(&context), "muCtxGetCurrent");
    if (!context) {
      check(musaFree(0), "init primary context");
      check(muCtxGetCurrent(&context), "muCtxGetCurrent");
    }

    int device = 0;
    check(muCtxGetDevice(&device), "muCtxGetDevice");

    Entry* entry = nullptr;
    {
      std::lock_guard<std::mutex> guard(mutex_);
      entry = &devices_[{device, context}];
    }

    std::call_once(entry->once, [&] {
      // Serialize cold module loads across concurrent first-use threads.
      static std::mutex load_mutex;
      std::lock_guard<std::mutex> load_guard(load_mutex);
      check(muModuleLoadData(&entry->module, image), "muModuleLoadData");
      const MUresult status =
          muModuleGetFunction(&entry->function, entry->module, symbol);
      if (status != MUSA_SUCCESS) {
        (void)muModuleUnload(entry->module);
        entry->module = nullptr;
        check(status, "muModuleGetFunction");
      }
    });

    check(muLaunchKernel(entry->function, static_cast<unsigned>(grid), 1, 1,
                         threads, 1, 1, shared, static_cast<MUstream>(stream),
                         args, nullptr),
          symbol);
  }

 private:
  struct Entry {
    std::once_flag once;
    MUmodule module{};
    MUfunction function{};
  };

  std::mutex mutex_;
  std::map<std::pair<int, MUcontext>, Entry> devices_;
};

}  // namespace ninetoothed::moore
