#pragma once

#include <mcr/mc_runtime.h>

#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

namespace ninetoothed::metax {

struct View {
  const void* data;
  const int64_t* sizes;
  const int64_t* strides;
};

inline void check(mcError_t status, const char* op) {
  if (status != mcSuccess) {
    throw std::runtime_error(std::string(op) + ": " + mcGetErrorString(status));
  }
}

// One instance per generated kernel. Module lifetime follows the device context.
class ModuleCache {
 public:
  void launch(const void* image, const char* symbol, uint64_t grid,
              unsigned threads, unsigned shared, void* stream, void** args) {
    if (grid == 0) {
      return;
    }
    if (grid > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error("grid exceeds MACA launch limit");
    }

    int device = 0;
    check(mcGetDevice(&device), "mcGetDevice");

    Entry* entry = nullptr;
    {
      std::lock_guard<std::mutex> guard(mutex_);
      entry = &devices_[device];
    }
    std::call_once(entry->once, [&] {
      // Serialize cold module loads across concurrent first-use threads.
      static std::mutex load_mutex;
      std::lock_guard<std::mutex> load_guard(load_mutex);
      check(mcModuleLoadData(&entry->module, image), "mcModuleLoadData");
      const mcError_t status =
          mcModuleGetFunction(&entry->function, entry->module, symbol);
      if (status != mcSuccess) {
        (void)mcModuleUnload(entry->module);
        entry->module = nullptr;
        check(status, "mcModuleGetFunction");
      }
    });

    check(mcModuleLaunchKernel(entry->function, static_cast<unsigned>(grid), 1,
                               1, threads, 1, 1, shared,
                               static_cast<mcStream_t>(stream), args, nullptr),
          symbol);
  }

 private:
  struct Entry {
    std::once_flag once;
    mcModule_t module{};
    mcFunction_t function{};
  };

  std::mutex mutex_;
  std::map<int, Entry> devices_;
};

}  // namespace ninetoothed::metax
