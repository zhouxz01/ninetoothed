#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninetoothed::nvidia {

struct View {
  const void* data;
  const int64_t* sizes;
  const int64_t* strides;
};

inline void check(cudaError_t status, const char* op) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(op) + ": " +
                             cudaGetErrorString(status));
  }
}

inline void check(CUresult status, const char* op) {
  if (status == CUDA_SUCCESS) {
    return;
  }
  const char* message = nullptr;
  cuGetErrorString(status, &message);
  throw std::runtime_error(std::string(op) + ": " +
                           (message ? message : std::to_string(status)));
}

// One instance per generated kernel. Module lifetime follows the active CUDA
// device context.
class ModuleCache {
 public:
  void launch(const void* image, const char* symbol, uint64_t grid,
              unsigned threads, unsigned shared, void* stream, void** args) {
    if (grid == 0) {
      return;
    }
    if (grid > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error("grid exceeds CUDA launch limit");
    }

    CUcontext context = nullptr;
    check(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
    if (!context) {
      check(cudaFree(0), "init primary context");
      check(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
    }

    CUdevice device = 0;
    check(cuCtxGetDevice(&device), "cuCtxGetDevice");

    const std::pair<CUdevice, std::uintptr_t> key{
        device, reinterpret_cast<std::uintptr_t>(context)};
    Entry* entry = nullptr;
    {
      std::lock_guard<std::mutex> guard(mutex_);
      entry = &devices_[key];
    }

    std::call_once(entry->once, [&] {
      // Serialize cold module loads across concurrent first-use threads.
      static std::mutex load_mutex;
      std::lock_guard<std::mutex> load_guard(load_mutex);
      check(cuModuleLoadData(&entry->module, image), "cuModuleLoadData");
      CUresult status =
          cuModuleGetFunction(&entry->function, entry->module, symbol);
      if (status != CUDA_SUCCESS) {
        (void)cuModuleUnload(entry->module);
        entry->module = nullptr;
        check(status, "cuModuleGetFunction");
      }
      if (shared > 48 * 1024) {
        status = cuFuncSetAttribute(
            entry->function,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            static_cast<int>(shared));
        if (status != CUDA_SUCCESS) {
          (void)cuModuleUnload(entry->module);
          entry->module = nullptr;
          check(status, "cuFuncSetAttribute");
        }
      }
    });

    check(cuLaunchKernel(entry->function, static_cast<unsigned>(grid), 1, 1,
                         threads, 1, 1, shared, static_cast<CUstream>(stream),
                         args, nullptr),
          symbol);
  }

 private:
  struct Entry {
    std::once_flag once;
    CUmodule module{};
    CUfunction function{};
  };

  std::mutex mutex_;
  std::map<std::pair<CUdevice, std::uintptr_t>, Entry> devices_;
};

}  // namespace ninetoothed::nvidia
