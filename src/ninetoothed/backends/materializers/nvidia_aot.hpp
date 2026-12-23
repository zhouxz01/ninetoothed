#ifndef NINETOOTHED_BACKENDS_MATERIALIZERS_NVIDIA_AOT_HPP_
#define NINETOOTHED_BACKENDS_MATERIALIZERS_NVIDIA_AOT_HPP_

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#include "_triton_aot.hpp"

namespace ninetoothed::nvidia {

using View = triton_aot::View;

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

struct Traits {
  static constexpr const char* kPlatformName = "CUDA";
  using Key = std::pair<CUdevice, std::uintptr_t>;
  using Module = CUmodule;
  using Function = CUfunction;

  static Key current_key() {
    CUcontext context = nullptr;
    check(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
    if (!context) {
      check(cudaFree(0), "init primary context");
      check(cuCtxGetCurrent(&context), "cuCtxGetCurrent");
    }
    CUdevice device = 0;
    check(cuCtxGetDevice(&device), "cuCtxGetDevice");
    return {device, reinterpret_cast<std::uintptr_t>(context)};
  }

  static void load_module(Module* module, const void* image) {
    check(cuModuleLoadData(module, image), "cuModuleLoadData");
  }

  static void unload_module(Module module) { (void)cuModuleUnload(module); }

  static void get_function(Function* fn, Module module, const char* symbol) {
    check(cuModuleGetFunction(fn, module, symbol), "cuModuleGetFunction");
  }

  static void configure_function(Function fn, unsigned shared) {
    if (shared > 48 * 1024) {
      check(cuFuncSetAttribute(fn,
                               CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                               static_cast<int>(shared)),
            "cuFuncSetAttribute");
    }
  }

  static void launch_kernel(Function fn, unsigned grid, unsigned threads,
                            unsigned shared, void* stream, void** args,
                            const char* symbol) {
    check(cuLaunchKernel(fn, grid, 1, 1, threads, 1, 1, shared,
                         static_cast<CUstream>(stream), args, nullptr),
          symbol);
  }
};

using ModuleCache = triton_aot::ModuleCache<Traits>;

}  // namespace ninetoothed::nvidia

#endif  // NINETOOTHED_BACKENDS_MATERIALIZERS_NVIDIA_AOT_HPP_
