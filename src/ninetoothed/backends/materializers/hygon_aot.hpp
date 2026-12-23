#ifndef NINETOOTHED_BACKENDS_MATERIALIZERS_HYGON_AOT_HPP_
#define NINETOOTHED_BACKENDS_MATERIALIZERS_HYGON_AOT_HPP_

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif
#include <hip/hip_runtime_api.h>

#include <stdexcept>
#include <string>
#include <utility>

#include "_triton_aot.hpp"

namespace ninetoothed::hygon {

#ifndef NINETOOTHED_HYGON_VIEW_DEFINED
#define NINETOOTHED_HYGON_VIEW_DEFINED
using View = triton_aot::View;
#endif

inline void check(hipError_t status, const char* op) {
  if (status != hipSuccess) {
    throw std::runtime_error(std::string(op) + ": " +
                             hipGetErrorString(status));
  }
}

struct Traits {
  static constexpr const char* kPlatformName = "HIP";
  using Key = std::pair<int, hipCtx_t>;
  using Module = hipModule_t;
  using Function = hipFunction_t;

  static Key current_key() {
    int device = 0;
    check(hipGetDevice(&device), "hipGetDevice");
    // DTK may report a null current context for the implicit primary context.
    // Keep that valid key and let hipModuleLoadData initialize on first use.
    hipCtx_t context = nullptr;
    check(hipCtxGetCurrent(&context), "hipCtxGetCurrent");
    return {device, context};
  }

  static void load_module(Module* module, const void* image) {
    check(hipModuleLoadData(module, image), "hipModuleLoadData");
  }

  static void unload_module(Module module) { (void)hipModuleUnload(module); }

  static void get_function(Function* fn, Module module, const char* symbol) {
    check(hipModuleGetFunction(fn, module, symbol), "hipModuleGetFunction");
  }

  static void configure_function(Function, unsigned) {}

  static void launch_kernel(Function fn, unsigned grid, unsigned threads,
                            unsigned shared, void* stream, void** args,
                            const char* symbol) {
    check(
        hipModuleLaunchKernel(fn, grid, 1, 1, threads, 1, 1, shared,
                              static_cast<hipStream_t>(stream), args, nullptr),
        symbol);
  }
};

using ModuleCache = triton_aot::ModuleCache<Traits>;

}  // namespace ninetoothed::hygon

#endif  // NINETOOTHED_BACKENDS_MATERIALIZERS_HYGON_AOT_HPP_
