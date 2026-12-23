#ifndef NINETOOTHED_BACKENDS_MATERIALIZERS_MOORE_AOT_HPP_
#define NINETOOTHED_BACKENDS_MATERIALIZERS_MOORE_AOT_HPP_

#include <musa.h>
#include <musa_runtime.h>

#include <stdexcept>
#include <string>
#include <utility>

#include "_triton_aot.hpp"

namespace ninetoothed::moore {

using View = triton_aot::View;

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

struct Traits {
  static constexpr const char* kPlatformName = "MUSA";
  using Key = std::pair<int, MUcontext>;
  using Module = MUmodule;
  using Function = MUfunction;

  static Key current_key() {
    MUcontext context = nullptr;
    check(muCtxGetCurrent(&context), "muCtxGetCurrent");
    if (!context) {
      check(musaFree(0), "init primary context");
      check(muCtxGetCurrent(&context), "muCtxGetCurrent");
    }
    int device = 0;
    check(muCtxGetDevice(&device), "muCtxGetDevice");
    return {device, context};
  }

  static void load_module(Module* module, const void* image) {
    check(muModuleLoadData(module, image), "muModuleLoadData");
  }

  static void unload_module(Module module) { (void)muModuleUnload(module); }

  static void get_function(Function* fn, Module module, const char* symbol) {
    check(muModuleGetFunction(fn, module, symbol), "muModuleGetFunction");
  }

  static void configure_function(Function, unsigned) {}

  static void launch_kernel(Function fn, unsigned grid, unsigned threads,
                            unsigned shared, void* stream, void** args,
                            const char* symbol) {
    check(muLaunchKernel(fn, grid, 1, 1, threads, 1, 1, shared,
                         static_cast<MUstream>(stream), args, nullptr),
          symbol);
  }
};

using ModuleCache = triton_aot::ModuleCache<Traits>;

}  // namespace ninetoothed::moore

#endif  // NINETOOTHED_BACKENDS_MATERIALIZERS_MOORE_AOT_HPP_
