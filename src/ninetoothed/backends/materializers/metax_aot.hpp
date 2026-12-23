#ifndef NINETOOTHED_BACKENDS_MATERIALIZERS_METAX_AOT_HPP_
#define NINETOOTHED_BACKENDS_MATERIALIZERS_METAX_AOT_HPP_

#include <mcr/mc_runtime.h>

#include <stdexcept>
#include <string>

#include "_triton_aot.hpp"

namespace ninetoothed::metax {

using View = triton_aot::View;

inline void check(mcError_t status, const char* op) {
  if (status != mcSuccess) {
    throw std::runtime_error(std::string(op) + ": " + mcGetErrorString(status));
  }
}

struct Traits {
  static constexpr const char* kPlatformName = "MACA";
  using Key = int;
  using Module = mcModule_t;
  using Function = mcFunction_t;

  static Key current_key() {
    int device = 0;
    check(mcGetDevice(&device), "mcGetDevice");
    return device;
  }

  static void load_module(Module* module, const void* image) {
    check(mcModuleLoadData(module, image), "mcModuleLoadData");
  }

  static void unload_module(Module module) { (void)mcModuleUnload(module); }

  static void get_function(Function* fn, Module module, const char* symbol) {
    check(mcModuleGetFunction(fn, module, symbol), "mcModuleGetFunction");
  }

  static void configure_function(Function, unsigned) {}

  static void launch_kernel(Function fn, unsigned grid, unsigned threads,
                            unsigned shared, void* stream, void** args,
                            const char* symbol) {
    check(mcModuleLaunchKernel(fn, grid, 1, 1, threads, 1, 1, shared,
                               static_cast<mcStream_t>(stream), args, nullptr),
          symbol);
  }
};

using ModuleCache = triton_aot::ModuleCache<Traits>;

}  // namespace ninetoothed::metax

#endif  // NINETOOTHED_BACKENDS_MATERIALIZERS_METAX_AOT_HPP_
