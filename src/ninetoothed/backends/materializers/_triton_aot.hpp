#ifndef NINETOOTHED_BACKENDS_MATERIALIZERS_TRITON_AOT_HPP_
#define NINETOOTHED_BACKENDS_MATERIALIZERS_TRITON_AOT_HPP_

#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

namespace ninetoothed::triton_aot {

struct View {
  const void* data;
  const int64_t* sizes;
  const int64_t* strides;
};

// One instance per generated kernel. Module lifetime follows the active device
// context key returned by Traits::current_key().
template <typename Traits>
class ModuleCache {
 public:
  void launch(const void* image, const char* symbol, uint64_t grid,
              unsigned threads, unsigned shared, void* stream, void** args) {
    if (grid == 0) {
      return;
    }
    if (grid > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error(std::string("grid exceeds ") +
                                Traits::kPlatformName + " launch limit");
    }

    const typename Traits::Key key = Traits::current_key();
    Entry* entry = nullptr;
    {
      std::lock_guard<std::mutex> guard(mutex_);
      entry = &devices_[key];
    }

    std::call_once(entry->once, [&] {
      // Serialize cold module loads across concurrent first-use threads.
      static std::mutex load_mutex;
      std::lock_guard<std::mutex> load_guard(load_mutex);
      Traits::load_module(&entry->module, image);
      try {
        Traits::get_function(&entry->function, entry->module, symbol);
        Traits::configure_function(entry->function, shared);
      } catch (...) {
        Traits::unload_module(entry->module);
        entry->module = typename Traits::Module{};
        throw;
      }
    });

    Traits::launch_kernel(entry->function, static_cast<unsigned>(grid), threads,
                          shared, stream, args, symbol);
  }

 private:
  struct Entry {
    std::once_flag once;
    typename Traits::Module module{};
    typename Traits::Function function{};
  };

  std::mutex mutex_;
  std::map<typename Traits::Key, Entry> devices_;
};

}  // namespace ninetoothed::triton_aot

#endif  // NINETOOTHED_BACKENDS_MATERIALIZERS_TRITON_AOT_HPP_
