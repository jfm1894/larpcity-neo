// `larp::app::install_gpu` (apps/larp/gpu.h) for a `larp` built with
// LARP_RUST_GPU: the Rust layer behind the runtime's tables, or, with LARP_CPP_GPU
// too, the C++ one only (gpu/switch_entry.h); never both in one process.
// apps/larp/gpu.cpp defines the C++ layer's when LARP_RUST_GPU is off.
#include <cstdlib>
#include <format>
#include <string_view>

#include "../../apps/larp/neo_switches.h"
#include "larp/core/log.h"
#include "larp/ffi/gpu_rust_runtime.h"
#include "larp/ffi/rust_gpu.h"
#if defined(LARP_CPP_GPU)
#include "larp/gpu/switch_entry.h"
#include "larp/gpu/switch_on.h"
#endif

namespace larp::app {

const char* install_gpu();
void set_window_title(std::wstring_view title);

const char* install_gpu() {
  // Neo's switches, said and turned into the layer's variables before it reads any (neo_switches.h).
  neo::start_switches();
#if defined(LARP_CPP_GPU)
  // A build with the C++ layer runs only on it (user, 12-11: no Rust GPU fallback). LARP_GPU is set to cpp here,
  // before anything reads it (layer::cpp() reads it once), so every reader agrees; any other value is said and
  // ignored.
  const char* const asked = std::getenv("LARP_GPU");  // NOLINT(concurrency-mt-unsafe): no thread of ours yet
  if (asked != nullptr && *asked != '\0' && std::string_view(asked) != "cpp")
    log_text(Level::Warn, "larp::neo",
             std::format("LARP_GPU={} ignored: this build runs on the C++ GPU layer only", asked));
  _putenv_s("LARP_GPU", "cpp");
  log_text(Level::Info, "larp::neo", "the GPU layer: C++");
  return gpu::install_cpp_gpu();
#else
  // (The C++ layer's own cpp_gpu_selected() would link that layer in.)
  const char* const asked = std::getenv("LARP_GPU");
  if (asked != nullptr && std::string_view(asked) == "cpp")
    log_text(Level::Warn, "larp::neo", "LARP_GPU=cpp ignored: this build has no C++ GPU layer (LARP_CPP_GPU)");
  log_text(Level::Info, "larp::neo",
           larp_rs_heap() == 1
               ? "the Rust layer's heap: mimalloc, as the regular build's (LARP_SYSTEM_HEAP=1 keeps the system heap)"
               : "the Rust layer's heap: the system heap (LARP_SYSTEM_HEAP=1, or a build without mimalloc)");
  return ffi::rust_gpu::install();
#endif
}
void set_window_title(std::wstring_view title) {
#if defined(LARP_CPP_GPU)
  if (gpu::cpp_gpu_installed()) return gpu::set_cpp_window_title(title);
#endif
  ffi::rust_gpu::set_window_title(title);
}

}  // namespace larp::app
