#include "gpu.h"

#include <cstdlib>
#include <format>
#include <string_view>

#include "larp/core/log.h"
#include "larp/gpu/device.h"
#include "larp/gpu/root.h"
#include "larp/hle/modules/d3d12x.h"
#if defined(LARP_GPU_LAYER) && !defined(LARP_RUST_GPU)
#include "larp/gpu/switch_entry.h"
#include "larp/gpu/switch_on.h"
#include "neo_switches.h"
#endif

namespace larp::app {

#if defined(LARP_GPU_LAYER) && !defined(LARP_RUST_GPU)

// The C++ GPU layer alone (LARP_CPP_GPU, no Rust library): it is the layer, there is no other.
const char* install_gpu() {
  // Neo's switches, said and turned into the layer's variables before it reads any (neo_switches.h).
  neo::start_switches();
  // What reads LARP_GPU (gpu::cpp_gpu_selected) agrees: this process runs on the C++ layer.
  const char* const asked = std::getenv("LARP_GPU");  // NOLINT(concurrency-mt-unsafe): no thread of ours yet
  if (asked != nullptr && *asked != '\0' && std::string_view(asked) != "cpp")
    log_text(Level::Warn, "larp::neo",
             std::format("LARP_GPU={} ignored: this build has the C++ GPU layer only", asked));
  _putenv_s("LARP_GPU", "cpp");
  log_text(Level::Info, "larp::neo", "the GPU layer: C++ (no Rust library in this build)");
  return gpu::install_cpp_gpu();
}

void set_window_title(std::wstring_view title) {
  if (gpu::cpp_gpu_installed()) gpu::set_cpp_window_title(title);
}

#elif !defined(LARP_GPU_LAYER)

namespace {

using gpu::object::Iid;

i32 create_device(const void* adapter, const u32* parameters, const void* iid, void** out) {
  return gpu::device::create(adapter, parameters, static_cast<const Iid*>(iid),
                             static_cast<gpu::object::This*>(static_cast<void*>(out)));
}
i32 configure_virtual_memory(void* config) {
  return gpu::device::configure_virtual_memory(static_cast<gpu::device::VirtualMemory*>(config));
}
i32 serialize(const void* desc, u32 version, void** blob, void** error) {
  return gpu::root::serialize(static_cast<const gpu::root::Desc*>(desc), version, blob, error);
}
i32 serialize_versioned(const void* desc, void** blob, void** error) {
  return gpu::root::serialize_versioned(static_cast<const gpu::root::VersionedDesc*>(desc), blob, error);
}
i32 create_deserializer(const u8* blob, usize size, const void* iid, void** out) {
  return gpu::root::create_deserializer(blob, size, static_cast<const Iid*>(iid), out);
}

}  // namespace

const char* install_gpu() {
  static constexpr char kName[] = "C++ larp_gpu (device, root signatures, fences, queries; the rest not ported)";
  // The device answers queries for itself through the object layer.
  gpu::device::install();
  hle::d3d12x::GpuEntry entry;
  entry.name = kName;
  entry.create_device = &create_device;
  entry.configure_virtual_memory = &configure_virtual_memory;
  entry.serialize_root_signature = &serialize;
  entry.serialize_versioned_root_signature = &serialize_versioned;
  entry.create_root_signature_deserializer = &create_deserializer;
  // Not ported yet, left empty (each is skipped): the resource allocator,
  // the failure report, the shader and pipeline caches, replacement shaders,
  // the watchdog feed, the stall observer, the card budget.
  hle::d3d12x::set_gpu_entry(entry);
  // `hle::set_gpu_hooks` stays as it is: no part of the C++ layer answers
  // the runtime's calls yet, and each falls back as gpu_hooks.h says.
  return kName;
}

void set_window_title(std::wstring_view) {}

#endif  // without the Rust library; with it, the bridge's adapter (rust_gpu_app.cpp) defines both

}  // namespace larp::app
