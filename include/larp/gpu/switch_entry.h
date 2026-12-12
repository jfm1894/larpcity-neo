// The C++ GPU layer behind the runtime (SWITCH-ON.md part j section 1, host-21; Windows): the runtime's GpuEntry
// (hle::d3d12x) filled from the C++ modules and the callbacks the runtime is told through, in place of the Rust
// layer's adapter (src/ffi/rust_gpu_win.cpp's entry() and install()). larp's install_gpu() calls install_cpp_gpu()
// only in a build with LARP_CPP_GPU and only when LARP_GPU=cpp (gpu::cpp_gpu_selected()); it then never calls
// ffi::rust_gpu::install(): the two layers never run in one process.
//
// Each entry does what the adapter's Rust function does (ffi/larp-gpu-ffi lib.rs, larp-gpu 06c7b857 with the Neo
// patches) with the C++ port of the module behind it:
//   create_device            the settings' output size to output_mode::set_present_size, then device::create
//                            (device.rs: the host device is made at its first use, not here)
//   configure_virtual_memory device::configure_virtual_memory
//   root signatures          root::serialize / serialize_versioned / create_deserializer
//   use_allocator            resource::use_allocator
//   on_failure               host::on_failure: the runtime's report is called with the text, then the process
//                            ends (the Rust's `failed`)
//   use_shader_cache         shader_cache::use_shader_cache; use_pipeline_cache: pipeline::use_pipeline_cache
//   shader_replace_open      shader_replace::open, its error's text cut to the buffer
//   feed_watchdog_at         pipeline::feed_watchdog_at
//   stacks_at_stall          stall::stacks_with
//   cardmem_ask              cardmem::ask
//   configure_graphics_pipeline_residency, set_default_present_cap, set_native_output: pipeline's, output_mode's,
//                            dxgi::set_native_output
// install_cpp_gpu() (once): perf::start(), gpu::switch_on() (every install, the translator's and the runtime's
// tables), set_gpu_entry(cpp_gpu_entry()), then the runtime callbacks: host::on_presenter_message (the runtime's
// window input, the window's title set at its first message), host::on_every_report and queue::on_present (perf's
// report/frame, then what the runtime registered), regions::mapped_pages_from (hle::xmem::mapped_pages_c).
#pragma once

#include <string_view>

#include "larp/core/base.h"

namespace larp::hle::d3d12x {
struct GpuEntry;
}

namespace larp::gpu {

// What the log's `gpu` line names for the C++ layer.
inline constexpr char kCppGpuName[] = "C++ larp_gpu (LARP_GPU=cpp)";

// The runtime's GpuEntry from the C++ modules. Makes nothing and changes no table: only the entries.
[[nodiscard]] hle::d3d12x::GpuEntry cpp_gpu_entry();

// The C++ layer behind the runtime (see above). Once per process (later calls do nothing); before the title's
// imports are bound. Returns kCppGpuName.
const char* install_cpp_gpu();
// Whether install_cpp_gpu() ran in this process.
[[nodiscard]] bool cpp_gpu_installed() noexcept;

// The title of the window the C++ layer shows the picture in: set on the window at its first message after
// WM_NCCREATE (as the Rust adapter's set_window_title). Kept only until the window has it.
void set_cpp_window_title(std::wstring_view title);

namespace switch_entry_detail {
// shader_replace_open's error into `error` (`error_len` bytes, NUL-terminated, cut to the buffer), as the adapter
// does with the Rust's text.
void give_error(std::string_view text, char* error, usize error_len) noexcept;
}  // namespace switch_entry_detail

}  // namespace larp::gpu
