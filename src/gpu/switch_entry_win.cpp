// The C++ GPU layer behind the runtime (gpu/switch_entry.h): the runtime's GpuEntry from the C++ modules and the
// callbacks it is told through, as src/ffi/rust_gpu_win.cpp does for the Rust layer.
#include "larp/gpu/switch_entry.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <expected>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <windows.h>

#include "larp/core/perf_log.h"
#include "larp/gpu/cardmem.h"
#include "larp/gpu/device.h"
#include "larp/gpu/dxgi.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_window.h"
#include "larp/gpu/object.h"
#include "larp/gpu/output_mode.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/root.h"
#include "larp/gpu/shader_cache.h"
#include "larp/gpu/shader_replace.h"
#include "larp/gpu/stall.h"
#include "larp/gpu/switch_on.h"
#include "larp/hle/gpu_hooks.h"
#include "larp/hle/modules/d3d12x.h"
#include "larp/hle/modules/xmem.h"
#include "larp/hle/settings.h"

namespace larp::gpu {
namespace {

using object::Iid;

// ---- hle::d3d12x::GpuEntry ----

i32 create_device(const void* adapter, const u32* parameters, const void* iid, void** out) {
  // The released layer shows the picture at the size the run names (set_present_size); without it, at the largest
  // plane's. The settings are read before the title makes its device (the adapter's create_device).
  if (const auto size = hle::settings::output_size()) output_mode::set_present_size(size->first, size->second);
  return device::create(adapter, parameters, static_cast<const Iid*>(iid),
                        static_cast<object::This*>(static_cast<void*>(out)));
}
i32 configure_virtual_memory(void* config) {
  return device::configure_virtual_memory(static_cast<device::VirtualMemory*>(config));
}
i32 serialize(const void* desc, u32 version, void** blob, void** error) {
  return root::serialize(static_cast<const root::Desc*>(desc), version, blob, error);
}
i32 serialize_versioned(const void* desc, void** blob, void** error) {
  return root::serialize_versioned(static_cast<const root::VersionedDesc*>(desc), blob, error);
}
i32 create_deserializer(const u8* blob, usize size, const void* iid, void** out) {
  return root::create_deserializer(blob, size, static_cast<const Iid*>(iid), out);
}

// lib.rs's ON_FAILURE and `failed`: the runtime's report is told the text; if it comes back, the process ends here.
std::atomic<void (*)(const char*, usize)> g_report{nullptr};
[[noreturn]] void failed(std::string_view what) {
  if (auto f = g_report.load(std::memory_order_acquire)) f(what.data(), what.size());
  std::abort();
}
void on_failure(void (*report)(const char* what, usize len)) {
  void (*none)(const char*, usize) = nullptr;
  g_report.compare_exchange_strong(none, report, std::memory_order_acq_rel);  // first call wins
  host::on_failure(&failed);
}
void use_shader_cache(const wchar_t* dir) { shader_cache::use_shader_cache(Path(dir)); }
void use_pipeline_cache(const wchar_t* dir) { pipeline::use_pipeline_cache(Path(dir)); }
bool shader_replace_open(char* error, usize error_len) {
  const std::expected<void, std::string> opened = shader_replace::open();
  if (opened) return true;
  switch_entry_detail::give_error(opened.error(), error, error_len);
  return false;
}
void feed_watchdog_at(uptr at) { pipeline::feed_watchdog_at(at); }
void cardmem_ask(bool given, u64 bytes) { cardmem::ask(given ? std::optional<u64>(bytes) : std::nullopt); }
void configure_graphics_pipeline_residency(bool keep) { pipeline::configure_graphics_pipeline_residency(keep); }
void set_default_present_cap(u32 width, u32 height) { output_mode::set_default_present_cap(width, height); }
void set_native_output(u32 width, u32 height) { (void)dxgi::set_native_output(width, height); }

// ---- the runtime's callbacks ----

// set_cpp_window_title's text, and whether the window has it yet.
std::wstring g_window_title;
std::atomic<bool> g_window_titled{false};

// The presenter window asks here first for every message (host::on_presenter_message; lib.rs's
// presenter_message -> window_input). The first message after the window's creation names it, on the window's own
// thread: WM_NCCREATE's default handling sets the text the window was made with, so nothing at or before it.
bool presenter_message(void* hwnd, u32 message, usize wparam, iptr lparam) {
  if (message != WM_GETMINMAXINFO && message != WM_NCCREATE && !g_window_title.empty() &&
      !g_window_titled.exchange(true, std::memory_order_relaxed))
    SetWindowTextW(static_cast<HWND>(hwnd), g_window_title.c_str());
  return hle::window_input(hwnd, message, wparam, lparam).has_value();
}
void every_report() {
  perf::report();
  if (auto f = hle::registered_every_report()) f();
}
void present() {
  perf::frame();
  if (auto f = hle::registered_present()) f();
}
// lib.rs's mapped_pages: the runtime pushes each page; nothing listed when it cannot say now.
void mapped_page(void* ctx, uptr at, uptr section, uptr place) {
  static_cast<std::vector<regions::MappedPage>*>(ctx)->push_back({at, {section, place}});
}
bool mapped_pages(usize from, usize to, std::vector<regions::MappedPage>& out) {
  const bool ok = hle::xmem::mapped_pages_c(from, to, &out, &mapped_page);
  if (!ok) out.clear();
  return ok;
}

std::once_flag g_once;
std::atomic<bool> g_installed{false};

}  // namespace

void switch_entry_detail::give_error(std::string_view text, char* error, usize error_len) noexcept {
  if (error == nullptr || error_len == 0) return;
  const usize n = text.size() < error_len - 1 ? text.size() : error_len - 1;
  if (n != 0) std::memcpy(error, text.data(), n);
  error[n] = '\0';
}

hle::d3d12x::GpuEntry cpp_gpu_entry() {
  hle::d3d12x::GpuEntry e;
  e.name = kCppGpuName;
  e.create_device = &create_device;
  e.configure_virtual_memory = &configure_virtual_memory;
  e.serialize_root_signature = &serialize;
  e.serialize_versioned_root_signature = &serialize_versioned;
  e.create_root_signature_deserializer = &create_deserializer;
  e.use_allocator = [](hle::d3d12x::AllocRoutine alloc, hle::d3d12x::FreeRoutine free) {
    resource::use_allocator(alloc, free);
  };
  e.on_failure = &on_failure;
  e.use_shader_cache = &use_shader_cache;
  e.use_pipeline_cache = &use_pipeline_cache;
  e.shader_replace_open = &shader_replace_open;
  e.feed_watchdog_at = &feed_watchdog_at;
  e.stacks_at_stall = [](void (*dump)()) { stall::stacks_with(dump); };
  e.cardmem_ask = &cardmem_ask;
  e.configure_graphics_pipeline_residency = &configure_graphics_pipeline_residency;
  e.set_default_present_cap = &set_default_present_cap;
  e.set_native_output = &set_native_output;
  return e;
}

const char* install_cpp_gpu() {
  std::call_once(g_once, [] {
    perf::start();
    switch_on();
    hle::d3d12x::set_gpu_entry(cpp_gpu_entry());
    (void)host::on_presenter_message(&presenter_message);
    host::on_every_report(&every_report);
    queue::on_present(&present);
    regions::mapped_pages_from(&mapped_pages);
    g_installed.store(true, std::memory_order_release);
  });
  return kCppGpuName;
}

bool cpp_gpu_installed() noexcept { return g_installed.load(std::memory_order_acquire); }

void set_cpp_window_title(std::wstring_view title) {
  if (!g_window_titled.load(std::memory_order_relaxed)) g_window_title = title;
}

}  // namespace larp::gpu
