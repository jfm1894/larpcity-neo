// host.rs's create(): the real CreateCalls. d3d12/dxgi entries from System32 (as host_device_win.cpp takes them).
#include "larp/gpu/host.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>

#include <cstdlib>
#include <format>
#include <optional>
#include <string>

#include "larp/core/switch.h"
#include "larp/gpu/host_adapter.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/pipeline_parts.h"
#include "larp/gpu/pix_module.h"
#include "larp/gpu/tdr.h"
#include "larp/shader/emit/emit.h"

namespace larp::gpu::host {

namespace {

template <class F>
F system_entry(const wchar_t* dll, const char* name) {
  const HMODULE module = LoadLibraryExW(dll, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  return module == nullptr ? nullptr : reinterpret_cast<F>(reinterpret_cast<void*>(GetProcAddress(module, name)));
}

// larp_core::switch::on: unset or an off word is off; an on word on; anything else on, with a warning.
bool switch_on(const char* name) {
  const char* raw = std::getenv(name);
  if (raw == nullptr) return false;
  std::string said(switches::detail::trimmed(raw));
  for (char& ch : said) {
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
  }
  if (said == "1" || said == "on" || said == "true" || said == "yes") return true;
  if (said.empty() || said == "0" || said == "off" || said == "false" || said == "no") return false;
  log_text(Level::Warn, "larp_core::switch",
           std::format("{}: \"{}\" is not a switch word, read as on; use 1 or 0", name, raw));
  return true;
}

bool real_debug_on() {
  static const bool on = switch_on("LARP_D3D12_DEBUG");
  return on;
}
bool real_gbv_on() {
  static const bool on = real_debug_on() && switch_on("LARP_D3D12_GBV");
  return on;
}
bool real_dred_on() {
  static const bool on = switch_on("LARP_D3D12_DRED");
  return on;
}
bool real_on_wine() {
  static const bool wine = [] {
    const HMODULE ntdll = GetModuleHandleA("ntdll.dll");
    return ntdll != nullptr && GetProcAddress(ntdll, "wine_get_version") != nullptr;
  }();
  return wine;
}

i32 real_debug_interface(DebugInterface which, void** out) {
  using Get = HRESULT(WINAPI*)(REFIID, void**);
  static const Get get = system_entry<Get>(L"d3d12.dll", "D3D12GetDebugInterface");
  *out = nullptr;
  if (get == nullptr) return HRESULT_FROM_WIN32(ERROR_PROC_NOT_FOUND);
  return which == DebugInterface::Debug ? get(__uuidof(ID3D12Debug), out)
                                        : get(__uuidof(ID3D12DeviceRemovedExtendedDataSettings), out);
}

i32 real_debug_cast(void* layer, u32 which, void** out) {
  *out = nullptr;
  auto* l = static_cast<ID3D12Debug*>(layer);
  return which == 1 ? l->QueryInterface(__uuidof(ID3D12Debug1), out) : l->QueryInterface(__uuidof(ID3D12Debug2), out);
}

bool real_module_loaded(const wchar_t* name) {
  if (GetModuleHandleW(name) != nullptr) return true;
  (void)error_from_thread(HRESULT_FROM_WIN32(GetLastError()));
  return false;
}

i32 real_create_queue(ID3D12Device* device, i32 type, void** out) {
  D3D12_COMMAND_QUEUE_DESC desc{};
  desc.Type = static_cast<D3D12_COMMAND_LIST_TYPE>(type);
  *out = nullptr;
  return device->CreateCommandQueue(&desc, __uuidof(ID3D12CommandQueue), out);
}

i32 real_create_fence(ID3D12Device* device, u64 value, void** out) {
  *out = nullptr;
  return device->CreateFence(value, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence), out);
}

i32 real_create_event(void** out) {
  const HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  *out = event;
  return event == nullptr ? HRESULT_FROM_WIN32(GetLastError()) : S_OK;
}

i32 real_factory4(void** out) {
  using Create = HRESULT(WINAPI*)(UINT, REFIID, void**);
  static const Create create = system_entry<Create>(L"dxgi.dll", "CreateDXGIFactory2");
  *out = nullptr;
  return create == nullptr ? HRESULT_FROM_WIN32(ERROR_PROC_NOT_FOUND) : create(0, __uuidof(IDXGIFactory4), out);
}

i32 real_adapter_by_luid(void* factory, Luid luid, void** out) {
  LUID l{};
  l.LowPart = luid.low;
  l.HighPart = luid.high;
  *out = nullptr;
  return static_cast<IDXGIFactory4*>(factory)->EnumAdapterByLuid(l, __uuidof(IDXGIAdapter3), out);
}

}  // namespace

CreateCalls real_create_calls() noexcept {
  CreateCalls c;
  c.prepare_host = [] { pipeline::prepare_host(); };
  c.pix_load = [] { pix::own::load(); };
  c.pix_capturing = [] { return pix::own::capturing(); };
  c.pix_mark_attached = [] { pix::own::mark_attached(); };
  c.debug_on = real_debug_on;
  c.gbv_on = real_gbv_on;
  c.dred_on = real_dred_on;
  c.debug_interface = real_debug_interface;
  c.enable_debug_layer = [](void* layer) { static_cast<ID3D12Debug*>(layer)->EnableDebugLayer(); };
  c.debug_cast = real_debug_cast;
  c.set_gbv = [](void* d1, bool on) { static_cast<ID3D12Debug1*>(d1)->SetEnableGPUBasedValidation(on ? TRUE : FALSE); };
  c.set_gbv_flags = [](void* d2, u32 flags) {
    static_cast<ID3D12Debug2*>(d2)->SetGPUBasedValidationFlags(static_cast<D3D12_GPU_BASED_VALIDATION_FLAGS>(flags));
  };
  c.dred_breadcrumbs = [](void* s, i32 e) {
    static_cast<ID3D12DeviceRemovedExtendedDataSettings*>(s)->SetAutoBreadcrumbsEnablement(
        static_cast<D3D12_DRED_ENABLEMENT>(e));
  };
  c.dred_page_faults = [](void* s, i32 e) {
    static_cast<ID3D12DeviceRemovedExtendedDataSettings*>(s)->SetPageFaultEnablement(
        static_cast<D3D12_DRED_ENABLEMENT>(e));
  };
  c.streamline = [] { return false; };
  c.slfg_init = [] {};
  c.slfg_device_made = [](ID3D12Device*) -> void* { return nullptr; };
  // The executable's LARP_BUILD_NAME is not seen by larp_gpu: host-21's install sets this entry.
  c.build_name = []() -> std::string_view { return "dev"; };
  c.on_wine = real_on_wine;
  c.module_loaded = real_module_loaded;
  c.host_device = [] {
    auto device = create_host_device();
    if (device && shader::emit::translation_options().native_f16) {
      D3D12_FEATURE_DATA_D3D12_OPTIONS4 options{};
      shader::emit::set_host_native_f16(
          SUCCEEDED((*device)->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &options, sizeof options)) &&
          options.Native16BitShaderOpsSupported);
    }
    return device;
  };
  c.samplers_prime = [](ID3D12Device* device) { pipeline::samplers::prime(device); };
  c.tdr_log = [] { tdr::log(); };
  c.set_host_max_wave = [](u32 lanes) { shader::emit::set_host_max_wave(lanes); };
  c.info_queue = [](ID3D12Device* device, void** out) -> i32 {
    *out = nullptr;
    return device->QueryInterface(__uuidof(ID3D12InfoQueue), out);
  };
  c.create_queue = real_create_queue;
  c.create_fence = real_create_fence;
  c.create_event = real_create_event;
  c.rtv_size = [](ID3D12Device* device) -> u32 {
    return device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
  };
  c.factory4 = real_factory4;
  c.adapter_by_luid = real_adapter_by_luid;
  c.pipeline_identity = [](void*, bool) -> WindowsIdentity* { return nullptr; };
  c.set_windows_identity = [](WindowsIdentity*) {};
  c.require_shader_caps = [](ID3D12Device* device) { require_shader_caps(device, real_on_wine()); };
  c.require_ray_queries = [](ID3D12Device* device) {
    require_ray_queries(device, real_on_wine(), switch_on("LARP_ALLOW_NO_RT"));
  };
  return c;
}

}  // namespace larp::gpu::host
