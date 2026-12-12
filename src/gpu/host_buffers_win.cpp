// host.rs's host buffers: the real BufferCalls.
#include "larp/gpu/host_buffers.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d12.h>

#include <cstdlib>
#include <format>
#include <string>

#include "larp/core/switch.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_adapter.h"
#include "larp/gpu/nvapi.h"

namespace larp::gpu::host {

namespace {

// std::env::var_os as UTF-8 (lossy; "1" stays "1" and nothing else becomes it).
std::optional<std::string> real_note_env() {
  const wchar_t* name = L"LARP_NOTE_BUFFERS";
  const DWORD need = GetEnvironmentVariableW(name, nullptr, 0);
  if (need == 0) {
    if (GetLastError() == ERROR_ENVVAR_NOT_FOUND) return std::nullopt;
    return std::string();
  }
  std::wstring wide(need, L'\0');
  const DWORD got = GetEnvironmentVariableW(name, wide.data(), need);
  wide.resize(got < need ? got : 0);
  if (wide.empty()) return std::string();
  const int bytes = WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), nullptr, 0, nullptr,
                                        nullptr);
  std::string out(static_cast<usize>(bytes > 0 ? bytes : 0), '\0');
  if (bytes > 0) {
    WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), out.data(), bytes, nullptr, nullptr);
  }
  return out;
}

// larp_core::switch::on("LARP_NAME_OBJECTS"): unset or an off word is off; an on word on; anything else on, with a
// warning (as host_win.cpp's).
bool real_name_objects() {
  const char* name = "LARP_NAME_OBJECTS";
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

ID3D12Device* real_host_device() {
  Host* h = host();
  return h == nullptr ? nullptr : h->device;
}

u64 real_gpu_address(ID3D12Resource* buffer) { return buffer->GetGPUVirtualAddress(); }

void real_texture_desc(ID3D12Resource* texture, D3D12_RESOURCE_DESC* out) { *out = texture->GetDesc(); }

u64 real_allocation_size(ID3D12Device* device, const D3D12_RESOURCE_DESC& desc) {
  return device->GetResourceAllocationInfo(0, 1, &desc).SizeInBytes;
}

void* real_as_object(void* object) {
  void* out = nullptr;
  if (FAILED(static_cast<IUnknown*>(object)->QueryInterface(__uuidof(ID3D12Object), &out))) return nullptr;
  return out;
}

void real_set_name(void* object, std::u16string_view name) {
  const std::wstring text(name.begin(), name.end());
  (void)static_cast<ID3D12Object*>(object)->SetName(text.c_str());
}

ID3D12Resource* real_heaps_buffer(ID3D12Device* device, heaps::Kind kind, hostmem::Pool pool, u64 size, u32 state,
                                  u32 flags, const std::source_location& caller) {
  return heaps::buffer(device, kind, static_cast<heaps::Pool>(pool), size, state, flags, caller);
}

i32 real_map(ID3D12Resource* resource, void** data) { return resource->Map(0, nullptr, data); }

i32 real_create_committed(ID3D12Device* device, const D3D12_HEAP_PROPERTIES& heap, i32 heap_flags,
                          const D3D12_RESOURCE_DESC& desc, u32 state, ID3D12Resource** out) {
  *out = nullptr;
  return device->CreateCommittedResource(&heap, static_cast<D3D12_HEAP_FLAGS>(heap_flags), &desc,
                                         static_cast<D3D12_RESOURCE_STATES>(state), nullptr,
                                         __uuidof(ID3D12Resource), reinterpret_cast<void**>(out));
}

void real_committed(hostmem::Pool pool, const D3D12_HEAP_PROPERTIES& heap, ID3D12Resource* resource) {
  hostmem::committed(pool, heap, resource);
}

void real_set_resource(ID3D12Device* device, ID3D12Resource* resource, residency::Priority priority) {
  residency::set_resource(device, resource, priority);
}

i32 real_check_feature(ID3D12Device* device, i32 feature, void* data, u32 size) {
  return device->CheckFeatureSupport(static_cast<D3D12_FEATURE>(feature), data, size);
}

bool real_discrete_nvidia(void* adapter) { return is_discrete_nvidia(adapter); }

void real_note_status(std::string text) { nvapi::note_status(std::move(text)); }

std::optional<u64> real_cpu_visible_vidmem(ID3D12Device* device) { return nvapi::cpu_visible_vidmem(device); }

bool real_has_expanded_bar(u64 total) { return nvapi::has_expanded_bar(total); }

i32 real_create_cpu_visible_heap(ID3D12Device* device, u64 size, ID3D12Heap** heap) {
  *heap = nullptr;
  return nvapi::create_cpu_visible_heap(device, size, heap);
}

i32 real_create_placed(ID3D12Device* device, ID3D12Heap* heap, u64 offset, const D3D12_RESOURCE_DESC& desc,
                       u32 state, ID3D12Resource** out) {
  *out = nullptr;
  return device->CreatePlacedResource(heap, offset, &desc, static_cast<D3D12_RESOURCE_STATES>(state), nullptr,
                                      __uuidof(ID3D12Resource), reinterpret_cast<void**>(out));
}

i32 real_set_private_interface(ID3D12Resource* resource, const GUID& key, ID3D12Heap* heap) {
  return resource->SetPrivateDataInterface(key, heap);
}

void real_set_heap(ID3D12Device* device, ID3D12Heap* heap, residency::Priority priority) {
  residency::set_heap(device, heap, priority);
}

i32 real_create_heap(ID3D12Device* device, const D3D12_HEAP_DESC& desc, ID3D12Heap** out) {
  *out = nullptr;
  return device->CreateHeap(&desc, __uuidof(ID3D12Heap), reinterpret_cast<void**>(out));
}

void real_heap_counted(hostmem::Pool pool, ID3D12Heap* heap) { hostmem::heap(pool, heap); }

i32 real_create_placed2(ID3D12Device10* device, ID3D12Heap* heap, u64 offset, const D3D12_RESOURCE_DESC1& desc,
                        i32 layout, ID3D12Resource** out) {
  *out = nullptr;
  return device->CreatePlacedResource2(heap, offset, &desc, static_cast<D3D12_BARRIER_LAYOUT>(layout), nullptr, 0,
                                       nullptr, __uuidof(ID3D12Resource), reinterpret_cast<void**>(out));
}

i32 real_create_committed3(ID3D12Device10* device, const D3D12_HEAP_PROPERTIES& heap, i32 heap_flags,
                           const D3D12_RESOURCE_DESC1& desc, i32 layout, ID3D12Resource** out) {
  *out = nullptr;
  return device->CreateCommittedResource3(&heap, static_cast<D3D12_HEAP_FLAGS>(heap_flags), &desc,
                                          static_cast<D3D12_BARRIER_LAYOUT>(layout), nullptr, nullptr, 0, nullptr,
                                          __uuidof(ID3D12Resource), reinterpret_cast<void**>(out));
}

}  // namespace

BufferCalls real_buffer_calls() noexcept {
  BufferCalls c;
  c.note_env = real_note_env;
  c.name_objects = real_name_objects;
  c.host_device = real_host_device;
  c.gpu_address = real_gpu_address;
  c.texture_desc = real_texture_desc;
  c.allocation_size = real_allocation_size;
  c.as_object = real_as_object;
  c.set_name = real_set_name;
  c.heaps_buffer = real_heaps_buffer;
  c.map = real_map;
  c.create_committed = real_create_committed;
  c.committed = real_committed;
  c.set_resource = real_set_resource;
  c.check_feature = real_check_feature;
  c.discrete_nvidia = real_discrete_nvidia;
  c.note_status = real_note_status;
  c.cpu_visible_vidmem = real_cpu_visible_vidmem;
  c.has_expanded_bar = real_has_expanded_bar;
  c.create_cpu_visible_heap = real_create_cpu_visible_heap;
  c.create_placed = real_create_placed;
  c.set_private_interface = real_set_private_interface;
  c.set_heap = real_set_heap;
  c.create_heap = real_create_heap;
  c.heap_counted = real_heap_counted;
  c.create_placed2 = real_create_placed2;
  c.create_committed3 = real_create_committed3;
  return c;
}

}  // namespace larp::gpu::host
