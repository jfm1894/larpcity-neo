// The real ListsCalls (gpu-host-15a; host_lists.h): allocators, the device's and lists' calls, the card's clock's
// threads, cardzones' layer marks, barriers' sync_on and the log.
#include "larp/gpu/host_lists.h"

#include <windows.h>
#include <d3d12.h>

#include <string>
#include <system_error>
#include <thread>
#include <utility>

#include "larp/core/log.h"
#include "larp/gpu/allocators.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/submitzones.h"

namespace larp::gpu::host {

namespace {

// An allocator's lease as a list of ours holds it.
struct AllocatorLease final : list::HeldLease {
  explicit AllocatorLease(allocators::Lease held) noexcept : lease(std::move(held)) {}
  void closed() noexcept override { lease.closed(); }
  allocators::Lease lease;
};

std::expected<std::pair<std::unique_ptr<list::HeldLease>, ID3D12GraphicsCommandList*>, WinError> real_create(
    usize kind, ID3D12Device* device) {
  auto made = allocators::create(kind, device);
  if (!made) return std::unexpected(error_from_hresult(made.error()));
  return std::pair<std::unique_ptr<list::HeldLease>, ID3D12GraphicsCommandList*>(
      std::make_unique<AllocatorLease>(std::move(made->first)), made->second);
}

std::expected<ID3D12GraphicsCommandList*, WinError> real_closed_list(usize kind, ID3D12Device* device) {
  auto made = allocators::closed_list(kind, device);
  if (!made) return std::unexpected(error_from_hresult(made.error()));
  return *made;
}

std::expected<std::unique_ptr<list::HeldLease>, WinError> real_open(usize kind, ID3D12GraphicsCommandList* list) {
  auto opened = submitzones::host([&] { return allocators::open(kind, list); });
  if (!opened) return std::unexpected(error_from_hresult(opened.error()));
  return std::make_unique<AllocatorLease>(std::move(*opened));
}

template <class T>
std::expected<T*, WinError> cast(ID3D12GraphicsCommandList* list) {
  T* out = nullptr;
  const HRESULT hr = list->QueryInterface(__uuidof(T), reinterpret_cast<void**>(&out));
  if (FAILED(hr) || out == nullptr) return std::unexpected(error_from_thread(FAILED(hr) ? hr : E_POINTER));
  return out;
}

std::expected<ID3D12CommandAllocator*, WinError> real_create_allocator(ID3D12Device* device) {
  ID3D12CommandAllocator* out = nullptr;
  const HRESULT hr = device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&out));
  if (FAILED(hr)) return std::unexpected(error_from_thread(hr));
  return out;
}

std::expected<ID3D12GraphicsCommandList*, WinError> real_create_list(ID3D12Device* device,
                                                                     ID3D12CommandAllocator* allocator) {
  ID3D12GraphicsCommandList* out = nullptr;
  const HRESULT hr =
      device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator, nullptr, IID_PPV_ARGS(&out));
  if (FAILED(hr)) return std::unexpected(error_from_thread(hr));
  return out;
}

std::expected<void, WinError> real_close(ID3D12GraphicsCommandList* list) {
  const HRESULT hr = list->Close();
  if (FAILED(hr)) return std::unexpected(error_from_thread(hr));
  return {};
}

ID3D12Fence* real_create_fence(ID3D12Device* device) {
  ID3D12Fence* out = nullptr;
  if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&out)))) return nullptr;
  return out;
}

std::optional<std::string> real_spawn(std::string name, std::function<void()> body) {
  try {
    std::thread([name = std::move(name), body = std::move(body)] {
      std::wstring wide(name.begin(), name.end());
      SetThreadDescription(GetCurrentThread(), wide.c_str());
      body();
    }).detach();
  } catch (const std::system_error& e) {
    return std::string(e.what());
  }
  return std::nullopt;
}

}  // namespace

ListsCalls real_lists_calls() noexcept {
  ListsCalls c;
  c.create = &real_create;
  c.closed_list = &real_closed_list;
  c.open = &real_open;
  c.cast7 = &cast<ID3D12GraphicsCommandList7>;
  c.cast_command_list = &cast<ID3D12CommandList>;
  c.create_allocator = &real_create_allocator;
  c.create_list = &real_create_list;
  c.close = &real_close;
  c.create_fence = &real_create_fence;
  c.add_ref = [](void* object) {
    if (object != nullptr) static_cast<IUnknown*>(object)->AddRef();
  };
  c.release = [](void* object) {
    if (object != nullptr) static_cast<IUnknown*>(object)->Release();
  };
  c.spawn = &real_spawn;
  c.clock_watch = &card_clock_watch;
  c.clock_held = &card_clock_held;
  c.layer = [](ID3D12GraphicsCommandList* list, bool ahead, const char* name) { cardzones::layer(list, ahead, name); };
  c.layer_close = [](ID3D12GraphicsCommandList* list) { cardzones::layer_close(list); };
  c.sync_on = [](ID3D12GraphicsCommandList* list) { return barriers::sync_on(list) == 0; };
  c.log = [](Level level, std::string_view text) { log_text(level, "larp_gpu::host", text); };
  return c;
}

}  // namespace larp::gpu::host
