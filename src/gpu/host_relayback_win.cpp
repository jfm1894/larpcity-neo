// host.rs's relay fetches and read_now: the real RelayBackCalls (the D3D12 and Win32 calls, Host::read_back_buffer,
// wait_card, the steady clock, the copy's opening and merge, shadow::relay_fetched).
// shadow_copy.h first: <windows.h> (host_cardwork.h's) defines `small`.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_relayback.h"

#include <chrono>

#include "larp/gpu/host_memory.h"

namespace larp::gpu::host {

namespace {

std::expected<void, WinError> checked(HRESULT hr) {
  if (FAILED(hr)) return std::unexpected(error_from_thread(hr));
  return {};
}

}  // namespace

RelayBackCalls real_relay_back_calls() noexcept {
  RelayBackCalls r;
  r.create_fence = [](ID3D12Device* device) -> std::expected<ID3D12Fence*, WinError> {
    ID3D12Fence* fence = nullptr;
    const HRESULT hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
    if (FAILED(hr)) return std::unexpected(error_from_thread(hr));
    if (fence == nullptr) return std::unexpected(error_empty());
    return fence;
  };
  r.create_event = []() -> std::expected<void*, WinError> {
    HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (event == nullptr) return std::unexpected(error_from_thread(HRESULT_FROM_WIN32(GetLastError())));
    return static_cast<void*>(event);
  };
  r.signal = [](void* queue, ID3D12Fence* fence, u64 value) {
    return checked(static_cast<ID3D12CommandQueue*>(queue)->Signal(fence, value));
  };
  r.set_event_on_completion = [](ID3D12Fence* fence, u64 value, void* event) {
    return checked(fence->SetEventOnCompletion(value, static_cast<HANDLE>(event)));
  };
  r.wait_card = [](void* event, const char* what) { wait_card(event, what); };
  r.read_back_buffer = [](Host& host, hostmem::Pool pool, u64 size) { return host.read_back_buffer(pool, size); };
  r.copy_texture_region = [](ID3D12GraphicsCommandList* list, ID3D12Resource* buffer,
                             const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& footprint, ID3D12Resource* texture, u32 sub) {
    D3D12_TEXTURE_COPY_LOCATION to{};
    to.pResource = buffer;
    to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    to.PlacedFootprint = footprint;
    D3D12_TEXTURE_COPY_LOCATION from{};
    from.pResource = texture;
    from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    from.SubresourceIndex = sub;
    list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
  };
  r.map = [](ID3D12Resource* buffer, u64 total) -> std::expected<const u8*, WinError> {
    const D3D12_RANGE read{0, static_cast<SIZE_T>(total)};
    void* data = nullptr;
    if (auto m = checked(buffer->Map(0, &read, &data)); !m) return std::unexpected(m.error());
    return static_cast<const u8*>(data);
  };
  r.unmap = [](ID3D12Resource* buffer) {
    const D3D12_RANGE written{0, 0};
    buffer->Unmap(0, &written);
  };
  r.add_ref = [](void* object) {
    if (object != nullptr) static_cast<IUnknown*>(object)->AddRef();
  };
  r.now_us = []() -> u64 {
    return static_cast<u64>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
  };
  r.opening = [](shadow::Shadow& copy, std::span<const shadow::Range> pieces) { copy.opening(pieces); };
  r.card_merge_relay = [](shadow::Shadow& copy, usize at, std::span<const u8> gpu, u64 fetched_after,
                          std::vector<u8>& title) { return copy.card_merge_relay(at, gpu, fetched_after, title); };
  r.relay_fetched = [](u64 number) { shadow::relay_fetched(number); };
  return r;
}

}  // namespace larp::gpu::host
