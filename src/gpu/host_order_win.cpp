// host_order.h's real entries (OrderCalls: the D3D12 calls, cardzones, submitzones, host::fail) and
// fill_order_hooks().
// shadow_copy.h first: <windows.h> (host_cardwork.h's) defines `small`.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_order.h"

#include <d3d12.h>

#include "larp/gpu/cardzones.h"
#include "larp/gpu/host_lists.h"
#include "larp/gpu/host_relay.h"
#include "larp/gpu/host_relayland.h"
#include "larp/gpu/submitzones.h"

namespace larp::gpu::host {

namespace {

// pix/wire.rs's METADATA_UNICODE (PIX_EVENT_UNICODE_VERSION).
constexpr UINT kMetadataUnicode = 0;

ID3D12CommandQueue* q(void* queue) { return static_cast<ID3D12CommandQueue*>(queue); }
ID3D12Fence* f(void* fence) { return static_cast<ID3D12Fence*>(fence); }

std::expected<void, WinError> checked(HRESULT hr) {
  if (FAILED(hr)) return std::unexpected(error_from_thread(static_cast<i32>(hr)));
  return {};
}

}  // namespace

OrderCalls real_order_calls() noexcept {
  OrderCalls r;
  r.completed = [](void* fence) -> u64 { return f(fence)->GetCompletedValue(); };
  r.wait = [](void* queue, void* fence, u64 value) { return checked(q(queue)->Wait(f(fence), value)); };
  r.signal = [](void* queue, void* fence, u64 value) { return checked(q(queue)->Signal(f(fence), value)); };
  r.execute = [](void* queue, std::span<ID3D12CommandList* const> lists) {
    q(queue)->ExecuteCommandLists(static_cast<UINT>(lists.size()), lists.data());
  };
  r.clock_calibration = [](void* queue) -> std::expected<std::pair<u64, u64>, WinError> {
    UINT64 card = 0;
    UINT64 ours = 0;
    if (auto c = checked(q(queue)->GetClockCalibration(&card, &ours)); !c) return std::unexpected(c.error());
    return std::pair<u64, u64>{card, ours};
  };
  r.timestamp_frequency = [](void* queue) -> std::expected<u64, WinError> {
    UINT64 hz = 0;
    if (auto c = checked(q(queue)->GetTimestampFrequency(&hz)); !c) return std::unexpected(c.error());
    return hz;
  };
  r.set_marker = [](void* queue, std::span<const char16_t> wide) {
    q(queue)->SetMarker(kMetadataUnicode, wide.data(), static_cast<UINT>(wide.size() * 2));
  };
  r.sending = [](usize queue) { cardzones::sending(queue); };
  r.behind = [](usize queue, u8 what) { cardzones::behind(queue, what); };
  r.card_clock = [](Host& host) { return card_clock(host); };
  r.submit_zone = [](const std::function<void()>& run) { submitzones::host([&] { run(); }); };
  r.fail = [](std::string what) { fail(std::move(what)); };
  return r;
}

void fill_order_hooks() noexcept {
  RelayCalls relay = relay_calls();
  relay.order = [](Host& host, usize queue, u64 value, usize why) { return order(host, queue, value, why); };
  relay.flights = [](Host& host, usize of, u64 floor,
                     const std::function<void(std::span<const FlightAt>, u64)>& fn) {
    return flights(host, of, floor, fn);
  };
  set_relay_calls(relay);
  RelayLandCalls land = relay_land_calls();
  land.signal = [](Host& host, std::array<u64, 2>& submitted, usize queue) { return signal(host, submitted, queue); };
  set_relay_land_calls(land);
}

}  // namespace larp::gpu::host
