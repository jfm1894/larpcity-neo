// host.rs's ordering of the two host queues and its sends (larp-gpu at 06c7b857, gpu-host-17a; host.rs 10186-10536
// less the PIX event stack's begin/end/drop_owner): Host::order (a host queue told to wait for the other's fence, for
// the card's clock too), queue_clock, queue_pix_set_marker, signal, send_lists, send_groups, has_flights, flights (the
// flights in the line of one queue above a floor), graphics_send (the graphics queue behind the compute queue's
// flights a send may touch), sends_signal, tiles_send/send_tile_mappings, geometry_tiles_sent and copies_behind_tiles.
// fill_order_hooks() points 16a's RelayCalls::order/flights and 16b2's RelayLandCalls::signal at them (only host-21
// calls it).
//
// Differences from the Rust: free functions taking the Host (host.h stays as it is). Every D3D12 call goes through
// `OrderCalls` (GetCompletedValue, Wait, Signal, ExecuteCommandLists, GetClockCalibration, GetTimestampFrequency,
// SetMarker), as do cardzones::sending/behind, submitzones::host and host::fail; Host::behind_copies (15b) is 16a's
// RelayCalls::behind_copies. queues::waited/sent/marked/untold_send are the release build's no-ops. The PIX event
// stack (pix/events.rs) is not ported yet: queue_pix_begin_event/end_event/drop_owner wait for it.
//
// Include it after shadow_copy.h and shadow_lookup.h: the <windows.h> it brings defines `small`.
#pragma once

#include <array>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_touch.h"

struct ID3D12CommandList;

namespace larp::gpu::host {

// What the functions here call outside host_order.cpp. Unset: the real ones (host_order_win.cpp).
struct OrderCalls {
  // fence.GetCompletedValue() (a host fence: Host::fences, tiles_fence).
  u64 (*completed)(void* fence) = nullptr;
  // queue.Wait(fence, value) and queue.Signal(fence, value) (host queues: Host::queues, copy_queue).
  std::expected<void, WinError> (*wait)(void* queue, void* fence, u64 value) = nullptr;
  std::expected<void, WinError> (*signal)(void* queue, void* fence, u64 value) = nullptr;
  // queue.ExecuteCommandLists(lists).
  void (*execute)(void* queue, std::span<ID3D12CommandList* const> lists) = nullptr;
  // queue.GetClockCalibration: (the card's clock, ours); queue.GetTimestampFrequency.
  std::expected<std::pair<u64, u64>, WinError> (*clock_calibration)(void* queue) = nullptr;
  std::expected<u64, WinError> (*timestamp_frequency)(void* queue) = nullptr;
  // queue.SetMarker(pix METADATA_UNICODE, the UTF-16 name and its NUL).
  void (*set_marker)(void* queue, std::span<const char16_t> wide) = nullptr;
  // cardzones::sending(queue) and cardzones::behind(queue, what).
  void (*sending)(usize queue) = nullptr;
  void (*behind)(usize queue, u8 what) = nullptr;
  // Host::card_clock (host_lists.h; 15a): the card's clock, made at the first send (null: none).
  CardClock* (*card_clock)(Host& host) = nullptr;
  // submitzones::host(f).
  void (*submit_zone)(const std::function<void()>& f) = nullptr;
  // host::fail (host_report's). Where a stand-in returns, the function returns at once (order: false).
  void (*fail)(std::string what) = nullptr;
};

[[nodiscard]] const OrderCalls& order_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_order_calls(const OrderCalls& calls) noexcept;
[[nodiscard]] OrderCalls real_order_calls() noexcept;

// Host::order: host queue `queue` goes behind the other's fence at `value` (counted for `why`) unless it already
// waited that far or the other got there; for the card's clock the wait is noted. Whether a wait was put on the queue.
bool order(Host& host, usize queue, u64 value, usize why);
// Host::queue_clock: host queue `queue`'s clock now and its ticks a second (none: a call failed).
[[nodiscard]] std::optional<std::pair<u64, u64>> queue_clock(Host& host, usize queue);
// Host::queue_pix_set_marker: a PIX marker `name` on the host queue of title queue kind `kind`.
void queue_pix_set_marker(Host& host, u32 kind, std::string_view name);
// Host::signal: submitted[queue] + 1 signalled on the queue's fence behind what was sent to it: the value.
[[nodiscard]] std::expected<u64, WinError> signal(Host& host, std::array<u64, 2>& submitted, usize queue);
// Host::send_lists: `lists` (if any) sent to host queue `queue`, then signal.
[[nodiscard]] std::expected<u64, WinError> send_lists(Host& host, std::array<u64, 2>& submitted, usize queue,
                                                      std::span<ID3D12CommandList* const> lists);
// Host::send_groups: lists up to each of `ends` sent and signalled (the marks), then the rest with send_lists.
[[nodiscard]] std::expected<std::pair<std::vector<u64>, u64>, WinError> send_groups(
    Host& host, std::array<u64, 2>& submitted, usize queue, std::span<ID3D12CommandList* const> lists,
    std::span<const usize> ends);
// Host::has_flights: whether host queue `of` has work signalled above `floor` the card has not finished.
[[nodiscard]] bool has_flights(Host& host, usize of, u64 floor);
// Host::flights: the flights in the line of host queue `of` above `floor` (and above what the card finished), oldest
// first, given to `f` with the value of `of`'s fence the other queue last waited for. False (`f` not called): none.
bool flights(Host& host, usize of, u64 floor, const std::function<void(std::span<const FlightAt>, u64)>& f);
// Host::graphics_send: a send to the graphics queue of kind `kind` (queues::kSend*); it goes behind the compute
// queue's newest flight not waited for if any such flight may touch what `touches` names (or is not known).
void graphics_send(Host& host, usize kind, const std::function<bool(const Touch&)>& touches);
// Host::sends_signal: with late, after sends made since the last: a signal on the graphics queue (Host::sends_at).
void sends_signal(Host& host, std::array<u64, 2>& submitted, bool late);
// Host::tiles_send: tile mappings sent to the graphics queue with `send` (unmaps: behind the copies and the compute
// queue's flights first).
void tiles_send(Host& host, bool unmaps, const std::function<void(void* queue)>& send);
// Host::send_tile_mappings: the order of tiles_send's steps.
void send_tile_mappings(bool unmaps, const std::function<void()>& wait_for_copies,
                        const std::function<void()>& order_graphics_send,
                        const std::function<void()>& mark_graphics_send, const std::function<void()>& send);
// Host::geometry_tiles_sent: the tile mappings' fence signalled on the graphics queue.
void geometry_tiles_sent(Host& host);
// Host::copies_behind_tiles: the copy queue waits for the tile mappings sent so far.
void copies_behind_tiles(Host& host);

// Points RelayCalls::order and RelayCalls::flights (host_relay.h) and RelayLandCalls::signal (host_relayland.h) at
// these, keeping every other entry. Only host-21 calls it.
void fill_order_hooks() noexcept;

}  // namespace larp::gpu::host
