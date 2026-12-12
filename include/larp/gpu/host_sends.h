// host.rs's sends ahead of a submission (gpu-host-15b1; host.rs 8041-8528, 8901-8923): what waits to go up before a
// submission's lists (Host::small_and_heap_send, small_send, pieces_send) on the copy queue (copy_list, copy_send,
// copy_send_refs on host_copies.h's runs) or the graphics queue (readback objects' bytes), the copy queue's fence
// (signal_copies) and a host queue's wait for it (behind_copies), and the card's clock told of a send (card_sent, on
// host_report.h's card_clock_sent).
//
// The Rust's `Host::` methods are free functions here taking the Host, named as the Rust's. Every call outside this
// file and host_lists' goes through `SendCalls` (host_sends_win.cpp fills the real ones), so the sends run on
// stand-ins in tests and the refdiff; the lists' own calls (close, casts, release, log) are host_lists.h's
// ListsCalls. graphics_send and copies_behind_tiles are host-17's: their entries do nothing until host-21 points
// them at host-17's.
//
// Differences from the Rust, all deliberate:
// - What is let go goes through typed retire entries (retire_kept, retire_copy, retire_ref, retire_pieces,
//   release_ups, release_sent), so that the parts of a retired object go in the Rust's order.
// - small_send's copies borrow the buffers (CopyUp), where the Rust's take references until they are sent.
// - A fail entry that returns (tests) makes the send return at once.
#pragma once

#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_lists.h"
#include "larp/gpu/host_touch.h"
#include "larp/gpu/pieces.h"
#include "larp/gpu/shadow_lookup.h"
#include "larp/gpu/staging.h"

struct ID3D12GraphicsCommandList;
struct ID3D12GraphicsCommandList7;
struct ID3D12CommandList;
struct ID3D12Resource;

namespace larp::gpu::host {

using SendRef = std::shared_ptr<shadow::Shadow>;
using SendKept = staging::Kept;

// What the sends reach outside this file and host_lists'. Unset entries: the real ones (host_sends_win.cpp).
struct SendCalls {
  // pieces::take, pieces::sent.
  std::vector<pieces::CopyUp> (*pieces_take)() = nullptr;
  void (*pieces_sent)(std::span<const pieces::CopyUp> copies) = nullptr;
  // shadow::owned_sends_waiting, shadow::owned_sends(number).
  bool (*owned_sends_waiting)() = nullptr;
  std::vector<shadow::OwnedSend> (*owned_sends)(u64 number) = nullptr;
  // Of a send's copy: copy.readback().is_some(), copy.uploaded(), copy.buffer.
  bool (*copy_readback)(const SendRef& copy) = nullptr;
  bool (*copy_uploaded)(const SendRef& copy) = nullptr;
  ID3D12Resource* (*copy_buffer)(const SendRef& copy) = nullptr;
  // heapfeed::queued, heapfeed::take_for_send(number).
  bool (*heap_queued)() = nullptr;
  std::optional<std::pair<std::vector<heapfeed::Queued>, heapfeed::Kept>> (*heap_take)(u64 number) = nullptr;
  // sparse::send.
  void (*sparse_send)() = nullptr;
  // Host::copies_behind_tiles and Host::graphics_send (host-17; unset: nothing until host-21).
  void (*copies_behind_tiles)(Host& host) = nullptr;
  void (*graphics_send)(Host& host, usize kind, const std::function<bool(const Touch&)>& touches) = nullptr;
  // perf_flags::opt_copy_batch.
  bool (*opt_copy_batch)() = nullptr;
  bool (*opt_early_copy_signal)() = nullptr;
  // host::retire of an upload buffer, a host copy, a piece's buffer, a submission's pieces' copies; host::retire_release
  // of upload buffers, and of (pieces' copies, upload buffers, host copies).
  void (*retire_kept)(SendKept object) = nullptr;
  void (*retire_copy)(SendRef copy) = nullptr;
  void (*retire_ref)(pieces::HostRef object) = nullptr;
  void (*retire_pieces)(std::vector<pieces::CopyUp> copies) = nullptr;
  void (*release_ups)(usize bytes, std::vector<SendKept> ups) = nullptr;
  void (*release_sent)(usize bytes, std::vector<pieces::CopyUp> pieces, std::vector<SendKept> ups,
                       std::vector<SendRef> copies) = nullptr;
  // A UAV barrier on everything; CopyBufferRegion; the global barrier COPY_DEST -> COPY_DEST of the copy queue.
  void (*uav_barrier)(ID3D12GraphicsCommandList* list) = nullptr;
  void (*copy_region)(ID3D12GraphicsCommandList* list, ID3D12Resource* to, u64 at, ID3D12Resource* from, u64 offset,
                      u64 len) = nullptr;
  void (*copy_barrier)(ID3D12GraphicsCommandList7* list) = nullptr;
  // ExecuteCommandLists of one list; Signal and Wait of a queue on a fence; a fence's GetCompletedValue.
  void (*execute)(void* queue, ID3D12CommandList* list) = nullptr;
  std::expected<void, WinError> (*signal)(void* queue, void* fence, u64 value) = nullptr;
  std::expected<void, WinError> (*wait)(void* queue, void* fence, u64 value) = nullptr;
  u64 (*completed)(void* fence) = nullptr;
  // cardzones::behind(queue, what).
  void (*behind)(usize queue, u8 what) = nullptr;
  // The clock (now_us).
  u64 (*now)() = nullptr;
  // host::fail. Where a stand-in returns, the send returns at once.
  void (*fail)(std::string what) = nullptr;
  // The copy feeder's (feed_copies): heapfeed::take_for_send(number, most); retirement().started; and
  // Retirement::stamp_ready_retirements of upload buffers at submission `number` (retire_release would stamp the
  // submissions started now, and with none running let them go at once, under copies not yet run).
  std::optional<std::pair<std::vector<heapfeed::Queued>, heapfeed::Kept>> (*heap_take_most)(u64 number,
                                                                                              usize most) = nullptr;
  u64 (*started)() = nullptr;
  void (*release_at)(u64 number, usize bytes, std::vector<SendKept> ups) = nullptr;
};
[[nodiscard]] const SendCalls& send_calls() noexcept;
// Sets the table: set entries replace the real ones.
void set_send_calls(const SendCalls& calls) noexcept;
[[nodiscard]] SendCalls real_send_calls() noexcept;

// Host::small_and_heap_send: ahead of submission `number`'s lists, pieces' copies, buffer objects' and taken
// buffers' bytes and the write-combined heap's in one copy_send_refs; readback objects' bytes on the graphics queue.
void small_and_heap_send(Host& host, u64 number);
// Host::small_send: taken buffers' and buffer objects' bytes on the copy queue, readback objects' on the graphics
// queue.
void small_send(Host& host, u64 number);
// Host::copy_list: a list of the copy queue's, open on one of this thread's copy allocators (none: said).
[[nodiscard]] std::optional<Small> copy_list(Host& host);
// Host::copy_send / copy_send_refs: `copies` to the copy queue in the order given, a list per run (one list with
// barriers between runs where perf_flags::opt_copy_batch and the list is a list7), kept until submission `number`
// has finished.
void copy_send(Host& host, u64 number, std::span<const CopyUp> copies);
void copy_send_refs(Host& host, u64 number, std::span<const CopyRef> copies);
// Host::signal_copies: the copy queue's fence signalled once behind copies sent since its last signal.
void signal_copies(Host& host);
// Host::behind_copies: host queue `queue` runs nothing sent from here on before the copy queue's sends so far.
void behind_copies(Host& host, usize queue);
// The copies of the fed heap one round of the copy feeder sends at most: a submission that comes while it holds the
// submission lock waits for no more than these.
inline constexpr usize kFeedMost = 1024;
// The copy feeder's round (LARP_OPT_COPY_FEEDER; host_land.h's copy_feeder): where the fed heap has copies queued
// and no submission holds the submission lock, the first `most` of them go to the copy queue as
// small_and_heap_send's would, taken by the next submission to start, and the graphics queue goes behind them. A
// submission under way sends them itself. The copies sent.
usize feed_copies(Host& host, usize most = kFeedMost);
// Host::pieces_send: the pieces' bytes waiting to go up, on the copy queue, behind the tiles' mappings.
void pieces_send(Host& host, u64 number);
// Host::card_sent: lists of ours just went to host queue `queue` (the card's clock).
void card_sent(Host& host, usize queue);

// Sets gpu-host-c's RelayCalls::card_sent and behind_copies from these; every other entry kept. Nothing of the
// running program calls it yet (host-21's install will).
void fill_sends_hooks();

}  // namespace larp::gpu::host
