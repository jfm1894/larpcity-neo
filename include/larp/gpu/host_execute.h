// host.rs's submissions from the title's queues and our own up to the submission itself (larp-gpu at 06c7b857 with
// patch upstream/0104's host part, gpu-host-17b; host.rs 10173-10177 execute and 10532-10859 title_ordered .. settle
// of the 0104-patched file, with 1260-1292 should_sweep_before_submit, sweep and finished, and 0104's try_enter_sweep):
// Host::execute, title_ordered, graphics_lists, compute_lists(_no_flights), behind_fetch, execute_late, run_own,
// execute_own, sweep (patch 0104: outside the submission lock, behind the SWEEPING guard) and settle.
//
// Differences from the Rust: free functions taking the Host (host.h stays as it is). Host::submit is host-18's: an
// ExecuteCalls entry (unset: no submission, nothing comes back) until host-21 points it at host-18's submit. Every
// other call outside this file is an ExecuteCalls entry whose real one is the function on master (17a's order,
// flights and send_lists; host_touch.h's across; 15b's card_sent and object_send; host_land.h's late_threads and
// relay_wait; the D3D12 calls). A flight's lists and their order are one queue::Taken (the Rust's Vec<Detached> and
// Vec<usize>). vmcalls::enter and the tracy zone are the release build's no-ops; queues::submitted/waited the release
// build's no-ops.
//
// Include it after shadow_copy.h and shadow_lookup.h: the <windows.h> it brings defines `small`.
#pragma once

#include <array>
#include <atomic>
#include <expected>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_touch.h"
#include "larp/gpu/queue.h"

struct ID3D12CommandList;
struct ID3D12Fence;
struct ID3D12GraphicsCommandList;

namespace larp::gpu::list {
struct HostList;
}

namespace larp::gpu::host {

// What Host::submit hands back for a submission it sent and did not wait for: the submission lock, still held, and
// the Sent.
using Submitted = std::optional<std::pair<std::unique_lock<std::mutex>, Sent>>;

// What the functions here call outside host_execute.cpp. Unset: the real ones (host_execute_win.cpp), but `submit`.
struct ExecuteCalls {
  // ---- Host methods of other steps ----
  // Host::submit (18): unset, nothing is sent and nothing comes back (host-21 points it at host-18's).
  Submitted (*submit)(Host& host, std::span<const list::HostList* const> runs, bool late, bool own, usize queue,
                      std::array<u64, 2> after) = nullptr;
  // host_order.h's order, flights and send_lists (17a).
  bool (*order)(Host& host, usize queue, u64 value, usize why) = nullptr;
  bool (*flights)(Host& host, usize of, u64 floor,
                  const std::function<void(std::span<const FlightAt>, u64)>& f) = nullptr;
  std::expected<u64, WinError> (*send_lists)(Host& host, std::array<u64, 2>& submitted, usize queue,
                                             std::span<ID3D12CommandList* const> lists) = nullptr;
  // host_touch.h's across.
  std::pair<u64, std::optional<Untold>> (*across)(usize queue, const Touch& t, std::span<const FlightAt> flights,
                                                  u64 waited, u64 floor) = nullptr;
  // host_sends.h's card_sent (15b1) and host_texsends.h's object_send (15b2).
  void (*card_sent)(Host& host, usize queue) = nullptr;
  void (*object_send)(Host& host, u64 number) = nullptr;
  // ---- D3D12 ----
  // fence.GetCompletedValue(); a reference to a fence (AddRef: let go with PlanCalls::release, as Held does).
  u64 (*completed)(ID3D12Fence* fence) = nullptr;
  ID3D12Fence* (*retain)(ID3D12Fence* fence) = nullptr;
  // queue.Wait(fence, value), queue.Signal(fence, value), queue.ExecuteCommandLists(lists).
  std::expected<void, WinError> (*wait)(void* queue, ID3D12Fence* fence, u64 value) = nullptr;
  std::expected<void, WinError> (*signal)(void* queue, ID3D12Fence* fence, u64 value) = nullptr;
  void (*execute)(void* queue, std::span<ID3D12CommandList* const> lists) = nullptr;
  // list.cast::<ID3D12CommandList>() (a reference the caller lets go after the call is made).
  std::expected<ID3D12CommandList*, WinError> (*cast)(ID3D12GraphicsCommandList* list) = nullptr;
  void (*let_go)(ID3D12CommandList* list) = nullptr;
  // A host list's command list (HostList::list).
  ID3D12GraphicsCommandList* (*list_of)(const list::HostList& list) = nullptr;
  // ---- the line, the lists, the reports ----
  // list::hosts_of and list::recycle.
  std::vector<const list::HostList*> (*hosts)(const queue::Taken& lists) = nullptr;
  void (*recycle)(queue::Taken lists) = nullptr;
  // host_land.h's late_threads and relay_wait; host_flights.h's late and in_air_changed (the line's lock held);
  // host_settle.h's flying.
  void (*late_threads)() = nullptr;
  void (*relay_wait)(usize why, const std::function<bool(const Line&)>& done) = nullptr;
  bool (*late)() = nullptr;
  void (*in_air_changed)(std::span<const shadow::Range> written,
                         std::span<const std::tuple<usize, usize, usize>> by_copy) = nullptr;
  bool (*flying)() = nullptr;
  // host_report.h's working, host_retire.h's submitting and finished.
  bool (*working)(bool on) = nullptr;
  void (*submitting)(u64 phase, usize lists) = nullptr;
  u64 (*finished)() = nullptr;
  // queues::untold_textures (a diagnostics count: nothing in a release build).
  void (*untold_textures)(usize queue, std::array<u32, 2> found, bool waited) = nullptr;
  // cardzones::behind, layers_sent and sent_at.
  void (*behind)(usize queue, u8 what) = nullptr;
  std::vector<cardzones::Layer> (*layers_sent)(usize runs, usize queue) = nullptr;
  cardzones::Sending (*sent_at)() = nullptr;
  // host_clock.h's tick and now_ms.
  void (*tick)() = nullptr;
  u64 (*now_ms)() = nullptr;
  // The sweep's calls: descriptor::stage::sweep, pipeline::save_lists_soon, shadow::let_go_idle,
  // shadow::trim_uploads and heapfeed::trim_uploads.
  void (*stage_sweep)() = nullptr;
  void (*save_lists_soon)() = nullptr;
  void (*let_go_idle)() = nullptr;
  void (*shadow_trim)(u64 finished, u64 now) = nullptr;
  void (*heapfeed_trim)(u64 finished, u64 now) = nullptr;
  // submitzones::host(f).
  void (*submit_zone)(const std::function<void()>& f) = nullptr;
  // host::fail (host_report's). It does not return (a stand-in that returns: the function returns at once).
  void (*fail)(std::string what) = nullptr;
};

[[nodiscard]] const ExecuteCalls& execute_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one; `submit`: none).
void set_execute_calls(const ExecuteCalls& calls) noexcept;
[[nodiscard]] ExecuteCalls real_execute_calls() noexcept;

// Host::execute: runs closed lists and waits for them (Host::submit, not late, on the graphics queue).
void execute(Host& host, std::span<const list::HostList* const> runs);
// Host::title_ordered: the other queue's fence value a submission to `queue` is behind by the title's waits (`after`,
// per host queue), this one's or an earlier one's.
u64 title_ordered(Host& host, usize queue, std::array<u64, 2> after);
// Host::graphics_lists: a graphics queue submission's lists (what they touch `g`) go behind the compute flights they
// share something with or that may need it; `floor`: the compute fence value the title's waits put them behind.
void graphics_lists(Host& host, const Touch& g, u64 floor);
// Host::compute_lists: a compute queue submission's lists go behind what they need of the graphics queue: one wait
// for the furthest of `title`, with `setup` all sent to the graphics queue, the layer's last sends and the graphics
// flights they meet; counted for the reason that asked the furthest.
void compute_lists(Host& host, const Touch& c, u64 title, u64 floor, bool setup);
// Host::compute_lists_no_flights: compute_lists where has_flights saw no graphics flights above the floor.
void compute_lists_no_flights(Host& host, u64 title, bool setup);
// Host::behind_fetch: a compute queue submission's lists go behind the relay's last fetch on the graphics queue if
// the card has not run it (called with queue_order held up to the lists' ExecuteCommandLists).
void behind_fetch(Host& host);
// Host::execute_late: taken lists `lists` (with their order) go to host queue `queue` behind the flights `after`
// names, not waited for: they join the line of flights (with LATE_MOST lists in the air, it waits until there are
// fewer). No order: the lists are recycled at once.
void execute_late(Host& host, queue::Taken lists, usize queue, std::array<u64, 2> after);
// Host::run_own: a closed list of frame generation's on the graphics queue, then `fence` signalled with `value`.
std::expected<void, WinError> run_own(Host& host, ID3D12GraphicsCommandList* list, ID3D12Fence* fence, u64 value);
// Host::execute_own: `list` (the present's copy) sent as a flight, behind compute flights touching `textures`; the
// submission's number.
u64 execute_own(Host& host, const list::HostList& list, std::span<const usize> textures);
// Host::sweep (patch 0104): before a submission starts, outside the submission lock, sweep() at once when no flights
// are in the air, else after SWEEP_SETTLE_MS; skipped while another thread sweeps (SWEEPING).
void sweep(Host& host, bool late);
// Host::settle: waits until every flight in the air has landed and none is being landed (nothing if not late).
// `submitted`: the submission lock's value (held by the caller).
void settle(Host& host, std::array<u64, 2>& submitted, usize why);

// Whether Host::sweep runs sweep() before a submission (behind: flights in the air).
[[nodiscard]] constexpr bool should_sweep_before_submit(bool behind, u64 now, u64 last_swept) noexcept {
  return !behind || now > last_swept + SWEEP_SETTLE_MS;
}
// Once a second, before a submission starts: lets go of what nothing names any more; the staged views every call.
void sweep();

// try_enter_sweep (patch 0104): the flag taken (the guard gives it back), or none if it was taken already.
class SweepGuard {
 public:
  SweepGuard(SweepGuard&& o) noexcept : flag_(std::exchange(o.flag_, nullptr)) {}
  SweepGuard& operator=(SweepGuard&&) = delete;
  ~SweepGuard() {
    if (flag_ != nullptr) flag_->store(false, std::memory_order_release);
  }

 private:
  friend std::optional<SweepGuard> try_enter_sweep(std::atomic<bool>& flag) noexcept;
  explicit SweepGuard(std::atomic<bool>& flag) noexcept : flag_(&flag) {}
  std::atomic<bool>* flag_;
};
[[nodiscard]] std::optional<SweepGuard> try_enter_sweep(std::atomic<bool>& flag) noexcept;

// Points host_relayland.h's... nothing: the entries here that host-21 must set are ExecuteCalls::submit (18). The
// other steps' tables that call these (QueueHooks host_execute/_late, ShowCalls execute_own, ReadyCalls::execute,
// dlssfg's run_own) are pointed at them by fill_execute_hooks(). Only host-21 calls it.
void fill_execute_hooks() noexcept;

namespace detail {
// Tests, refdiff: Host::sweep's SWEPT and SWEEPING and sweep()'s LAST set back.
void reset_sweep_for_tests() noexcept;
}  // namespace detail

}  // namespace larp::gpu::host
