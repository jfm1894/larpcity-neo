// host.rs's report lines and failure reporting (port of larp-gpu host.rs at
// 06c7b857, lines 1886-2514 less the trail and the submitting phase, which
// are host_retire.h's): what was going on when the host device went
// (`removal_context`, said once by `log_removal_context`), the counters the
// frame and memory lines read (SUBMISSION_US, COPY_BACK, CARD_CLOCK_US,
// WORKING, PREPARING, MADE, ALIVE, LISTS), the card's clock (`CardClock`, its
// state and its two threads per host queue), the presents sent ahead and
// their line, the card's clock line, the card memory line, the busy share's
// words, the process's private bytes and private resident memory, what the
// runtime asked to be told (`on_failure`, `on_report`, `on_every_report`,
// `on_frame_thread`, `frame_thread`) and `fail`, with its DRED and
// vkd3d-proton checks.
//
// Differences from the Rust, all deliberate:
// - Times are microseconds on host_retire.h's `now_us` clock everywhere; the
//   Rust takes some from `Instant` (its idle, held and both stretches, the
//   presents in the air, the submitting thread's stands), whose differences it
//   truncates to microseconds after subtracting, where the C++ subtracts
//   microseconds: a stretch can read one microsecond apart.
// - Each function that reads the clock has an `_at` form taking it; lines the
//   Rust logs through `tracing` go through `ReportHooks::log` (unset: the
//   log's `log_text`, module larp_gpu::host).
// - `fail` is `fail_report` (everything up to the runtime's report, the text
//   returned) and `fail`, which hands that to the runtime or aborts. The
//   host's parts of it (the device's removed reason, `removal_data`,
//   `log_messages`, the debug layer's queue), `dred_on` (host.rs 4014, a
//   switch) and the flights in the line at a removal (`say_flights`) are
//   `ReportHooks`, filled by the steps that port them (gpu-host-5, -18, -19,
//   -11); unfilled, there is no host and no line. The removed reason is the
//   hook's text, which must read as the windows crate's `Error` does.
// - `on_failure`'s function returns void (C++ function pointers carry no
//   [[noreturn]]); `fail` aborts if it returns.
// - The card's clock's thread bodies (`card_clock_watch`, `card_clock_held`)
//   are host_report_win.cpp's, on `card_clock_*` steps here that take the
//   time: what the Rust does under the state's lock after each wait.
//   `card_sent`'s and the queue wait's part of the state (host.rs 8905-8921,
//   10200-10207) are `card_clock_sent` and `card_clock_wait` here, for
//   gpu-host-15a and -17 to call.
// - `log_removal_context`'s once-only flag is a member of `ReportCounters`
//   (tests reset it).
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/log.h"

struct ID3D12Fence;

namespace larp::gpu::host {

// The statics of host.rs's report lines (the Rust's names in the comments).
struct ReportCounters {
  // Time spent in submissions since the last frame-rate line, us: preparing, waiting for the GPU.
  std::array<std::atomic<u64>, 2> submission_us{};  // SUBMISSION_US
  // Shader-written ranges compared and copied back: us, bytes that differed.
  std::array<std::atomic<u64>, 2> copy_back{};  // COPY_BACK
  // The card's clock, us since the last line: idle, of that behind us, stood waiting, both queues running,
  // graphics and compute standing at a wait for the other.
  std::array<std::atomic<u64>, 6> card_clock_us{};  // CARD_CLOCK_US
  // The submission lock's holder: us worked so far, since when it works now (now_us + 1; 0: it does not).
  std::array<std::atomic<u64>, 2> working{};  // WORKING
  // Whether the clock's thread for each host queue watches it.
  std::array<std::atomic<bool>, 2> card_clock_watched{};  // CARD_CLOCK_WATCHED
  // Title memory copies while preparing: us, bytes.
  std::array<std::atomic<u64>, 2> preparing{};  // PREPARING
  // Host buffers made since the start, (count, bytes): upload heap, shared with the processor, the card's own.
  std::array<std::atomic<u64>, 6> made{};  // MADE
  // Alive now: host lists; scratch chunks, bytes; of those spare, bytes; chunks reused; other upload buffers, bytes.
  std::array<std::atomic<u64>, 8> alive{};  // ALIVE
  // Lists made; preludes made; private bytes grown while making lists; lists alive never reset.
  std::array<std::atomic<u64>, 4> lists{};  // LISTS
  // log_removal_context has said it (its SAID).
  std::atomic<bool> removal_said{false};
};
[[nodiscard]] ReportCounters& report_counters() noexcept;

// What the report lines reach outside this file.
struct ReportHooks {
  // The log (unset: log_text with module larp_gpu::host).
  void (*log)(Level level, std::string_view text) = nullptr;
  // The clock (unset: now_us).
  u64 (*now)() = nullptr;
  // pipeline::removal_note (unset: the pipelines' on Windows, empty elsewhere).
  std::string (*removal_note)() = nullptr;
  // The flights in the line of flights sent ahead at a removal: says them (say_flights, "in the line at the
  // removal", 0, true) if any and returns true; false when another thread holds the line. Unset: no line (true).
  bool (*line_flights)() = nullptr;
  // Whether there is a host (host::host().is_some()). Unset: none.
  bool (*host_present)() = nullptr;
  // The device's removed reason, as the windows crate's Error says it; nullopt: not removed.
  std::optional<std::string> (*removed_reason)() = nullptr;
  // host.rs's dred_on.
  bool (*dred_on)() = nullptr;
  // Host::removal_data(&[]).
  std::string (*removal_data)() = nullptr;
  // Host::log_messages: the debug layer's first error.
  std::optional<std::string> (*log_messages)() = nullptr;
  // Whether the host has the debug layer's queue (Host::messages).
  bool (*has_messages)() = nullptr;
  // aftermath::wait_dump (the Rust's feature "aftermath", off in every build).
  void (*aftermath_wait_dump)() = nullptr;
  // VKD3D_CONFIG (unset: the environment's, as UTF-8).
  std::optional<std::string> (*vkd3d_config)() = nullptr;
  // Sleeps `seconds` (unset: this thread sleeps).
  void (*sleep_s)(u32 seconds) = nullptr;
  // stall::doing(Doing::Idle, 0) for the card's clock's threads: `start` true as it begins, false as it ends.
  void (*stall_idle)(bool start) = nullptr;
};
[[nodiscard]] ReportHooks& report_hooks() noexcept;

// ---- removal ----

// What was going on when the host device went, at `now`: the submitting thread's phase, whether a submission
// was on the card, the pipelines' note, the retirements, the submissions and the trail.
[[nodiscard]] std::string removal_context_at(u64 now);
[[nodiscard]] std::string removal_context();
// Says removal_context in the log, once; then the flights in the line (ReportHooks::line_flights).
void log_removal_context();

// ---- the submission lock's holder and the card's clock ----

// The holder starts (`on`) or stops working at `now`; whether it worked until then.
bool working_at(bool on, u64 now);
bool working(bool on);
// Microseconds worked so far, at `now`.
[[nodiscard]] u64 worked_at(u64 now);
[[nodiscard]] u64 worked();
// The holder stood waiting for the card from `since` until `now`.
void stood_at(u64 since, u64 now);
void stood(u64 since);

// Disjoint intervals of the graphics clock. A wait can be queued long
// before any work needs it, so an empty queue takes priority over waits.
struct GraphicsGaps {
  u64 since = 0, last = 0, worked = 0, frames = 0;
  u64 title = 0, preparing = 0, present = 0, copy = 0, compute = 0;
  u64 sends = 0, copy_waits = 0;
  bool presenting = false, copying = false, watching = false;
};

struct ClockWait {
  u64 before, value;
  bool copy = false;
};

// The card's clock's state (ClockState); times are now_us.
struct ClockState {
  // Signals sent so far on each queue's fence.
  std::array<u64, 2> sent{};
  // Per queue, since when the card has reached its last signal (nullopt while something sent is not run).
  std::array<std::optional<u64>, 2> idle{};
  // While both are idle: since when, and what `worked` said then.
  std::optional<std::pair<u64, u64>> none;
  // Per queue, inter-queue waits in issuance order, including graphics waits for uploads.
  std::array<std::deque<ClockWait>, 2> waits;
  GraphicsGaps gaps;
  // Per queue, while it stands at a wait for the other: since when.
  std::array<std::optional<u64>, 2> held{};
  // While both have something to run and neither stands at a wait: since when.
  std::optional<u64> both;
};
// The state as made at the first send: both queues idle since `now`.
[[nodiscard]] ClockState clock_state_at(u64 now);
// After a change of a queue's idle or held time: starts or ends the stretch both queues run in.
void clock_both(ClockState& state, u64 now);
// card_sent's part of the state: queue `queue` was sent lists; returns the value its clock fence is signalled to.
u64 card_clock_sent(ClockState& state, usize queue, u64 now);
// A wait for the other queue went on `queue` for the other's host fence to reach `value`.
void card_clock_wait(ClockState& state, usize queue, u64 value, bool copy = false);
void graphics_present_at(ClockState& state, bool on, u64 now);
void graphics_copy_at(ClockState& state, bool on, u64 now);
[[nodiscard]] std::optional<GraphicsGaps> graphics_frame_at(ClockState& state, u64 now);
[[nodiscard]] std::string graphics_gap_text(const GraphicsGaps& gaps, bool watched);
// card_clock_watch, after its wait: the card reached signal `target` on `queue` at `now`.
void card_clock_reached(ClockState& state, usize queue, u64 target, u64 now);
// card_clock_held: `queue` stands at a wait for the other from `now` ...
void card_clock_held_from(ClockState& state, usize queue, u64 now);
// ... until `now`.
void card_clock_held_until(ClockState& state, usize queue, u64 now);

// What the card's clock is measured with (CardClock): made by the host at its first send (gpu-host-15a).
struct CardClock {
  // A fence per host queue, and the host's own fence per host queue (which a queue's wait names).
  std::array<ID3D12Fence*, 2> fences{};
  std::array<ID3D12Fence*, 2> host{};
  ID3D12Fence* copy = nullptr;
  std::mutex lock;
  ClockState state;
  std::array<std::condition_variable, 2> sent;
  std::array<std::condition_variable, 2> waits;
};
// Look up the process clock without making a device or starting any threads.
[[nodiscard]] CardClock* current_card_clock();
void graphics_present(bool on);
void graphics_frame();
// The clock's thread for host queue `queue` (card_clock_watch) and its second (card_clock_held); they never
// return. Windows only.
void card_clock_watch(CardClock& clock, usize queue);
void card_clock_held(CardClock& clock, usize queue);

// ---- the presents sent ahead ----

// A present sent ahead as submission `flown`, with `air` earlier ones not finished, whose Present took `call_us`.
void present_ahead_at(u64 flown, u64 air, u64 call_us, u64 now);
// Submissions up to `last` have landed: the presents among them.
void presents_landed_at(u64 last, u64 now);
// The presents' line since the last (nullopt: none since), and the counts begin again.
[[nodiscard]] std::optional<std::string> presents_ahead_text();
// presents_ahead_text in the log, at debug.
void presents_ahead_line();
// Forgets every present (tests and the refdiff).
void presents_reset();

// ---- the frame lines' parts ----

// CARD_CLOCK_US per frame (taken), said at debug; the card's busy share in percent, nullopt (no line) while the
// clock's threads do not watch both queues.
std::optional<f64> card_clock_line(f64 frames, f64 ms);
// The line after the frame line: the card's memory as the system counts it, [own, shared] of
// [budget, use, ...].
[[nodiscard]] std::string card_memory_line(const std::array<std::array<u64, 4>, 2>& groups);
// The frame line's words for the card's busy share.
[[nodiscard]] std::string busy_text(std::optional<f64> busy);

// ---- the process's memory ----

// Committed private memory (PagefileUsage of the short counters).
[[nodiscard]] u64 private_bytes();
// Private memory resident in the PC's memory: the private working set where the long counters have it, else the
// private bytes.
[[nodiscard]] u64 private_resident();
// private_resident's choice: the long counters filled and their private working set, else the short read.
[[nodiscard]] constexpr std::optional<u64> private_resident_from(bool filled, u64 private_working_set) noexcept {
  if (filled && private_working_set != 0) return private_working_set;
  return std::nullopt;
}

// ---- what the runtime asked to be told ----

// What a host GPU failure does (the runtime's crash report): the first set stays.
void on_failure(void (*report)(std::string_view text));
// Adds to what the runtime prints with each diagnostics report.
void on_report(void (*report)());
// Sets what the runtime prints with each report in every build (the first set stays).
void on_every_report(void (*report)());
// Sets what each of the layer's frame threads calls first (the first set stays).
void on_frame_thread(void (*start)());
// What was added by on_report, in order; what on_every_report set.
[[nodiscard]] std::vector<void (*)()> reports();
[[nodiscard]] void (*every_report())();
// Called first by each of the layer's frame threads.
void frame_thread();

// ---- failure ----

// Whether a failure text already includes a DRED report from a submission path.
[[nodiscard]] bool has_dred_report(std::string_view text) noexcept;
// VKD3D_CONFIG's value if it asks vkd3d-proton for its fault report or breadcrumbs.
[[nodiscard]] std::optional<std::string> vkd3d_reports_faults_from(std::optional<std::string_view> config);
[[nodiscard]] std::optional<std::string> vkd3d_reports_faults();
// A host GPU failure: what failed, the removal reason and DRED, the debug layer's first error, said in the log
// (with the removal context once, and vkd3d-proton's wait); the text for the runtime's report.
[[nodiscard]] std::string fail_report(std::string what);
// Ends the run on a host GPU failure (fail_report, then on_failure's report or abort).
[[noreturn]] void fail(std::string what);

}  // namespace larp::gpu::host
