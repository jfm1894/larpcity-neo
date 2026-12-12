// host.rs's line of flights, the submissions sent ahead the card has not run yet (gpu-host-11b; host.rs 5118-5120
// late, 5121-5127 the line's condvars, 5276-5288 Declared/Closed, 5396-5515 release/Sent/Flight/touch_ref,
// 5822-5913 Late/Line/push_signal/settle_late_signal/LINE/line/WHY_*, 6028-6100 SWEEP_SETTLE_MS/IN_AIR/
// in_air_changed/flights_write(_only)/fill_late, 13997-14053 flights_of/say_flights). fill_flight_hooks() hands
// late, flights_write(_only) and the line's flights at a removal to the tables that ask host for them.
//
// Not here (diagnostics only, or dropped): release()'s cfg(diagnostics) look at ranges still held, read_first,
// ReadSettle, READ_SETTLES/READ_FIRST, say_flights' noted commands, unfinished_flights. LATE_STATS/LATE_WAITED and
// the landing and settling of the line are gpu-host-12b/13's.
//
// Differences from the Rust: a Flight's lists and their order are one queue::Taken (the Rust's Vec<Detached> and
// Vec<usize>; list::hosts_of gives its host lists, a FlightCalls entry); CardPlan is host_plan.h's (gpu-host-12a);
// Line::landed
// keeps a Taken per landed flight; every call outside this file (Shadow::copy_back_done, shadow::race,
// fence::FenceRef::retain, fence::set, list::hosts_of, queues::name, the switch LARP_GPU_TIMING, the log) is a
// FlightCalls entry; shadow::race takes its text made, not a closure; the pipelines' `{:?}` escapes ASCII as
// str::escape_debug does and passes other UTF-8 as it is.
#pragma once

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/fence.h"
#include "larp/gpu/host_plan.h"
#include "larp/gpu/host_touch.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/shadow_copy.h"

namespace larp::gpu::host {

// What the line of flights calls outside host_flights.cpp. Unset: the real ones.
struct FlightCalls {
  // Shadow::copy_back_done: the copy's ranges a flight declared are put back from the card.
  void (*copy_back_done)(const shadow::ShadowRef& copy, std::span<const shadow::Range> ranges) = nullptr;
  // shadow::race (the text made).
  void (*race)(usize kind, const std::string& what) = nullptr;
  // list::hosts_of: the host lists of taken lists, by their place.
  std::vector<const list::HostList*> (*hosts_of)(const queue::Taken& taken) = nullptr;
  // fence::FenceRef::retain and fence::set.
  fence::FenceRef (*fence_retain)(object::This fence) = nullptr;
  void (*fence_set)(object::This fence, u64 value) = nullptr;
  // timing_on: larp_core::switch::on("LARP_GPU_TIMING"), read once per run.
  bool (*timing_on)() = nullptr;
  // queues::name.
  const char* (*queue_name)(usize queue) = nullptr;
  // tracing::error! (error) or tracing::warn!, module larp_gpu::host.
  void (*say)(bool error, std::string_view text) = nullptr;
};
[[nodiscard]] const FlightCalls& flight_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_flight_calls(const FlightCalls& calls) noexcept;
[[nodiscard]] FlightCalls real_flight_calls() noexcept;

// Whether submissions are sent without waiting for the card (the line of flights): unless the timing run is on.
[[nodiscard]] bool late();
// late, for the other modules.
[[nodiscard]] bool fill_late();

// Per host copy, the ranges a submission's shaders may write, as declared (address, end).
using Declared = std::pair<shadow::ShadowRef, std::vector<shadow::Range>>;
// Per host copy, ranges a submission's card copies wrote from another host copy (`from`): kept closed to the copy's
// refreshes until the submission lands. Until then they count as `from`'s writes in the air.
struct Closed {
  shadow::ShadowRef copy;
  std::vector<shadow::Range> ranges;
  shadow::ShadowRef from;
};

// A bottom-of-pipe write: address, what, bytes, and the value of its host queue's fence signalled behind the list
// that holds it.
struct LateWrite {
  usize address = 0;
  queue::Written what;
  usize bytes = 0;
  u64 fence = 0;
};

// What Host::submit hands back for a submission it sent and did not wait for.
struct Sent {
  // Its number among the submissions started.
  u64 number = 0;
  // The host queue its lists went to (queues), and the value signalled on that queue's fence behind them.
  usize queue = 0;
  u64 fence = 0;
  std::optional<CardPlan> card;
  std::vector<Declared> back;
  // Ranges its card copies wrote from other copies.
  std::vector<Closed> closed;
  // Title memory ranges written by its texture read-backs on landing.
  std::vector<shadow::Range> backs;
  // Its bottom-of-pipe writes (fence at most `fence`).
  std::vector<LateWrite> writes;
  // What its lists touch, for the other host queue's work sent while it may run.
  std::optional<FlightTouch> touch;
  // The marks of its lists of the layer's own.
  std::vector<cardzones::Layer> layers;
  // How its lists were sent (cardzones::sent_at).
  cardzones::Sending sent_at;
};

// A submission on the card that has not been waited for: its host lists, taken from the title's (which it may
// reset meanwhile), and what is to be done once it has run.
struct Flight {
  u64 number = 0;
  usize queue = 0;
  u64 fence = 0;
  // Its taken lists and the order they run in.
  queue::Taken lists;
  std::optional<CardPlan> card;
  std::vector<Declared> back;
  std::vector<Closed> closed;
  std::vector<shadow::Range> backs;
  std::optional<FlightTouch> touch;
  std::vector<cardzones::Layer> layers;
  cardzones::Sending sent_at;

  [[nodiscard]] const std::vector<usize>& order() const noexcept { return lists.order(); }
  // What this flight touches, built once on the first ask (none: no touch kept).
  [[nodiscard]] const Touch* touch_ref() const;
};

// Puts back the ranges a landed flight declared and closed, per copy (a range both declared and closed, or closed
// twice, is a race of kind 1).
void release(const Flight& flight);

// One thing in the line of what waits for the card, in order: a flight, a bottom-of-pipe write of the flight before
// it, a fence signalled behind the flights before it.
struct LateSignal {
  fence::FenceRef fence;
  u64 value = 0;
};
using Late = std::variant<Flight, LateWrite, LateSignal>;

struct Line {
  std::vector<Late> line;
  // The title memory the flights' shaders and read-backs may write (address, end), in order and joined.
  std::vector<shadow::Range> written;
  // `written` by owner (Shadow pointer, or 0 for read-backs), joined per owner.
  std::vector<std::tuple<usize, usize, usize>> by_copy;
  // Host lists in the flights.
  usize lists = 0;
  // A settle has taken the line and is not done: a signal still goes behind it.
  bool settling = false;
  // Something was settled away from a queue's own calls: the helper thread looks at what queues hold.
  bool poke = false;
  // Host lists of landed flights, with when they landed, for the lander.
  std::vector<std::pair<std::chrono::steady_clock::time_point, queue::Taken>> landed;
  // The bottom-of-pipe writes of the flights being landed (taken out of `line`, not done yet).
  std::vector<std::tuple<usize, queue::Written, usize>> in_hand;

  // A fence signalled behind the line's flights: false (nothing put) with nothing in the line and no settle.
  bool push_signal(object::This fence, u64 value);
};

void settle_late_signal(fence::FenceRef fence, u64 value);

// LINE and its lock; LINE_MOVED (a flight joins or it is poked), RELAY_MOVED (something joins, for the lander's
// thread), LINE_LANDED (flights have landed).
[[nodiscard]] std::mutex& line_mutex() noexcept;
// The line; with line_mutex held.
[[nodiscard]] Line& line_locked() noexcept;
[[nodiscard]] std::condition_variable& line_moved() noexcept;
[[nodiscard]] std::condition_variable& relay_moved() noexcept;
[[nodiscard]] std::condition_variable& line_landed() noexcept;

// Why flights were settled (LATE_STATS' places from 2 on).
inline constexpr usize WHY_SYNC = 2;
inline constexpr usize WHY_VALUE = 4;
inline constexpr usize WHY_STALE = 5;
inline constexpr usize WHY_READ = 6;
inline constexpr usize WHY_RUN = 7;
inline constexpr usize WHY_MOST = 8;
inline constexpr usize WHY_FENCE = 10;
inline constexpr u64 SWEEP_SETTLE_MS = 5000;

// IN_AIR: the line's written and by_copy as the last change left them, for reads without the line's lock.
void in_air_changed(std::span<const shadow::Range> written, std::span<const std::tuple<usize, usize, usize>> by_copy);
// Whether a flight in the air may write some of [from, to).
[[nodiscard]] bool flights_write(usize from, usize to);
// Whether every write in the air over [from, to) is `copy`'s own (none: true).
[[nodiscard]] bool flights_write_only(const shadow::Shadow* copy, usize from, usize to);

// The flights in `line`, oldest first.
[[nodiscard]] std::vector<const Flight*> flights_of(const Line& line);
// Says `flights` (oldest first): their numbers, then each one's lists in the order they run with their pipelines.
// `what` heads every line; `error`: as errors, else warnings. `noted` is the diagnostics build's (unused).
void say_flights(std::span<const Flight* const> flights, std::string_view what, usize noted, bool error);

// Fills draw's host_late/host_flights_write(_only), fence's, list's and queue's host_late and ReportHooks'
// line_flights.
void fill_flight_hooks() noexcept;

}  // namespace larp::gpu::host
