// slotfree.rs (gpu-mods-c-1): the title's view slots go back to its pool only when no list in flight can name them,
// and their host slots keep what they showed until then. The title's desc_view_pool_free is detoured: defer() (on
// the title's thread) clears the slot's record word and queues the slot; it is pushed back to the pool by the title's
// function as it was (send(), and at each later free) once kFrames frames of the submit thread have begun since and
// every submission started by then has finished, the texture registry's hold on its host slot ended and the host slot
// made null just before. More than kLimit waiting is taken as this module's fault: the oldest go back early, counted
// and said once. Every call outside the file goes through SlotfreeCalls, so the refdiff runs it on stand-ins. What
// slotfree.rs counts for diagnostics only (waits, nulled's counts and lines, frame_reset's line, the periodic line) is
// not here: nulled/frame_reset/line do nothing, as in a release build.
#pragma once

#include <array>
#include <atomic>
#include <deque>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::slotfree {

// Frames the submit thread must have begun since a free before its stamp is taken; slots waiting at most.
inline constexpr u64 kFrames = 3;
inline constexpr usize kLimit = 65'536;

// What slotfree calls outside the file. Unset entries are the real ones (slotfree_win.cpp).
struct SlotfreeCalls {
  // The record at `slot` cleared under descriptor::Writing (its first word, unaligned, to 0).
  void (*clear_record)(u64 slot) = nullptr;
  // frame::current, host::started, host::finished.
  u64 (*frame_current)() = nullptr;
  u64 (*host_started)() = nullptr;
  u64 (*host_finished)() = nullptr;
  // texevents::slot_returning, descriptor::view_slot_returning.
  void (*texevents_slot_returning)(u64 slot) = nullptr;
  void (*view_slot_returning)(u64 slot) = nullptr;
  // A warning line of the module's (larp_gpu::slotfree).
  void (*warn)(std::string_view text) = nullptr;
};
[[nodiscard]] const SlotfreeCalls& slotfree_calls() noexcept;
// Sets the entries given (others real); the tables set stay for the process.
void set_slotfree_calls(const SlotfreeCalls& calls) noexcept;

// The detour is placed: `push` is desc_view_pool_free as it was (an address; 0 until placed).
void placed(usize push) noexcept;
// The title freed the view slot at `slot` (its record's address) and the layer has been told: the record reads as no
// view from here on, and the slot goes back to the pool when no list in flight can name it. The slots that can go
// back now do.
void defer(u64 slot);
// Pushes the slots whose wait is over, each after the layer's hold on its host slot is ended; from defer and once a
// submission (Host::submit).
void send();

// Diagnostics only in the Rust (nulled's counts and lines, frame_reset's and the periodic line): nothing here.
template <class What, class How>
[[nodiscard]] std::optional<std::string> nulled(u64 /*handle*/, bool /*buffer*/, What&& /*what*/, How&& /*how*/) {
  return std::nullopt;
}
inline void frame_reset() noexcept {}
inline void line(double /*frames*/) noexcept {}

namespace detail {

struct Waiting {
  u64 slot;
  u64 frame;  // the frame of the free
  u64 stamp;  // the last submission started when kFrames frames had begun since the free; 0 until then
};

// The waiting slots, oldest first; entries[0..stamped] all stamped, entries[stamped..] not.
struct Queue {
  std::deque<Waiting> entries;
  usize stamped = 0;

  void push(u64 slot, u64 frame) { entries.push_back(Waiting{slot, frame, 0}); }
  struct Ready {
    std::vector<u64> slots;
    u64 early = 0;
    u64 waited_frames = 0;
  };
  // Stamps the newly eligible entries from `stamped` on and takes every entry whose wait is over (or over kLimit).
  [[nodiscard]] Ready take_ready(u64 frame, u64 started, u64 finished);
};

// The module's counts (FRAME: deferred, pushed, early, waited frames, nulled while waiting x2), MOST, EARLY_SAID.
inline constexpr usize kDeferred = 0;
inline constexpr usize kPushed = 1;
inline constexpr usize kEarly = 2;
inline constexpr usize kWaitedFrames = 3;
inline constexpr usize kNulledWaiting = 4;
inline constexpr usize kCounts = 6;
struct State {
  std::array<u64, kCounts> frame{};
  u64 most = 0;
  u64 early_said = 0;
  usize waiting = 0;
  usize stamped = 0;
  bool has_waiting = false;
  u64 stamps = 0;  // the queue's stamps and frames folded (for the refdiff)
};
// A look at the module's state, for tests and the refdiff.
[[nodiscard]] State state();

}  // namespace detail
}  // namespace larp::gpu::slotfree
