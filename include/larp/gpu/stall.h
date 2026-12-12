// What our threads are waiting for when the title stops making frames (port of larp-gpu stall.rs at 06c7b857; the
// release patches leave the file as it was). Each thread that waits at one of our locks or conditions notes what it
// waits for in a slot of its own (doing: a word, an address or number, and since when), and puts back what it noted
// before when the wait ends. A thread of ours (start) looks at the frame count every 100 ms; when no frame has begun
// for LARP_STALL_S seconds (20 by default; 0 turns it off) it says, once per stall and once more at three times it,
// every slot that is not idle and the state of the locks it can look at without waiting; at the second it has
// every thread's stack printed (stacks_with's dump, once per run).
//
// Everything this asks outside the file (the clock, the thread's id and name, the frame count, host::tick and
// submitting_now, queue::held_report, the watch's locks, the data directory and the stall file, LARP_STALL_S, the
// log, the thread) is a `StallCalls` entry; real_stall_calls() (stall_win.cpp) are the real ones. The watch's
// locks_state is not ported on the C++ side (watch.h: its lock notes are not): unset, both locks read free with no
// text. The diagnostics counts (notes, the profiler's zones) are not ported.
//
// fill_stall_hooks() sets frame's FrameHooks::stall_start, host_memory's MemoryCalls and host_land's LandCalls
// stall_doing/stall_done, PipelineHooks::stall_doing, QueueHooks::stall_idle, ReportHooks::stall_idle and
// WideHooks::stall_doing (each table read first, its other entries kept); host-21 points the runtime's
// stacks_at_stall at stacks_with. Nothing calls it until then.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::stall {

// What a thread is doing, as noted in its slot.
enum class Doing : u32 {
  Nothing = 0,   // nothing noted (running, or never waited)
  Idle,          // a kept thread with nothing to do
  GuardsLock,    // waiting for the guards' lock (watch)
  JournalLock,   // waiting for the write-watch journal's lock
  ReadingWait,   // waiting to read title memory in place while the runtime changes its mapping (the address)
  ChangeWait,    // the runtime waiting to change the mapping until reads in place end (the address)
  Handler,       // our handler of a write to a guarded block (the address)
  CardWait,      // waiting for the card (a fence)
  LineWait,      // waiting for the line of submissions sent ahead to move
  WideWait,      // waiting for the other threads' jobs of a wide refresh
  PipelineWait,  // waiting for a pipeline another thread makes
  PipelineMake,  // making a pipeline on this thread
};
// The name the Rust's Debug gives it.
[[nodiscard]] std::string_view name(Doing what) noexcept;

// Threads with a slot at most; later ones note nothing.
inline constexpr usize kSlots = 256;

struct Locks {
  bool guards_held = false;
  bool journal_held = false;
  std::string text;
};

struct StallCalls {
  // Milliseconds since the process's clock began.
  u64 (*now_ms)() = nullptr;
  // GetCurrentThreadId.
  u32 (*thread_id)() = nullptr;
  // The name a thread was given (SetThreadDescription), empty if none or not readable.
  std::string (*name_of)(u32 thread) = nullptr;
  // frame::current.
  u64 (*frame_current)() = nullptr;
  // host::tick.
  void (*host_tick)() = nullptr;
  // host::submitting_now.
  std::string (*submitting_now)() = nullptr;
  // queue::held_report.
  std::vector<std::string> (*held_report)() = nullptr;
  // watch::locks_state (unset: both free, no text).
  Locks (*locks_state)() = nullptr;
  // LARP_DATA_DIR (none: unset).
  std::optional<std::string> (*data_dir)() = nullptr;
  // Appends `lines` (each ended with a newline) to `<dir>\stalls.log`, created if missing; false if it could not be
  // opened.
  bool (*append_file)(const std::string& dir, const std::vector<std::string>& lines) = nullptr;
  // LARP_STALL_S (none: unset).
  std::optional<std::string> (*stall_s)() = nullptr;
  // tracing::warn!.
  void (*warn)(const std::string& text) = nullptr;
  // Runs `body` on a thread named "larp-stall" (nothing if it cannot be made).
  void (*spawn)(void (*body)()) = nullptr;
  // Sleeps `ms` milliseconds.
  void (*sleep_ms)(u32 ms) = nullptr;
};
void set_stall_calls(const StallCalls& calls) noexcept;
[[nodiscard]] const StallCalls& stall_calls() noexcept;
// The real ones (stall_win.cpp).
[[nodiscard]] StallCalls real_stall_calls() noexcept;

// What doing returns: puts the slot back as it was when it ends.
class Noted {
 public:
  Noted() = default;
  ~Noted();
  Noted(Noted&& o) noexcept;
  Noted& operator=(Noted&& o) noexcept;
  Noted(const Noted&) = delete;
  Noted& operator=(const Noted&) = delete;
  // Ends with the slot left as noted (the Rust's mem::forget).
  void forget() noexcept { armed_ = false; }

 private:
  friend Noted doing(Doing what, u64 arg);
  bool armed_ = false;
  u32 what_ = 0;
  u64 arg_ = 0;
  u64 since_ = 0;
};

// Notes in this thread's slot that it is doing `what` (at `arg`) until what this returns ends.
[[nodiscard]] Noted doing(Doing what, u64 arg);
// The same for the tables that ask it with a begin and an end: `doing_begin` keeps the Noted on a stack of the
// thread's, `doing_end` ends the last one kept (none: nothing).
void doing_begin(Doing what, u64 arg);
void doing_end();

// This thread took lock `which` of the watch (0 the guards', 1 the journal's).
void took(usize which);

// LARP_STALL_S's value in seconds, 20 when unset or not a number (trimmed).
[[nodiscard]] u64 parse_stall_s(std::optional<std::string_view> value);

// Starts the thread that watches for stalls, once (not when LARP_STALL_S is 0).
void start();
// What the watching thread does every 100 ms, on its state: says the stall at LARP_STALL_S seconds without a new
// frame and once more at three times it (then the stacks).
struct Watch {
  u64 frame = 0;
  u64 since_ms = 0;
  int said = 0;
};
void watch_step(Watch& w);

// Keeps `dump` (every thread's stack) for the stall's second report (the first kept stays).
void stacks_with(void (*dump)());
// Every thread's stack, once per run, under `why`.
void stacks(std::string_view why);

// Says what every thread with a slot is waiting for, and the locks' state, under `why`.
void say(std::string_view why);

// Sets the entries of the tables that ask stall.rs (each table read first, its other entries kept).
void fill_stall_hooks() noexcept;

namespace detail {
// The coarse clock as the watching thread last set it (0: the clock itself).
void set_coarse(u64 at) noexcept;
// Slots taken (at most kSlots), and the last `n` slots, newest first: "thread:what:arg(hex):since" each; then the
// takers.
[[nodiscard]] std::string dump(usize n);
}  // namespace detail

}  // namespace larp::gpu::stall
