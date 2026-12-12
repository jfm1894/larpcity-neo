#include "larp/gpu/frame.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <optional>
#include <thread>

#include "larp/core/log.h"
#include "larp/core/prof.h"

namespace larp::gpu::frame {
namespace {

using Clock = std::chrono::steady_clock;
using std::chrono::nanoseconds;

struct Pace {
  Clock::time_point start;
  nanoseconds interval;
  // The tick number at `start` (ticks go on across interval changes).
  u64 first;
};

std::mutex g_mu;
std::optional<Pace> g_clock;
std::atomic<u64> g_frame{0};
// Per event kind (origin, vblank, flip and later kinds): the last tick a wait
// for it ended on.
std::atomic<u64> g_last[3];

std::atomic<void (*)()> g_host_tick{nullptr}, g_stall_start{nullptr}, g_reflex{nullptr};
std::atomic<void (*)(u64)> g_slept{nullptr};

std::atomic<u64>& last(u32 kind) { return g_last[std::min<usize>(kind, 2)]; }

void call(const std::atomic<void (*)()>& f) {
  if (const auto p = f.load(std::memory_order_acquire)) p();
}

}  // namespace

void set_frame_hooks(const FrameHooks& h) noexcept {
  g_host_tick.store(h.host_tick, std::memory_order_release);
  g_stall_start.store(h.stall_start, std::memory_order_release);
  g_reflex.store(h.reflex_submit_begin, std::memory_order_release);
  g_slept.store(h.slept, std::memory_order_release);
}

FrameHooks frame_hooks() noexcept {
  FrameHooks h;
  h.host_tick = g_host_tick.load(std::memory_order_acquire);
  h.stall_start = g_stall_start.load(std::memory_order_acquire);
  h.reflex_submit_begin = g_reflex.load(std::memory_order_acquire);
  h.slept = g_slept.load(std::memory_order_acquire);
  return h;
}

namespace detail {

Next next_tick(u64 first, nanoseconds interval, nanoseconds elapsed, u64 last_tick) noexcept {
  const u64 e = static_cast<u64>(std::max<i64>(elapsed.count(), 0));
  const u64 i = static_cast<u64>(std::max<i64>(interval.count(), 1));
  const u64 tick = std::max(first + (e / i + 1), last_tick + 1);
  // u128 in the Rust; ticks times an interval stay far below 2^64 ns (584 years).
  const u64 at = (tick - first) * i;
  return {tick, nanoseconds(static_cast<i64>(at > e ? at - e : 0))};
}

void reset() noexcept {
  std::lock_guard lock(g_mu);
  g_clock.reset();
  g_frame.store(0);
  for (auto& l : g_last) l.store(0);
}

}  // namespace detail

Hresult set_interval(const void*, const void*, u32 length, u32, u32) {
  const nanoseconds interval = length == 0 ? nanoseconds(kSixtieth) : nanoseconds(std::chrono::microseconds(length));
  LARP_LOG(Info, "gpu", "frame interval: asked by the title", log_arg("interval_us", interval.count() / 1000));
  // A new interval starts from now, after the last tick handed out.
  u64 first = 0;
  for (const auto& l : g_last) first = std::max(first, l.load(std::memory_order_relaxed));
  std::lock_guard lock(g_mu);
  g_clock = Pace{Clock::now(), interval, first};
  return kOk;
}

Hresult schedule(const void*, u32, u32, const u8*, u32) { return kOk; }

u64 current() noexcept { return g_frame.load(std::memory_order_relaxed); }

Hresult wait(const void*, u32 kind, u32 timeout_ms, const u8*, u32 flags, u64* token) {
  LARP_ZONE("frame wait");
  const bool origin = kind == kOrigin;
  detail::Next next;
  {
    std::lock_guard lock(g_mu);
    if (!g_clock) g_clock = Pace{Clock::now(), nanoseconds(kSixtieth), 0};
    next = detail::next_tick(g_clock->first, g_clock->interval, Clock::now() - g_clock->start,
                             last(kind).load(std::memory_order_relaxed));
  }
  u64 tick = next.tick;
  nanoseconds wait = next.wait;
  const nanoseconds limit = std::chrono::milliseconds(timeout_ms);
  // A blocking wait for an event that has happened since the last wait for it
  // ended (a frame took longer than a tick) ends at once, on the tick that
  // passed: sleeping on to the next one cost 17 ms of every 730 ms frame.
  // Polls (a time-out shorter than a tick) answer as before.
  if (limit >= wait && tick > last(kind).load(std::memory_order_relaxed) + 1) {
    --tick;
    wait = nanoseconds::zero();
  }
  if (const auto slept = g_slept.load(std::memory_order_acquire))
    slept(static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(std::min(wait, limit)).count()));
  Hresult hr;
  if (wait > limit) {
    std::this_thread::sleep_for(limit);
    hr = kTimeout;
  } else {
    std::this_thread::sleep_for(wait);
    // fetch_max
    auto& l = last(kind);
    u64 seen = l.load(std::memory_order_relaxed);
    while (seen < tick && !l.compare_exchange_weak(seen, tick, std::memory_order_relaxed)) {
    }
    hr = kOk;
  }
  // A frame begun on a time-out takes no tick: its flip still does.
  if (origin && (hr == kOk || (flags & kTokenOnTimeout) != 0)) {
    // Tokens count frames (consecutive), not ticks.
    const u64 frame = g_frame.fetch_add(1, std::memory_order_relaxed) + 1;
    LARP_FRAME_MARK;
    call(g_host_tick);
    call(g_stall_start);
    call(g_reflex);
    if (token != nullptr) *token = frame;
  }
  return hr;
}

Hresult statistics(const void*, u64, u32, u32* count, u8*) {
  if (count != nullptr) *count = 0;
  return kOk;
}

}  // namespace larp::gpu::frame
