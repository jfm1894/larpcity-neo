// Frame pacing (port of larp-gpu frame.rs): the title sets a frame interval
// and waits for each frame to begin. Ours is a clock started by the first
// interval set, ticking once per interval; the token is the frame number.
// Each event kind (origin, vblank, flip) happens once per tick, so two waits
// for the same kind never end on the same tick: the title polls the origin
// with "token on time-out" (starting its next frame at once) and is paced by
// a blocking wait for the flip before each present.
//
// shortcut: event offsets are ignored (every event is at the tick); tie the
// clock to presentation if a title paces by them.
//
// The device methods are plain Win64 functions for the device's method
// table. What a new frame tells the rest of the layer (host tick, stall
// watch, Reflex, frame-wait statistics) goes through FrameHooks until those
// parts are ported.
#pragma once

#include <chrono>

#include "larp/core/base.h"

namespace larp::gpu::frame {

using Hresult = i32;
inline constexpr Hresult kOk = 0;
// What a wait returns when its time is up first (S_FALSE).
inline constexpr Hresult kTimeout = 1;
// The frame-origin event: the one that starts frames and makes tokens.
inline constexpr u32 kOrigin = 0;
// Make the frame's token even if the wait times out (the title starts the
// frame early).
inline constexpr u32 kTokenOnTimeout = 2;
inline constexpr std::chrono::microseconds kSixtieth{16'667};

struct FrameHooks {
  void (*host_tick)() = nullptr;            // larp_gpu::host::tick
  void (*stall_start)() = nullptr;          // larp_gpu::stall::start
  void (*reflex_submit_begin)() = nullptr;  // larp_gpu::reflex::submit_begin
  void (*slept)(u64 us) = nullptr;          // larp_gpu::framewaits::slept
};
void set_frame_hooks(const FrameHooks& hooks) noexcept;
// The table as set last (so one entry can be set and the others kept).
[[nodiscard]] FrameHooks frame_hooks() noexcept;

// Device methods (slots 0x270-0x288). `self` and the lists are unused.
// A frame every `length` microseconds (0: a sixtieth). The period is how many
// intervals a frame may take to reach the display, not part of the rate.
Hresult set_interval(const void* self, const void* output, u32 length, u32 period, u32 flags);
// Events are scheduled at every tick.
Hresult schedule(const void* self, u32 kind, u32 offset, const u8* list, u32 flags);
// Blocks until the next tick (or the time-out); an origin wait then hands out
// the new frame's token. Other events keep the token the title passes. Ticks
// are absolute (start plus whole intervals), so lateness never accumulates.
Hresult wait(const void* self, u32 kind, u32 timeout_ms, const u8* list, u32 flags, u64* token);
// No statistics are kept, so none are returned.
Hresult statistics(const void* self, u64 token, u32 kinds, u32* count, u8* out);

// Frames begun so far (frame waits that ended).
[[nodiscard]] u64 current() noexcept;

namespace detail {
// The next tick after `elapsed` since the clock's start and after `last` (the
// last tick a wait for the kind ended on), and how long from `elapsed` until
// it. `first` is the tick number at the start.
struct Next {
  u64 tick;
  std::chrono::nanoseconds wait;
};
[[nodiscard]] Next next_tick(u64 first, std::chrono::nanoseconds interval, std::chrono::nanoseconds elapsed,
                             u64 last) noexcept;
// Tests: forget the clock, the frame count and the last ticks.
void reset() noexcept;
}  // namespace detail

}  // namespace larp::gpu::frame
