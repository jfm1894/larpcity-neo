// host.rs's clock and RAM statics (gpu-switch, gap G1 of the switch-on
// survey; host.rs 1089-1121, 1132-1157, 1186-1213 of the release): now_ms
// (milliseconds since the first call), the coarse clock tick moves, moment
// (frames begun above bit 32, tenths of a second below), note_used,
// long_ago, available_physical_ram, the RAM floor read once
// (LARP_HOST_RAM_FLOOR_MB) and host_ram_ok. The arithmetic is host_pure.h's
// (gpu-host-2); fresh_id is host_list.h's (gpu-host-8b).
//
// Every outside ask (the clock, the frame count, the RAM, the variable) is a
// `ClockCalls` entry, so the refdiff and the tests run the same code with
// stand-ins. fill_clock_hooks() puts these into shadow's LookupHooks and
// CopyHooks (host-21 calls it; FrameHooks::host_tick is set whole by
// host-21 with `tick`).
#pragma once

#include <atomic>
#include <optional>
#include <string>

#include "larp/core/base.h"

namespace larp::gpu::host {

struct ClockCalls {
  // A monotonic clock in nanoseconds (Rust's Instant::now). Null: the real one.
  u64 (*instant_ns)() = nullptr;
  // Frames begun so far (crate::frame::current). Null: frame::current.
  u64 (*frame)() = nullptr;
  // GlobalMemoryStatusEx's ullAvailPhys into `avail`; false if the call failed. Null: the real one.
  bool (*memory_status)(u64* avail) = nullptr;
  // An environment variable, none where it is unset (or not Unicode). Null: the real one.
  std::optional<std::string> (*env)(const char* name) = nullptr;
};
// Sets the table (whole: read clock_calls(), change entries, set it back).
void set_clock_calls(const ClockCalls& calls) noexcept;
[[nodiscard]] const ClockCalls& clock_calls() noexcept;

// Milliseconds since the first call.
[[nodiscard]] u64 now_ms();
// Moves the coarse clock to now_ms (never back, whichever thread moves it
// last): at every submission, every frame begun and every 100 ms by the
// stall watch. A host object is noted as used at every bind that names it.
void tick();
// This moment, for telling later how long ago it was (long_ago): the frames
// begun so far (high half) and tenths of a second since the start by the
// coarse clock (the clock itself until that is first moved).
[[nodiscard]] u64 moment();
// Notes in `used` that it was used at this moment: stored only where that
// changes, so threads binding the same object within a tenth of a second
// leave its line shared.
void note_used(std::atomic<u64>& used);
// Whether `moment` lies at least `ms` milliseconds and `frames` frames back.
[[nodiscard]] bool long_ago(u64 moment, u64 ms, u64 frames);
// Available physical RAM on the host in bytes (GlobalMemoryStatusEx).
[[nodiscard]] std::optional<u64> available_physical_ram();
// The least free physical RAM, in MiB, for making new host copies
// (LARP_HOST_RAM_FLOOR_MB, default 768, 0 turns the gate off): read once.
[[nodiscard]] u64 host_ram_floor_mb();
// Whether a new host copy may be made now (host_ram_ok_for at the run's
// floor and the RAM available now). Asked only where a copy is optional.
[[nodiscard]] bool host_ram_ok();

// shadow's LookupHooks host_ram_ok/note_used/long_ago/ram_idle_ms/now_ms and
// CopyHooks moment/note_used (read-modify-write: others' entries stay).
void fill_clock_hooks();

namespace detail {
// The coarse clock (0: not moved yet).
[[nodiscard]] u64 coarse_ms() noexcept;
// Tests: forgets the clock's start, the coarse clock and the floor read.
void reset_clock_for_tests() noexcept;
}  // namespace detail

}  // namespace larp::gpu::host
