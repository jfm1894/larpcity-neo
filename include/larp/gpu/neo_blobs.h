// LarpCity Neo: the pipeline blobs' writer keeps up with the pipelines made,
// and what it still has queued when the run ends is written before the
// process goes (port of larp-gpu neo/blobs.rs of the patched release,
// common/0005; LARP_NEO_BLOB_WRITER, on unless 0).
//
// The release writes each compiled pipeline's blob on one thread below
// normal priority (gpu/pipeline_blobs_win.cpp), and at the end waits 2 s for
// its queue. While the pipeline workers make the first start's pipelines,
// that thread hardly runs: in one measured run it wrote about 100 blobs a
// minute during the warm-up, with 44,861 queued at the peak. A run closed
// before the queue is empty loses the rest, while the list of the title's
// creations is saved whole, so the next start makes them all again.
//
// With this switch the writer runs at normal priority while its queue is
// long (kRaiseAt or more, until it is down to kLowerAt), and the end waits
// for the queue up to LARP_NEO_BLOB_FLUSH_S seconds (default
// kFlushDefaultS), with the writer at normal priority. What is written is the
// same; only when. The writer's priority goes through BlobsCalls (install()
// fills it).
#pragma once

#include <chrono>
#include <optional>
#include <string_view>

#include "larp/core/base.h"

namespace larp::gpu::neo::blobs {

// The queue at which the writer is raised to normal priority, and the one at
// which it goes back below normal.
inline constexpr u64 kRaiseAt = 1024;
inline constexpr u64 kLowerAt = 64;
// The most seconds the end waits for the writer, by default, and the bounds
// of LARP_NEO_BLOB_FLUSH_S. The release's own wait is 2 s.
inline constexpr u64 kFlushDefaultS = 90;
inline constexpr u64 kFlushLeastS = 2;
inline constexpr u64 kFlushMostS = 600;

// Whether the switch is on (unless LARP_NEO_BLOB_WRITER=0).
[[nodiscard]] bool on();

// Whether the writer runs at normal priority, with `queued` entries given to
// it and not written, `raised` now, the run `ending`.
[[nodiscard]] constexpr bool wants_normal(u64 queued, bool raised, bool ending) noexcept {
  return ending || queued >= kRaiseAt || (raised && queued > kLowerAt);
}

// The writer, before each job: its priority for a queue of `queued`.
void writer_pace(u64 queued);

// LARP_NEO_BLOB_FLUSH_S: seconds, within the bounds; the default unset or
// for anything but a number.
[[nodiscard]] u64 flush_s(std::optional<std::string_view> value) noexcept;

// At the end (pipeline blobs' end), with `queued` entries not written: how
// long the end waits for them, in seconds. 2, as the release, with the switch
// off.
[[nodiscard]] u64 end_wait(u64 queued);

// After the end's wait: says what was left, if anything was queued.
void ended(u64 left, std::chrono::nanoseconds waited);

struct BlobsCalls {
  // SetThreadPriority(GetCurrentThread(), normal ? NORMAL : BELOW_NORMAL)
  // (null: nothing).
  void (*set_priority)(bool normal) = nullptr;
};
void set_blobs_calls(const BlobsCalls& calls) noexcept;
[[nodiscard]] const BlobsCalls& blobs_calls() noexcept;
// Fills BlobsCalls with the real call (neo_blobs_win.cpp).
void install();

namespace detail {
// Forgets the switch, the end and this thread's priority (tests, refdiff).
void reset() noexcept;
}  // namespace detail

}  // namespace larp::gpu::neo::blobs
