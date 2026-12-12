// host.rs's landing of what flights did (gpu-host-14a; host.rs 7094-7097 LAND_STATS, 7290-7331 relay_hand_back,
// 7333-7608 late_line, 7610-7735 push_declared_range, declared_writes, read_backs, hand_back): the frame-rate line's
// texts of the line of flights and the relay, the ranges a submission's shaders may write per host copy, the
// read-backs of a list that has run, and what shaders wrote going back into title memory.
//
// Not here: late_line's diagnostics-build texts (READ_SETTLES, FILL_LATE, CONSTANTS_IN_PLACE, CARD_CONSTANTS,
// WIDE_REFRESH, watch's lock waits, shadow's wide/gaps/snap stats, the stall notes, safecopy's NOT_IN_PLACE,
// CARD_ORDER, RECHECK, READ_FIRST), read_backs' heap constants' compare and the copystat counts (diagnostics only);
// the profiler zones. The threads that land flights are host_land.h's (gpu-host-14b).
//
// Differences from the Rust: every call outside this file (the log's debug line, queue::release_waited,
// shadow::merged_stats, Shadow::carded/relay_compared/relay_merge/copy_back_with/copy_back_done, shadow::find_all,
// copyback::ran, copyback::readbacks::land, a read-back buffer's Map/Unmap) is a `LateCalls` entry; the keys of
// declared_writes are the copies' pointers as in the Rust; a list's Deferred is read with its deferred_mu held and
// its card_declared with card_declared_mu, as the Rust's guards.
#pragma once

#include <array>
#include <atomic>
#include <span>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/copyback.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/shadow_copy.h"

struct ID3D12Resource;

namespace larp::gpu::host {

// What the landing calls outside host_late.cpp. Unset: the real ones.
struct LateCalls {
  // tracing::debug!, module larp_gpu::host.
  void (*debug)(std::string_view text) = nullptr;
  // queue::release_waited and shadow::merged_stats (each zeroes what it gives).
  std::array<u64, 5> (*release_waited)() = nullptr;
  std::array<u64, 3> (*merged_stats)() = nullptr;
  // The host copy's: carded, relay_compared, relay_merge, copy_back_with, copy_back_done.
  bool (*carded)(const shadow::Shadow& copy) = nullptr;
  void (*relay_compared)(shadow::Shadow& copy, usize address, usize len) = nullptr;
  usize (*relay_merge)(shadow::Shadow& copy, usize at, usize n, std::vector<u8>& now, std::vector<u8>& title) = nullptr;
  usize (*copy_back_with)(shadow::Shadow& copy, usize address, usize len, std::vector<shadow::Range> found) = nullptr;
  void (*copy_back_done)(shadow::Shadow& copy, std::span<const shadow::Range> ranges) = nullptr;
  // shadow::find_all.
  std::vector<std::vector<shadow::Range>> (*find_all)(std::span<const shadow::Scan> work) = nullptr;
  // copyback::ran and copyback::readbacks::land.
  void (*copyback_ran)(std::vector<copyback::Back> backs) = nullptr;
  void (*readbacks_land)(std::vector<copyback::readbacks::Back> backs) = nullptr;
  // A read-back buffer's Map(0, None) (null: it failed or gave null) and Unmap(0, None).
  void* (*map)(ID3D12Resource* buffer) = nullptr;
  void (*unmap)(ID3D12Resource* buffer) = nullptr;
};
[[nodiscard]] const LateCalls& late_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_late_calls(const LateCalls& calls) noexcept;
[[nodiscard]] LateCalls real_late_calls() noexcept;

// LAND_STATS, since the last frame-rate line (with late): the most host lists waiting in Line::landed at once, and the
// longest time in microseconds from a flight's landing to the reset of its lists.
[[nodiscard]] std::array<std::atomic<u64>, 2>& land_stats() noexcept;

// With late: what shaders wrote to the declared ranges `back` of copies in the PC's memory goes into title memory
// (Shadow::relay_merge; the ranges are not done with here).
void relay_hand_back(std::span<const Declared> back);

// For the frame-rate line (with late): what the line of flights and the relay did per frame since the last one.
void late_line(f64 frames);

// Appends `range` to the slot for `key` in `out`, making the slot with `make` on first sight, an identical range
// once.
template <class T, class Make>
void push_declared_range(std::vector<std::pair<T, std::vector<shadow::Range>>>& out,
                         std::unordered_map<usize, usize>& by_key, usize key, Make&& make, shadow::Range range) {
  if (const auto it = by_key.find(key); it != by_key.end()) {
    auto& ranges = out[it->second].second;
    bool has = false;
    for (const shadow::Range& r : ranges) has = has || r == range;
    if (!has) ranges.push_back(range);
  } else {
    const usize idx = out.size();
    by_key.emplace(key, idx);
    out.emplace_back(make(), std::vector<shadow::Range>{range});
  }
}

// The ranges the shaders of `runs` may write, per host copy, as declared (their GpuWrite steps and card copies).
[[nodiscard]] std::vector<Declared> declared_writes(std::span<const list::HostList* const> runs);

// After `list` has run: the texels its read-backs copied into host buffers of ours go to the title's memory.
void read_backs(const list::HostList& list);

// After the card ran what declared `back`: what shaders wrote there goes into title memory, and the ranges are done
// with.
void hand_back(std::span<const Declared> back);

}  // namespace larp::gpu::host
