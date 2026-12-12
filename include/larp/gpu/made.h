// Host objects made, counted by who asked: one line beside the frame line, in every build (port of larp-gpu
// made.rs at 06c7b857; the release patches leave the file as it was). On Microsoft's runtime a committed buffer, a
// heap, a command allocator or a command list made on its own is an allocation of the graphics kernel's, with
// paging work on the card; what a frame makes is said by its maker, to be kept and used again instead.
//
// The Rust's caller (#[track_caller]) is the caller's std::source_location here: the tables that ask with one pass
// it on; host_lists' ListsCalls and rt_ready's ReadyCalls ask without one, and are counted at the table's name
// (line 0). Sites with as many made keep the order of their key (what, file, line, column): the Rust's is its
// hash map's. heaps::counts and the log are `MadeCalls` entries (real_made_calls() in made_win.cpp).
//
// fill_made_hooks() sets made_at of AllocatorsHooks, HeapsHooks, TexheapHooks, BufferCalls, ScratchCalls, ListsCalls
// and ReadyCalls (each table read first, its other entries kept). host_meter's Side::MadeLog is to call log (G10).
// Nothing calls fill_made_hooks until host-21's install.
#pragma once

#include <array>
#include <source_location>
#include <string>
#include <string_view>

#include "larp/core/base.h"

namespace larp::gpu::made {

struct MadeCalls {
  // heaps::counts: placed, given back, lost, heaps, released.
  std::array<u64, 5> (*heaps_counts)() = nullptr;
  // tracing::debug!.
  void (*debug)(const std::string& text) = nullptr;
};
void set_made_calls(const MadeCalls& calls) noexcept;
[[nodiscard]] const MadeCalls& made_calls() noexcept;
[[nodiscard]] MadeCalls real_made_calls() noexcept;

// One host object of kind `what`, `bytes` long, was made for the caller at `file`:`line`:`column`.
void at(std::string_view what, u64 bytes, std::string_view file, u32 line, u32 column);
inline void at(std::string_view what, u64 bytes, const std::source_location& caller = std::source_location::current()) {
  at(what, bytes, caller.file_name(), caller.line(), caller.column());
}

// Says what was made since the last line, per frame, most made first (the 16 most).
void log(f64 frames);

void fill_made_hooks() noexcept;

namespace detail {
// Every site forgotten (tests).
void reset();
}  // namespace detail

}  // namespace larp::gpu::made
