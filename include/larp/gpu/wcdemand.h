// The title's write-combined heap, committed as it is used (port of larp-gpu wcdemand.rs at 06c7b857; the release
// patches leave the file as it was). The title commits the whole heap at start and its allocator hands out ranges
// of it; here the heap is only reserved (on_demand, asked by XMemVirtualAlloc) and the allocator's two entries are
// detoured by the front end: an allocation's pages are committed when the allocator hands it out (allocated), and
// when it is freed the pages no live neighbour shares are given back (freeing), before the allocator hears of the
// free. An access of the heap outside a live allocation faults; the handler commits the page and has the
// instruction run again (counted in figures()).
//
// Everything this asks outside the file (VirtualAlloc/VirtualFree, the clock, frames presented, regions' test of the
// heap's reservation, the exception handler's installing, the log) is a `WcCalls` entry; real_wc_calls()
// (wcdemand_win.cpp) are the real ones. fill_wcdemand_hooks() sets hostmem's HostmemHooks::wcdemand_figures.
// host-21 points hle's GpuHooks wcdemand_on_demand/wcdemand_reserved and the front end's layer::wcdemand_arm/
// allocated/freeing at on_demand/reserved and arm/allocated/freeing; nothing calls them until then.
#pragma once

#include <array>
#include <optional>
#include <string>

#include "larp/core/base.h"

namespace larp::gpu::wcdemand {

// The host's page.
inline constexpr usize kPage = 4096;

enum class Level : u8 { Error, Warn };

struct WcCalls {
  // VirtualAlloc(at, len, MEM_COMMIT, protect) is not null.
  bool (*commit)(uptr at, usize len, u32 protect) = nullptr;
  // VirtualFree(at, len, MEM_DECOMMIT).
  void (*decommit)(uptr at, usize len) = nullptr;
  // A monotonic clock in nanoseconds (std::time::Instant).
  u64 (*now_ns)() = nullptr;
  // queue::presented.
  u64 (*presented)() = nullptr;
  // regions::is_wc_heap.
  bool (*is_wc_heap)(u32 kind, u64 flags, u32 protect) = nullptr;
  // Installs the vectored exception handler (first in line) that calls outside_access.
  void (*add_handler)() = nullptr;
  // The last system error's text (std::io::Error::last_os_error).
  std::string (*last_error)() = nullptr;
  void (*say)(Level level, const std::string& text) = nullptr;
};
void set_wc_calls(const WcCalls& calls) noexcept;
[[nodiscard]] const WcCalls& wc_calls() noexcept;
// The real ones (wcdemand_win.cpp).
[[nodiscard]] WcCalls real_wc_calls() noexcept;

// The detours on the allocator's entries are in place for the allocator object at `allocator`: from now on the
// heap's reservation is not committed. Call before the title runs.
void arm(uptr allocator);
// Whether a reservation with these arguments of XMemVirtualAlloc is the heap's and is to be made without its commit.
[[nodiscard]] bool on_demand(u32 kind, u64 flags, u32 protect);
// The heap was reserved at [base, base + len), its pages to be committed with the host protection `protect`.
void reserved(uptr base, usize len, u32 protect);
// The allocator object `allocator` handed out [at, at + len): its pages are committed.
void allocated(uptr allocator, uptr at, usize len);
// The allocator object `allocator` is about to free the allocation at `at`: the pages no live neighbour shares are
// given back.
void freeing(uptr allocator, uptr at);

// Bytes committed for live allocations now and at most, pages the handler committed, commits the host refused;
// then per frame since the last call: commits, milliseconds in them, decommits, milliseconds in them. None while
// the heap is the title's own commit.
struct Figures {
  std::array<u64, 4> counts{};
  std::array<f64, 4> a_frame{};
};
[[nodiscard]] std::optional<Figures> figures();

// The exception handler's work for an exception `code` with `params` parameters, access kind `what` (0 read,
// 1 write) at `at`, by the instruction at `address`: true (continue execution) where it committed the page.
[[nodiscard]] bool outside_access(i32 code, u32 params, usize what, uptr at, uptr address);

// Sets hostmem's HostmemHooks::wcdemand_figures (the table read first, its other entries kept).
void fill_wcdemand_hooks() noexcept;

namespace detail {
// Every static as at start (tests, refdiff; the handler's install stays done).
void reset();
// The live allocations (address, length) in order, and the four counts.
[[nodiscard]] std::string dump();
// The number of live allocations, and the address of the i-th in order (0: none).
[[nodiscard]] usize live_count();
[[nodiscard]] uptr live_at(usize i);
// The heap's reservation's base (0: not reserved).
[[nodiscard]] uptr base();
}  // namespace detail

}  // namespace larp::gpu::wcdemand
