// Port of larp-gpu tablefill.rs (rel-src 06c7b857): descriptor tables as the title describes them, what a table bound
// by address holds, told where the title makes it.
//
// A flush that needs a table fills it whole in one call and binds it in the same call on the same thread; the front
// end's detour of the fill leaves a note for its thread (filled), which the bind of that very address takes (noted).
// The persistent tables of the title's global blocks are bound by address with no fill: table objects made once at
// the title's init, in one array of the title's, read here once the title has made them (persistent_tables tells
// where; unfilled finds one by address). Their entries are written only through the device's CopyDescriptorsSimple,
// which tells each write here (written): a table's count of writes (writes) is what a list built from it stands
// under. entries reads a description's layout (title data) into a table's entries.
//
// The counts (N, the release build's order: diagnostics-only counters are left out) are kept per thread and go to the
// total 256 additions at a time, only where a report is printed (cardzones' times); Dropped and OddLayouts always,
// at once. report is the line behind the card's time report (LARP_CARD_TIMES).
//
// Title memory (layouts, the array of objects, the objects, the byte that says they are made) is read in place.
// The outside calls (cardzones::times, the log) are TablefillCalls entries.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/draw.h"

namespace larp::gpu::tablefill {

// What describes a table bound by address (draw.h's): nothing, a fill's with its layout, persistent table i.
using Described = draw::Described;

// An entry's class in a layout, at kClassShift above its index in the table.
inline constexpr u32 kSrv = 0;
inline constexpr u32 kUav = 1;
inline constexpr u32 kCbv = 2;
inline constexpr u32 kClassShift = 16;
inline constexpr u32 kIndex = 0xFFFF;

// What is counted of tables' lists, since the start (the release build's tablefill::N).
enum class N : u32 {
  Fills = 0,
  BuiltTransient,
  BuiltPersistent,
  Entries,
  Bytes,
  ByteViews,
  ByteViewsEvery,
  Found,
  Skipped,
  Worked,
  WorkedEntries,
  Retaken,
  Emptied,
  Opened,
  Copied,
  Carries,
  Carried,
  CarriesInPlace,
  RootTables,
  RootTablesSame,
  RootViews,
  RootViewsSame,
  RootConstants,
  RootConstantsSame,
  Dropped,
  OddLayouts,
};
inline constexpr usize kCounts = static_cast<usize>(N::OddLayouts) + 1;
// A thread's counts go to the total after this many additions.
inline constexpr u32 kTogether = 256;

struct TablefillCalls {
  // cardzones::times(). Unset: cardzones::times().
  bool (*times)() = nullptr;
  // The module's lines: level 0 debug, 1 info, 2 warn. Unset: core log.
  void (*log)(int level, const std::string& text) = nullptr;
};
[[nodiscard]] const TablefillCalls& tablefill_calls() noexcept;
void set_tablefill_calls(const TablefillCalls& calls) noexcept;

// The title has filled the table at `table` whole, as `layout` lays it out (the front end's detour, after the fill,
// on the thread that filled). A layout with bytes +10 or +12 set is counted (OddLayouts), the first said.
void filled(u64 table, u64 layout);
// The layout of the calling thread's last fill, if it filled the table at `table`, which the thread binds now: the
// note is taken.
[[nodiscard]] std::optional<u64> noted(u64 table);
// What describes `table`, bound with no fill of the calling thread's before it: the persistent table at that
// address, else nothing.
[[nodiscard]] Described unfilled(u64 table);
// The size in slots of the table `described` describes, with its entries put into `out` (each its index in the
// table, its class at kClassShift), read from its layout now. None for no description or no layout. An entry at or
// past the table's size is left out (said once).
[[nodiscard]] std::optional<u32> entries(const Described& described, std::vector<u32>& out);
// Where the title keeps its persistent tables: `count` pointers from `array` to table objects, each with its layout
// pointer at `layout_at` (the low two bits the table's root index) and its table's address at `table_at`; the array
// is read once the byte at `made` is set.
void persistent_tables(usize array, usize count, usize made, usize layout_at, usize table_at);
// The count of writes into persistent table `i` so far.
[[nodiscard]] u64 writes(u32 i);
// The device wrote the view descriptors [dst, dst + len) (bytes): each persistent table it meets has its count of
// writes moved.
void written(u64 dst, u64 len);
// Counts `by` of `n`.
void add(N n, u64 by);
// Behind the report of the card's time (LARP_CARD_TIMES): the counts since the last report, per frame of `frames`.
void report(f64 frames);

// Sets tablefill.rs's entries of the tables that ask it (tablefill_install.cpp, Windows): draw's tablefill_add /
// tablefill_noted / tablefill_unfilled, the lists' tablefill_writes / tablefill_entries, descriptor's
// tablefill_written and cardzones' tablefill_report; each table read first, its other entries kept. Not called at
// run time yet (the front end's fills and persistent_tables go to the Rust until the switch-on).
void install();

namespace detail {
// Tests: the persistent tables and where they are forgotten (read again at the next ask).
void forget_persistent();
// The totals (this thread's counts not yet in them left out).
[[nodiscard]] std::array<u64, kCounts> totals();
// The persistent tables as read (none: not yet): each table's start, end and index by start; the layouts and the
// counts of writes by index; the first start and the last end.
struct Seen {
  std::vector<std::array<u64, 3>> tables;
  std::vector<u64> layouts;
  std::vector<u64> writes;
  u64 low = 0;
  u64 high = 0;
};
[[nodiscard]] std::optional<Seen> seen();
// The calling thread's note: table and layout (0: none).
[[nodiscard]] std::pair<u64, u64> note();
}  // namespace detail

}  // namespace larp::gpu::tablefill
