// Port of larp-gpu watch.rs (rel-src 06c7b857), the release's code (the
// diagnostics: `observe`/`unobserve`, `calls`, the slow askings, the copy
// counts and the writer log, are not ported; neither are stall.rs's notes
// around the locks, stall.rs being unported).
//
// Which title memory the title wrote since a host copy took it: a journal of
// each 64 KiB page's last write, numbered by the asking, filled from the
// kernel's write watch (GetWriteWatch with reset), asked ahead for a
// submission's refreshes or once for the whole submission. Physical-page
// views cannot be write-watched: there a copy leaves each block it took
// read-only (the guards), with the other addresses of its bytes, and the
// vectored handler takes the first write (watch-4 registers it). Our own
// writes open the guards first; reads in place and changes of mapping keep
// apart where their bytes meet (the spans).
//
// Every outside call (the kernel's memory calls, the handler's registration,
// finals, texevents, bufobj, heapfeed, titleviews, on_wine, the clock and the
// environment) goes through `WatchCalls`; `install()` (watch_win.cpp) sets the
// real ones.
#pragma once

#include <atomic>
#include <functional>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::watch {

// The unit tracked and copied (64 KiB), the kernel's page, the guarded block.
inline constexpr usize kPage = usize{64} << 10;
inline constexpr usize kKernelPage = 4096;
inline constexpr usize kBlock = kPage;
// Ranges of one submission closer than this (pages) are asked together; the
// most one asking covers.
inline constexpr usize kAheadGap = (usize{8} << 20) / kPage;
inline constexpr usize kAheadMax = (usize{1} << 30) / kPage;
// A page shown at more addresses than this is guarded at one address alone.
inline constexpr usize kManyViews = 64;

using Run = std::pair<usize, usize>;
// `writes`' answer: the asking's number, then (page, asking) in page order.
using Written = std::pair<u64, std::vector<std::pair<usize, u64>>>;

// MEMORY_BASIC_INFORMATION's fields watch.rs reads.
struct Region {
  usize base = 0;
  usize size = 0;
  u32 state = 0;
  u32 protect = 0;
  u32 type = 0;
};
inline constexpr u32 kMemCommit = 0x1000, kMemReserve = 0x2000, kMemFree = 0x10000, kMemMapped = 0x40000;
inline constexpr u32 kPageNoAccess = 0x01, kPageReadOnly = 0x02, kPageReadWrite = 0x04, kPageExecuteRead = 0x20,
                     kPageExecuteReadWrite = 0x40;
inline constexpr u32 kAccessViolation = 0xC0000005u;
inline constexpr i32 kContinueExecution = -1, kContinueSearch = 0;

struct WatchCalls {
  // GetWriteWatch(WRITE_WATCH_FLAG_RESET, ...): 0 if it answered.
  u32 (*get_write_watch)(u32 flags, usize base, usize size, usize* found, usize* count, u32* granularity) = nullptr;
  // VirtualQuery: the bytes written (0: failed).
  usize (*virtual_query)(usize at, Region* info) = nullptr;
  // VirtualProtect: true if set.
  bool (*virtual_protect)(usize at, usize size, u32 protection, u32* old) = nullptr;
  // AddVectoredExceptionHandler(1, ...) of the guards' handler (which 0) or the gap's (1).
  void (*add_handler)(u32 which) = nullptr;
  // finals::written / remapped, texevents::ours, bufobj::layer_writes, heapfeed::layer_wrote.
  void (*finals_written)(usize at, usize len, bool copy_back) = nullptr;
  void (*finals_remapped)(usize at, usize len) = nullptr;
  void (*texevents_ours)(usize at, usize len) = nullptr;
  void (*bufobj_layer_writes)(usize at, usize len) = nullptr;
  void (*heapfeed_layer_wrote)(usize at, usize len) = nullptr;
  // titleviews: the other addresses of a block's bytes; of a range's (each
  // given to `f`, pages shown at `fewer_than` or more addresses left out); views_gone.
  std::vector<usize> (*aliases_of_block)(usize block_address) = nullptr;
  void (*aliases_of_range)(usize at, usize len, usize fewer_than, void (*f)(void*, usize), void* ctx) = nullptr;
  void (*views_gone)(usize at, usize len) = nullptr;
  // host::on_wine; LARP_GUARD_HOT (nullopt: unset); a steady clock (ns); an info line.
  bool (*on_wine)() = nullptr;
  std::optional<std::string> (*env_guard_hot)() = nullptr;
  u64 (*now_ns)() = nullptr;
  void (*info)(const std::string& line) = nullptr;
};
[[nodiscard]] const WatchCalls& watch_calls() noexcept;
void set_watch_calls(const WatchCalls& calls) noexcept;
// (watch_win.cpp, watch-4) Sets WatchCalls' real entries, and fills watch.rs's
// entries in the tables that ask it.
void install();

// The journal.
[[nodiscard]] bool kept() noexcept;
void ask_ahead(std::span<const Run> ranges);
void ask_ahead_done();
void ask_once(std::span<const Run> ranges);
void ask_once_end();
void wrote(usize at, usize len);
[[nodiscard]] std::optional<Written> asked(usize start, usize end);
[[nodiscard]] std::optional<Written> writes(usize start, usize end);

// The guards.
void views_mapped(usize at, usize len);
[[nodiscard]] u8 read_only_why(usize at, usize len);
// `ranges`: (address, length).
void opening(std::span<const Run> ranges);

// Our writes into title memory. `writing` opens; `written` (the drop of
// watch.rs's Writing) tells the consumers.
void writing(usize at, usize len);
void written(usize at, usize len);
// Opens, runs `write` with the guards' lock held, then tells heapfeed.
void our_write(usize at, usize len, const std::function<void()>& write);
void kernel_write_begins(usize at, usize len);
void kernel_wrote(usize at, usize len);

// Reads in place and changes of mapping. Each gives a span number its end takes.
[[nodiscard]] u64 title_memory_reading(usize at, usize len);
[[nodiscard]] std::optional<u64> title_memory_reading_now(usize at, usize len);
void title_memory_read_done(u64 span);
[[nodiscard]] u64 title_memory_remapping(usize at, usize len);
void title_memory_remapping_done(u64 span);
// The hooks' forms, ended by the range (the first read, or change under way, of that range).
void reading_by_range(usize at, usize len);
[[nodiscard]] bool reading_now_by_range(usize at, usize len);
void read_done_by_range(usize at, usize len);
void remapping_by_range(usize at, usize len);
void remapping_done_by_range(usize at, usize len);
void title_memory_remapped(usize at, usize len);
void title_memory_view_again(usize at, usize len);
enum class ViewShort : u8 { Section, Place, Placeholders, Joined };
void title_memory_view_short(ViewShort why, usize n);
void title_memory_view_call(bool map, usize pages, usize alive);
void title_memory_view_cut(usize again);

// The counters (watch.rs's ALIASES, REMAPS, VIEW_CALLS, VIEWS_ALIVE).
extern std::atomic<u64> g_aliases[3];
extern std::atomic<u64> g_remaps[3];
extern std::atomic<u64> g_view_calls[12];
extern std::atomic<u64> g_views_alive;

// The handlers' bodies (the exception's code, its parameter count, the
// first two parameters): kContinueExecution or kContinueSearch.
[[nodiscard]] i32 on_write(u32 code, u32 parameters, usize what, usize at);
[[nodiscard]] i32 on_gap(u32 code, u32 parameters, usize what, usize at);

// The pure range algebra (exposed for the tests).
void normalize_ahead(std::vector<Run>& ahead);
void insert_ahead_run(std::vector<Run>& ahead, usize first, usize last);
[[nodiscard]] bool ahead_covers(std::span<const Run> ahead, usize first, usize last);
[[nodiscard]] std::vector<Run> ask_once_uncovered(std::vector<Run>& ahead, std::span<const Run> ranges,
                                                  const std::function<bool(usize)>& is_known_view,
                                                  const std::function<bool(usize, usize)>& ask);
[[nodiscard]] usize first_missing(const std::set<usize>& set, usize first, usize last);
[[nodiscard]] std::vector<Run> missing_runs(const std::set<usize>& set, usize first, usize last);

namespace detail {
// Everything back to the start (the journal, the guards, the spans, the
// counters, the hot setting, the handlers' registration); the tests' and the
// refdiff's.
void reset_for_tests();
// Threads waiting on the spans now.
[[nodiscard]] usize spans_waiting();
// Holds the guards' lock until the returned object goes (read_only_why's 1).
struct GuardsHeld {
  GuardsHeld();
  ~GuardsHeld();
  GuardsHeld(const GuardsHeld&) = delete;
  GuardsHeld& operator=(const GuardsHeld&) = delete;
};
}  // namespace detail

}  // namespace larp::gpu::watch
