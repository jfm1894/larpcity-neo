// The title's reservations of memory, with the labels the title gave them
// (port of larp-gpu regions.rs at 06c7b857).
//
// On the console every reservation says who may touch the memory:
// `XMemVirtualAlloc`'s flags name the processors that reach it (CPU, GPU or
// both) and its protection carries, above the host's bits, the GPU's access
// (none, read-only, read-write), write-combining and coherence. The host has
// no such bits and the hle layer drops them when it makes the reservation;
// this table keeps them, by address (`reserved`).
//
// From them:
// - the memory the GPU owns (`owned`, `touches_owned`): the alias pool's
//   reservation, whose host copies are the only holders of its bytes, and the
//   buffers of the write-combined heap taken from their creation to their
//   release (`take`, `untake`, `touches_taken`, `in_taken`);
// - the write-combined heap, the coherent heaps, the heaps committed at their
//   reservation, the execute-read reservations and the graphics heap
//   (`in_wc_heap`, `in_coherent`, `in_committed_heap`, `in_execute_read`,
//   `in_graphics_heap`, `graphics_heap`).
//
// The hot questions take no lock: the few heaps stand in atomic slots
// (`detail::RangeSet`), the owned ranges' bounds and the execute-read and
// graphics-heap runs behind sequence counts (`detail::OwnedFast`,
// `detail::RangeSnapshot`), with the tables under a lock behind them.
//
// It also counts, per reservation, what the layer does with the memory (the
// refreshes of host copies, the bytes read, compared and written back), for
// `log`; what went through title memory where the GPU owns it (`refused`);
// and the reads of title memory inside taken buffers (`stale_read`).
//
// Not ported: what only the Rust's `diagnostics` feature builds (`log_pool`,
// `wc_heap_parts`, `base_of`, `describe`, the note to `finals`).
// `shadow::owned_copies` goes through `RegionsHooks`.
#pragma once

#include <array>
#include <atomic>
#include <map>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <source_location>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::regions {

// Why a buffer's host copy read title memory.
enum class Why : u8 {
  First,      // the page was never copied before
  Written,    // the write watch or the guards said the page was written since
  Unwatched,  // the memory is not watched: copied whole at every refresh
  BySize,     // a root view read by the engine's size: copied whole, nothing asked
  Final,      // a final range, copied once per generation
};

// Kinds of `refused`.
enum class Refused : u8 {
  Rects,
  ReadBack,
  Write,
  Constants,
  Copy,
  Window,
  WindowPart,    // a window outside buffers made partly over a taken buffer
  WindowBefore,  // a window outside buffers that lay over a buffer when it was taken
  CopyPart,      // a title copy with a side partly in memory the GPU owns
};

using Range = std::pair<usize, usize>;

// What shadow.rs gives: the host copies alive in the card's memory, their
// bytes, and how many of them are windows outside buffers.
struct RegionsHooks {
  std::array<u64, 3> (*owned_copies)() = nullptr;
};
void set_regions_hooks(const RegionsHooks& hooks) noexcept;
// The table as set last (so one entry can be set and the others kept).
[[nodiscard]] RegionsHooks regions_hooks() noexcept;

// A 64 KiB page of title memory that shows a physical page: its address and
// that page as two numbers, the same for one physical page at every address
// it is mapped at.
struct MappedPage {
  usize at = 0;
  std::array<usize, 2> page{};
  friend bool operator==(const MappedPage&, const MappedPage&) = default;
};
// What the hle layer, which maps the title's physical pages, says is mapped
// in `[from, to)` now; false, with nothing listed, where it cannot say now
// without waiting.
using MappedPages = bool (*)(usize from, usize to, std::vector<MappedPage>& out);
// The hle layer gives the way to ask; the first one given stays.
void mapped_pages_from(MappedPages pages) noexcept;
// The pages of title memory in `[from, to)` that show a physical page now, in
// address order. None where the hle layer cannot say, or gave no way to ask.
[[nodiscard]] std::optional<std::vector<MappedPage>> pool_pages(usize from, usize to);

// The title reserved `[base, base + len)` with these arguments of
// `XMemVirtualAlloc`. A reservation inside an earlier one is kept beside it:
// an address belongs to the smallest reservation that holds it.
// `title_placed`: the title gave the address, we did not choose it.
void reserved(usize base, usize len, u32 kind, u64 flags, u32 protect, bool title_placed);

// Whether all of `[at, at + len)` lies in the write-combined heap's
// reservation; here and below a `len` of 0 asks about the byte at `at`.
[[nodiscard]] bool in_wc_heap(usize at, usize len) noexcept;
// Whether any of `[at, at + len)` lies in the write-combined heap.
[[nodiscard]] bool meets_wc_heap(usize at, usize len) noexcept;
// Whether these arguments of `XMemVirtualAlloc` are the write-combined heap's.
[[nodiscard]] bool is_wc_heap(u32 kind, u64 flags, u32 protect) noexcept;
// Whether all of `[at, at + len)` lies in one reservation labelled GPU coherent.
[[nodiscard]] bool in_coherent(usize at, usize len) noexcept;
// Whether all of `[at, at + len)` lies in one of the title's heaps committed
// at their reservation.
[[nodiscard]] bool in_committed_heap(usize at, usize len) noexcept;

// Whether all of `[at, at + len)` is memory the GPU owns.
[[nodiscard]] bool owned(usize at, usize len) noexcept;
// Whether any of `[at, at + len)` is memory the GPU owns.
[[nodiscard]] bool touches_owned(usize at, usize len) noexcept;
// Whether any of `[at, at + len)` lies in a taken buffer: a read of title
// memory there reads bytes the GPU no longer keeps in it.
[[nodiscard]] bool touches_taken(usize at, usize len) noexcept;
// Whether all of `[at, at + len)` lies in one taken buffer.
[[nodiscard]] bool in_taken(usize at, usize len) noexcept;
// The starts of the taken buffers sharing a byte with `[at, at + len)`,
// highest first.
[[nodiscard]] std::vector<usize> taken_meeting(usize at, usize len);
// The buffer at `[start, start + len)` of the write-combined heap is the
// GPU's from now on. False, and nothing changes, if any of it is already.
bool take(usize start, usize len);
// The taken buffer at `start` is no longer the GPU's. False if none was
// taken there.
bool untake(usize start);
// Taken buffers now and their bytes.
[[nodiscard]] std::array<u64, 2> taken_now() noexcept;
// The alias pool's reservations now: (start, end).
[[nodiscard]] std::vector<Range> pool_ranges();
// How many times the title has reserved its alias pool.
[[nodiscard]] u64 pool_placements() noexcept;
// The alias pool's reservation that holds `address`.
[[nodiscard]] std::optional<Range> pool_range_of(usize address) noexcept;

// Whether all of `[at, at + len)` lies in one reservation labelled GPU
// execute-read that is the smallest holding each of its bytes.
[[nodiscard]] bool in_execute_read(usize at, usize len);
// The count of reservations told so far.
[[nodiscard]] u64 told() noexcept;
// The reservations made with these XMem flags, as (base, bytes).
[[nodiscard]] std::vector<Range> with_flags(u64 flags);
// Whether `[at, end)` lies in the title's graphics heap.
[[nodiscard]] bool in_graphics_heap(usize at, usize end);
// The title's graphics heap as runs of addresses `[start, end)`, in order,
// reservations that touch joined.
[[nodiscard]] std::vector<std::pair<u64, u64>> graphics_heap();

// The counts per reservation (`log`): a refresh of a host copy asked about
// `[from, from + len)` that took `us`; title memory read into a buffer's host
// copy, and why; the time a refresh spent asking which pages were written;
// a read for any purpose; a compare after a submission with the bytes put
// back; and, in memory the GPU owns, a refresh not made, shader writes not
// compared, a title copy done on the card, a copy done in title memory.
void refreshed(usize from, usize len, u64 us);
void read(usize from, usize to);
void why(usize from, usize to, Why reason);
void asked(usize from, u64 us);
void read_any(usize from, usize len);
void compared(usize from, usize len, usize written);
void kept(usize from, usize len);
void unbacked(usize from, usize len);
void on_card(usize dst, usize src, usize len);
void into(usize to, usize len);

// Something of kind `kind` at `[at, at + len)` went through title memory that
// the GPU owns; counted in every build, said once per kind.
void refused(Refused kind, usize at, usize len);
[[nodiscard]] u64 refused_count(Refused kind) noexcept;
// A window of title memory outside buffers, `[start, start + bytes)` for an
// ask of `[at, at + len)` made at `asker`, lies partly over a taken buffer.
void window_over_taken(usize at, usize len, usize start, usize bytes,
                       const std::source_location& asker = std::source_location::current());
// Asks through windows of title memory that read part of a taken buffer,
// since the start.
[[nodiscard]] u64 window_reads_taken() noexcept;
// An ask of `[at, at + len)` made at `asker`, through the window `[start,
// start + bytes)` of title memory outside buffers, reads part of a taken
// buffer.
void ask_reaches_taken(usize at, usize len, usize start, usize bytes,
                       const std::source_location& asker = std::source_location::current());
// Reads of title memory inside taken buffers by the layer, since the start:
// reads, bytes; and per frame (`take_frame`: read and set to zero).
[[nodiscard]] std::array<u64, 4> stale(bool take_frame = false) noexcept;
// A read of title memory `[at, at + len)` made at `from` met a taken buffer.
void stale_read(usize at, usize len, const std::source_location& from = std::source_location::current());
// The stale reads by reader since the start, most bytes first: where, reads,
// bytes.
struct StaleReader {
  std::string at;
  u64 reads = 0;
  u64 bytes = 0;
};
[[nodiscard]] std::vector<StaleReader> stale_readers();

// Logs the counts per frame, the reservations with most bytes read first,
// and once the whole table.
void log(f64 frames);

namespace detail {

// Who made a range the GPU's.
enum class Owner : u8 { Pool, Taken };

struct OwnedEntry {
  usize end = 0;
  Owner owner = Owner::Pool;
};
using OwnedMap = std::map<usize, OwnedEntry>;
struct Met {
  usize start = 0;
  usize end = 0;
  Owner owner = Owner::Pool;
};
// The ranges of `map` sharing a byte with `[at, end)`, highest first.
[[nodiscard]] std::vector<Met> meeting(const OwnedMap& map, usize at, usize end);

// The ranges the GPU owns, by start, with per-owner bounds kept beside them.
struct OwnedTable {
  OwnedMap map;
  usize pool_count = 0;
  usize pool_min = ~usize{0};
  usize pool_max = 0;
  usize taken_count = 0;
  usize taken_min = ~usize{0};
  usize taken_max = 0;

  bool insert_taken(usize start, usize end);
  std::optional<usize> remove_taken(usize start);
  void recompute_bounds();
};

struct OwnedSnapshot {
  usize pool_count = 0;
  usize pool_min = 0;
  usize pool_max = 0;
  usize taken_count = 0;
  usize taken_min = 0;
  usize taken_max = 0;
};

// A summary of `OwnedTable` behind a sequence count, on a cache line of its
// own. Writers hold the table's lock, so they are serialized; readers take
// no lock for the common cases and fall back to the table otherwise.
struct alignas(64) OwnedFast {
  std::atomic<u64> seq{0};
  std::atomic<usize> pool_count{0};
  std::atomic<usize> pool_min{~usize{0}};
  std::atomic<usize> pool_max{0};
  std::atomic<usize> taken_count{0};
  std::atomic<usize> taken_min{~usize{0}};
  std::atomic<usize> taken_max{0};

  void publish(const OwnedTable& table) noexcept;
  [[nodiscard]] std::optional<OwnedSnapshot> snapshot() const noexcept;
};

struct OwnedIndex {
  mutable std::shared_mutex lock;
  OwnedTable table;
  OwnedFast fast;

  [[nodiscard]] bool owned(usize at, usize len) const;
  [[nodiscard]] bool touches_owned(usize at, usize len) const;
  [[nodiscard]] bool touches_taken(usize at, usize len) const;
  [[nodiscard]] bool in_taken(usize at, usize len) const;
  [[nodiscard]] std::vector<usize> taken_meeting(usize at, usize len) const;
  [[nodiscard]] std::vector<Range> pool_ranges() const;
  [[nodiscard]] std::optional<Range> pool_range_of(usize address) const;
};

// An append-only table of `[base, end)` ranges: up to `Inline` of them in
// atomic slots published by one store to `count`, the rest under a lock.
template <usize Inline>
struct RangeSet {
  std::atomic<usize> count{0};
  std::array<std::pair<std::atomic<usize>, std::atomic<usize>>, Inline> slots{};
  mutable std::shared_mutex lock;
  std::vector<Range> overflow;

  // Adds `[base, base + len)` unless a range already covers it; whether it
  // was added.
  bool add(usize base, usize len);
  // Whether all of `[at, at + len)` lies inside one range.
  [[nodiscard]] bool contains(usize at, usize len) const;
  // Whether any byte of `[at, at + len)` lies inside a range.
  [[nodiscard]] bool meets(usize at, usize len) const;
};

inline constexpr usize kHeapInline = 8;
inline constexpr usize kOverflowed = ~usize{0};

// Up to `Inline` `[start, end)` ranges behind a sequence count; a layout that
// does not fit sets `count` to `kOverflowed` and readers take the table.
template <usize Inline>
struct alignas(64) RangeSnapshot {
  std::atomic<u64> seq{0};
  std::atomic<usize> count{0};
  std::array<std::pair<std::atomic<usize>, std::atomic<usize>>, Inline> slots{};

  // Publishes `ranges`, or overflow (`nullptr`, or more than `Inline`). The
  // caller serializes writers.
  void publish(const Range* ranges, usize n) noexcept;
  // Whether `[at, end)` lies inside one published range; none if a publish
  // is under way or on overflow.
  [[nodiscard]] std::optional<bool> contains_range(usize at, usize end, bool require_at_lt_end) const noexcept;
  // The published ranges; none on overflow or a publish under way.
  [[nodiscard]] std::optional<std::vector<std::pair<u64, u64>>> copy_u64() const;
};

inline constexpr usize kCounts = 23;

struct Region {
  usize base = 0;
  usize len = 0;
  // The allocation type, XMem flags and protection as the title passed them.
  u32 kind = 0;
  u64 flags = 0;
  u32 protect = 0;
  std::array<std::atomic<u64>, kCounts> counts{};

  Region() = default;
  Region(usize base_, usize len_, u32 kind_, u64 flags_, u32 protect_) noexcept
      : base(base_), len(len_), kind(kind_), flags(flags_), protect(protect_) {}
  Region(Region&& o) noexcept : base(o.base), len(o.len), kind(o.kind), flags(o.flags), protect(o.protect) {
    for (usize i = 0; i < kCounts; ++i) counts[i].store(o.counts[i].load(std::memory_order_relaxed), std::memory_order_relaxed);
  }
  Region& operator=(Region&&) = delete;
};

// Rebuild a snapshot from the table, for `in_execute_read`, and for
// `in_graphics_heap` and `graphics_heap`.
void publish_exec_read(RangeSnapshot<kHeapInline>& snapshot, const std::vector<Region>& regions);
void publish_graphics_heap(RangeSnapshot<kHeapInline>& snapshot, const std::vector<Region>& regions);
[[nodiscard]] const Region* smallest(const std::vector<Region>& regions, usize at) noexcept;
[[nodiscard]] bool in_execute_read_slow(const std::vector<Region>& regions, usize at, usize end) noexcept;
// The console's protection bits in words.
[[nodiscard]] std::string words(u64 flags, u32 protect);
// The taken buffers sharing a byte with `[at, at + len)`, for a log line.
[[nodiscard]] std::string taken_met(usize at, usize len);
// Whether a taken buffer is held (mirrors the taken count).
[[nodiscard]] bool any_taken() noexcept;
// The counts of the reservation at `[base, base + len)`, or of memory in no
// reservation (`len == 0`), as they stand.
[[nodiscard]] std::array<u64, kCounts> counts_of(usize base, usize len);
// Everything back to the start (tests).
void reset();

inline usize saturating_end(usize at, usize len) noexcept { return len > ~usize{0} - at ? ~usize{0} : at + len; }

template <usize Inline>
bool RangeSet<Inline>::add(usize base, usize len) {
  const usize end = saturating_end(base, len);
  const std::unique_lock guard(lock);
  const usize n = count.load(std::memory_order_relaxed);
  const usize in_slots = n < Inline ? n : Inline;
  for (usize i = 0; i < in_slots; ++i) {
    const usize b = slots[i].first.load(std::memory_order_relaxed);
    const usize e = slots[i].second.load(std::memory_order_relaxed);
    if (b <= base && end <= e) return false;
  }
  for (const auto& [b, e] : overflow)
    if (b <= base && end <= e) return false;
  if (n < Inline) {
    slots[n].first.store(base, std::memory_order_relaxed);
    slots[n].second.store(end, std::memory_order_relaxed);
  } else {
    overflow.emplace_back(base, end);
  }
  count.store(n + 1, std::memory_order_release);
  return true;
}

template <usize Inline>
bool RangeSet<Inline>::contains(usize at, usize len) const {
  const usize n = count.load(std::memory_order_acquire);
  if (n == 0) return false;
  const usize end = saturating_end(at, len > 1 ? len : 1);
  const usize in_slots = n < Inline ? n : Inline;
  for (usize i = 0; i < in_slots; ++i) {
    const usize b = slots[i].first.load(std::memory_order_relaxed);
    const usize e = slots[i].second.load(std::memory_order_relaxed);
    if (b <= at && end <= e) return true;
  }
  if (n <= Inline) return false;
  const std::shared_lock guard(lock);
  for (const auto& [b, e] : overflow)
    if (b <= at && end <= e) return true;
  return false;
}

template <usize Inline>
bool RangeSet<Inline>::meets(usize at, usize len) const {
  const usize n = count.load(std::memory_order_acquire);
  if (n == 0) return false;
  const usize end = saturating_end(at, len > 1 ? len : 1);
  const usize in_slots = n < Inline ? n : Inline;
  for (usize i = 0; i < in_slots; ++i) {
    const usize b = slots[i].first.load(std::memory_order_relaxed);
    const usize e = slots[i].second.load(std::memory_order_relaxed);
    if (b < end && at < e) return true;
  }
  if (n <= Inline) return false;
  const std::shared_lock guard(lock);
  for (const auto& [b, e] : overflow)
    if (b < end && at < e) return true;
  return false;
}

template <usize Inline>
void RangeSnapshot<Inline>::publish(const Range* ranges, usize n) noexcept {
  const u64 s = seq.load(std::memory_order_relaxed);
  seq.store(s + 1, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_release);
  if (ranges != nullptr && n <= Inline) {
    for (usize i = 0; i < n; ++i) {
      slots[i].first.store(ranges[i].first, std::memory_order_relaxed);
      slots[i].second.store(ranges[i].second, std::memory_order_relaxed);
    }
    count.store(n, std::memory_order_relaxed);
  } else {
    count.store(kOverflowed, std::memory_order_relaxed);
  }
  seq.store(s + 2, std::memory_order_release);
}

template <usize Inline>
std::optional<bool> RangeSnapshot<Inline>::contains_range(usize at, usize end, bool require_at_lt_end) const noexcept {
  const u64 s1 = seq.load(std::memory_order_acquire);
  if ((s1 & 1) != 0) return std::nullopt;
  const usize n = count.load(std::memory_order_relaxed);
  if (n > Inline) return std::nullopt;
  bool hit = false;
  for (usize i = 0; i < n; ++i) {
    const usize b = slots[i].first.load(std::memory_order_relaxed);
    const usize e = slots[i].second.load(std::memory_order_relaxed);
    if (b <= at && end <= e && (!require_at_lt_end || at < e)) {
      hit = true;
      break;
    }
  }
  // Boehm (2012) section 4: the fence pairs with the writer's after its odd
  // store, so the relaxed loads above cannot sink past the second look.
  std::atomic_thread_fence(std::memory_order_acquire);
  if (seq.load(std::memory_order_acquire) != s1) return std::nullopt;
  return hit;
}

template <usize Inline>
std::optional<std::vector<std::pair<u64, u64>>> RangeSnapshot<Inline>::copy_u64() const {
  const u64 s1 = seq.load(std::memory_order_acquire);
  if ((s1 & 1) != 0) return std::nullopt;
  const usize n = count.load(std::memory_order_relaxed);
  if (n > Inline) return std::nullopt;
  std::array<std::pair<u64, u64>, Inline> out{};
  for (usize i = 0; i < n; ++i)
    out[i] = {u64{slots[i].first.load(std::memory_order_relaxed)}, u64{slots[i].second.load(std::memory_order_relaxed)}};
  std::atomic_thread_fence(std::memory_order_acquire);
  if (seq.load(std::memory_order_acquire) != s1) return std::nullopt;
  return std::vector<std::pair<u64, u64>>(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(n));
}

}  // namespace detail

}  // namespace larp::gpu::regions
