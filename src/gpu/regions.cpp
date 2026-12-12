#include "larp/gpu/regions.h"

#include <algorithm>
#include <bit>
#include <format>
#include <string_view>

#include "larp/core/log.h"
#include "larp/gpu/frame.h"

namespace larp::gpu::regions {

namespace {

using detail::kCounts;
using detail::kHeapInline;
using detail::Owner;
using detail::OwnedIndex;
using detail::RangeSet;
using detail::RangeSnapshot;
using detail::Region;
using detail::saturating_end;

constexpr std::string_view kModule = "larp_gpu::regions";
constexpr auto kRelaxed = std::memory_order_relaxed;

// What is counted per reservation.
enum Count : usize {
  kRefreshes,    // refreshes of a host copy whose range starts here
  kAsked,        // the bytes those refreshes were asked about
  kRefreshUs,    // their time in microseconds
  kReads,        // reads of title memory into a buffer's host copy that start here
  kRead,         // bytes read from here into buffers' host copies
  kAllReads,     // reads of title memory for any purpose that start here
  kAllRead,      // bytes read from here for any purpose
  kCompares,     // ranges compared after a submission that start here
  kCompared,     // bytes of here compared after submissions
  kWrittenBack,  // bytes of those written back into title memory
  kAskUs,        // microseconds refreshes that start here spent asking which pages were written
  kWhy,          // bytes read into buffers' host copies, by `Why` (`kWhys` counts)
  // In memory the GPU owns: refreshes of its host copies asked for and not
  // made, and their bytes.
  kKept = 16,
  kKeptBytes,
  // Shader writes declared on its host copies and not compared or put back.
  kUnbacked,
  kUnbackedBytes,
  // The title's GPU copies with a side here, done on the card between host
  // copies instead of in title memory.
  kOnCard,
  kOnCardBytes,
  // Bytes written into title memory here by copies done in title memory,
  // counted only in memory the GPU owns.
  kInto,
};
static_assert(kInto + 1 == kCounts);

constexpr usize kWhys = 5;
constexpr std::string_view kWhyWords[kWhys] = {"never copied before", "said written", "not watched", "a root view by size",
                                               "a final range's one copy"};

// How the title reserves its alias pool: `XMemVirtualAlloc(0, size,
// MEM_RESERVE | 64 KiB pages, 0x23, 0x2404)`, its only call with these three.
// Write-combined, GPU read-write memory that only physical pages ever back:
// its host copies are the only holders of its bytes.
struct Label {
  u32 kind;
  u64 flags;
  u32 protect;
  [[nodiscard]] constexpr bool is(u32 k, u64 f, u32 p) const noexcept { return k == kind && f == flags && p == protect; }
};
constexpr Label kPool{0x2040'2000, 0x23, 0x2404};
// How the title reserves its write-combined heap: `XMemVirtualAlloc(0, size,
// MEM_COMMIT | MEM_RESERVE | 2 MiB pages, 0x283, 0x2404)`, its only call with
// these three.
constexpr Label kWcHeap{0x2000'3000, 0x283, 0x2404};
// The console's "GPU coherent" label in a reservation's protection.
constexpr u32 kGpuCoherent = 0x2'0000;
// The console's "GPU execute-read" label: the GPU never writes such memory.
constexpr u32 kGpuExecuteRead = 0x8000;
// The flags of the title's reservations that make up its graphics heap.
constexpr u64 kGraphicsHeap = 0x27;
// How many of a kind of read of bytes the GPU does not keep in title memory
// are said one by one; after them, each one that doubles the count.
constexpr u64 kSaidEach = 16;

constexpr std::string_view kRefusedWords[9] = {
    "rectangle lists whose vertices lie in it not drawn",
    "read backs into it not made (a pitch or offset the host cannot copy to)",
    "bottom-of-pipe writes into it made in title memory only",
    "constants in it read from title memory (no room on the card for the list)",
    "title copies over it not made (no host copy)",
    "windows of title memory outside buffers made in it",
    "windows of title memory made partly over a taken buffer (mirrored: their bytes there are title memory's)",
    "windows of title memory already over a buffer when it was taken (mirrored as before)",
    "title copies partly over it made in title memory (a side neither wholly the GPU's nor wholly not)",
};

using Counts = std::array<std::atomic<u64>, kCounts>;

std::shared_mutex g_regions_lock;
std::vector<Region> g_regions;
// The same counts for memory in no reservation.
Counts g_outside{};

// The ranges the GPU owns. They do not overlap, so the range an address lies
// in is the last one starting at or below it. The alias pool's reservation
// alive: the title gives a pool back with `VirtualFree`, which we do not see;
// its next pool's reservation, or another reservation over its addresses, is
// what says it is gone (`reserved`). Taken buffers come and go with the
// title's creation and release (`take`, `untake`).
OwnedIndex g_owned;
std::atomic<bool> g_any_taken{false};
std::atomic<u64> g_taken_now[2]{};
// The frame each taken buffer was taken in, by start. Locked after
// `g_owned`, never before it.
std::mutex g_taken_frame_lock;
std::map<usize, u64> g_taken_frame;

RangeSnapshot<kHeapInline> g_exec_read_fast;
RangeSnapshot<kHeapInline> g_graphics_heap_fast;
RangeSet<kHeapInline> g_wc_heaps;
RangeSet<kHeapInline> g_coherent;
// The title's heaps committed at their reservation: the write-combined heap
// and the coherent heaps, each made by one call that reserves and commits it
// read-write. Their bytes are readable for the run.
RangeSet<kHeapInline> g_committed;

std::atomic<u64> g_pool_placements{0};
std::atomic<MappedPages> g_mapped_pages{nullptr};
std::atomic<u64> g_reserved{0};
std::atomic<u64> g_refused[9]{};
std::atomic<u64> g_window_reads_taken{0};
std::atomic<u64> g_stale[4]{};
struct StaleAt {
  std::source_location at;
  u64 reads;
  u64 bytes;
};
std::mutex g_stale_at_lock;
std::vector<StaleAt> g_stale_at;
std::atomic<usize> g_table_said{0};

std::mutex g_hooks_lock;
RegionsHooks g_hooks;

std::string place(const std::source_location& at) { return std::format("{}:{}:{}", at.file_name(), at.line(), at.column()); }

// The last range of `map` starting at or below `at`.
const detail::OwnedMap::value_type* at_or_below(const detail::OwnedMap& map, usize at) {
  auto it = map.upper_bound(at);
  if (it == map.begin()) return nullptr;
  return &*std::prev(it);
}

// A reservation with these arguments: noted if it is the write-combined
// heap's.
void wc_heap(usize base, usize len, u32 kind, u64 flags, u32 protect) {
  if (!kWcHeap.is(kind, flags, protect)) return;
  if (!g_wc_heaps.add(base, len)) return;
  log_text(Level::Debug, kModule,
           std::format("write-combined heap: its reservation (its buffers' final ranges) base={:#x} len={:#x}", base, len));
}

// Noted if it is labelled GPU coherent.
void coherent(usize base, usize len, u32 protect) {
  if ((protect & kGpuCoherent) == 0) return;
  g_coherent.add(base, len);
}

// Noted if it is the write-combined heap's or one labelled GPU coherent, and
// the call commits it readable and writable.
void committed_heap(usize base, usize len, u32 kind, u64 flags, u32 protect) {
  constexpr u32 kMemCommit = 0x1000;
  constexpr u32 kPageReadWrite = 4;
  const bool heap = kWcHeap.is(kind, flags, protect) || (protect & kGpuCoherent) != 0;
  if (!heap || (kind & kMemCommit) == 0 || (protect & 0xff) != kPageReadWrite) return;
  g_committed.add(base, len);
}

// The owned ranges as they change with a reservation of `[base, base +
// len)`: added if it is the pool's, else, where we chose the address (not a
// part of a reservation the title placed itself), cut out of the pool's
// ranges: the pool that held those addresses was given back. Taken buffers
// lie in the write-combined heap, which is never given back.
void own(usize base, usize len, u32 kind, u64 flags, u32 protect, bool title_placed) {
  const bool pool = kPool.is(kind, flags, protect);
  if (title_placed && !pool) return;
  const std::unique_lock guard(g_owned.lock);
  detail::OwnedTable& owned = g_owned.table;
  const usize end = saturating_end(base, len);
  bool changed = false;
  if (pool) {
    g_pool_placements.fetch_add(1, kRelaxed);
    const auto* holder = at_or_below(owned.map, base);
    const bool held = holder != nullptr && end <= holder->second.end;
    if (!held) {
      // One pool at a time: the title releases the whole pool before it
      // reserves the next (a frame reset, a rebuild), so the ranges of an
      // earlier one are free addresses by now.
      std::vector<Range> gone;
      for (const auto& [b, v] : owned.map)
        if (v.owner == Owner::Pool) gone.emplace_back(b, v.end);
      for (const auto& [b, e] : gone) {
        owned.map.erase(b);
        log_text(Level::Debug, kModule,
                 std::format("alias pool: a reservation of it was given back: the title reserved its next pool "
                             "base={:#x} len={:#x}",
                             b, e - b));
      }
      owned.map[base] = {end, Owner::Pool};
      changed = true;
      log_text(Level::Debug, kModule,
               std::format("alias pool: its reservation (its memory is the GPU's) base={:#x} len={:#x}", base, len));
    }
  } else if (owned.pool_count > 0) {
    for (const detail::Met& r : detail::meeting(owned.map, base, end)) {
      if (r.owner != Owner::Pool) continue;
      const usize b = r.start;
      const usize e = r.end;
      log_text(Level::Debug, kModule,
               std::format("alias pool: a reservation of it was given back: another reservation lies over it "
                           "base={:#x} len={:#x} by={:#x}+{:#x}",
                           b, e - b, base, len));
      owned.map.erase(b);
      if (b < base) owned.map[b] = {base, Owner::Pool};
      if (end < e) owned.map[end] = {e, Owner::Pool};
      changed = true;
    }
  }
  if (changed) {
    owned.recompute_bounds();
    g_owned.fast.publish(owned);
  }
}

// The counters of the reservation `at` lies in, and where the next border of
// any reservation above `at` is.
std::pair<Counts*, usize> counters(std::vector<Region>& regions, usize at) {
  usize border = ~usize{0};
  for (const Region& r : regions) {
    for (const usize b : {r.base, r.base + r.len})
      if (b > at && b < border) border = b;
  }
  Region* best = nullptr;
  for (Region& r : regions)
    if (r.base <= at && at - r.base < r.len && (best == nullptr || r.len < best->len)) best = &r;
  return {best != nullptr ? &best->counts : &g_outside, border};
}

// One event at `from` with `bytes[from..to)` split at the borders of the
// reservations.
void count(usize from, usize to, Count event, Count bytes) {
  const std::shared_lock guard(g_regions_lock);
  usize at = from;
  while (at < to) {
    const auto [c, border] = counters(g_regions, at);
    if (at == from) (*c)[event].fetch_add(1, kRelaxed);
    const usize upto = std::min(border, to);
    (*c)[bytes].fetch_add(upto - at, kRelaxed);
    at = upto;
  }
}

void add_at(usize from, Count which, u64 by) {
  const std::shared_lock guard(g_regions_lock);
  (*counters(g_regions, from).first)[which].fetch_add(by, kRelaxed);
}

std::string join(const std::vector<std::string>& parts, std::string_view with) {
  std::string out;
  for (usize i = 0; i < parts.size(); ++i) {
    if (i != 0) out += with;
    out += parts[i];
  }
  return out;
}

}  // namespace

namespace detail {

std::vector<Met> meeting(const OwnedMap& map, usize at, usize end) {
  std::vector<Met> out;
  for (auto it = map.lower_bound(end); it != map.begin();) {
    --it;
    if (it->second.end <= at) break;
    out.push_back({it->first, it->second.end, it->second.owner});
  }
  return out;
}

bool OwnedTable::insert_taken(usize start, usize end) {
  if (!meeting(map, start, end).empty()) return false;
  map[start] = {end, Owner::Taken};
  taken_count += 1;
  taken_min = std::min(taken_min, start);
  taken_max = std::max(taken_max, end);
  return true;
}

std::optional<usize> OwnedTable::remove_taken(usize start) {
  const auto found = map.find(start);
  if (found == map.end() || found->second.owner != Owner::Taken) return std::nullopt;
  const usize end = found->second.end;
  map.erase(found);
  taken_count -= 1;
  if (taken_count == 0) {
    taken_min = ~usize{0};
    taken_max = 0;
  } else {
    // The ranges are disjoint, so starts and ends both rise in key order.
    if (start == taken_min) {
      taken_min = ~usize{0};
      for (const auto& [s, v] : map) {
        if (v.owner == Owner::Taken) {
          taken_min = s;
          break;
        }
      }
    }
    if (end == taken_max) {
      taken_max = 0;
      for (auto it = map.rbegin(); it != map.rend(); ++it) {
        if (it->second.owner == Owner::Taken) {
          taken_max = it->second.end;
          break;
        }
      }
    }
  }
  return end;
}

void OwnedTable::recompute_bounds() {
  pool_count = 0;
  pool_min = ~usize{0};
  pool_max = 0;
  taken_count = 0;
  taken_min = ~usize{0};
  taken_max = 0;
  for (const auto& [start, v] : map) {
    if (v.owner == Owner::Pool) {
      pool_count += 1;
      pool_min = std::min(pool_min, start);
      pool_max = std::max(pool_max, v.end);
    } else {
      taken_count += 1;
      taken_min = std::min(taken_min, start);
      taken_max = std::max(taken_max, v.end);
    }
  }
}

void OwnedFast::publish(const OwnedTable& table) noexcept {
  const u64 s = seq.load(kRelaxed);
  seq.store(s + 1, kRelaxed);
  std::atomic_thread_fence(std::memory_order_release);
  pool_count.store(table.pool_count, kRelaxed);
  pool_min.store(table.pool_min, kRelaxed);
  pool_max.store(table.pool_max, kRelaxed);
  taken_count.store(table.taken_count, kRelaxed);
  taken_min.store(table.taken_min, kRelaxed);
  taken_max.store(table.taken_max, kRelaxed);
  seq.store(s + 2, std::memory_order_release);
}

std::optional<OwnedSnapshot> OwnedFast::snapshot() const noexcept {
  const u64 s1 = seq.load(std::memory_order_acquire);
  if ((s1 & 1) != 0) return std::nullopt;
  const OwnedSnapshot snap{pool_count.load(kRelaxed), pool_min.load(kRelaxed),  pool_max.load(kRelaxed),
                           taken_count.load(kRelaxed), taken_min.load(kRelaxed), taken_max.load(kRelaxed)};
  // Boehm (2012) section 4: the fence pairs with the writer's after its odd
  // store, so the relaxed loads above cannot sink past the second look.
  std::atomic_thread_fence(std::memory_order_acquire);
  if (seq.load(std::memory_order_acquire) != s1) return std::nullopt;
  return snap;
}

bool OwnedIndex::owned(usize at, usize len) const {
  const usize end = saturating_end(at, std::max<usize>(len, 1));
  if (const auto snap = fast.snapshot()) {
    if (snap->pool_count == 1 && snap->pool_min <= at && end <= snap->pool_max) return true;
    if (snap->taken_count == 1 && snap->taken_min <= at && end <= snap->taken_max) return true;
    const bool maybe_pool = snap->pool_count > 1 && snap->pool_min <= at && end <= snap->pool_max;
    const bool maybe_taken = snap->taken_count > 1 && snap->taken_min <= at && end <= snap->taken_max;
    if (!maybe_pool && !maybe_taken) return false;
  }
  const std::shared_lock guard(lock);
  const auto* holder = at_or_below(table.map, at);
  return holder != nullptr && end <= holder->second.end;
}

bool OwnedIndex::touches_owned(usize at, usize len) const {
  const usize end = saturating_end(at, std::max<usize>(len, 1));
  if (const auto snap = fast.snapshot()) {
    if (snap->pool_count == 1 && snap->pool_min < end && at < snap->pool_max) return true;
    if (snap->taken_count == 1 && snap->taken_min < end && at < snap->taken_max) return true;
    const bool maybe_pool = snap->pool_count > 1 && snap->pool_min < end && at < snap->pool_max;
    const bool maybe_taken = snap->taken_count > 1 && snap->taken_min < end && at < snap->taken_max;
    if (!maybe_pool && !maybe_taken) return false;
  }
  const std::shared_lock guard(lock);
  return !meeting(table.map, at, end).empty();
}

bool OwnedIndex::touches_taken(usize at, usize len) const {
  const usize end = saturating_end(at, std::max<usize>(len, 1));
  if (const auto snap = fast.snapshot()) {
    if (snap->taken_count == 0 || !(snap->taken_min < end && at < snap->taken_max)) return false;
    if (snap->taken_count == 1) return true;
  }
  const std::shared_lock guard(lock);
  for (const Met& r : meeting(table.map, at, end))
    if (r.owner == Owner::Taken) return true;
  return false;
}

bool OwnedIndex::in_taken(usize at, usize len) const {
  const usize end = saturating_end(at, std::max<usize>(len, 1));
  if (const auto snap = fast.snapshot()) {
    if (snap->taken_count == 0 || !(snap->taken_min <= at && end <= snap->taken_max)) return false;
    if (snap->taken_count == 1) return true;
  }
  const std::shared_lock guard(lock);
  const auto* holder = at_or_below(table.map, at);
  return holder != nullptr && end <= holder->second.end && holder->second.owner == Owner::Taken;
}

std::vector<usize> OwnedIndex::taken_meeting(usize at, usize len) const {
  const usize end = saturating_end(at, std::max<usize>(len, 1));
  if (const auto snap = fast.snapshot()) {
    if (snap->taken_count == 0 || !(snap->taken_min < end && at < snap->taken_max)) return {};
    if (snap->taken_count == 1) return {snap->taken_min};
  }
  const std::shared_lock guard(lock);
  std::vector<usize> out;
  for (const Met& r : meeting(table.map, at, end))
    if (r.owner == Owner::Taken) out.push_back(r.start);
  return out;
}

std::vector<Range> OwnedIndex::pool_ranges() const {
  if (const auto snap = fast.snapshot()) {
    if (snap->pool_count == 0) return {};
    if (snap->pool_count == 1) return {{snap->pool_min, snap->pool_max}};
  }
  const std::shared_lock guard(lock);
  std::vector<Range> out;
  for (const auto& [s, v] : table.map)
    if (v.owner == Owner::Pool) out.emplace_back(s, v.end);
  return out;
}

std::optional<Range> OwnedIndex::pool_range_of(usize address) const {
  if (const auto snap = fast.snapshot()) {
    if (snap->pool_count == 0 || !(snap->pool_min <= address && address < snap->pool_max)) return std::nullopt;
    if (snap->pool_count == 1) return Range{snap->pool_min, snap->pool_max};
  }
  const std::shared_lock guard(lock);
  const auto* holder = at_or_below(table.map, address);
  if (holder == nullptr || holder->second.owner != Owner::Pool || address >= holder->second.end) return std::nullopt;
  return Range{holder->first, holder->second.end};
}

void publish_exec_read(RangeSnapshot<kHeapInline>& snapshot, const std::vector<Region>& regions) {
  std::array<Range, kHeapInline> out{};
  usize n = 0;
  for (usize idx = 0; idx < regions.size(); ++idx) {
    const Region& h = regions[idx];
    if ((h.protect & kGpuExecuteRead) == 0) continue;
    const usize h_end = saturating_end(h.base, h.len);
    // The fast path is exact when no other reservation of smaller or equal
    // length overlaps `h`; otherwise the whole table is looked through.
    bool shadowed = false;
    for (usize j = 0; j < regions.size() && !shadowed; ++j) {
      const Region& r = regions[j];
      shadowed = j != idx && r.len <= h.len && r.base < h_end && h.base < saturating_end(r.base, r.len);
    }
    if (shadowed || n == kHeapInline) {
      snapshot.publish(nullptr, 0);
      return;
    }
    out[n++] = {h.base, h_end};
  }
  snapshot.publish(out.data(), n);
}

void publish_graphics_heap(RangeSnapshot<kHeapInline>& snapshot, const std::vector<Region>& regions) {
  std::vector<Range> raw;
  for (const Region& r : regions)
    if (r.flags == kGraphicsHeap) raw.emplace_back(r.base, saturating_end(r.base, r.len));
  std::sort(raw.begin(), raw.end());
  std::array<Range, kHeapInline> runs{};
  usize n = 0;
  for (const auto& [start, end] : raw) {
    if (n > 0 && start <= runs[n - 1].second) {
      runs[n - 1].second = std::max(runs[n - 1].second, end);
    } else if (n < kHeapInline) {
      runs[n++] = {start, end};
    } else {
      snapshot.publish(nullptr, 0);
      return;
    }
  }
  snapshot.publish(runs.data(), n);
}

const Region* smallest(const std::vector<Region>& regions, usize at) noexcept {
  const Region* best = nullptr;
  for (const Region& r : regions)
    if (r.base <= at && at - r.base < r.len && (best == nullptr || r.len < best->len)) best = &r;
  return best;
}

bool in_execute_read_slow(const std::vector<Region>& regions, usize at, usize end) noexcept {
  const Region* holder = smallest(regions, at);
  if (holder == nullptr) return false;
  if ((holder->protect & kGpuExecuteRead) == 0 || end > saturating_end(holder->base, holder->len)) return false;
  for (const Region& r : regions)
    if (r.base > at && r.base < end && r.len < holder->len) return false;
  return true;
}

std::string words(u64 flags, u32 protect) {
  std::string w;
  switch (flags & 3) {
    case 1: w = "reached by the CPU only"; break;
    case 2: w = "reached by the GPU only"; break;
    case 3: w = "reached by both"; break;
    default: w = "reached by neither"; break;
  }
  switch (protect & 0xff) {
    case 1: w += ", CPU no access"; break;
    case 2: w += ", CPU read-only"; break;
    case 4: w += ", CPU read-write"; break;
    default: w += ", CPU other"; break;
  }
  static constexpr std::pair<u32, std::string_view> kBits[] = {
      {0x400, "write-combined"},    {0x800, "GPU no access"},     {0x1000, "GPU read-only"},
      {0x2000, "GPU read-write"},   {0x4000, "GPU execute"},      {0x8000, "GPU execute-read"},
      {0x1'0000, "GPU execute-read-write"}, {0x2'0000, "GPU coherent"}, {0x4'0000, "GPU uncached"},
  };
  for (const auto& [bit, word] : kBits) {
    if ((protect & bit) != 0) {
      w += ", ";
      w += word;
    }
  }
  return w;
}

std::string taken_met(usize at, usize len) {
  const usize end = saturating_end(at, std::max<usize>(len, 1));
  const std::shared_lock owned(g_owned.lock);
  const std::lock_guard frames(g_taken_frame_lock);
  std::vector<std::string> met;
  for (const Met& r : meeting(g_owned.table.map, at, end)) {
    if (r.owner != Owner::Taken) continue;
    const auto frame = g_taken_frame.find(r.start);
    met.push_back(frame != g_taken_frame.end()
                      ? std::format("{:#x}+{:#x} taken in frame {}", r.start, r.end - r.start, frame->second)
                      : std::format("{:#x}+{:#x}", r.start, r.end - r.start));
  }
  std::reverse(met.begin(), met.end());
  return join(met, ", ");
}

bool any_taken() noexcept { return g_any_taken.load(std::memory_order_acquire); }

std::array<u64, kCounts> counts_of(usize base, usize len) {
  const std::shared_lock guard(g_regions_lock);
  const Counts* c = &g_outside;
  if (len != 0) {
    c = nullptr;
    for (const Region& r : g_regions)
      if (r.base == base && r.len == len) c = &r.counts;
  }
  std::array<u64, kCounts> out{};
  if (c != nullptr)
    for (usize i = 0; i < kCounts; ++i) out[i] = (*c)[i].load(kRelaxed);
  return out;
}

void reset() {
  {
    const std::unique_lock guard(g_regions_lock);
    g_regions.clear();
    for (auto& c : g_outside) c.store(0, kRelaxed);
    const Range none{};
    g_exec_read_fast.publish(&none, 0);
    g_graphics_heap_fast.publish(&none, 0);
  }
  {
    const std::unique_lock guard(g_owned.lock);
    g_owned.table = OwnedTable{};
    g_owned.fast.publish(g_owned.table);
    const std::lock_guard frames(g_taken_frame_lock);
    g_taken_frame.clear();
  }
  for (RangeSet<kHeapInline>* set : {&g_wc_heaps, &g_coherent, &g_committed}) {
    const std::unique_lock guard(set->lock);
    set->count.store(0, std::memory_order_release);
    set->overflow.clear();
  }
  g_any_taken.store(false, std::memory_order_release);
  for (auto& v : g_taken_now) v.store(0, kRelaxed);
  g_pool_placements.store(0, kRelaxed);
  g_reserved.store(0, kRelaxed);
  for (auto& v : g_refused) v.store(0, kRelaxed);
  g_window_reads_taken.store(0, kRelaxed);
  for (auto& v : g_stale) v.store(0, kRelaxed);
  {
    const std::lock_guard guard(g_stale_at_lock);
    g_stale_at.clear();
  }
  g_table_said.store(0, kRelaxed);
}

}  // namespace detail

void set_regions_hooks(const RegionsHooks& hooks) noexcept {
  const std::lock_guard guard(g_hooks_lock);
  g_hooks = hooks;
}

RegionsHooks regions_hooks() noexcept {
  const std::lock_guard guard(g_hooks_lock);
  return g_hooks;
}

void mapped_pages_from(MappedPages pages) noexcept {
  MappedPages none = nullptr;
  g_mapped_pages.compare_exchange_strong(none, pages, std::memory_order_acq_rel);
}

std::optional<std::vector<MappedPage>> pool_pages(usize from, usize to) {
  const MappedPages ask = g_mapped_pages.load(std::memory_order_acquire);
  if (ask == nullptr) return std::nullopt;
  std::vector<MappedPage> pages;
  if (!ask(from, to, pages)) return std::nullopt;
  return pages;
}

void reserved(usize base, usize len, u32 kind, u64 flags, u32 protect, bool title_placed) {
  if (len == 0) return;
  g_reserved.fetch_add(1, kRelaxed);
  own(base, len, kind, flags, protect, title_placed);
  wc_heap(base, len, kind, flags, protect);
  coherent(base, len, protect);
  committed_heap(base, len, kind, flags, protect);
  const std::unique_lock guard(g_regions_lock);
  const auto same = std::find_if(g_regions.begin(), g_regions.end(),
                                 [&](const Region& r) { return r.base == base && r.len == len; });
  if (same != g_regions.end()) {
    same->kind = kind;
    same->flags = flags;
    same->protect = protect;
  } else {
    g_regions.emplace_back(base, len, kind, flags, protect);
  }
  detail::publish_exec_read(g_exec_read_fast, g_regions);
  detail::publish_graphics_heap(g_graphics_heap_fast, g_regions);
}

bool in_wc_heap(usize at, usize len) noexcept { return g_wc_heaps.contains(at, len); }
bool meets_wc_heap(usize at, usize len) noexcept { return g_wc_heaps.meets(at, len); }
bool is_wc_heap(u32 kind, u64 flags, u32 protect) noexcept { return kWcHeap.is(kind, flags, protect); }
bool in_coherent(usize at, usize len) noexcept { return g_coherent.contains(at, len); }
bool in_committed_heap(usize at, usize len) noexcept { return g_committed.contains(at, len); }

bool owned(usize at, usize len) noexcept { return g_owned.owned(at, len); }
bool touches_owned(usize at, usize len) noexcept { return g_owned.touches_owned(at, len); }
bool touches_taken(usize at, usize len) noexcept { return g_owned.touches_taken(at, len); }
bool in_taken(usize at, usize len) noexcept { return g_owned.in_taken(at, len); }
std::vector<usize> taken_meeting(usize at, usize len) { return g_owned.taken_meeting(at, len); }

bool take(usize start, usize len) {
  if (len == 0 || len > ~usize{0} - start) return false;
  const usize end = start + len;
  const std::unique_lock guard(g_owned.lock);
  if (!g_owned.table.insert_taken(start, end)) return false;
  {
    const std::lock_guard frames(g_taken_frame_lock);
    g_taken_frame[start] = frame::current();
  }
  g_taken_now[0].fetch_add(1, kRelaxed);
  g_taken_now[1].fetch_add(len, kRelaxed);
  g_owned.fast.publish(g_owned.table);
  g_any_taken.store(true, std::memory_order_release);
  return true;
}

bool untake(usize start) {
  const std::unique_lock guard(g_owned.lock);
  const auto end = g_owned.table.remove_taken(start);
  if (!end) return false;
  {
    const std::lock_guard frames(g_taken_frame_lock);
    g_taken_frame.erase(start);
  }
  const u64 left = g_taken_now[0].fetch_sub(1, kRelaxed) - 1;
  g_taken_now[1].fetch_sub(*end - start, kRelaxed);
  g_owned.fast.publish(g_owned.table);
  if (left == 0) g_any_taken.store(false, std::memory_order_release);
  return true;
}

std::array<u64, 2> taken_now() noexcept { return {g_taken_now[0].load(kRelaxed), g_taken_now[1].load(kRelaxed)}; }
std::vector<Range> pool_ranges() { return g_owned.pool_ranges(); }
u64 pool_placements() noexcept { return g_pool_placements.load(kRelaxed); }
std::optional<Range> pool_range_of(usize address) noexcept { return g_owned.pool_range_of(address); }

bool in_execute_read(usize at, usize len) {
  const usize end = saturating_end(at, std::max<usize>(len, 1));
  if (const auto hit = g_exec_read_fast.contains_range(at, end, true)) return *hit;
  const std::shared_lock guard(g_regions_lock);
  return detail::in_execute_read_slow(g_regions, at, end);
}

u64 told() noexcept { return g_reserved.load(kRelaxed); }

std::vector<Range> with_flags(u64 flags) {
  const std::shared_lock guard(g_regions_lock);
  std::vector<Range> out;
  for (const Region& r : g_regions)
    if (r.flags == flags) out.emplace_back(r.base, r.len);
  return out;
}

bool in_graphics_heap(usize at, usize end) {
  if (at >= end) return true;
  if (const auto hit = g_graphics_heap_fast.contains_range(at, end, false)) return *hit;
  std::vector<Range> regions = with_flags(kGraphicsHeap);
  std::sort(regions.begin(), regions.end());
  usize reached = at;
  for (const auto& [base, len] : regions) {
    const usize region_end = saturating_end(base, len);
    if (base <= reached && region_end > reached) reached = region_end;
  }
  return reached >= end;
}

std::vector<std::pair<u64, u64>> graphics_heap() {
  if (auto runs = g_graphics_heap_fast.copy_u64()) return std::move(*runs);
  std::vector<Range> regions = with_flags(kGraphicsHeap);
  std::sort(regions.begin(), regions.end());
  std::vector<std::pair<u64, u64>> runs;
  for (const auto& [base, len] : regions) {
    const u64 start = base;
    const u64 end = saturating_end(base, len);
    if (!runs.empty() && start <= runs.back().second)
      runs.back().second = std::max(runs.back().second, end);
    else
      runs.emplace_back(start, end);
  }
  return runs;
}

void refreshed(usize from, usize len, u64 us) {
  count(from, from + len, kRefreshes, kAsked);
  add_at(from, kRefreshUs, us);
}

void read(usize from, usize to) { count(from, to, kReads, kRead); }

void why(usize from, usize to, Why reason) {
  const std::shared_lock guard(g_regions_lock);
  usize at = from;
  while (at < to) {
    const auto [c, border] = counters(g_regions, at);
    const usize upto = std::min(border, to);
    (*c)[kWhy + static_cast<usize>(reason)].fetch_add(upto - at, kRelaxed);
    at = upto;
  }
}

void asked(usize from, u64 us) { add_at(from, kAskUs, us); }
void read_any(usize from, usize len) { count(from, from + len, kAllReads, kAllRead); }

void compared(usize from, usize len, usize written) {
  count(from, from + len, kCompares, kCompared);
  add_at(from, kWrittenBack, written);
}

void kept(usize from, usize len) { count(from, from + len, kKept, kKeptBytes); }
void unbacked(usize from, usize len) { count(from, from + len, kUnbacked, kUnbackedBytes); }

void on_card(usize dst, usize src, usize len) {
  const usize at = owned(dst, len) ? dst : src;
  count(at, at + len, kOnCard, kOnCardBytes);
}

void into(usize to, usize len) {
  if (!touches_owned(to, len)) return;
  const std::shared_lock guard(g_regions_lock);
  usize at = to;
  while (at < to + len) {
    const auto [c, border] = counters(g_regions, at);
    const usize upto = std::min(border, to + len);
    // (Only where the GPU owns the memory: the line is the pool's.)
    if (owned(at, 1)) (*c)[kInto].fetch_add(upto - at, kRelaxed);
    at = upto;
  }
}

void refused(Refused kind, usize at, usize len) {
  const usize k = static_cast<usize>(kind);
  if (g_refused[k].fetch_add(1, kRelaxed) == 0) {
    log_text(Level::Warn, kModule,
             std::format("memory the GPU owns: {} (said once; diagnostics builds count them with the reservations) "
                         "at={:#x} len={}",
                         kRefusedWords[k], at, len));
  }
}

u64 refused_count(Refused kind) noexcept { return g_refused[static_cast<usize>(kind)].load(kRelaxed); }

void window_over_taken(usize at, usize len, usize start, usize bytes, const std::source_location& asker) {
  const u64 nth = g_refused[static_cast<usize>(Refused::WindowPart)].fetch_add(1, kRelaxed) + 1;
  log_text(Level::Debug, kModule,
           std::format("memory the GPU owns: a window of title memory outside buffers is made partly over a buffer the "
                       "GPU owns (harmless unless an ask through it reads there) at={:#x} len={} window={:#x}+{:#x} "
                       "asker={} nth={}",
                       at, len, start, bytes, place(asker), nth));
}

u64 window_reads_taken() noexcept { return g_window_reads_taken.load(kRelaxed); }

void ask_reaches_taken(usize at, usize len, usize start, usize bytes, const std::source_location& asker) {
  const u64 nth = g_window_reads_taken.fetch_add(1, kRelaxed) + 1;
  if (nth <= kSaidEach || std::has_single_bit(nth)) {
    log_text(Level::Error, kModule,
             std::format("memory the GPU owns: an ask through a window of title memory outside buffers reads part of a "
                         "buffer the GPU owns: it gets title memory's bytes there, not what the GPU holds (the first "
                         "16 said, then each that doubles the count) at={:#x} len={} window={:#x}+{:#x} asker={} "
                         "nth={} frame={} buffers={}",
                         at, len, start, bytes, place(asker), nth, frame::current(), detail::taken_met(at, len)));
  }
}

std::array<u64, 4> stale(bool take_frame) noexcept {
  return {g_stale[0].load(kRelaxed), g_stale[1].load(kRelaxed),
          take_frame ? g_stale[2].exchange(0, kRelaxed) : g_stale[2].load(kRelaxed),
          take_frame ? g_stale[3].exchange(0, kRelaxed) : g_stale[3].load(kRelaxed)};
}

void stale_read(usize at, usize len, const std::source_location& from) {
  g_stale[0].fetch_add(1, kRelaxed);
  g_stale[1].fetch_add(len, kRelaxed);
  g_stale[2].fetch_add(1, kRelaxed);
  g_stale[3].fetch_add(len, kRelaxed);
  u64 nth = 1;
  {
    const std::lock_guard guard(g_stale_at_lock);
    const auto same = std::find_if(g_stale_at.begin(), g_stale_at.end(), [&](const StaleAt& e) {
      return e.at.file_name() == from.file_name() && e.at.line() == from.line() && e.at.column() == from.column();
    });
    if (same != g_stale_at.end()) {
      same->reads += 1;
      same->bytes += len;
      nth = same->reads;
    } else {
      g_stale_at.push_back({from, 1, len});
    }
  }
  if (nth <= kSaidEach || std::has_single_bit(nth)) {
    log_text(Level::Error, kModule,
             std::format("title memory read inside a buffer the GPU owns: the bytes there are not what the GPU holds "
                         "(a reader's first 16 said, then each that doubles its count) at={:#x} len={} reader={} "
                         "nth={} frame={} buffers={}",
                         at, len, place(from), nth, frame::current(), detail::taken_met(at, len)));
  }
}

std::vector<StaleReader> stale_readers() {
  std::vector<StaleReader> out;
  {
    const std::lock_guard guard(g_stale_at_lock);
    for (const StaleAt& e : g_stale_at) out.push_back({place(e.at), e.reads, e.bytes});
  }
  std::stable_sort(out.begin(), out.end(), [](const StaleReader& a, const StaleReader& b) { return a.bytes > b.bytes; });
  return out;
}

void log(f64 frames) {
  const std::shared_lock guard(g_regions_lock);
  if (g_table_said.exchange(g_regions.size(), kRelaxed) != g_regions.size()) {
    log_text(Level::Debug, kModule,
             std::format("  the title's reservations: {} (an address belongs to the smallest that holds it)",
                         g_regions.size()));
    std::vector<const Region*> all;
    for (const Region& r : g_regions) all.push_back(&r);
    std::stable_sort(all.begin(), all.end(), [](const Region* a, const Region* b) {
      return a->base != b->base ? a->base < b->base : a->len > b->len;
    });
    for (const Region* r : all) {
      log_text(Level::Debug, kModule,
               std::format("  reservation {:#x}+{:#x} ({:.1f} MB): allocation type {:#x}, XMem flags {:#x}, protection "
                           "{:#x} ({})",
                           r->base, r->len, static_cast<f64>(r->len) / 1e6, r->kind, r->flags, r->protect,
                           detail::words(r->flags, r->protect)));
    }
  }
  using Row = std::pair<std::string, std::array<f64, kCounts>>;
  const auto take = [frames](Counts& c) {
    std::array<f64, kCounts> out{};
    for (usize i = 0; i < kCounts; ++i) out[i] = static_cast<f64>(c[i].exchange(0, kRelaxed)) / frames;
    return out;
  };
  std::vector<Row> rows;
  for (Region& r : g_regions) {
    rows.emplace_back(std::format("{:#x}+{:#x} (flags {:#x}, protection {:#x}: {})", r.base, r.len, r.flags, r.protect,
                                  detail::words(r.flags, r.protect)),
                      take(r.counts));
  }
  rows.emplace_back("none (memory in no reservation)", take(g_outside));
  std::erase_if(rows, [](const Row& row) {
    return std::none_of(row.second.begin(), row.second.end(), [](f64 v) { return v > 0.0; });
  });
  std::stable_sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.second[kAllRead] > b.second[kAllRead]; });
  const auto sum = [&rows](Count i) {
    f64 total = 0.0;
    for (const Row& row : rows) total += row.second[i];
    return total;
  };
  log_text(Level::Debug, kModule,
           std::format("  title memory by the title's reservations, per frame: {:.0f} refreshes of buffers' host copies "
                       "asked about {:.1f} MB in {:.1f} ms; {:.1f} MB read into those copies in {:.0f} reads; {:.1f} "
                       "MB read for any purpose in {:.0f} reads; {:.1f} MB compared after submissions in {:.0f} "
                       "ranges, {:.2f} MB of it written back (bytes are split at the reservations' borders; a "
                       "refresh's time and a range's written-back bytes go where it starts)",
                       sum(kRefreshes), sum(kAsked) / 1e6, sum(kRefreshUs) / 1e3, sum(kRead) / 1e6, sum(kReads),
                       sum(kAllRead) / 1e6, sum(kAllReads), sum(kCompared) / 1e6, sum(kCompares),
                       sum(kWrittenBack) / 1e6));
  for (const auto& [name, c] : rows) {
    log_text(Level::Debug, kModule,
             std::format("  by reservation {}: {:.0f} refreshes asked about {:.1f} MB in {:.1f} ms; {:.2f} MB read "
                         "into copies in {:.0f} reads; {:.2f} MB read for any purpose in {:.0f} reads; {:.2f} MB "
                         "compared in {:.0f} ranges, {:.3f} MB written back",
                         name, c[kRefreshes], c[kAsked] / 1e6, c[kRefreshUs] / 1e3, c[kRead] / 1e6, c[kReads],
                         c[kAllRead] / 1e6, c[kAllReads], c[kCompared] / 1e6, c[kCompares], c[kWrittenBack] / 1e6));
    f64 given = 0.0;
    for (usize i = 0; i < kWhys; ++i) given += c[kWhy + i];
    if (c[kRead] > 0.0 || c[kAskUs] > 0.0) {
      std::vector<std::string> whys;
      for (usize i = 0; i < kWhys; ++i)
        if (c[kWhy + i] > 0.0) whys.push_back(std::format("{} {:.2f} MB", kWhyWords[i], c[kWhy + i] / 1e6));
      log_text(Level::Debug, kModule,
               std::format("    its refreshes asked what was written for {:.1f} ms; read into copies because: {}; no "
                           "reason given {:.2f} MB",
                           c[kAskUs] / 1e3, whys.empty() ? std::string("nothing") : join(whys, ", "),
                           std::max(c[kRead] - given, 0.0) / 1e6));
    }
    bool any_owned = false;
    for (usize i = kKept; i <= kInto; ++i) any_owned = any_owned || c[i] > 0.0;
    if (any_owned) {
      log_text(Level::Debug, kModule,
               std::format("    owned by the GPU: {:.0f} refreshes of its host copies not made ({:.1f} MB asked); "
                           "{:.0f} ranges shaders may write not compared ({:.1f} MB); {:.1f} of the title's copies "
                           "done on the card between host copies ({:.2f} MB); {:.3f} MB written into its title "
                           "memory by copies done there",
                           c[kKept], c[kKeptBytes] / 1e6, c[kUnbacked], c[kUnbackedBytes] / 1e6, c[kOnCard],
                           c[kOnCardBytes] / 1e6, c[kInto] / 1e6));
    }
  }
  std::vector<std::string> pools;
  {
    const std::shared_lock owned_guard(g_owned.lock);
    for (const auto& [s, v] : g_owned.table.map)
      if (v.owner == Owner::Pool) pools.push_back(std::format("{:#x}+{:#x}", s, v.end - s));
  }
  RegionsHooks hooks;
  {
    const std::lock_guard hooks_guard(g_hooks_lock);
    hooks = g_hooks;
  }
  const std::array<u64, 3> copies = hooks.owned_copies != nullptr ? hooks.owned_copies() : std::array<u64, 3>{};
  std::vector<std::string> went;
  for (usize i = 0; i < 9; ++i) {
    const u64 n = g_refused[i].load(kRelaxed);
    if (n > 0) went.push_back(std::format("{} {}", n, kRefusedWords[i]));
  }
  const auto [taken, taken_bytes] = taken_now();
  log_text(Level::Debug, kModule,
           std::format("  memory the GPU owns: {} alias pool ranges ({}) and {} taken buffers of the write-combined heap "
                       "({:.1f} MB); {} host copies alive in the card's memory ({:.1f} MB), {} of them windows "
                       "outside buffers; since the start: {}",
                       pools.size(), join(pools, ", "), taken, static_cast<f64>(taken_bytes) / 1e6, copies[0],
                       static_cast<f64>(copies[1]) / 1e6, copies[2],
                       went.empty() ? std::string("nothing went through title memory") : join(went, "; ")));
  if (g_any_taken.load(kRelaxed) || g_stale[0].load(kRelaxed) > 0) {
    const std::array<u64, 4> now = stale(true);
    const std::vector<StaleReader> readers = stale_readers();
    std::vector<std::string> said;
    for (usize i = 0; i < readers.size() && i < 12; ++i)
      said.push_back(std::format("{} {} reads {:.2f} MB", readers[i].at, readers[i].reads,
                                 static_cast<f64>(readers[i].bytes) / 1e6));
    log_text(Level::Debug, kModule,
             std::format("  memory the GPU owns, title memory read inside taken buffers by readers with no path to the "
                         "card (stale bytes): per frame {:.1f} reads, {:.3f} MB; since the start {} reads, {:.2f} MB; "
                         "by reader: {}",
                         static_cast<f64>(now[2]) / frames, static_cast<f64>(now[3]) / 1e6 / frames, now[0],
                         static_cast<f64>(now[1]) / 1e6, said.empty() ? std::string("none") : join(said, ", ")));
  }
}

}  // namespace larp::gpu::regions
