// Port of apps/larp heap_events.rs (see heap_events.h). The hooks are the
// Rust's, in its order, with its log lines; a function's comment says what
// it stands in place of.
#include "heap_events.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <condition_variable>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "larp/core/log.h"

#if defined(LARP_GPU_LAYER)
#include "larp/ffi/gpu_rust.h"
#include "larp/ffi/gpu_rust_heap.h"
#include "layer_cpp.h"
#endif

namespace larp::app::heap_events {

namespace {

using game::hooks::Function;
using game::hooks::HeapEvents;
using game::hooks::ViewItems;

constexpr const char* kModule = "larp::heap_events";

// ---- the feed ----

#if defined(LARP_GPU_LAYER)
void rust_written(uptr address, usize len, Event event) {
  LARP_RS(heapfeed_written)(address, len, static_cast<u8>(event));
}
void rust_cards_own(std::span<const Range> ranges) {
  static_assert(sizeof(Range) == sizeof(larp_rs_heap_range_t));
  std::vector<larp_rs_heap_range_t> own;
  own.reserve(ranges.size());
  for (const Range& r : ranges) own.push_back({r.from, r.to});
  LARP_RS(heapfeed_cards_own)(own.data(), own.size());
}
void rust_regions(std::span<const Region> regions) {
  std::vector<larp_rs_heap_region_t> named;
  named.reserve(regions.size());
  for (const Region& r : regions)
    named.push_back({reinterpret_cast<const uint8_t*>(r.name.data()), r.name.size(), r.from, r.to});
  LARP_RS(heapfeed_regions)(named.data(), named.size());
}
#if defined(LARP_DIAGNOSTICS) && defined(LARP_RUST_GPU_DIAGNOSTICS)
void rust_table(usize place, uptr material, uptr table, u64 base, std::span<const u32> slots) {
  larp_rs_tableslots_table(place, material, table, base, slots.data(), slots.size());
}
#endif

constinit Feed g_feed{
    .on = [] { return LARP_RS(heapfeed_on)(); },
    .written = &rust_written,
    .cards_own = &rust_cards_own,
    .regions = &rust_regions,
    .transient_pool = [](uptr from, uptr to) { LARP_RS(heapfeed_transient_pool)(from, to); },
    .flipped = [] { LARP_RS(heapfeed_flipped)(); },
    .hooked = [] { LARP_RS(heapfeed_hooked)(); },
    .frame_built = [] { LARP_RS(reflex_frame_built)(); },
#if defined(LARP_DIAGNOSTICS) && defined(LARP_RUST_GPU_DIAGNOSTICS)
    .table = &rust_table,
#else
    .table = nullptr,
#endif
};
#else
constinit Feed g_feed{};
#endif

bool feed_on() { return g_feed.on != nullptr && g_feed.on(); }
void written(uptr address, usize len, Event event) { g_feed.written(address, len, event); }

// ---- the table, the originals, the counts ----

// The build's table and the image's base, set before the first detour is
// placed.
constinit const HeapEvents* g_table = nullptr;
constinit uptr g_image = 0;

// The functions as they were, one per hook, by the indices below.
constinit std::array<std::atomic<uptr>, 18> g_originals{};
constexpr usize kWriteback = 0;
constexpr usize kFlip = 1;
constexpr usize kEnqueueLists = 2;
constexpr usize kEnqueueBatch = 3;
constexpr usize kKick = 4;
constexpr usize kKickAsync = 5;
constexpr usize kEndPhaseSubmit = 6;
constexpr usize kMaterialCreate = 7;
constexpr usize kMaterialSetParam = 8;
constexpr usize kMaterialSetTexture = 9;
constexpr usize kMaterialRebuildTextures = 10;
constexpr usize kMaterialBind = 11;
constexpr usize kRecordRebuild = 12;
constexpr usize kDrawpacketBuild = 13;
constexpr usize kDiscardBatch = 14;
constexpr usize kViewFinish = 15;
constexpr usize kMaterialCopyParam = 16;
#if defined(LARP_DIAGNOSTICS)
constexpr usize kHitRecord = 17;
#endif

// Slot `row` holds the function as it was, of type `F` (stored by the detour
// before the hook could be reached).
template <class F>
F original(usize row) noexcept {
  return reinterpret_cast<F>(g_originals[row].load(std::memory_order_acquire));
}

// A field of a title structure (any alignment).
template <class T>
T load(uptr address) noexcept {
  T value;
  std::memcpy(&value, reinterpret_cast<const void*>(address), sizeof value);
  return value;
}

// A title global, which other threads may store meanwhile (a single aligned
// load).
template <class T>
T global(uptr address) noexcept {
  return *reinterpret_cast<const volatile T*>(address);
}

// What the detours saw that the reading of the title's code says does not
// happen, since the start, by detail's indices: a walk of a page chain longer
// than the pool has pages (stopped there); a page or a kept cursor outside
// the transient pool or its page (not marked); a page's mark below its
// cursor, so of an earlier lifetime of the page (ignored); the bytes by which
// a context's cursor at the nested enqueue of a kick and of an end of phase
// stood below its cursor at the outer entry less the trim; the transient
// bytes allocated inside an async kick. And how often a material's bind
// ended while a setter of material instances ran on another thread, and of
// those how often the setter was of the bound material, so that the bind
// waited for it (setters_done).
constinit std::array<std::atomic<u64>, 8> g_seen{};

using detail::kAsyncKickAllocated;
using detail::kBindWaited;
using detail::kBindWhileSetting;
using detail::kEndPhaseBelowTrim;
using detail::kKickBelowTrim;
using detail::kOutside;
using detail::kStaleMark;
using detail::kWalkStopped;
using detail::PageState;

void seen(usize what, u64 n) noexcept { g_seen[what].fetch_add(n, std::memory_order_relaxed); }

// The flips between two lines of the counts.
constexpr u64 kFlipsPerLine = 300;
constinit std::atomic<u64> g_flips{0};

// A walk's bound where the title gives none (the entries of a batch, and the
// pages before the pool is known): a guard against a wrong offset on a title
// thread, far above what a batch holds.
constexpr usize kWalkGuard = usize{1} << 16;

// The transient pool as `transient_pool_init` made it, and per page the
// cursor its holder had at its last kick (0: none since its last release).
struct Pool {
  uptr base;
  usize page;
  usize count;
  std::unique_ptr<std::atomic<uptr>[]> marks;

  // The mark of the page at `memory`, if it is a page of the pool.
  std::atomic<uptr>* mark(uptr memory) const noexcept {
    const uptr offset = memory - base;
    if (offset % page != 0) return nullptr;
    const usize index = offset / page;
    return index < count ? &marks[index] : nullptr;
  }
};

std::atomic<uptr>* mark_of(const Pool* pool, uptr memory) noexcept {
  return pool != nullptr ? pool->mark(memory) : nullptr;
}

// The detours' own state: how far each frame heap's write-back job went (per
// heap of FrameHeapGlobals::written_back, the base it wrote back from and the
// end of its range; (0, 0) none since the last flip), and the transient
// pages' marks. The job writes on its thread and the flip reads on the update
// thread; a page's mark is set by its context's thread at a kick and taken by
// the enqueuing or discarding thread at its release, which follows the page's
// retirement. The enqueues and the discard are the only releases of a page to
// the free list.
std::mutex g_heaps_mu;
constinit std::array<std::pair<uptr, uptr>, 3> g_heaps{};
constinit std::atomic<Pool*> g_pool{nullptr};

// The write-back job wrote heap `i` back from its base to `end`.
void job_wrote(usize i, uptr base, uptr end) {
  std::lock_guard lock(g_heaps_mu);
  g_heaps[i] = {base, end};
}

// Where the job's range of heap `i` ended, if it was of the buffer at `base`;
// forgotten either way (the flip moves the heap on).
std::optional<uptr> job_end(usize i, uptr base) {
  std::pair<uptr, uptr> was;
  {
    std::lock_guard lock(g_heaps_mu);
    was = std::exchange(g_heaps[i], {0, 0});
  }
  if (was.first == base && base != 0) return was.second;
  return std::nullopt;
}

// The transient pool, once the title has made it.
const Pool* pool_of(const HeapEvents& t, uptr image) {
  if (const Pool* pool = g_pool.load(std::memory_order_acquire)) return pool;
  const auto& tp = t.transient;
  // The title's globals, aligned, in its mapped image; written once by
  // `transient_pool_init` before any page is handed out.
  const uptr base = global<uptr>(image + tp.pool_base);
  const usize page = global<u32>(image + tp.page_size);
  const usize count = global<u32>(image + tp.page_count);
  if (base == 0 || page == 0 || count == 0) return nullptr;
  auto made = std::make_unique<Pool>();
  made->base = base;
  made->page = page;
  made->count = count;
  made->marks = std::make_unique<std::atomic<uptr>[]>(count);
  for (usize i = 0; i < count; ++i) made->marks[i].store(0, std::memory_order_relaxed);
  Pool* expected = nullptr;
  if (g_pool.compare_exchange_strong(expected, made.get(), std::memory_order_acq_rel)) return made.release();
  return expected;  // another thread's, made meanwhile
}

// ---- the frame heaps ----

// In place of `xmem_cache_writeback_range(address, len)`: the range is
// final; a range from the current base of a heap the job writes back is the
// job's (no other writer starts there), and its end is that heap's mark. Then
// the function.
u64 written_back(uptr address, usize len) {
  const auto fn = original<u64 (*)(uptr, usize)>(kWriteback);
  if (!feed_on()) return fn(address, len);
  if (const HeapEvents* t = g_table) {
    const uptr image = g_image;
    if (len > 0) written(address, len, Event::WriteBack);
    const auto& f = t->frame_heaps;
    for (usize i = 0; i < f.written_back.size(); ++i) {
      // The title's global, eight bytes per heap.
      const uptr base = global<uptr>(image + f.base + sizeof(u64) * f.written_back[i]);
      if (base != 0 && base == address) job_wrote(i, base, address + len);
    }
  }
  return fn(address, len);
}

// The names of the frame heaps' buffers, by heap and buffer slot, for the
// check's report.
constexpr std::string_view kFrameHeapBuffers[6][3] = {
    {"frame heap 0, buffer 0", "frame heap 0, buffer 1", "frame heap 0, buffer 2"},
    {"frame heap 1, buffer 0", "frame heap 1, buffer 1", "frame heap 1, buffer 2"},
    {"frame heap 2, buffer 0", "frame heap 2, buffer 1", "frame heap 2, buffer 2"},
    {"frame heap 3, buffer 0", "frame heap 3, buffer 1", "frame heap 3, buffer 2"},
    {"frame heap 4, buffer 0", "frame heap 4, buffer 1", "frame heap 4, buffer 2"},
    {"frame heap 5, buffer 0", "frame heap 5, buffer 1", "frame heap 5, buffer 2"},
};

// `t` is the table of the image at `image`, whose frame heaps and pool are
// laid out.
void flip_ranges(const HeapEvents& t, uptr image) {
  const auto& f = t.frame_heaps;
  for (usize i = 0; i < f.written_back.size(); ++i) {
    const usize heap = f.written_back[i];
    // Eight bytes per heap each; the state's low dword is the bottom cursor.
    const uptr base = global<uptr>(image + f.base + sizeof(u64) * heap);
    const u64 state = global<u64>(image + f.state + sizeof(u64) * heap);
    const uptr start = job_end(i, base).value_or(base);
    const uptr end = base + static_cast<u32>(state);
    if (base != 0 && end > start) written(start, end - start, Event::Flip);
  }
  std::vector<Range> cards;
  cards.reserve(f.cards.size() * f.buffer_slots);
  for (const usize heap : f.cards) {
    // A u32 per heap each and the heap's buffer slots.
    const usize count = std::min<usize>(global<u32>(image + f.counts + sizeof(u32) * heap), f.buffer_slots);
    const usize size = global<u32>(image + f.sizes + sizeof(u32) * heap);
    for (usize slot = 0; slot < count; ++slot) {
      const uptr buffer = global<uptr>(image + f.buffers + f.buffer_stride * heap + sizeof(u64) * slot);
      if (buffer != 0 && size != 0) cards.push_back({buffer, buffer + size});
    }
  }
  g_feed.cards_own(cards);
  // The heap's parts by name, for the check's report: every buffer of frame
  // heaps 1 to 5 and the gpupool region.
  std::vector<Region> parts;
  parts.reserve(std::size(kFrameHeapBuffers) * f.buffer_slots + 1);
  for (usize heap = 1; heap < std::size(kFrameHeapBuffers); ++heap) {
    const usize count = std::min<usize>(global<u32>(image + f.counts + sizeof(u32) * heap), f.buffer_slots);
    const usize size = global<u32>(image + f.sizes + sizeof(u32) * heap);
    for (usize slot = 0; slot < std::min<usize>(count, std::size(kFrameHeapBuffers[heap])); ++slot) {
      const uptr buffer = global<uptr>(image + f.buffers + f.buffer_stride * heap + sizeof(u64) * slot);
      if (buffer != 0 && size != 0) parts.push_back({kFrameHeapBuffers[heap][slot], buffer, buffer + size});
    }
  }
  // The gpupool region's address and size.
  {
    const uptr pool = global<uptr>(image + f.gpupool);
    const usize bytes = static_cast<usize>(global<u64>(image + f.gpupool_size));
    if (pool != 0 && bytes != 0) parts.push_back({"the gpupool region", pool, pool + bytes});
  }
  g_feed.regions(parts);
  const auto& tp = t.transient;
  const uptr pool = global<uptr>(image + tp.pool_base);
  const usize bytes = static_cast<usize>(global<u64>(image + tp.pool_size));
  g_feed.transient_pool(pool, pool + bytes);
  g_feed.flipped();
}

// The line of what the detours saw.
void print_seen() {
  if (log_cap() < Level::Debug) return;
  log_text(Level::Debug, kModule, detail::seen_line());
}

// In place of `frameheap_flip()`: before the function, the bottom-up ranges
// of heaps 1 to 3 that the job did not write back (from its mark, or from the
// base without one, to the bottom cursor), the buffers of heaps 4 and 5 as
// the card's own, the transient pool, and the flip.
u64 flipping() {
  const auto fn = original<u64 (*)()>(kFlip);
  // The tick's frame is built: its number goes to the render thread.
  if (g_feed.frame_built != nullptr) g_feed.frame_built();
  if (!feed_on()) return fn();
  if (const HeapEvents* t = g_table) {
    // The table's globals of this image; the flip runs on the update thread
    // with the render thread idle, so each heap's base and cursors are those
    // of the ending frame.
    flip_ranges(*t, g_image);
    const u64 flips = g_flips.fetch_add(1, std::memory_order_relaxed) + 1;
    if (flips % kFlipsPerLine == 0) print_seen();
  }
  return fn();
}

// ---- the transient pool's pages ----

// Each page on one chain of a batch's entries: the chain whose head is at
// `head_at` of an entry and whose link is at `next_at` of a page record;
// `each(pool, memory, page size)`.
//
// `batch` is a submit batch the title passed to an enqueue or a discard,
// alive for the call, laid out as the table says; the two offsets are those
// of one of an entry's page chains.
template <class Each>
void walk_pages(const HeapEvents& t, uptr image, uptr batch, usize head_at, usize next_at, Each&& each) {
  const auto& tp = t.transient;
  const Pool* pool = pool_of(t, image);
  const usize page = pool != nullptr ? pool->page : static_cast<usize>(global<u32>(image + tp.page_size));
  if (batch == 0 || page == 0) return;
  // A page is on one chain at a time.
  const usize most = pool != nullptr ? pool->count : kWalkGuard;
  usize entries = 0, pages = 0;
  // The batch's entries and their page chains, each ending at 0, every link
  // read only when not 0.
  uptr entry = load<uptr>(batch + tp.batch_entries_at);
  while (entry != 0) {
    if (++entries > kWalkGuard) {
      seen(kWalkStopped, 1);
      return;
    }
    uptr record = load<uptr>(entry + head_at);
    while (record != 0) {
      if (++pages > most) {
        seen(kWalkStopped, 1);
        return;
      }
      each(pool, load<uptr>(record + tp.page_memory_at), page);
      record = load<uptr>(record + next_at);
    }
    entry = load<uptr>(entry + tp.entry_next_at);
  }
}

// Each page on the freed chains of a batch's entries, the pages the title
// releases with the batch.
template <class Each>
void walk_freed(const HeapEvents& t, uptr image, uptr batch, Each&& each) {
  const auto& tp = t.transient;
  walk_pages(t, image, batch, tp.entry_freed_at, tp.page_next_at, std::forward<Each>(each));
}

// One released page at `memory`, `page` bytes.
void release_page(const Pool* pool, uptr memory, usize page) {
  if (memory == 0) {
    seen(kOutside, 1);
    return;
  }
  const uptr end = memory + page;
  uptr mark = 0;
  if (std::atomic<uptr>* m = mark_of(pool, memory)) {
    mark = m->exchange(0, std::memory_order_acq_rel);
  } else {
    seen(kOutside, 1);
  }
  uptr top = end;
  if (mark != 0) {
    if (mark >= memory && mark <= end) {
      top = mark;
    } else {
      seen(kStaleMark, 1);
    }
  }
  if (top > memory) written(memory, top - memory, Event::TransientRelease);
}

// The pages on the freed chains of a batch's entries are final: each goes up
// whole, or below its mark if it was kicked (the bytes above went up at the
// kicks), and its mark is forgotten.
void release_freed_pages(const HeapEvents& t, uptr image, uptr batch) { walk_freed(t, image, batch, &release_page); }

// What a keep-enqueue's context holds at its nested enqueue: its kept page's
// memory (0: none), and the page it kept at its keep-enqueue before with the
// cursor it had there, if it has left that page since.
struct Held {
  uptr kept = 0;
  std::optional<std::pair<uptr, uptr>> left;
};

// Per context (its page state's address): the page it kept at its last
// keep-enqueue of the graphics queue and its cursor there, which is that
// page's mark until the page is released.
std::mutex g_last_kept_mu;
std::map<uptr, std::pair<uptr, uptr>>& last_kept() {
  static auto* const map = new std::map<uptr, std::pair<uptr, uptr>>();  // never destroyed: title threads outlive main
  return *map;
}

// The pages a batch of the graphics queue names, at its enqueue. Its freed
// pages are final (release_freed). So are the pages its context retired and
// still holds: a context changes page when the current one is full and drops
// only its own reference to the old one (`transient_alloc_new_page`), while
// every constants block bound from it keeps one until its slot is bound again
// or the context closes (`gctx_release_slot_page_refs`, which no kick calls).
// Such a page is on no freed chain and is not the kept page, and the lists a
// kick enqueues read it. The title names those pages at the enqueue: every
// page first taken since the context's enqueue before is on a chain of the
// batch's entries (`transient_page_take`), and the one other page written
// since then is the page kept there, which the layer knows by its mark. Each
// that is neither freed nor kept goes up, whole, or below its mark: nothing
// but the CPU writes a page of the pool, and below a retired page's last
// cursor lie bytes no list of this lifetime reads. Its release later sends it
// again.
void enqueue_batch_pages(const HeapEvents& t, uptr image, uptr batch, const Held& held) {
  const auto& tp = t.transient;
  std::vector<uptr> freed;
  walk_freed(t, image, batch, [&](const Pool* pool, uptr memory, usize page) {
    freed.push_back(memory);
    release_page(pool, memory, page);
  });
  walk_pages(t, image, batch, tp.entry_taken_at, tp.page_next_taken_at, [&](const Pool*, uptr memory, usize page) {
    if (memory != 0 && memory != held.kept && std::find(freed.begin(), freed.end(), memory) == freed.end())
      written(memory, page, Event::TransientRetired);
  });
  // The page kept at the keep-enqueue before, left since and not released
  // with this batch (its mark is still that cursor).
  if (held.left) {
    const auto [memory, cursor] = *held.left;
    if (cursor > memory) {
      if (const std::atomic<uptr>* mark = mark_of(pool_of(t, image), memory);
          mark != nullptr && mark->load(std::memory_order_acquire) == cursor)
        written(memory, cursor - memory, Event::TransientRetired);
    }
  }
}

// `cmdbuf` is a context's page state, laid out as `t` says.
PageState page_state(const HeapEvents& t, uptr cmdbuf) noexcept {
  const auto& tp = t.transient;
  // The record's memory read only when there is a record.
  const uptr record = load<uptr>(cmdbuf + tp.page_at);
  return PageState{
      .record = record,
      .memory = record == 0 ? 0 : load<uptr>(record + tp.page_memory_at),
      .cursor = load<uptr>(cmdbuf + tp.cursor_at),
      .left = load<u32>(cmdbuf + tp.left_at),
  };
}

// The kept page of `cmdbuf` as it stands: from its cursor up to its mark, or
// to its end without one, is final, and the mark moves to the cursor. The
// state read, if the context has a page in the pool.
std::optional<PageState> kept_page(const HeapEvents& t, uptr image, uptr cmdbuf) {
  const PageState state = page_state(t, cmdbuf);
  if (state.record == 0) return std::nullopt;
  const Pool* pool = pool_of(t, image);
  if (pool == nullptr) return std::nullopt;
  const uptr end = state.memory + pool->page;
  if (state.memory == 0 || !(state.cursor >= state.memory && state.cursor <= end)) {
    seen(kOutside, 1);
    return std::nullopt;
  }
  // A page outside the pool has no mark: its kicks and its release each tell
  // it whole.
  uptr previous = 0;
  if (std::atomic<uptr>* mark = pool->mark(state.memory)) {
    previous = mark->exchange(state.cursor, std::memory_order_acq_rel);
  } else {
    seen(kOutside, 1);
  }
  uptr top = end;
  if (previous != 0) {
    if (previous >= state.cursor && previous <= end) {
      top = previous;
    } else {
      seen(kStaleMark, 1);
    }
  }
  if (top > state.cursor) written(state.cursor, top - state.cursor, Event::TransientKick);
  return state;
}

// A keep-enqueue of the graphics queue running on this thread: its context's
// page state, that state at the outer function's entry, and the count for the
// cursor's fall beyond the trim.
struct Keeping {
  uptr cmdbuf;
  PageState entry;
  usize below_trim;
};

// The keep-enqueue this thread is in, until the nested enqueue takes it or
// the outer function returns.
thread_local constinit std::optional<Keeping> t_keeping;

// The note of a keep-enqueue, cleared when the outer function returns.
class KeepNote {
 public:
  KeepNote() = default;
  KeepNote(const KeepNote&) = delete;
  KeepNote& operator=(const KeepNote&) = delete;
  ~KeepNote() {
    if (armed_) t_keeping = before_;
  }
  // The note for a keep-enqueue of `cmdbuf` at the outer function's entry.
  void note(const HeapEvents& t, uptr cmdbuf, usize below_trim) {
    before_ = std::exchange(t_keeping, Keeping{cmdbuf, page_state(t, cmdbuf), below_trim});
    armed_ = true;
  }

 private:
  bool armed_ = false;
  std::optional<Keeping> before_;
};

// At the nested enqueue of a keep-enqueue on this thread (after the list
// close and the trim, before anything is posted): the kept page from the
// cursor as it stands now, and how far the cursor fell beyond the trim since
// the outer entry, on the same page. What the context holds, for
// enqueue_pages.
Held kept_at_enqueue(const HeapEvents& t, uptr image, const Keeping& keeping) {
  const std::optional<PageState> now = kept_page(t, image, keeping.cmdbuf);
  std::optional<std::pair<uptr, uptr>> before;
  {
    std::lock_guard lock(g_last_kept_mu);
    auto& last = last_kept();
    if (!now) {
      last.erase(keeping.cmdbuf);
      return Held{};
    }
    if (const auto it = last.find(keeping.cmdbuf); it != last.end()) {
      before = it->second;
      it->second = {now->memory, now->cursor};
    } else {
      last.emplace(keeping.cmdbuf, std::pair<uptr, uptr>{now->memory, now->cursor});
    }
  }
  if (now->record == keeping.entry.record) {
    const uptr expected = detail::trimmed(t, keeping.entry);
    if (now->cursor < expected) seen(keeping.below_trim, expected - now->cursor);
  }
  Held held;
  held.kept = now->memory;
  if (before && before->first != now->memory) held.left = before;
  return held;
}

// In place of `frame_gpuqueue_enqueue_lists(batch, ...)`: a keep-enqueue this
// thread is in reports its context's kept page; the batch's freed pages are
// final, and the pages its context retired and still holds (enqueue_pages);
// then the function.
u64 enqueueing_lists(uptr batch, uptr b, uptr c) {
  const auto fn = original<u64 (*)(uptr, uptr, uptr)>(kEnqueueLists);
  if (!feed_on()) return fn(batch, b, c);
  if (const HeapEvents* t = g_table) {
    // The context of the keep-enqueue this call is nested in, on this thread.
    Held held;
    if (const std::optional<Keeping> keeping = std::exchange(t_keeping, std::nullopt))
      held = kept_at_enqueue(*t, g_image, *keeping);
    // The batch the title passed, alive for this call.
    enqueue_batch_pages(*t, g_image, batch, held);
  }
  return fn(batch, b, c);
}

// In place of `frame_gpuqueue_enqueue_batch(queue, batch, ...)`: the batch's
// freed pages are final; then the function.
u64 enqueueing_batch(uptr queue, uptr batch, uptr c) {
  const auto fn = original<u64 (*)(uptr, uptr, uptr)>(kEnqueueBatch);
  if (!feed_on()) return fn(queue, batch, c);
  if (const HeapEvents* t = g_table) release_freed_pages(*t, g_image, batch);
  return fn(queue, batch, c);
}

// In place of `frame_gpuqueue_discard_batch_items_q(queue, batch)`: the pages
// on the batch's freed chains go back to the free list unexecuted; nothing
// goes up (no list reads them), and their marks are forgotten so that none
// outlives the release. Then the function.
u64 discarding(uptr queue, uptr batch) {
  const auto fn = original<u64 (*)(uptr, uptr)>(kDiscardBatch);
  if (!feed_on()) return fn(queue, batch);
  if (const HeapEvents* t = g_table) {
    walk_freed(*t, g_image, batch, [](const Pool* pool, uptr memory, usize) {
      if (std::atomic<uptr>* mark = mark_of(pool, memory)) mark->store(0, std::memory_order_release);
    });
  }
  return fn(queue, batch);
}

// In place of `gctx_kick_q(cmdbuf, &token, ctx)`: the kick is noted on this
// thread for the nested `frame_gpuqueue_enqueue_lists`, which reports the
// kept page after the close and the trim; then the function.
u64 kicking(uptr cmdbuf, uptr token, uptr ctx) {
  const auto fn = original<u64 (*)(uptr, uptr, uptr)>(kKick);
  if (!feed_on()) return fn(cmdbuf, token, ctx);
  // The context's page state the title passed, alive for this call.
  KeepNote note;
  if (const HeapEvents* t = g_table) note.note(*t, cmdbuf, kKickBelowTrim);
  return fn(cmdbuf, token, ctx);
}

// In place of `gctx_end_phase_submit(ctx)`: when the context's flag says it
// enqueues, as `kicking` for its page state; then the function.
u64 phase_submitting(uptr ctx) {
  const auto fn = original<u64 (*)(uptr)>(kEndPhaseSubmit);
  if (!feed_on()) return fn(ctx);
  KeepNote note;
  if (const HeapEvents* t = g_table) {
    const auto& tp = t->transient;
    // The context the title passed, alive for this call: its flag byte and
    // its page state.
    if (load<u8>(ctx + tp.submit_flag_at) == tp.submit_flag)
      note.note(*t, ctx + tp.context_cmdbuf_at, kEndPhaseBelowTrim);
  }
  return fn(ctx);
}

// In place of `cctx_kick_async_q(cmdbuf, &token, cctx)`: the kept page from
// its cursor at entry is final (the batch may be enqueued on another thread
// before the function returns); then the function, and if the cursor fell
// beyond the trim meanwhile on the same page, those bytes too, counted, with
// the mark lowered to the cursor.
u64 kicking_async(uptr cmdbuf, uptr token, uptr cctx) {
  const auto fn = original<u64 (*)(uptr, uptr, uptr)>(kKickAsync);
  if (!feed_on()) return fn(cmdbuf, token, cctx);
  const HeapEvents* t = g_table;
  if (t == nullptr) return fn(cmdbuf, token, cctx);
  const uptr image = g_image;
  // The context's page state the title passed, alive for this call and after
  // it (its context's).
  const std::optional<PageState> entry = kept_page(*t, image, cmdbuf);
  const u64 result = fn(cmdbuf, token, cctx);
  if (entry) {
    const PageState now = page_state(*t, cmdbuf);
    const uptr expected = detail::trimmed(*t, *entry);
    if (now.record == entry->record && now.cursor < expected) {
      written(now.cursor, entry->cursor - now.cursor, Event::TransientKick);
      if (std::atomic<uptr>* mark = mark_of(pool_of(*t, image), entry->memory))
        mark->store(now.cursor, std::memory_order_release);
      seen(kAsyncKickAllocated, expected - now.cursor);
    }
  }
  return result;
}

// ---- the material constants ----

// A material's instances as its structures hold them now.
struct Instances {
  // S, the handles H (0: none), the blocks n and the table's slots t.
  uptr shader;
  uptr handles;
  usize blocks;
  usize slots;
};

// `material` is 0 or a material the title passed, alive for the call, laid
// out as `t` says.
std::optional<Instances> instances(const HeapEvents& t, uptr material) noexcept {
  const auto& m = t.materials;
  if (material == 0) return std::nullopt;
  // P at +0, S at P+0, each read only when not 0.
  const uptr p = load<uptr>(material);
  if (p == 0) return std::nullopt;
  const uptr shader = load<uptr>(p);
  if (shader == 0) return std::nullopt;
  return Instances{
      .shader = shader,
      .handles = load<uptr>(material + m.handles_at),
      .blocks = load<u8>(shader + m.block_count_at),
      .slots = load<u8>(p + m.table_slots_at),
  };
}

// `instances` with handles.
std::optional<Instances> instances_with_handles(const HeapEvents& t, uptr material) noexcept {
  std::optional<Instances> of = instances(t, material);
  if (of && of->handles == 0) of.reset();
  return of;
}

// Handle `i` of the instances (its pointer at +0).
uptr handle(const HeapEvents& t, const Instances& of, usize i) noexcept { return of.handles + t.materials.handle * i; }

// `of` was read by `instances` with handles; handle `i` exists.
u64 stamp(const HeapEvents& t, const Instances& of, usize i) noexcept {
  return load<u64>(handle(t, of, i) + t.materials.stamp_at);
}

// Block `k`'s instance is final.
void block_written(const HeapEvents& t, const Instances& of, usize k) {
  if (k >= of.blocks) return;
  // Handle k of n, and the shader's sizes (u16 each), read only when not 0.
  const uptr sizes = load<uptr>(of.shader + t.materials.block_sizes_at);
  if (sizes == 0) return;
  const usize size = load<u16>(sizes + sizeof(u16) * k);
  const uptr ptr = load<uptr>(handle(t, of, k));
  if (ptr != 0 && size != 0) written(ptr, size, Event::Material);
}

// The texture-index table's instance is final.
void table_written(const HeapEvents& t, const Instances& of) {
  if (of.slots == 0) return;
  // With slots, the handles are n + 1 and the table's is H[n].
  const uptr ptr = load<uptr>(handle(t, of, of.blocks));
  if (ptr != 0) written(ptr, t.materials.table_slot * of.slots, Event::Material);
}

// The setters of a material's instances in flight, which can be inside their
// function while another thread binds that material
// (`gbuf_material_set_cb_param_q`, `gbuf_material_set_texture_index_q`,
// `gbuf_material_rebuild_texture_indices_q`), by the material each was
// passed, one entry per setter. A setter that replaces a stamped instance
// stores the new handle before it fills the new instance, and one that finds
// the instance unstamped writes it in place; neither holds anything against a
// bind. A bind in between binds and stamps the handle as it then stands, and
// the bytes the bind's detour took are of an instance still being written.
// The card reads them when the list that bound them executes, which can come
// before the setter's own announcement at its return; on the console the card
// reads memory at that moment, long after the setter is done. So a bind whose
// material has a setter in flight ends only when that setter's announcement
// is queued (setters_done): what was queued for the bind is then complete,
// the setter's copy taken after the bind's and applied after it. The setters
// take only the pool's free-list lock (held for a few stores, never across a
// wait) and the current thread's allocator, and their detours the feed's lock
// (never held across a wait); none of them waits for a recording thread, and
// none calls a bind, so a waiting bind cannot hold up what it waits for. The
// other two writers of the pool are not among them: every caller found of the
// instances' creation and of the copy of a parameter passes a material
// placed, cloned or made in the same call.
std::mutex g_setters_mu;
std::vector<uptr>& setters() {
  static auto* const list = new std::vector<uptr>();  // never destroyed
  return *list;
}
std::condition_variable& setters_cv() {
  static auto* const cv = new std::condition_variable();  // never destroyed
  return *cv;
}

// How many entries the setters' list holds: read by every bind with no lock,
// so that binds take the lock only while some setter is in flight.
constinit std::atomic<usize> g_setting{0};

// A setter of the material's instances in flight on this thread, from before
// its function to after its announcement.
class Setting {
 public:
  // Entered before the title's function: the count's increment is a locked
  // instruction, so it is visible before any store or load of the function
  // (the handle's store, the stamp's test).
  explicit Setting(uptr material) : material_(material) {
    std::lock_guard lock(g_setters_mu);
    setters().push_back(material);
    g_setting.fetch_add(1, std::memory_order_seq_cst);
  }
  Setting(const Setting&) = delete;
  Setting& operator=(const Setting&) = delete;
  // Left after the setter's announcement is queued.
  ~Setting() {
    {
      std::lock_guard lock(g_setters_mu);
      auto& list = setters();
      if (const auto it = std::find(list.begin(), list.end(), material_); it != list.end()) {
        *it = list.back();
        list.pop_back();
      }
      g_setting.fetch_sub(1, std::memory_order_seq_cst);
    }
    setters_cv().notify_all();
  }

 private:
  uptr material_;
};

// At the end of a bind of `material`, with a setter in flight somewhere:
// waits until no setter of `material` is (its announcement is queued).
void setters_done(uptr material) {
  seen(kBindWhileSetting, 1);
  std::unique_lock lock(g_setters_mu);
  const auto in_flight = [&] {
    const auto& list = setters();
    return std::find(list.begin(), list.end(), material) != list.end();
  };
  if (!in_flight()) return;
  seen(kBindWaited, 1);
  setters_cv().wait(lock, [&] { return !in_flight(); });
}

// The instances of the material at `material`, as its writer left them.
void material_written(uptr material, bool blocks, bool table) {
  const HeapEvents* t = g_table;
  if (t == nullptr) return;
  // The material the title passed to the writer, alive at its return; the
  // handles read only when not 0.
  const std::optional<Instances> of = instances_with_handles(*t, material);
  if (!of) return;
  if (blocks)
    for (usize k = 0; k < of->blocks; ++k) block_written(*t, *of, k);
  if (table) table_written(*t, *of);
}

// In place of `gbuf_material_cb_instances_create_q(material)`: the function,
// then every block and the table.
u64 material_created(uptr material) {
  const auto fn = original<u64 (*)(uptr)>(kMaterialCreate);
  if (!feed_on()) return fn(material);
  const u64 result = fn(material);
  material_written(material, true, true);
  return result;
}

// In place of `gbuf_material_set_cb_param_q(material, param, source, size)`:
// the function, then the parameter's block (its handle read after the
// function, which may have replaced it); parameter 0 writes nothing. A setter
// in flight (Setting) from before the function to after the block.
u64 material_param_set(uptr material, uptr param, uptr source, uptr size) {
  const auto fn = original<u64 (*)(uptr, uptr, uptr, uptr)>(kMaterialSetParam);
  if (!feed_on()) return fn(material, param, source, size);
  const Setting setting(material);
  const u64 result = fn(material, param, source, size);
  // A byte, in the low byte of its register.
  param &= 0xff;
  if (const HeapEvents* t = g_table; param != 0 && t != nullptr) {
    const auto& m = t->materials;
    // The material the title passed, alive at the return: its shader's
    // parameter table (read only when not 0) and the block it names.
    if (const std::optional<Instances> of = instances_with_handles(*t, material)) {
      const uptr params = load<uptr>(of->shader + m.params_at);
      if (params != 0) {
        const u16 k = load<u16>(params + m.param_stride * (param - 1) + m.param_block_at);
        block_written(*t, *of, k);
      }
    }
  }
  return result;
}

// In place of `gbuf_material_copy_param_q(material, param, source, source
// param)`: the function, then, for a constant parameter, its block, which the
// function wrote whole in place whatever the instance's stamp.
u64 material_param_copied(uptr material, uptr param, uptr source, uptr source_param) {
  const auto fn = original<u64 (*)(uptr, uptr, uptr, uptr)>(kMaterialCopyParam);
  if (!feed_on()) return fn(material, param, source, source_param);
  const u64 result = fn(material, param, source, source_param);
  // A byte, in the low byte of its register.
  param &= 0xff;
  if (const HeapEvents* t = g_table; param != 0 && t != nullptr) {
    const auto& m = t->materials;
    // The material the title passed, alive at the return: its shader's
    // parameter table (read only when not 0), the parameter's kind and the
    // block it names.
    if (const std::optional<Instances> of = instances_with_handles(*t, material)) {
      const uptr params = load<uptr>(of->shader + m.params_at);
      if (params != 0) {
        const uptr record = params + m.param_stride * (param - 1);
        if (load<u8>(record + m.param_kind_at) == m.param_constant)
          block_written(*t, *of, load<u16>(record + m.param_block_at));
      }
    }
  }
  return result;
}

// In place of `gbuf_material_set_texture_index_q(material, slot)`: the
// function, then the table; its value passed back. A setter in flight
// (Setting) from before the function to after the table.
u64 material_texture_set(uptr material, uptr slot) {
  const auto fn = original<u64 (*)(uptr, uptr)>(kMaterialSetTexture);
  if (!feed_on()) return fn(material, slot);
  const Setting setting(material);
  const u64 result = fn(material, slot);
  material_written(material, false, true);
  return result;
}

// In place of `gbuf_material_rebuild_texture_indices_q(material)`: the
// function, then the table. A setter in flight (Setting) from before the
// function to after the table.
u64 material_textures_rebuilt(uptr material) {
  const auto fn = original<u64 (*)(uptr)>(kMaterialRebuildTextures);
  if (!feed_on()) return fn(material);
  const Setting setting(material);
  const u64 result = fn(material);
  material_written(material, false, true);
  return result;
}

#if defined(LARP_DIAGNOSTICS)
// Diagnostics: the title names the texture-index table of `material` for the
// card at `place` (0 the bind, 1 a hit record); its slots as they stand are
// counted by what each names (the layer's tableslots).
//
// `of` was read by `instances` of `material` with handles.
void table_looked(usize place, uptr material, const Instances& of) {
  const HeapEvents* t = g_table;
  if (t == nullptr || g_feed.table == nullptr) return;
  if (of.slots == 0) return;
  // With slots the table's handle is H[n], and its instance holds that many
  // slots; the title's global.
  const uptr ptr = load<uptr>(handle(*t, of, of.blocks));
  if (ptr == 0) return;
  const u64 base = global<u64>(g_image + t->materials.view_index_base);
  std::array<u32, 256> slots{};
  for (usize i = 0; i < of.slots; ++i) slots[i] = load<u32>(ptr + t->materials.table_slot * i);
  g_feed.table(place, material, ptr, base, std::span<const u32>(slots.data(), of.slots));
}
#endif

// In place of `gbuf_material_bind_instances_q(material, ctx, descriptor)`:
// each handle the descriptor names whose stamp is 0 (bound for the first time
// since it was written; a later writer of a stamped handle replaces it) is
// final; then the function, which reads the handles again, binds and stamps
// them all; then, while a setter of the material is in flight, the wait for
// its announcement (setters_done). The function's stamps and the load of the
// setters' count are kept in order by a full fence: a setter that the load
// does not see had not entered when the stamps were stored, so its stamp test
// finds them and it writes a new instance this bind did not name; one that
// published a handle this bind read had entered before (the title's stores
// and loads keep their order on x86-64, and the entry is a locked
// instruction). Once per draw: a load per named handle when there is nothing
// to copy, the fence, and a load of the count.
u64 material_binding(uptr material, uptr ctx, uptr descriptor) {
  const auto fn = original<u64 (*)(uptr, uptr, uptr)>(kMaterialBind);
  if (!feed_on() || descriptor == 0) return fn(material, ctx, descriptor);
  if (const HeapEvents* t = g_table) {
    const auto& m = t->materials;
    // The material and the descriptor the title passed, alive for this call:
    // the descriptor's bytes as the table lays them out, the handles it names
    // (which the function stamps).
    if (const std::optional<Instances> of = instances_with_handles(*t, material)) {
      const u8 root = load<u8>(descriptor + m.bind_root_at);
      const u8 view = load<u8>(descriptor + m.bind_view_at);
      if ((root != m.no_root_constant || view != 0) && of->slots != 0) {
#if defined(LARP_DIAGNOSTICS)
        table_looked(0, material, *of);
#endif
        if (stamp(*t, *of, of->blocks) == 0) table_written(*t, *of);
      }
      const usize textures = load<u8>(descriptor + m.bind_textures_at);
      const uptr blocks_at = descriptor + m.bind_textures_at + 1 + textures;
      const usize named = load<u8>(blocks_at);
      for (usize j = 0; j < named; ++j) {
        const usize k = load<u8>(blocks_at + 1 + j);
        if (k < of->blocks && stamp(*t, *of, k) == 0) block_written(*t, *of, k);
      }
    }
  }
  const u64 result = fn(material, ctx, descriptor);
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (g_setting.load(std::memory_order_relaxed) != 0) setters_done(material);
  return result;
}

#if defined(LARP_DIAGNOSTICS)
// Diagnostics, in place of the hit records' builder: the function, then the
// material's table when the record names it.
u64 hit_record_built(uptr geometry, uptr record, uptr a3, uptr a4, uptr a5, uptr a6) {
  const auto fn = original<u64 (*)(uptr, uptr, uptr, uptr, uptr, uptr)>(kHitRecord);
  const u64 result = fn(geometry, record, a3, a4, a5, a6);
  if (const HeapEvents* t = g_table; t != nullptr && geometry != 0 && record != 0) {
    // The geometry and the record the title passed, alive for this call; the
    // material at the geometry's +0, as the function read it.
    if (load<u32>(record + t->hit_table_at) != 0) {
      const uptr material = load<uptr>(geometry);
      if (const std::optional<Instances> of = instances_with_handles(*t, material)) table_looked(1, material, *of);
    }
  }
  return result;
}
#endif

// ---- the record pool, the draw records, the instance lists ----

// In place of `gpupool_record48_rebuild_q(set)`: whether it writes a record
// is read at entry; then the function, and the record it wrote, by the index
// it returns (passed back).
u64 record_rebuilt(uptr set) {
  const auto fn = original<u64 (*)(uptr)>(kRecordRebuild);
  if (!feed_on()) return fn(set);
  const HeapEvents* t = g_table;
  if (t == nullptr) return fn(set);
  const auto& r = t->record_pool;
  // The set the title passed, alive for this call.
  const bool writes = set != 0 && load<i64>(set + r.rebuild_at) < 0;
  const u64 result = fn(set);
  if (writes) {
    // The title's global, the pool's descriptor (read only when not 0): its
    // records' base and stride.
    const uptr pool = global<uptr>(g_image + r.pool);
    if (pool != 0) {
      const uptr records = load<uptr>(pool + r.records_at);
      const usize stride = load<u32>(pool + r.stride_at);
      const usize index = static_cast<usize>(result & r.index_mask);
      if (records != 0) written(records + index * stride, r.record, Event::RecordPool);
    }
  }
  return result;
}

// In place of `drawpacket_build(item, model, a, b, e)` (the fifth on the
// stack, passed on there): the function, then the item's 92-byte draw record,
// which it writes on every path after its write-backs.
u64 drawpacket_built(uptr item, uptr model, u64 a, u64 b, u64 e) {
  const auto fn = original<u64 (*)(uptr, uptr, u64, u64, u64)>(kDrawpacketBuild);
  if (!feed_on()) return fn(item, model, a, b, e);
  const u64 result = fn(item, model, a, b, e);
  if (const HeapEvents* t = g_table; item != 0 && t != nullptr) {
    // The item the title passed; its caller uses it after the call, so it is
    // alive at the return.
    const uptr record = load<uptr>(item + t->draw_record_at);
    if (record != 0) written(record, t->draw_record, Event::WriteBack);
  }
  return result;
}

// The drawpacket item of `entity` for `view` with sub-item 0, as the title's
// `pass_entity_view_item_find(entity, view, 0)` finds it; 0 if it has none.
//
// `entity` is an entity the title's list for the view names, alive while the
// view's finish job runs, laid out as `t` says.
uptr view_item(const HeapEvents& t, uptr entity, u32 view) noexcept {
  const auto& v = t.view_items;
  // The entity's count of items and their addresses, each item's key read
  // only when the address is not 0.
  const usize count = std::min<usize>(load<u32>(entity + v.item_count_at), v.items_most);
  for (usize i = 0; i < count; ++i) {
    const uptr item = load<uptr>(entity + v.items_at + sizeof(u64) * i);
    if (item == 0) continue;
    const u32 key = load<u32>(item + v.item_key_at);
    if ((key >> v.view_shift) == view && ((key >> v.sub_shift) & v.sub_mask) == 0) return item;
  }
  return 0;
}

template <class... A>
void say(Level level, std::format_string<A...> fmt, A&&... a);

// The key of `object` in the frame's instance map as the finish job forms
// it, with the pool index `pool` (the object's own, or another for the test
// below); none when the pool has no descriptor (the job would fault there,
// it does not turn).
//
// `object` is 0 or an object the view's list names, laid out as `v` says, in
// an image at `image`.
std::optional<u32> instance_key(const ViewItems& v, uptr image, uptr object, usize pool) noexcept {
  if (object == 0) return 0x1FFFFu;
  // The pools' table is the title's, each descriptor's fields read only when
  // it is not 0.
  const uptr descriptor = global<uptr>(image + v.pools + sizeof(u64) * (pool & 0x1F));
  if (descriptor == 0) return std::nullopt;
  const uptr base = load<uptr>(descriptor);
  const usize stride = load<u32>(descriptor + v.pool_stride_at);
  const uptr generations = load<uptr>(descriptor + v.pool_generations_at);
  if (stride == 0 || generations == 0 || object < base) return std::nullopt;
  const u32 index = static_cast<u32>((object - base) / stride) & 0x1FFFF;
  const u32 generation = load<u32>(generations + sizeof(u32) * index);
  return index | ((static_cast<u32>(pool) & 0x1F) << 17) | ((generation << 5) & 0xFFC0'0000u);
}

// Whether the frame's instance map holds `key`, probed as its inserter
// probes it (a group with an empty control byte ends the search).
bool map_holds(const ViewItems& v, uptr image, u32 key) noexcept {
  // The map's count and groups, each group read only inside the count.
  const u32 groups_n = global<u32>(image + v.map);
  const uptr groups = global<uptr>(image + v.map + sizeof(u64));
  if (groups_n == 0 || groups == 0 || !std::has_single_bit(groups_n)) return false;
  u32 h = key ^ (key >> 16);
  h *= 0x85EB'CA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2'AE35u;
  h ^= h >> 16;
  const u8 tag = static_cast<u8>(h & 0x7F);
  u32 group = (h >> 7) & (groups_n - 1);
  for (u32 n = 0; n < groups_n; ++n) {
    const uptr at = groups + v.map_group * group;
    bool empty = false;
    for (usize i = 0; i < 16; ++i) {
      const u8 control = load<u8>(at + i);
      if (control == tag && load<u32>(at + 16 + 8 * i) == key) return true;
      empty |= control == 0x80;
    }
    if (empty) return false;
    group = (group + 1) & (groups_n - 1);
  }
  return false;
}

// How often the finish job was spared an object its map does not hold.
constinit std::atomic<u64> g_unheld{0};

// Calls the finish job `fn` for `vis`, but first asks the frame's instance
// map for every object of the view's list as the job will: the job's own
// probe has no end, so one object the map does not hold keeps it turning and
// the frame never begins (the stall reporter's "no frame begun", then the
// title's watchdog). Such entries are left out of the list the job reads (a
// list of our own, the title's put back at the return), so their objects are
// not drawn in this view this frame, and each case is told with what the map
// and the object say. Costs a hash probe per entry; the list is untouched
// when every object is held.
//
// `vis` is the view the title passed to its finish job, at the job's entry.
u64 without_unheld(uptr vis, u64 (*fn)(uptr)) {
  const HeapEvents* t = g_table;
  if (t == nullptr) return fn(vis);
  const uptr image = g_image;
  const ViewItems& v = t->view_items;
  if (vis == 0 || v.map == 0) return fn(vis);
  // The view the title passed and its list, which only its job reads while
  // it runs; each entry, object and entity as the job reads them; the list's
  // globals written back before the return.
  const i32 view = load<i32>(vis + v.view_at);
  if (view < 0) return fn(vis);
  const uptr list = image + v.lists + v.list_stride * static_cast<usize>(view);
  const usize count = global<u32>(list + v.count_at);
  const uptr entries = global<uptr>(list + v.entries_at);
  if (entries == 0 || count == 0 || count > kWalkGuard) return fn(vis);
  struct Unheld {
    uptr object;
    u32 key;
    usize pool;
  };
  const auto unheld = [&](usize i) -> std::optional<Unheld> {
    const uptr entry = entries + v.entry * i;
    const uptr entity = load<uptr>(entry + v.entry_entity_at);
    if (entity != 0 && (load<u8>(entity + v.skip_at) & v.skip_bit) != 0) return std::nullopt;
    const uptr object = load<uptr>(entry + v.entry_object_at);
    const usize pool = object == 0 ? 0 : load<u8>(object + v.pool_at);
    const std::optional<u32> key = instance_key(v, image, object, pool);
    if (!key || map_holds(v, image, *key)) return std::nullopt;
    return Unheld{object, *key, pool};
  };
  usize first = count;
  for (usize i = 0; i < count; ++i)
    if (unheld(i)) {
      first = i;
      break;
    }
  if (first == count) return fn(vis);
  // Eight-byte words, as aligned as the title's entries.
  const usize words = v.entry / sizeof(u64);
  std::vector<u64> kept;
  kept.reserve(count * words);
  usize left = 0;
  for (usize i = 0; i < count; ++i) {
    const uptr entry = entries + v.entry * i;
    if (i >= first) {
      if (const std::optional<Unheld> u = unheld(i)) {
        ++left;
        const u64 n = g_unheld.fetch_add(1, std::memory_order_relaxed);
        if (n < 32 || std::has_single_bit(n)) {
          const uptr entity = load<uptr>(entry + v.entry_entity_at);
          // The test of the bulk inserter, which takes the pool's index from
          // a 4-bit field: does the map hold the object under the index's
          // low four bits?
          const std::optional<u32> low_key = instance_key(v, image, u->object, u->pool & 0xF);
          const bool low = low_key && map_holds(v, image, *low_key);
          say(Level::Warn,
              "view finish: the frame's instance map does not hold the object of entry {} of view {}'s {} (object "
              "{:#x}, pool {}, key {:#010x}, entity {:#x}, has an item: {}); held under pool {}: {}; map {} groups, "
              "{} entries; left out so the finish job does not turn for ever (case {})",
              i, view, count, u->object, u->pool, u->key, entity,
              entity != 0 && view_item(*t, entity, static_cast<u32>(view)) != 0, u->pool & 0xF, low,
              global<u32>(image + v.map), global<u32>(image + v.map + 4), n + 1);
        }
        continue;
      }
    }
    for (usize w = 0; w < words; ++w) kept.push_back(load<u64>(entry + sizeof(u64) * w));
  }
  volatile uptr* const entries_at = reinterpret_cast<volatile uptr*>(list + v.entries_at);
  volatile u32* const count_at = reinterpret_cast<volatile u32*>(list + v.count_at);
  *entries_at = reinterpret_cast<uptr>(kept.data());
  *count_at = static_cast<u32>(count - left);
  const u64 result = fn(vis);
  *entries_at = entries;
  *count_at = static_cast<u32>(count);
  return result;
}

// In place of `frameheap_view_finish_fill_items(vis)`: the function, then the
// per-LOD instance lists of the items it filled, final now: the items of the
// view's CPU-path entities, each list whole (as many entries as the item's
// draw record says; the function fills a part).
u64 view_finished(uptr vis) {
  const auto fn = original<u64 (*)(uptr)>(kViewFinish);
  // The view the title passed, at the entry of its finish job.
  const u64 result = without_unheld(vis, fn);
  if (!feed_on()) return result;
  const HeapEvents* t = g_table;
  if (t == nullptr || vis == 0) return result;
  const auto& v = t->view_items;
  // The view the title passed, alive at the return (its finish job goes on
  // with it); the view's list of CPU-path instances, which the function has
  // just walked and no other thread changes while the view's job runs; each
  // entity and item as the function read them.
  const i32 view = load<i32>(vis + v.view_at);
  if (view < 0) return result;
  const uptr list = g_image + v.lists + v.list_stride * static_cast<usize>(view);
  const usize count = global<u32>(list + v.count_at);
  const uptr entries = global<uptr>(list + v.entries_at);
  if (entries == 0) return result;
  // Consecutive entries of one entity are the rule: its item is told once.
  uptr last = 0, told = 0;
  for (usize i = 0; i < std::min(count, kWalkGuard); ++i) {
    const uptr entity = load<uptr>(entries + v.entry * i + v.entry_entity_at);
    if (entity == 0 || entity == last || (load<u8>(entity + v.skip_at) & v.skip_bit) != 0) continue;
    last = entity;
    const uptr item = view_item(*t, entity, static_cast<u32>(view));
    if (item == 0 || item == told) continue;
    told = item;
    const uptr record = load<uptr>(item + t->draw_record_at);
    if (record == 0) continue;
    const usize bytes = static_cast<usize>(load<u32>(record + v.record_count_at)) * v.list_entry;
    for (usize lod = 0; lod < v.lods; ++lod) {
      const uptr lod_list = load<uptr>(item + v.lod_lists_at + sizeof(u64) * lod);
      if (lod_list != 0 && bytes != 0) written(lod_list, bytes, Event::InstanceLists);
    }
  }
  if (count > kWalkGuard) seen(kWalkStopped, 1);
  return result;
}

template <class... A>
void say(Level level, std::format_string<A...> fmt, A&&... a) {
  if (log_cap() < level) return;
  log_text(level, kModule, std::format(fmt, std::forward<A>(a)...));
}

template <class R, class... A>
uptr address_of(R (*f)(A...)) noexcept {
  return reinterpret_cast<uptr>(f);
}

}  // namespace

namespace detail {

std::optional<u32> instance_key(const game::hooks::ViewItems& v, uptr image, uptr object, usize pool) noexcept {
  return heap_events::instance_key(v, image, object, pool);
}
bool map_holds(const game::hooks::ViewItems& v, uptr image, u32 key) noexcept {
  return heap_events::map_holds(v, image, key);
}
u64 without_unheld(uptr vis, u64 (*finish)(uptr)) { return heap_events::without_unheld(vis, finish); }

u64 seen_count(usize what) noexcept { return what < g_seen.size() ? g_seen[what].load(std::memory_order_relaxed) : 0; }

void set_table(const HeapEvents* table, uptr image) noexcept {
  g_table = table;
  g_image = image;
}

void reset() noexcept {
  g_table = nullptr;
  g_image = 0;
  delete g_pool.exchange(nullptr, std::memory_order_acq_rel);
  {
    std::lock_guard lock(g_heaps_mu);
    g_heaps = {};
  }
  {
    std::lock_guard lock(g_last_kept_mu);
    last_kept().clear();
  }
  for (auto& n : g_seen) n.store(0, std::memory_order_relaxed);
  g_flips.store(0, std::memory_order_relaxed);
  t_keeping.reset();
}

uptr trimmed(const HeapEvents& t, const PageState& state) noexcept {
  return state.cursor - std::min<usize>(state.cursor % t.transient.trim, state.left);
}

bool kept(uptr cmdbuf, PageState* state) noexcept {
  const HeapEvents* t = g_table;
  if (t == nullptr) return false;
  const std::optional<PageState> read = kept_page(*t, g_image, cmdbuf);
  if (!read) return false;
  if (state != nullptr) *state = *read;
  return true;
}

void release_freed(uptr batch) {
  if (const HeapEvents* t = g_table) release_freed_pages(*t, g_image, batch);
}

void enqueue_pages(uptr batch) {
  if (const HeapEvents* t = g_table) enqueue_batch_pages(*t, g_image, batch, Held{});
}

std::string seen_line() {
  const auto n = [](usize i) { return g_seen[i].load(std::memory_order_relaxed); };
  return std::format(
      "heap events: since the start: page walks stopped at the pool's length {}, pages or cursors outside the "
      "pool {}, marks of a page's earlier lifetime {}; bytes below the trimmed cursor at the nested enqueue: "
      "kicks {}, ends of phase {}; transient bytes allocated inside an async kick {}; material binds ended while a "
      "material setter ran {}, waiting for a setter of the bound material {}",
      n(kWalkStopped), n(kOutside), n(kStaleMark), n(kKickBelowTrim), n(kEndPhaseBelowTrim), n(kAsyncKickAllocated),
      n(kBindWhileSetting), n(kBindWaited));
}

std::string error_text(const detour::Error& e) {
  switch (e.code) {
    case detour::Errc::Length:
      return std::format("a detour displaces 5 to {} bytes and a patch as many as it replaces, not {}",
                         detour::kMaxDisplaced, e.at);
    case detour::Errc::Displacement:
      return std::format("a displacement at {} is not inside the displaced bytes", e.at);
    case detour::Errc::OtherCode:
      return std::format("the code at {:#x} is not the code the hook was written for", e.at);
    case detour::Errc::NoRoom:
      return std::format("no free page near {:#x}", e.at);
    case detour::Errc::Reach:
      return std::format("{:#x} is out of reach of a 32-bit displacement", e.at);
    case detour::Errc::Protect:
      return std::format("the code at {:#x} cannot be made writable", e.at);
  }
  return "a detour error";
}

}  // namespace detail

void set_feed(const Feed& feed) noexcept { g_feed = feed; }

void heap_events(std::string_view blake3_hex, uptr base) {
  const game::hooks::Hooks* build = game::hooks::hooks(blake3_hex);
  if (build == nullptr || !build->heap_events) {
    say(Level::Warn, "hook: none for this build (heap events); the graphics heap is not fed");
    return;
  }
  // Not in the Rust (its feed is always there): a build whose GPU layer has
  // no heap feed places nothing.
  if (g_feed.on == nullptr || g_feed.written == nullptr || g_feed.cards_own == nullptr || g_feed.regions == nullptr ||
      g_feed.transient_pool == nullptr || g_feed.flipped == nullptr || g_feed.hooked == nullptr) {
    say(Level::Warn,
        "hook: heap events: this build's GPU layer has no heap feed; no hook is placed and the graphics heap is not fed");
    return;
  }
  const HeapEvents& e = *build->heap_events;
  if (g_table == nullptr) detail::set_table(&e, base);
  // The enqueues and the discard first, which take what the kicks note and
  // mark; the flip before the write-back, whose marks it takes. Until the
  // feed is told the hooks are in, each placed hook only calls the function.
  struct Detour {
    std::string_view name;
    const Function* f;
    uptr hook;
    usize row;
  };
  const std::array<Detour, 17> detours{{
      {"frame_gpuqueue_enqueue_lists", &e.enqueue_lists, address_of(&enqueueing_lists), kEnqueueLists},
      {"frame_gpuqueue_enqueue_batch", &e.enqueue_batch, address_of(&enqueueing_batch), kEnqueueBatch},
      {"frame_gpuqueue_discard_batch_items_q", &e.discard_batch, address_of(&discarding), kDiscardBatch},
      {"gctx_kick_q", &e.kick, address_of(&kicking), kKick},
      {"gctx_end_phase_submit", &e.end_phase_submit, address_of(&phase_submitting), kEndPhaseSubmit},
      {"cctx_kick_async_q", &e.kick_async, address_of(&kicking_async), kKickAsync},
      {"frameheap_flip", &e.flip, address_of(&flipping), kFlip},
      {"xmem_cache_writeback_range", &e.writeback, address_of(&written_back), kWriteback},
      {"gbuf_material_cb_instances_create_q", &e.material_create, address_of(&material_created), kMaterialCreate},
      {"gbuf_material_set_cb_param_q", &e.material_set_param, address_of(&material_param_set), kMaterialSetParam},
      {"gbuf_material_copy_param_q", &e.material_copy_param, address_of(&material_param_copied), kMaterialCopyParam},
      {"gbuf_material_set_texture_index_q", &e.material_set_texture, address_of(&material_texture_set),
       kMaterialSetTexture},
      {"gbuf_material_rebuild_texture_indices_q", &e.material_rebuild_textures, address_of(&material_textures_rebuilt),
       kMaterialRebuildTextures},
      {"gbuf_material_bind_instances_q", &e.material_bind, address_of(&material_binding), kMaterialBind},
      {"gpupool_record48_rebuild_q", &e.record_rebuild, address_of(&record_rebuilt), kRecordRebuild},
      {"drawpacket_build", &e.drawpacket_build, address_of(&drawpacket_built), kDrawpacketBuild},
      {"frameheap_view_finish_fill_items", &e.view_finish, address_of(&view_finished), kViewFinish},
  }};
  for (const Detour& d : detours) {
    // The table is for this exact image (its hash), mapped at `base`, and no
    // title code runs yet.
    const detour::Res<> placed =
        detour::detour(base + d.f->rva, d.f->entry, d.f->rip_relative, d.hook, g_originals[d.row]);
    if (placed) {
      say(Level::Debug, "hook: {} at title+{:#x} (heap events)", d.name, d.f->rva);
    } else {
      say(Level::Warn,
          "hook: {} at title+{:#x} not placed: {}; the hooks after it are not placed and the graphics heap is not fed "
          "(heap events)",
          d.name, d.f->rva, detail::error_text(placed.error()));
      return;
    }
  }
#if defined(LARP_DIAGNOSTICS)
  // Diagnostics: the hit records' builder, for the slots their material
  // tables name (the layer's tableslots). Nothing rests on it.
  {
    const Function& f = e.hit_record;
    const detour::Res<> placed =
        detour::detour(base + f.rva, f.entry, f.rip_relative, address_of(&hit_record_built), g_originals[kHitRecord]);
    if (placed) {
      say(Level::Debug, "hook: the hit records' builder at title+{:#x} (material tables' slots)", f.rva);
    } else {
      say(Level::Debug, "hook: the hit records' builder at title+{:#x} not placed: {}", f.rva,
          detail::error_text(placed.error()));
    }
  }
#endif
  g_feed.hooked();
  say(Level::Debug,
      "hook: heap events: all 17 hooks in; the title's statements that a range of the graphics heap is written are "
      "heard");
}

}  // namespace larp::app::heap_events
