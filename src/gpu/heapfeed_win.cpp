#include "larp/gpu/heapfeed.h"

#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <format>
#include <iterator>
#include <mutex>
#include <string_view>

#include "larp/core/log.h"
#include "larp/gpu/list.h"
#include "larp/gpu/perf_flags.h"
#include "larp/gpu/queue.h"

namespace larp::gpu::heapfeed {
namespace {

using namespace detail;
using staging::Made;
using staging::Piece;
using staging::Staging;
using staging::Want;
using Range = std::pair<usize, usize>;

constexpr std::string_view kModule = "larp_gpu::heapfeed";

HeapfeedHooks g_hooks;

// Whether the title-side hooks are all in (hooked).
std::atomic<bool> g_hooked{false};
// Whether the heap is not fed: said once, at the first ask for its title
// buffer that finds it cannot be (feeding, refused).
std::atomic<bool> g_not_fed{false};

// The card buffer and what it is of.
struct Heap {
  // Title memory [start, end): the heap's title buffer.
  usize start = 0;
  usize end = 0;
  // Its copy, the fed heap (Shadow::fed), and the card buffer it holds.
  Shadow shadow;
  Kept buffer;
};

// Upload buffers made for the feed since the start: arenas, buffers of
// their own; and their bytes.
std::atomic<u64> g_made[4];

// Staging's note of an upload buffer made.
void uploads_made(bool arena, u64 bytes) {
  const usize i = arena ? 0 : 1;
  g_made[i].fetch_add(1, std::memory_order_relaxed);
  g_made[2 + i].fetch_add(bytes, std::memory_order_relaxed);
}

constexpr const char* kStagingName = "upload memory of the fed graphics heap";

// What the feed holds, under one lock: an announcement takes its bytes and
// queues its copy under it, so the copies are queued in the order the bytes
// were taken, whatever threads announce.
//
// The lock protects what the feed holds; the host's calls that make memory
// (upload memory, staging) are made with no lock held, since every
// submission takes this lock (send). Where a range needs upload memory not
// yet made, the announcement lets the lock go, has it made, takes the lock
// again and goes on from that range (written, fill).
struct Feed {
  std::optional<Heap> heap;
  std::vector<Queued> queued;
  usize head = 0;  // Moved-from prefix. Always leave a live back() for push_queued or empty the vector.
  Staging staging{kStagingName, uploads_made};
  // The ranges the card alone writes, [from, to), sorted and apart
  // (cards_own).
  std::vector<Range> cards_own;

  void push_queued(Kept buffer, u64 offset, std::optional<usize> arena, u64 at, u64 len);
  std::expected<void, Want> queue(usize start, usize from, usize to, std::optional<Made>& made);
};

// Never destroyed, as the release's statics: nothing of the host's is let go
// as the process ends.
std::mutex g_feed_mu;
Feed& g_feed = *new Feed;

// The transient pool's title range [from, to) (transient_pool).
std::atomic<u64> g_transient[2];

// The heap's title range [start, end) once its card buffer is made (0, 0
// before): asked with no lock. Set once, under the feed's lock.
std::atomic<u64> g_range[2];

// Whether copies are queued (asked at every submission).
std::atomic<bool> g_queued{false};

// Since the last frame line: per Event, copies queued and their bytes; then
// ranges refused (in the card's own memory) and their bytes; ranges dropped
// before the card buffer was made and their bytes; reads of title memory
// that faulted and went through the kernel; microseconds the feed's lock
// was held by announcements.
std::atomic<u64> g_counts[kCounts];

void count(usize at, u64 n) noexcept { g_counts[at].fetch_add(n, std::memory_order_relaxed); }

// The fed heap's copy once its card buffer is made, with no lock: it is
// made once and never let go (the feed holds it for the run).
struct Fed {
  Shadow shadow;
  Kept buffer;
};
std::atomic<const Fed*> g_fed{nullptr};

// How the copies of the sends since the last line lie in the card buffer
// (lie).
std::atomic<u64> g_lie[10];

// Copies `len` bytes of title memory at `src` into `dst` (upload memory of
// ours). The source lies in the heap's range, which the runtime's views
// showed whole when the card buffer was made and which stays reserved for
// the run, so it is read where it is; a fault all the same goes to the
// kernel's read, and a range the kernel cannot read either is zeros.
void take(usize src, u8* dst, usize len) {
  const u8* const from = reinterpret_cast<const u8*>(src);
  if (g_hooks.safecopy_copy_known != nullptr && g_hooks.safecopy_copy_known(from, dst, len)) return;
  count(kFaulted, 1);
  if (g_hooks.host_read_title == nullptr || !g_hooks.host_read_title(from, dst, len)) std::memset(dst, 0, len);
}

// Appends a queued copy, coalescing with the previous entry when both come
// from the same staging arena and touch contiguously in both upload offset
// and card-buffer destination.
void Feed::push_queued(Kept buffer, u64 offset, std::optional<usize> arena, u64 at, u64 len) {
  if (!queued.empty()) {
    Queued& prev = queued.back();
    if (prev.buffer.get() == buffer.get()) {
      if (const auto merged = can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, arena, offset, at, len)) {
        prev.len = *merged;
        prev.pieces += 1;
        return;
      }
    }
  }
  const bool was_empty = queued.empty();
  queued.push_back(Queued{std::move(buffer), offset, arena, at, len, 1});
  if (was_empty) g_queued.store(true, std::memory_order_release);
}

// Title bytes [from, to) of the heap into upload memory, and their copy
// queued, in this one section of the feed's lock. `made`: upload memory made
// for this range's Want with the lock let go, taken first; what of it is not
// used stays there for the caller to drop with the lock let go. The error:
// the range needs upload memory not yet made, and nothing was taken or
// queued.
std::expected<void, Want> Feed::queue(usize start, usize from, usize to, std::optional<Made>& made) {
  const u64 len = to - from;
  auto piece = staging.cut_from(len, made);
  if (!piece) return std::unexpected(piece.error());
  take(from, piece->data, to - from);
  push_queued(std::move(piece->buffer), piece->offset, piece->arena, from - start, len);
  return {};
}

// No upload memory could be made for a range of the heap: it did not go up
// (said once).
void no_upload_memory() {
  static std::atomic<bool> said{false};
  if (!said.exchange(true, std::memory_order_relaxed))
    log_text(Level::Warn, kModule, "the fed graphics heap: no upload memory; a range did not go up (said once)");
}

// Calls `on_taken(arena)` once per original staging cut the copies stand
// for (a coalesced copy's `pieces`).
template <typename OnTaken>
void take_queued_pieces(std::span<const Queued> copies, OnTaken&& on_taken) {
  for (const Queued& q : copies)
    for (u32 i = 0; i < q.pieces; ++i) on_taken(q.arena);
}

// Behind line, where sends were counted (lie).
void lie_line(f64 frames) {
  std::array<u64, 10> c;
  for (usize i = 0; i < c.size(); ++i) c[i] = g_lie[i].exchange(0, std::memory_order_relaxed);
  if (const auto text = lie_text(c, frames)) log_text(Level::Info, kModule, *text);
}

// The first `most` copies queued, drained for submission `number`, and the
// card buffer; none where nothing is queued. The rest stay queued, ahead of
// what is queued after.
std::optional<std::pair<std::vector<Queued>, Kept>> drain(u64 number, usize most = ~usize{0}) {
  const bool cursor = most != ~usize{0} && perf_flags::opt_feed_cursor();
  std::optional<std::pair<std::vector<Queued>, Kept>> out;
  {
    const std::lock_guard guard(g_feed_mu);
    Feed& feed = g_feed;
    g_queued.store(false, std::memory_order_release);
    if (feed.queued.empty()) return std::nullopt;
    std::vector<Queued> copies;
    const auto first = feed.queued.begin() + static_cast<std::ptrdiff_t>(feed.head);
    if (feed.queued.size() - feed.head <= most) {
      if (feed.head != 0) feed.queued.erase(feed.queued.begin(), first);
      feed.head = 0;
      copies = std::move(feed.queued);
      feed.queued = {};
    } else {
      const auto cut = first + static_cast<std::ptrdiff_t>(most);
      copies.assign(std::make_move_iterator(first), std::make_move_iterator(cut));
      feed.head += most;
      // Charge a compaction to at least as many entries already sent. Even
      // with continuous appends, consumed storage stays below the live tail.
      if (!cursor || feed.head >= feed.queued.size() - feed.head) {
        feed.queued.erase(feed.queued.begin(), cut);
        feed.head = 0;
      }
      // push_queued says so only of an empty queue.
      g_queued.store(true, std::memory_order_release);
    }
    take_queued_pieces(copies, [&](std::optional<usize> arena) { feed.staging.taken(arena, number); });
    if (!feed.heap) return std::nullopt;
    out.emplace(std::move(copies), feed.heap->buffer);
  }
  if (g_hooks.cardzones_times != nullptr && g_hooks.cardzones_times()) {
    const std::array<u64, 10> counts = detail::lie(out->first);
    for (usize i = 0; i < counts.size(); ++i) g_lie[i].fetch_add(counts[i], std::memory_order_relaxed);
  }
  return out;
}

}  // namespace

void set_heapfeed_hooks(const HeapfeedHooks& hooks) noexcept { g_hooks = hooks; }
HeapfeedHooks heapfeed_hooks() noexcept { return g_hooks; }

void hooked() noexcept { g_hooked.store(true, std::memory_order_relaxed); }

bool on() noexcept { return g_hooked.load(std::memory_order_relaxed) && !g_not_fed.load(std::memory_order_acquire); }

bool feeding(u64 start, u64 len) {
  if (g_not_fed.load(std::memory_order_acquire)) return false;
  if (made()) return true;
  if (!g_hooked.load(std::memory_order_relaxed)) {
    refused(start, len,
            "the heap events' hooks, the title's statements that a range of the heap is written, are not all in for this "
            "build (`apps/larp` `heap_events`)");
    return false;
  }
  if (g_hooks.titleviews_shown == nullptr || !g_hooks.titleviews_shown(static_cast<usize>(start), static_cast<usize>(len))) {
    refused(start, len, "the runtime's views do not show all of its memory");
    return false;
  }
  return true;
}

void refused(u64 start, u64 len, std::string_view why) {
  if (!g_not_fed.exchange(true, std::memory_order_acq_rel))
    log_text(Level::Warn, kModule,
             std::format("the title's graphics heap {:#x}+{:#x} is not fed, its buffers have host copies of their own: {}",
                         start, len, why));
}

bool made() noexcept { return g_range[1].load(std::memory_order_acquire) != 0; }

void beside(u64 start, u64 len) {
  static std::atomic<bool> said{false};
  if (!said.exchange(true, std::memory_order_relaxed))
    log_text(Level::Warn, kModule,
             std::format("the title's graphics heap: a title buffer {:#x}+{:#x} outside the fed heap's range has a host "
                         "copy of its own (said once)",
                         start, len));
}

void transient_pool(usize from, usize to) noexcept {
  g_transient[0].store(from, std::memory_order_relaxed);
  g_transient[1].store(to, std::memory_order_relaxed);
}

void trim_uploads(u64 finished, u64 now) {
  std::vector<Kept> released;
  {
    const std::unique_lock guard(g_feed_mu, std::try_to_lock);
    if (!guard.owns_lock()) return;
    released = g_feed.staging.trim(finished, now);
  }
  if (!released.empty() && log_cap() >= Level::Debug)
    log_text(Level::Debug, kModule, std::format("fed graphics heap: released idle upload arenas arenas={}", released.size()));
}

bool fill(const Shadow& shadow, u64 start64, u64 len, ID3D12Resource* buffer) {
  const usize start = static_cast<usize>(start64);
  const usize end = static_cast<usize>(start64 + len);
  std::optional<Made> upload;
  for (;;) {
    std::unique_lock guard(g_feed_mu);
    Feed& feed = g_feed;
    if (feed.heap) {
      guard.unlock();
      upload.reset();
      return false;
    }
    if (const auto queued_all = feed.queue(start, start, end, upload); !queued_all) {
      guard.unlock();
      upload.reset();
      upload = queued_all.error().make();
      if (upload) continue;
      no_upload_memory();
      return false;
    }
    feed.heap = Heap{start, end, shadow, Kept(buffer)};
    // (Before the range: a caller that finds the range finds the copy.)
    if (g_fed.load(std::memory_order_acquire) == nullptr) g_fed.store(new Fed{shadow, Kept(buffer)}, std::memory_order_release);
    g_range[0].store(start, std::memory_order_release);
    g_range[1].store(end, std::memory_order_release);
    guard.unlock();
    upload.reset();
    log_text(Level::Info, kModule,
             std::format("the title's graphics heap {:#x}+{:#x}: one buffer in the card's memory, fed from title memory at "
                         "the title's announcements through the copy queue; nothing compared, nothing fetched back, no "
                         "guards",
                         start, len));
    return true;
  }
}

Shadow holding(u64 start, u64 len) {
  if (!holds(start, len)) return {};
  const Fed* const fed = g_fed.load(std::memory_order_acquire);
  return fed != nullptr ? fed->shadow : Shadow{};
}

bool holds(u64 at, u64 len) noexcept {
  const u64 end = g_range[1].load(std::memory_order_acquire);
  const u64 reach = at > ~u64{0} - len ? ~u64{0} : at + len;
  return end != 0 && at >= g_range[0].load(std::memory_order_acquire) && reach <= end;
}

const Shadow* copy_holding(u64 at, u64 len) noexcept {
  if (!holds(at, len)) return nullptr;
  const Fed* const fed = g_fed.load(std::memory_order_acquire);
  return fed != nullptr ? &fed->shadow : nullptr;
}

std::optional<CardBuffer> card_buffer() {
  const u64 end = g_range[1].load(std::memory_order_acquire);
  if (end == 0) return std::nullopt;
  const u64 start = g_range[0].load(std::memory_order_acquire);
  const Fed* const fed = g_fed.load(std::memory_order_acquire);
  if (fed == nullptr) return std::nullopt;
  return CardBuffer{fed->buffer, start, end - start};
}

void written(usize address, usize len, Event event) {
  if (len == 0 || !on()) return;
  const usize end = address > ~usize{0} - len ? ~usize{0} : address + len;
  // Outside the heap, once its range is known: no lock.
  {
    const usize start = static_cast<usize>(g_range[0].load(std::memory_order_acquire));
    const usize stop = static_cast<usize>(g_range[1].load(std::memory_order_acquire));
    if (stop != 0 && (address >= stop || end <= start)) return;
  }
  // Where the bytes not yet queued begin, and upload memory made for the
  // range there.
  usize at = address;
  std::optional<Made> upload;
  // Whether this announcement is counted among those refused in part.
  bool counted_refused = false;
  const usize e = static_cast<usize>(event);
  for (;;) {
    std::unique_lock guard(g_feed_mu);
    Feed& feed = g_feed;
    const auto held = std::chrono::steady_clock::now();
    if (!feed.heap) {
      guard.unlock();
      upload.reset();
      count(kDropped, 1);
      count(kDropped + 1, len);
      return;
    }
    const usize start = feed.heap->start;
    const usize from = std::max(at, feed.heap->start);
    const usize to = std::min(end, feed.heap->end);
    // The range that wants upload memory, and where it begins.
    std::optional<std::pair<Want, usize>> wanted;
    if (from < to) {
      const OutsidePieces pieces = outside(from, to, feed.cards_own);
      usize kept = 0;
      for (usize i = 0; i < pieces.size(); ++i) {
        const auto [a, b] = pieces[i];
        if (const auto queued_one = feed.queue(start, a, b, upload)) {
          kept += b - a;
          count(2 * e, 1);
          count(2 * e + 1, b - a);
        } else {
          wanted.emplace(queued_one.error(), a);
          break;
        }
      }
      // The card's own bytes passed over in this section.
      const usize passed = (wanted ? wanted->second : to) - from;
      if (kept < passed) {
        if (!counted_refused) {
          count(kRefused, 1);
          counted_refused = true;
        }
        count(kRefused + 1, passed - kept);
      }
    }
    guard.unlock();
    count(kHeldUs, static_cast<u64>(
                       std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - held).count()));
    // Made for a range that came out otherwise: dropped unlocked.
    upload.reset();
    if (!wanted) return;
    upload = wanted->first.make();
    if (!upload) {
      no_upload_memory();
      return;
    }
    at = wanted->second;
  }
}

void layer_wrote(usize at, usize len) {
  const usize start = static_cast<usize>(g_range[0].load(std::memory_order_acquire));
  const usize end = static_cast<usize>(g_range[1].load(std::memory_order_acquire));
  const usize reach = at > ~usize{0} - len ? ~usize{0} : at + len;
  if (end != 0 && at < end && reach > start) written(at, len, Event::Layer);
}

void cards_own(std::span<const std::pair<usize, usize>> ranges) {
  std::vector<Range> own = joined(ranges);
  const std::lock_guard guard(g_feed_mu);
  g_feed.cards_own = std::move(own);
}

void regions(std::span<const Region>) noexcept {}

void flipped() noexcept {}

void line(f64 frames) {
  std::array<u64, kCounts> c;
  for (usize i = 0; i < kCounts; ++i) c[i] = g_counts[i].exchange(0, std::memory_order_relaxed);
  if (!made()) return;
  if (log_cap() >= Level::Debug) log_text(Level::Debug, kModule, line_text(c, frames));
  lie_line(frames);
}

bool queued() noexcept { return g_queued.load(std::memory_order_acquire); }

std::optional<std::pair<std::vector<Queued>, Kept>> take_for_send(u64 number) { return drain(number); }

std::optional<std::pair<std::vector<Queued>, Kept>> take_for_send(u64 number, usize most) {
  return drain(number, std::max<usize>(most, 1));
}

void send(u64 number) {
  auto drained = drain(number);
  if (!drained) return;
  auto& [copies, buffer] = *drained;
  if (g_hooks.host_copy_send != nullptr) g_hooks.host_copy_send(number, buffer.get(), copies);
  // A buffer of its own is kept until this submission has finished (its
  // queue ran behind the copy); an arena's piece by its arena.
  for (Queued& q : copies)
    if (!q.arena && g_hooks.host_retire != nullptr) g_hooks.host_retire(q.buffer.release());
}

void install() {
  descriptor::host::HostHooks h = descriptor::host::host_hooks();
  h.heapfeed_card_buffer = [](ID3D12Resource** buffer, u64* from, u64* len) {
    auto card = card_buffer();
    if (!card) return false;
    *buffer = card->buffer.release();
    *from = card->start;
    *len = card->len;
    return true;
  };
  h.heapfeed_copy_holding = [](u64 base, u64 width) { return copy_holding(base, width) != nullptr; };
  h.heapfeed_copy = [](u64 at, u64 len) {
    const Shadow* const copy = copy_holding(at, len);
    return copy != nullptr ? *copy : Shadow{};
  };
  h.heapfeed_holds = [](u64 at, u64 len) { return holds(at, len); };
  descriptor::host::set_host_hooks(h);
  list::ListHooks l = list::list_hooks();
  l.heapfeed_holds = [](u64 at, u64 len) { return holds(at, len); };
  list::set_list_hooks(l);
  queue::QueueHooks q = queue::queue_hooks();
  q.heapfeed_layer_wrote = [](uptr at, usize len) { layer_wrote(at, len); };
  queue::set_queue_hooks(q);
}

namespace detail {

OutsidePieces outside(usize from, usize to, std::span<const std::pair<usize, usize>> skip) {
  OutsidePieces out;
  if (from >= to) return out;
  if (skip.empty() || to <= skip.front().first || from >= skip.back().second) {
    out.push({from, to});
    return out;
  }
  usize at = from;
  for (const auto& [a, b] : skip) {
    if (b <= at) continue;
    if (a >= to) break;
    if (a > at) out.push({at, a});
    at = std::max(at, b);
    if (at >= to) break;
  }
  if (at < to) out.push({at, to});
  return out;
}

std::vector<std::pair<usize, usize>> joined(std::span<const std::pair<usize, usize>> ranges) {
  std::vector<Range> own;
  for (const Range& r : ranges)
    if (r.first < r.second) own.push_back(r);
  std::sort(own.begin(), own.end());
  std::vector<Range> out;
  out.reserve(own.size());
  for (const auto& [a, b] : own) {
    if (!out.empty() && a <= out.back().second)
      out.back().second = std::max(out.back().second, b);
    else
      out.emplace_back(a, b);
  }
  return out;
}

std::array<u64, 10> lie(std::span<const Queued> copies) {
  std::vector<const Queued*> order;
  order.reserve(copies.size());
  for (const Queued& q : copies) order.push_back(&q);
  std::sort(order.begin(), order.end(), [](const Queued* a, const Queued* b) { return a->at < b->at; });
  std::array<u64, 10> counts{};
  counts[0] = 1;
  counts[1] = order.size();
  // The copy before that reaches furthest.
  const Queued* reach = nullptr;
  for (const Queued* q : order) {
    if (reach != nullptr) {
      const u64 end = reach->at + reach->len;
      if (q->at < end) {
        counts[2] += 1;
      } else if (const u64 gap = q->at - end; gap == 0) {
        counts[3] += 1;
        counts[4] += q->buffer.get() == reach->buffer.get() && q->offset == reach->offset + reach->len ? 1 : 0;
      } else if (gap <= kLieNear) {
        counts[5] += 1;
        counts[6] += gap;
      } else if (gap <= kLieClose) {
        counts[7] += 1;
        counts[8] += gap;
      } else {
        counts[9] += 1;
      }
      if (q->at + q->len <= end) continue;
    }
    reach = q;
  }
  return counts;
}

std::string line_text(const std::array<u64, kCounts>& c, f64 frames) {
  const auto n = [&](u64 v) { return static_cast<f64>(v) / frames; };
  const auto mb = [&](u64 v) { return static_cast<f64>(v) / 1e6 / frames; };
  const auto en = [&](Event event) { return n(c[2 * static_cast<usize>(event)]); };
  const auto em = [&](Event event) { return mb(c[2 * static_cast<usize>(event) + 1]); };
  return std::format(
      "the fed graphics heap per frame: copies queued (MB) at cache write-backs {:.1f} ({:.2f}), the frame heaps' flip "
      "{:.1f} ({:.2f}), transient releases {:.1f} ({:.2f}), transient kicks {:.1f} ({:.2f}), retired transient pages still "
      "held at an enqueue {:.1f} ({:.2f}), the material constants {:.1f} ({:.2f}), the record pool {:.1f} ({:.2f}), views' "
      "instance lists {:.1f} ({:.2f}), writes of ours {:.1f} ({:.2f}); ranges refused in the card's own memory {:.2f} "
      "({:.3f} MB), dropped before the card buffer was made {:.2f} ({:.3f} MB); the feed's lock held by announcements "
      "{:.0f} microseconds; reads of title memory that faulted {:.2f}",
      en(Event::WriteBack), em(Event::WriteBack), en(Event::Flip), em(Event::Flip), en(Event::TransientRelease),
      em(Event::TransientRelease), en(Event::TransientKick), em(Event::TransientKick), en(Event::TransientRetired),
      em(Event::TransientRetired), en(Event::Material), em(Event::Material), en(Event::RecordPool), em(Event::RecordPool),
      en(Event::InstanceLists), em(Event::InstanceLists), en(Event::Layer), em(Event::Layer), n(c[kRefused]),
      mb(c[kRefused + 1]), n(c[kDropped]), mb(c[kDropped + 1]), n(c[kHeldUs]), n(c[kFaulted]));
}

std::optional<std::string> lie_text(const std::array<u64, 10>& sums, f64 frames) {
  std::array<f64, 10> c;
  for (usize i = 0; i < c.size(); ++i) c[i] = static_cast<f64>(sums[i]) / frames;
  if (c[0] == 0.0) return std::nullopt;
  // (The runs of spaces are the release's.)
  return std::format(
      "the fed graphics heap's copies by where they lie (LARP_CARD_TIMES), per frame: {:.1f} sends of {:.1f} copies; sorted "
      "by where they go in their send, each against the furthest byte those before it reach: {:.1f} begin          before "
      "it, {:.1f} at it ({:.1f} of them with their upload pieces touching too), {:.1f} within {} bytes          behind it "
      "({:.0f} bytes between), {:.1f} within {} ({:.1f} KB between), {:.1f} further; the first of          each send and "
      "those further make {:.1f} blocks",
      c[0], c[1], c[2], c[3], c[4], c[5], kLieNear, c[6], c[7], kLieClose, c[8] / 1e3, c[9], c[0] + c[9]);
}

std::array<u64, kCounts> counts() noexcept {
  std::array<u64, kCounts> c;
  for (usize i = 0; i < kCounts; ++i) c[i] = g_counts[i].load(std::memory_order_relaxed);
  return c;
}

std::array<u64, 4> uploads() noexcept {
  return {g_made[0].load(std::memory_order_relaxed), g_made[1].load(std::memory_order_relaxed),
          g_made[2].load(std::memory_order_relaxed), g_made[3].load(std::memory_order_relaxed)};
}

void reset() {
  Feed old;
  {
    const std::lock_guard guard(g_feed_mu);
    std::swap(old, g_feed);
    g_range[0].store(0, std::memory_order_release);
    g_range[1].store(0, std::memory_order_release);
    delete g_fed.exchange(nullptr, std::memory_order_acq_rel);
    g_queued.store(false, std::memory_order_release);
  }
  g_hooked.store(false, std::memory_order_relaxed);
  g_not_fed.store(false, std::memory_order_release);
  for (auto& c : g_counts) c.store(0, std::memory_order_relaxed);
  for (auto& c : g_made) c.store(0, std::memory_order_relaxed);
  for (auto& c : g_lie) c.store(0, std::memory_order_relaxed);
  g_transient[0].store(0, std::memory_order_relaxed);
  g_transient[1].store(0, std::memory_order_relaxed);
}

}  // namespace detail
}  // namespace larp::gpu::heapfeed
