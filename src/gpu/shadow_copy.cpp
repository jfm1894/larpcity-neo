// See gpu/shadow_copy.h. Port of larp-gpu shadow.rs at 06c7b857: `Shadow`
// and what works on a copy's own bytes (the snapshots, the compare, the
// merges, the card copies' dirty ranges, the counters).
#include "larp/gpu/shadow_copy.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <format>
#include <list>
#include <thread>
#include <tuple>

#include "larp/core/log.h"
#include "larp/core/platform.h"
#include "larp/gpu/regions.h"

namespace larp::gpu::shadow {

namespace {

constexpr const char* kModule = "larp_gpu::shadow";
constexpr auto kRelaxed = std::memory_order_relaxed;

CopyHooks g_hooks;
Counters g_counters;
std::atomic<u64> g_next_id{1};
std::atomic<u64> g_prepared{0};
std::atomic<u64> g_relay_fetched{0};
std::array<std::atomic<u64>, 8> g_race_said;

std::mutex g_carded_lock;
std::vector<std::weak_ptr<Shadow>> g_carded;

// Parts noted for snapshots and not yet taken: (from, to, bytes), addresses.
std::mutex g_snaps_lock;
std::vector<std::tuple<usize, usize, usize>> g_snaps;

u64 moment() { return g_hooks.moment ? g_hooks.moment() : 0; }
bool read_into(usize from, std::span<u8> into) {
  if (g_hooks.read_into) return g_hooks.read_into(reinterpret_cast<const u8*>(from), into);
  std::memcpy(into.data(), reinterpret_cast<const u8*>(from), into.size());
  return true;
}
std::optional<Writes> watch_writes(usize from, usize to) {
  return g_hooks.writes ? g_hooks.writes(from, to) : std::nullopt;
}
void mapped_read(usize caller, usize bytes) { g_counters.mapped_read[caller].fetch_add(bytes, kRelaxed); }
constexpr u64 lines64(u64 len) noexcept { return (len + 0xffff) & ~u64{0xffff}; }

// The snapshots of a submission's shader-written ranges, and the compare
// that finds what the shaders wrote, run on several threads across ranges:
// a submission's snapshots are noted as it is prepared and taken together
// when its refreshes are done (`take_snapshots`), and the compares of
// everything declared run together after the card (`find_all`), both cut
// into pieces of work of about 1 MiB for a few threads that are kept.

std::atomic<void (*)()> g_frame_thread{nullptr};
std::atomic<void (*)(WideDoing, u64, bool)> g_stall_doing{nullptr};

// stall::doing for as long as it lives.
struct Doing {
  WideDoing what;
  u64 n;
  Doing(WideDoing what_in, u64 n_in) : what(what_in), n(n_in) {
    if (auto f = g_stall_doing.load(std::memory_order_acquire)) f(what, n, true);
  }
  ~Doing() {
    if (auto f = g_stall_doing.load(std::memory_order_acquire)) f(what, n, false);
  }
  Doing(const Doing&) = delete;
  Doing& operator=(const Doing&) = delete;
};

// This thread's calls of `wide` are counted apart (`wide_behind`).
thread_local bool t_wide_behind = false;

// The jobs of one call of `wide` not yet taken: the call's number and the jobs.
struct WideBatch {
  u64 id = 0;
  std::deque<Job> jobs;
};

// Threads kept for `wide`: what they are to do, a batch to each call of it,
// and the word that there is something.
struct Workers {
  std::mutex lock;
  std::list<WideBatch> batches;
  std::condition_variable more;
};

// The next job: the first batch's; empty batches are let go.
Job next_job(std::list<WideBatch>& batches) {
  const auto pick = std::find_if(batches.begin(), batches.end(), [](const WideBatch& b) { return !b.jobs.empty(); });
  if (pick == batches.end()) return nullptr;
  Job job = std::move(pick->jobs.front());
  pick->jobs.pop_front();
  std::erase_if(batches, [](const WideBatch& b) { return b.jobs.empty(); });
  return job;
}

// The kept threads, started once. They live for the run (never joined).
Workers& workers() {
  static Workers* const kept = [] {
    auto* w = new Workers;
    const unsigned cores = std::thread::hardware_concurrency();
    const usize n = std::clamp<usize>(cores == 0 ? 4 : cores / 4, 2, 6);
    for (usize i = 0; i < n; ++i) {
      std::thread([w, i] {
        thread::set_name(std::format("larp-wide-{}", i));
        if (auto f = g_frame_thread.load(std::memory_order_acquire)) f();
        for (;;) {
          Job job;
          {
            std::unique_lock guard(w->lock);
            const Doing idle(WideDoing::Idle, 0);
            while (!(job = next_job(w->batches))) w->more.wait(guard);
          }
          job();
        }
      }).detach();
    }
    return w;
  }();
  return *kept;
}

u64 micros(std::chrono::steady_clock::duration d) {
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(d).count());
}

// Runs `jobs` on the kept threads and on this one, and returns when all of
// them are done.
void wide(std::vector<Job> jobs) {
  if (jobs.size() < 2) {
    for (Job& job : jobs) job();
    return;
  }
  static std::atomic<u64> calls{0};
  const u64 id = calls.fetch_add(1, kRelaxed);
  const bool behind = t_wide_behind;
  const auto started = std::chrono::steady_clock::now();
  Workers& w = workers();
  struct Left {
    std::mutex lock;
    std::condition_variable done;
    usize n = 0;
  };
  const auto left = std::make_shared<Left>();
  left->n = jobs.size();
  {
    std::lock_guard guard(w.lock);
    WideBatch batch;
    batch.id = id;
    for (Job& job : jobs) {
      batch.jobs.emplace_back([left, job = std::move(job)]() mutable {
        job();
        std::lock_guard n(left->lock);
        if (--left->n == 0) left->done.notify_all();
      });
    }
    w.batches.push_back(std::move(batch));
  }
  w.more.notify_all();
  for (;;) {
    Job job;
    {
      std::lock_guard guard(w.lock);
      // Whatever is at the head of the line.
      const auto head = std::find_if(w.batches.begin(), w.batches.end(), [](const WideBatch& b) { return !b.jobs.empty(); });
      const bool foreign = head != w.batches.end() && head->id != id;
      job = next_job(w.batches);
      if (foreign && job) g_counters.wide_pool[6].fetch_add(1, kRelaxed);
    }
    if (!job) break;
    job();
  }
  const auto ran = std::chrono::steady_clock::now() - started;
  {
    std::unique_lock n(left->lock);
    const Doing waiting(WideDoing::WideWait, left->n);
    while (left->n > 0) left->done.wait(n);
  }
  const usize at = behind ? 3 : 0;
  const auto all = std::chrono::steady_clock::now() - started;
  g_counters.wide_pool[at].fetch_add(1, kRelaxed);
  g_counters.wide_pool[at + 1].fetch_add(micros(all), kRelaxed);
  g_counters.wide_pool[at + 2].fetch_add(all > ran ? micros(all - ran) : 0, kRelaxed);
}

// Whether page `page` (of title memory) is stale against `copied` from page `base`.
bool stale_page(const std::vector<u64>& copied, usize base, usize page, u64 write) {
  if (page - base >= copied.size()) return true;
  const u64 at = copied[page - base];
  return at == 0 || write > at;
}

}  // namespace

void set_copy_hooks(const CopyHooks& hooks) noexcept { g_hooks = hooks; }
const CopyHooks& copy_hooks() noexcept { return g_hooks; }

void set_wide_hooks(const WideHooks& hooks) noexcept {
  g_frame_thread.store(hooks.frame_thread, std::memory_order_release);
  g_stall_doing.store(hooks.stall_doing, std::memory_order_release);
}

WideHooks wide_hooks() noexcept {
  WideHooks h;
  h.frame_thread = g_frame_thread.load(std::memory_order_acquire);
  h.stall_doing = g_stall_doing.load(std::memory_order_acquire);
  return h;
}

void wide_behind() noexcept { t_wide_behind = true; }

void wide_run(std::vector<Job> jobs) { wide(std::move(jobs)); }
Counters& counters() noexcept { return g_counters; }

ShadowRef Shadow::make(HostRef buffer, u8* data, u64 gpu, u64 start, u64 len) {
  auto s = std::make_shared<Shadow>();
  const u64 pages = (start + len + kPage - 1) / kPage - start / kPage;
  g_counters.live[0].fetch_add(1, kRelaxed);
  g_counters.live[1].fetch_add(len, kRelaxed);
  s->buffer = std::move(buffer);
  s->data = data;
  s->gpu_base = gpu;
  s->start = start;
  s->len = len;
  s->copied.assign(static_cast<usize>(pages), 0);
  s->used.store(moment(), kRelaxed);
  s->id = g_next_id.fetch_add(1, kRelaxed);
  s->counted = true;
  return s;
}

ShadowRef Shadow::make_pieces(HostRef buffer, u64 gpu, u64 start, u64 len) {
  ShadowRef s = make(std::move(buffer), nullptr, gpu, start, 0);
  g_counters.live[0].fetch_sub(1, kRelaxed);
  s->len = len;
  s->watched.store(kNotWatched, kRelaxed);
  s->owned_memory = true;
  s->pieces = true;
  return s;
}

Shadow::~Shadow() {
  if (!counted || pieces) return;
  auto& c = g_counters;
  c.live[0].fetch_sub(1, kRelaxed);
  c.live[1].fetch_sub(len, kRelaxed);
  if (mapped) c.mapped[0].fetch_sub(len, kRelaxed);
  if (uploaded) {
    c.uploaded_live[0].fetch_sub(1, kRelaxed);
    c.uploaded_live[1].fetch_sub(lines64(len), kRelaxed);
  } else if (fed_heap) {
  } else if (owned_memory) {
    c.owned_live[0].fetch_sub(1, kRelaxed);
    c.owned_live[1].fetch_sub(lines64(len), kRelaxed);
    if (window) c.owned_live[2].fetch_sub(1, kRelaxed);
    if (taken) {
      c.taken_live[0].fetch_sub(1, kRelaxed);
      c.taken_live[1].fetch_sub(lines64(len), kRelaxed);
    }
  } else if (!card && !window && !mapped && lines64(len) < kCardLeast) {
    c.small[0].fetch_sub(1, kRelaxed);
  }
  if (card) {
    c.card_bytes[0].fetch_sub(card->size, kRelaxed);
    if (card->before) c.card_bytes[1].fetch_sub(card_hash_bytes(card->size), kRelaxed);
  }
}

u64 Shadow::room(u64 address) const noexcept {
  const u64 width = owned_memory ? lines64(len) : len;
  return start + width > address ? start + width - address : 0;
}

bool Shadow::unwatched() const noexcept { return watched.load(kRelaxed) == kNotWatched; }

void Shadow::used_again() {
  if (window && g_hooks.note_used) g_hooks.note_used(used);
}

void Shadow::used_by(const ShadowRef& self, void* list, u64, u64, u32) {
  self->used_again();
  if (self->uploaded && self->uploaded->lock_open() && g_hooks.note_open_use) {
    (void)g_hooks.note_open_use(list, self->uploaded);
  }
}

void Shadow::refresh(const ShadowRef& self, void* list, u64 address, u64 len, u32 ask) {
  // The layer's card buffer: only held.
  if (self->owned_memory) {
    (void)owned_use(self, list, address, len, ask);
    return;
  }
  len = std::min(len, self->start + self->len - address);
  if (g_hooks.defer_refresh) g_hooks.defer_refresh(list, self, static_cast<usize>(address), static_cast<usize>(len), ask);
}

bool Shadow::owned_use(const ShadowRef& self, void* list, u64, u64, u32) {
  const bool first = g_hooks.hold_copy ? g_hooks.hold_copy(list, self) : false;
  // A buffer object's copy: a list that uses it while a write lock on it is
  // open is noted.
  if (self->uploaded) {
    if (self->uploaded->lock_open() && g_hooks.note_open_use) (void)g_hooks.note_open_use(list, self->uploaded);
    return first;
  }
  return first;
}

void Shadow::refresh_exact(const ShadowRef& self, void* list, u64 address, u64 len, u32 ask) {
  if (self->owned_memory) {
    (void)owned_use(self, list, address, len, ask);
    return;
  }
  len = std::min(len, self->start + self->len - address);
  if (g_hooks.defer_exact) g_hooks.defer_exact(list, self, static_cast<usize>(address), static_cast<usize>(len), ask);
}

std::pair<u64, u32> Shadow::host_shape() {
  std::call_once(shape_once_, [this] { shape_ = g_hooks.shape ? g_hooks.shape(buffer) : std::pair<u64, u32>{0, 0}; });
  return shape_;
}

std::optional<OnElement> Shadow::on_element(u64 address, u64 element) {
  if (!lines || address < start) return std::nullopt;
  const u64 offset = address - start;
  const auto from = detail::grid_start(offset, element, kLead);
  if (!from) return std::nullopt;
  const u64 end = kLead + lines->bytes;
  if (*from >= end) return std::nullopt;
  const u64 bytes = end - *from;
  const u64 at = kLead + offset - *from;
  std::lock_guard guard(lines->made_lock);
  for (const auto& m : lines->made) {
    if (m.first == *from) return OnElement{m.second, at, bytes};
  }
  HostRef made = g_hooks.buffer_from ? g_hooks.buffer_from(lines->heap, *from, bytes, element) : nullptr;
  if (!made) return std::nullopt;
  log_text(Level::Debug, kModule,
           std::format("fed graphics heap: a buffer of {} MB placed at {:#x} of its host heap of {} MB for typed buffer "
                       "views of {}-byte elements on its element grid",
                       bytes >> 20, *from, end >> 20, element));
  lines->made.emplace_back(*from, made);
  return OnElement{std::move(made), at, bytes};
}

Range Shadow::inside(usize address, usize n) const noexcept {
  const usize s = static_cast<usize>(start), e = static_cast<usize>(start + len);
  const usize from = std::clamp(address, s, e);
  return {from - s, std::clamp(address + n, from, e) - s};
}

void Shadow::gpu_writes(const ShadowRef& self, void* list, u64 address, u64 len) {
  const auto hold = [&] {
    if (g_hooks.hold_copy) (void)g_hooks.hold_copy(list, self);
  };
  // The fed heap: what shaders write stays in its card buffer.
  if (self->fed_heap) return hold();
  len = std::min(len, self->left(address));
  // A buffer object's copy: the object leaves the class; what these shaders
  // write stays in this copy.
  if (self->uploaded) {
    self->uploaded->leave(bufobj::Leave::ShaderWrites);
    return hold();
  }
  // Memory the GPU owns: what shaders write stays in the copy; of a
  // readback object it is copied back behind the submission.
  if (self->owned_memory) {
    if (self->pieces && g_hooks.pieces_gpu_written) g_hooks.pieces_gpu_written(address, len);
    hold();
    if (self->readback && g_hooks.note_readback) {
      g_hooks.note_readback(list, self, static_cast<usize>(address), static_cast<usize>(len));
    }
    return;
  }
  if (g_hooks.defer_gpu_write) g_hooks.defer_gpu_write(list, self, static_cast<usize>(address), static_cast<usize>(len));
}

void Shadow::closing(usize address, usize n) {
  if (owned_memory) return;
  const Range range{address, address + n};
  std::lock_guard guard(pending_lock);
  {
    std::lock_guard f(flights_lock);
    flights.declare(range, g_prepared.load(kRelaxed));
  }
  if (pending.contains(range)) return;
  pending.push(range);
  pending.close(range);
}

void Shadow::writing(usize address, usize n) {
  if (owned_memory) return;
  if (mapped) g_counters.mapped[3].fetch_add(1, kRelaxed);
  const Range range{address, address + n};
  std::lock_guard guard(pending_lock);
  // Counted for this submission (once), whether or not an earlier one still
  // holds the range.
  {
    std::lock_guard f(flights_lock);
    flights.declare(range, g_prepared.load(kRelaxed));
  }
  // A range declared closed only has no snapshot yet: it gets one now.
  if (pending.contains(range)) {
    if (!pending.closed(range) || card) return;
    pending.reopen(range);
  }
  // In the card's memory: no snapshot.
  if (card) {
    pending.push(range);
    return;
  }
  // The parts no declared range holds yet: their bytes are taken now.
  std::vector<Range> parts{inside(address, n)};
  for (const Range& r : pending.list()) {
    if (r.second <= address || r.first >= address + n || r == range || pending.closed(r)) continue;
    const Range in = inside(r.first, r.second - r.first);
    std::vector<Range> rest;
    rest.reserve(parts.size() + 1);
    for (const Range& p : parts) {
      if (in.second <= p.first || in.first >= p.second) {
        rest.push_back(p);
        continue;
      }
      if (p.first < in.first) rest.emplace_back(p.first, in.first);
      if (in.second < p.second) rest.emplace_back(in.second, p.second);
    }
    parts = std::move(rest);
  }
  pending.push(range);
  usize taken_bytes = 0;
  for (const Range& p : parts) taken_bytes += p.second > p.first ? p.second - p.first : 0;
  g_counters.back_class[window ? 0 : 1].fetch_add(taken_bytes, kRelaxed);
  if (mapped) mapped_read(0, taken_bytes);
  std::lock_guard b(before_lock);
  if (!before) before = detail::pooled(static_cast<usize>(len));
  const usize at = reinterpret_cast<usize>(before->data());
  // Noted, and taken with the submission's other snapshots when its
  // refreshes are done (`take_snapshots`).
  std::lock_guard s(g_snaps_lock);
  const usize from = reinterpret_cast<usize>(data);
  for (const Range& p : parts) {
    if (p.first < p.second) g_snaps.emplace_back(from + p.first, at + p.first, p.second - p.first);
  }
}

usize Shadow::copy_back_with(usize address, usize n, std::vector<Range> found) {
  // (Memory the GPU owns has no declared ranges to put back.)
  if (owned_memory) return 0;
  std::lock_guard guard(before_lock);
  usize written = 0;
  const auto [from, to] = inside(address, n);
  const usize base = static_cast<usize>(start);
  compared(from, to);
  if (before && from < to) {
    const std::span<const u8> old(before->data() + from, to - from);
    // The pieces' guards opened together.
    opening(found);
    std::vector<u8> title;
    std::vector<Range> runs;
    for (const auto& [at, m] : found) {
      const std::span<u8> host(data + at, m);
      const usize place = at;
      const auto first = detail::back_piece(host, old.subspan(at - from, m), title, runs, [&](usize f, std::span<u8> t) {
        return read_into(base + place + f, t);
      });
      if (!first) continue;
      // Only the runs the GPU changed.
      written += detail::store_runs(base + at + *first, title, runs);
    }
  }
  return written;
}

void Shadow::compared(usize from, usize to) {
  auto& c = g_counters.back_class;
  c[window ? 2 : 3].fetch_add(to - from, kRelaxed);
  c[window ? 5 : 6].fetch_add(1, kRelaxed);
  if (!window && len >= (u64{1} << 20)) c[4].fetch_add(to - from, kRelaxed);
}

void Shadow::relay_compared(usize address, usize n) {
  const auto [from, to] = inside(address, n);
  compared(from, to);
}

usize Shadow::relay_merge(usize at, usize n, std::vector<u8>& now, std::vector<u8>& title) {
  const usize base = static_cast<usize>(start);
  if (card || owned_memory || n == 0 || at + n > static_cast<usize>(len)) return 0;
  std::lock_guard guard(before_lock);
  if (!before) {
    race(4, std::format("copy {}: merge of {:#x}+{:#x} found no snapshot", id, base + at, n));
    return 0;
  }
  if (mapped) mapped_read(3, n);
  // The card may write the mapping meanwhile: each byte read is one it held at some moment.
  now.assign(data + at, data + at + n);
  std::span<u8> kept(before->data() + at, n);
  const auto first = detail::first_difference(now, kept);
  if (!first) return 0;
  const usize last = detail::last_difference(now, kept).value_or(*first);
  at += *first;
  n = last + 1 - *first;
  const std::span<const u8> now_part(now.data() + *first, n);
  kept = kept.subspan(*first, n);
  title.assign(n, 0);
  // Title memory not there: looked at again when the next flight that
  // declared the range lands (the snapshot stays as it is).
  if (!read_into(base + at, title)) {
    race(5, std::format("copy {}: merge of {:#x}+{:#x} left, title memory not there", id, base + at, n));
    return 0;
  }
  std::vector<Range> runs;
  detail::merge_piece(now_part, kept, title, 0, runs);
  std::copy(now_part.begin(), now_part.end(), kept.begin());
  return detail::store_runs(base + at, title, runs);
}

void Shadow::copy_back_done(std::span<const Range> ranges) {
  std::lock_guard guard(pending_lock);
  std::vector<Range> free;
  {
    std::lock_guard f(flights_lock);
    free = flights.done(ranges);
  }
  if (!free.empty()) {
    std::sort(free.begin(), free.end());
    pending.retain([&](const Range& r) { return !std::binary_search(free.begin(), free.end(), r); });
  }
  if (!pending.list().empty() || card) return;
  std::optional<std::vector<u8>> bytes;
  {
    std::lock_guard b(before_lock);
    bytes.swap(before);
  }
  if (!bytes) return;
  // Parts noted for the snapshot and not yet taken: none, if nothing
  // declared is released early.
  {
    const usize lo = reinterpret_cast<usize>(bytes->data()), hi = lo + bytes->capacity();
    std::lock_guard s(g_snaps_lock);
    const auto noted = std::count_if(g_snaps.begin(), g_snaps.end(), [&](const auto& t) {
      return std::get<1>(t) >= lo && std::get<1>(t) < hi;
    });
    if (noted > 0) {
      race(2, std::format("copy {} at {:#x}: snapshot given back with {} parts noted, {} ranges released now", id, start,
                          noted, ranges.size()));
    }
  }
  detail::give_back(std::move(*bytes));
}

bool Shadow::writes_pending() {
  std::lock_guard guard(pending_lock);
  return !pending.list().empty();
}

std::optional<usize> Shadow::stale_why(usize address, usize n) {
  const usize s = static_cast<usize>(start), e = static_cast<usize>(start + len);
  const usize from = std::max(address, s), to = std::min(address + n, e);
  if (from >= to) return std::nullopt;
  const std::vector<Range> held_ranges = busy(from, to);
  if (held_ranges.empty()) return std::nullopt;
  if (watched.load(kRelaxed) == kNotWatched) return 0;
  const usize base = s / kPage;
  std::lock_guard guard(copied_lock);
  for (const auto& [a, b] : held_ranges) {
    const auto asked_now = g_hooks.asked ? g_hooks.asked(a, b) : std::nullopt;
    if (!asked_now) return 1;
    for (const auto& [page, write] : asked_now->written) {
      if (page >= base && stale_page(copied, base, page, write)) return 2;
    }
  }
  return std::nullopt;
}

bool Shadow::merge_under_writes(usize address, usize n, usize& runs_left) {
  const usize s = static_cast<usize>(start), e = static_cast<usize>(start + len);
  const usize from = std::max(address, s), to = std::min(address + n, e);
  // Memory the GPU owns: the title's bytes are never put in.
  if (from >= to || owned_memory) return false;
  // Not the closed ranges: a card copy of a flight writes them over whatever is put in now.
  std::vector<Range> open;
  {
    std::lock_guard guard(pending_lock);
    for (const Range& r : pending.list()) {
      if (r.first < to && r.second > from && !pending.closed(r)) {
        open.emplace_back(std::max(r.first, from), std::min(r.second, to));
      }
    }
  }
  if (open.empty()) return false;
  auto& settles = g_counters.merge_settles;
  auto& merged = g_counters.merged;
  if (watched.load(kRelaxed) == kNotWatched) {
    settles[0].fetch_add(1, kRelaxed);
    return true;
  }
  const usize base = s / kPage;
  std::vector<u8> page_bytes(kPage);
  for (const auto& [a, b] : open) {
    // As the refresh itself asks (`update_free`).
    const auto w = watch_writes(a, b);
    if (!w) {
      settles[1].fetch_add(1, kRelaxed);
      return true;
    }
    std::vector<usize> stale;
    {
      std::lock_guard guard(copied_lock);
      for (const auto& [page, write] : w->written) {
        if (page >= base && stale_page(copied, base, page, write)) stale.push_back(page);
      }
    }
    for (const usize page : stale) {
      const usize lo = std::max(page * kPage, a), hi = std::min((page + 1) * kPage, b);
      if (lo >= hi) continue;
      const usize m = hi - lo;
      const std::span<u8> title(page_bytes.data(), m);
      {
        // The lock of the copy's reference, from before title memory is
        // read until the title's bytes are in (the copy-back's thread
        // merges under the same lock).
        std::lock_guard guard(before_lock);
        // A page that is not there is left as it is, and looked at again next time.
        if (!read_into(lo, title)) continue;
        merged[0].fetch_add(1, kRelaxed);
        const usize at = lo - s;
        if (card) {
          const std::span<u8> kept(data + at, m);
          const std::vector<Range> runs = detail::changed_runs(title, kept);
          if (runs.size() > runs_left) {
            settles[3].fetch_add(1, kRelaxed);
            return true;
          }
          runs_left -= runs.size();
          for (const auto& [r, k] : runs) {
            std::memcpy(kept.data() + r, title.data() + r, k);
            card_changed(at + r, at + r + k);
            merged[1].fetch_add(1, kRelaxed);
            merged[2].fetch_add(k, kRelaxed);
          }
        } else {
          if (!before) {
            settles[2].fetch_add(1, kRelaxed);
            return true;
          }
          const std::span<u8> kept(before->data() + at, m);
          for (const auto& [r, k] : detail::changed_runs(title, kept)) {
            // The card may be writing the copy beside these bytes; they are
            // written here and nothing around them.
            std::memcpy(data + at + r, title.data() + r, k);
            std::memcpy(kept.data() + r, title.data() + r, k);
            merged[1].fetch_add(1, kRelaxed);
            merged[2].fetch_add(k, kRelaxed);
          }
        }
      }
      // Taken, if the range holds all of the page that is in the copy.
      if (std::max(page * kPage, s) >= a && std::min((page + 1) * kPage, e) <= b) {
        std::lock_guard guard(copied_lock);
        if (page - base < copied.size()) copied[page - base] = w->now;
      }
    }
  }
  return false;
}

usize Shadow::update(usize address, usize n) {
  // Memory the GPU owns: the copy holds its bytes.
  if (owned_memory) return 0;
  const usize s = static_cast<usize>(start), e = static_cast<usize>(start + len);
  const usize from = std::max(address, s), to = std::min(address + n, e);
  if (from >= to) return 0;
  std::vector<Range> held_ranges;
  {
    std::lock_guard guard(pending_lock);
    for (const Range& r : pending.list()) {
      if (r.first < to && r.second > from) held_ranges.push_back(r);
    }
  }
  if (finals::touches(from, to)) {
    if (const auto bytes = update_final(outside(from, to, held_ranges))) return *bytes;
  }
  if (!held_ranges.empty()) {
    std::sort(held_ranges.begin(), held_ranges.end());
    std::vector<Range> gaps;
    usize at = from;
    for (const auto& [a, b] : held_ranges) {
      if (a > at) gaps.emplace_back(at, a);
      at = std::max(at, b);
    }
    if (at < to) gaps.emplace_back(at, to);
    usize bytes = 0;
    for (const auto& [a, b] : gaps) bytes += update_free(a, b);
    return bytes;
  }
  return update_free(from, to);
}

std::optional<usize> Shadow::update_final(std::span<const Range> gaps) {
  bool any = false;
  usize bytes = 0;
  std::vector<Piece> parts;
  for (const auto& [from, to] : gaps) {
    auto got = finals::refresh(held, from, to, finals::Path::Refresh, [&](usize a, usize b) { return copy(a, b); });
    if (got) {
      any = true;
      bytes += got->second;
      for (const auto& [a, b] : got->first) parts.push_back({a, b, {from, to}});
    } else {
      parts.push_back({from, to, {from, to}});
    }
  }
  if (!any) return std::nullopt;
  return bytes + update_pieces(parts);
}

usize Shadow::update_pieces(std::span<const Piece> parts) {
  usize bytes = 0;
  usize i = 0;
  while (i < parts.size()) {
    const Range span = parts[i].span;
    usize k = i + 1;
    while (k < parts.size() && parts[k].span == span && parts[k].a / kPage <= (parts[k - 1].b - 1) / kPage + 1) ++k;
    std::vector<Range> group;
    for (usize j = i; j < k; ++j) group.emplace_back(parts[j].a, parts[j].b);
    i = k;
    const usize first = group.front().first, last = group.back().second;
    if (watched.load(kRelaxed) != kNotWatched) {
      if (const auto w = watch_writes(first, last)) {
        watched.store(1, kRelaxed);
        bytes += copy_stale_pieces(group, span, w->now, w->written);
        continue;
      }
      watched.store(kNotWatched, kRelaxed);
    }
    for (const auto& [a, b] : group) bytes += update_free(a, b);
  }
  return bytes;
}

usize Shadow::copy_stale_pieces(std::span<const Range> group, Range span, u64 now,
                                std::span<const std::pair<usize, u64>> written) {
  const usize s = static_cast<usize>(start), e = static_cast<usize>(start + len);
  const usize base = s / kPage;
  const usize first = group.front().first / kPage;
  const usize last = (group.back().second - 1) / kPage;
  // Per page: stale or not.
  std::vector<u8> stale;
  stale.reserve(last + 1 - first);
  {
    std::lock_guard guard(copied_lock);
    usize w = 0;
    while (w < written.size() && written[w].first < first) ++w;
    for (usize page = first; page <= last; ++page) {
      u64 write = 0;
      if (w < written.size() && written[w].first == page) write = written[w++].second;
      u64& at = copied[page - base];
      if (at == 0 || write > at) {
        stale.push_back(1);
        if (std::max(page * kPage, s) >= span.first && std::min((page + 1) * kPage, e) <= span.second) at = now;
      } else {
        stale.push_back(0);
      }
    }
  }
  usize bytes = 0;
  for (const auto& [a, b] : group) {
    std::optional<usize> run;
    const usize lo = a / kPage, hi = (b - 1) / kPage;
    for (usize page = lo; page <= hi + 1; ++page) {
      const bool is_stale = page <= hi && stale[page - first] != 0;
      if (is_stale) {
        if (!run) run = page;
      } else if (run) {
        bytes += copy(std::max(*run * kPage, a), std::min(page * kPage, b));
        run.reset();
      }
    }
  }
  return bytes;
}

usize Shadow::update_free(usize from, usize to) {
  if (watched.load(kRelaxed) != kNotWatched) {
    if (const auto w = watch_writes(from, to)) {
      watched.store(1, kRelaxed);
      return copy_stale(from, to, w->now, w->written);
    }
    watched.store(kNotWatched, kRelaxed);
  }
  (void)copy(from, to);
  return to - from;
}

usize Shadow::copy_stale(usize from, usize to, u64 now, std::span<const std::pair<usize, u64>> written) {
  const usize s = static_cast<usize>(start), e = static_cast<usize>(start + len);
  const usize base = s / kPage;
  std::lock_guard guard(copied_lock);
  usize w = 0;
  usize bytes = 0;
  std::optional<usize> run;
  const usize last = (to - 1) / kPage;
  for (usize page = from / kPage; page <= last; ++page) {
    // (The Rust peeks: an entry below `page` stays at the front and matches nothing after.)
    u64 write = 0;
    if (w < written.size() && written[w].first == page) write = written[w++].second;
    u64& at = copied[page - base];
    if (at == 0 || write > at) {
      if (std::max(page * kPage, s) >= from && std::min((page + 1) * kPage, e) <= to) at = now;
      if (!run) run = page;
    } else if (run) {
      bytes += copy(std::max(*run * kPage, from), std::min(page * kPage, to));
      run.reset();
    }
  }
  if (run) bytes += copy(std::max(*run * kPage, from), std::min((last + 1) * kPage, to));
  return bytes;
}

usize Shadow::copy(usize from, usize to) {
  const usize s = static_cast<usize>(start), e = static_cast<usize>(start + len);
  from = std::max(from, s);
  to = std::min(to, e);
  u8* at = data + (from - s);
  if (g_hooks.copy_mapped) {
    g_hooks.copy_mapped(at, reinterpret_cast<const u8*>(from), to - from, false);
  } else {
    std::memcpy(at, reinterpret_cast<const u8*>(from), to - from);
  }
  card_changed(from - s, to - s);
  return to - from;
}

std::array<usize, 3> Shadow::take_exact(std::span<const Range> ranges) {
  if (owned_memory) return {0, 0, 0};
  const std::vector<Range> cut_ranges = cut(ranges);
  if (cut_ranges.empty()) return {0, 0, 0};
  const std::vector<Range> held_ranges = busy(cut_ranges.front().first, cut_ranges.back().second);
  std::vector<Range> free;
  for (const auto& [lo, hi] : cut_ranges) {
    const auto out = outside(lo, hi, held_ranges);
    free.insert(free.end(), out.begin(), out.end());
  }
  usize copied_bytes = 0;
  for (const auto& [lo, hi] : free) {
    std::vector<Range> plain;
    auto got = finals::refresh(held, lo, hi, finals::Path::BySize, [&](usize a, usize b) {
      regions::why(a, b, regions::Why::Final);
      return copy(a, b);
    });
    if (got) {
      copied_bytes += got->second;
      plain = std::move(got->first);
    } else {
      plain.emplace_back(lo, hi);
    }
    for (const auto& [a, b] : plain) {
      regions::why(a, b, regions::Why::BySize);
      copied_bytes += copy(a, b);
    }
  }
  usize asked_bytes = 0, free_bytes = 0;
  for (const auto& r : cut_ranges) asked_bytes += r.second - r.first;
  for (const auto& r : free) free_bytes += r.second - r.first;
  return {cut_ranges.size(), copied_bytes, asked_bytes - free_bytes};
}

std::vector<Range> Shadow::cut(std::span<const Range> ranges) const {
  const usize s = static_cast<usize>(start), e = static_cast<usize>(start + len);
  std::vector<Range> in;
  for (const auto& [a, b] : ranges) {
    const Range r{std::max(a, s), std::min(b, e)};
    if (r.first < r.second) in.push_back(r);
  }
  return joined(std::move(in));
}

std::vector<Range> Shadow::busy(usize from, usize to) {
  std::vector<Range> out;
  std::lock_guard guard(pending_lock);
  for (const Range& r : pending.list()) {
    if (r.first < to && r.second > from) out.emplace_back(std::max(r.first, from), std::min(r.second, to));
  }
  return out;
}

void Shadow::card_changed(usize from, usize to) {
  if (!card || from >= to) return;
  std::lock_guard guard(card->dirty_lock);
  if (!card->dirty.empty()) {
    Range& last = card->dirty.back();
    if (from <= last.second && to >= last.first) {
      last = {std::min(last.first, from), std::max(last.second, to)};
      return;
    }
  }
  card->dirty.emplace_back(from, to);
}

std::optional<Shadow::Sides> Shadow::card_sides() {
  if (!card) return std::nullopt;
  std::lock_guard guard(card->before_lock);
  return Sides{card->staging, card->before, card->size};
}

std::optional<CardSpan> Shadow::card_span(usize address, usize end) const noexcept {
  const auto [from, to] = inside(address, end > address ? end - address : 0);
  if (from >= to) return std::nullopt;
  return detail::card_span_of(static_cast<usize>(start), from, to);
}

CardSpan Shadow::card_run(usize from, usize to) const noexcept {
  to = std::min(to, static_cast<usize>(len));
  return detail::card_span_of(static_cast<usize>(start), std::min(from, to > 0 ? to - 1 : 0), to);
}

Range Shadow::card_piece(const CardSpan& span, u32 i) const noexcept {
  return detail::card_piece_of(static_cast<usize>(start), static_cast<usize>(len), span, i);
}

void Shadow::opening(std::span<const Range> parts) {
  if (!g_hooks.opening) return;
  std::vector<Range> at;
  at.reserve(parts.size());
  for (const auto& [a, n] : parts) at.emplace_back(static_cast<usize>(start) + a, n);
  g_hooks.opening(at);
}

usize Shadow::card_merge(usize at, std::span<const u8> gpu, std::vector<u8>& title) {
  const usize base = static_cast<usize>(start);
  if (!card || at + gpu.size() > static_cast<usize>(len)) return 0;
  std::span<u8> old(data + at, gpu.size());
  const auto first = detail::first_difference(gpu, old);
  if (!first) return 0;
  const usize last = detail::last_difference(gpu, old).value_or(*first);
  at += *first;
  const usize n = last + 1 - *first;
  gpu = gpu.subspan(*first, n);
  old = old.subspan(*first, n);
  title.assign(n, 0);
  usize written = 0;
  if (read_into(base + at, title)) {
    std::vector<Range> runs;
    detail::merge_piece(gpu, old, title, 0, runs);
    std::copy(title.begin(), title.end(), old.begin());
    written = detail::store_runs(base + at, title, runs);
  } else {
    std::copy(gpu.begin(), gpu.end(), old.begin());
  }
  card_changed(at, at + n);
  return written;
}

usize Shadow::card_merge_relay(usize at, std::span<const u8> gpu, u64 fetched_after, std::vector<u8>& title) {
  const usize base = static_cast<usize>(start);
  if (!card || at + gpu.size() > static_cast<usize>(len)) return 0;
  std::lock_guard side(before_lock);
  std::span<u8> held_bytes(data + at, gpu.size());
  const auto first = detail::first_difference(gpu, held_bytes);
  if (!first) return 0;
  const usize last = detail::last_difference(gpu, held_bytes).value_or(*first);
  at += *first;
  const usize n = last + 1 - *first;
  gpu = gpu.subspan(*first, n);
  held_bytes = held_bytes.subspan(*first, n);
  std::vector<Range> skip;
  {
    std::lock_guard d(card->dirty_lock);
    std::lock_guard s(card->sent_lock);
    for (const Range& r : card->dirty) {
      if (r.first < at + n && r.second > at) skip.push_back(r);
    }
    for (const auto& [a, b, as] : card->sent) {
      if (as > fetched_after && a < at + n && b > at) skip.emplace_back(a, b);
    }
  }
  title.assign(n, 0);
  const bool there = read_into(base + at, title);
  std::vector<Range> runs;
  for (auto [a, b] : outside(at, at + n, std::move(skip))) {
    a -= at;
    b -= at;
    detail::merge_piece(gpu.subspan(a, b - a), held_bytes.subspan(a, b - a), std::span<u8>(title).subspan(a, b - a), a,
                        runs);
    std::memcpy(held_bytes.data() + a, gpu.data() + a, b - a);
  }
  if (!there && !runs.empty()) {
    race(5, std::format("copy {} (card): merge of {:#x}+{:#x} into its CPU side only, title memory not there", id,
                        base + at, n));
  }
  if (!there) return 0;
  return detail::store_runs(base + at, title, runs);
}

std::array<u64, 10> card_stats() {
  std::array<u64, 10> out{};
  for (usize i = 0; i < 7; ++i) out[i] = g_counters.card_stats[i].exchange(0, kRelaxed);
  {
    std::lock_guard guard(g_carded_lock);
    out[7] = static_cast<u64>(std::count_if(g_carded.begin(), g_carded.end(), [](const auto& w) { return !w.expired(); }));
  }
  out[8] = g_counters.card_bytes[0].load(kRelaxed);
  out[9] = g_counters.card_bytes[1].load(kRelaxed);
  return out;
}

void card_joined(const ShadowRef& copy) {
  std::lock_guard guard(g_carded_lock);
  g_carded.push_back(copy);
}

std::vector<std::pair<ShadowRef, std::vector<Range>>> card_dirty(u64 sent_as) {
  std::vector<std::pair<ShadowRef, std::vector<Range>>> out;
  std::lock_guard guard(g_carded_lock);
  const u64 fetched = g_relay_fetched.load(std::memory_order_acquire);
  std::erase_if(g_carded, [&](const std::weak_ptr<Shadow>& weak) {
    ShadowRef copy = weak.lock();
    if (!copy) return true;
    std::vector<Range> ranges;
    if (Card* c = copy->card.get()) {
      std::lock_guard d(c->dirty_lock);
      ranges = std::move(c->dirty);
      c->dirty.clear();
      std::lock_guard s(c->sent_lock);
      std::erase_if(c->sent, [&](const auto& t) { return std::get<2>(t) <= fetched; });
      for (const auto& [a, b] : ranges) c->sent.emplace_back(a, b, sent_as);
    }
    if (!ranges.empty()) out.emplace_back(std::move(copy), joined(std::move(ranges)));
    return false;
  });
  return out;
}

void preparing(u64 number) noexcept { g_prepared.store(number, kRelaxed); }

void relay_fetched(u64 number) noexcept {
  u64 seen = g_relay_fetched.load(std::memory_order_acquire);
  while (seen < number && !g_relay_fetched.compare_exchange_weak(seen, number, std::memory_order_acq_rel)) {
  }
}

void race(usize kind, const std::string& what) {
  const u64 n = g_counters.race[kind].fetch_add(1, kRelaxed);
  if (kind != 6 && g_race_said[kind].fetch_add(1, kRelaxed) < 8) {
    log_text(Level::Warn, kModule, std::format("shader-written bytes at risk: {} kind={} count={}", what, kind, n + 1));
  }
}

void take_snapshots() {
  std::vector<std::tuple<usize, usize, usize>> snaps;
  {
    std::lock_guard guard(g_snaps_lock);
    snaps.swap(g_snaps);
  }
  if (snaps.empty()) return;
  g_counters.race[6].fetch_add(snaps.size(), kRelaxed);
  wide(detail::copy_jobs(std::move(snaps)));
}

std::vector<std::vector<Range>> find_all(std::span<const Scan> work) {
  std::vector<detail::ScanAt> scans;
  scans.reserve(work.size());
  for (const Scan& w : work) {
    Shadow& copy = *w.copy;
    const auto [from, to] = copy.inside(w.address, w.end > w.address ? w.end - w.address : 0);
    if (copy.mapped) mapped_read(1, to > from ? to - from : 0);
    // The snapshot's memory stays until the range is done with
    // (`copy_back_done`), which comes after this.
    std::lock_guard guard(copy.before_lock);
    if (copy.before) {
      scans.push_back({reinterpret_cast<usize>(copy.data), reinterpret_cast<usize>(copy.before->data()),
                       static_cast<usize>(copy.start), from, to});
    } else {
      if (from < to) race(4, std::format("copy {}: compare of {:#x}..{:#x} found no snapshot", copy.id, w.address, w.end));
      scans.push_back({});
    }
  }
  return detail::find_pieces(std::move(scans));
}

void back_line(f64 frames) {
  std::array<f64, 7> c{};
  bool any = false;
  for (usize i = 0; i < 7; ++i) {
    c[i] = static_cast<f64>(g_counters.back_class[i].exchange(0, kRelaxed)) / frames;
    any = any || c[i] != 0.0;
  }
  if (!any) return;
  const auto mb = [](f64 v) { return v / static_cast<f64>(1 << 20); };
  log_text(Level::Debug, kModule,
           std::format("shader writes looked for on the CPU per frame: {:.1f} MB compared in {:.0f} ranges of windows "
                       "outside buffers ({:.1f} MB snapshotted), {:.1f} MB in {:.0f} ranges of title buffers' copies "
                       "({:.1f} MB snapshotted), of them {:.1f} MB in copies of 1 MiB or more (the card would look there)",
                       mb(c[2]), c[5], mb(c[0]), mb(c[3]), c[6], mb(c[1]), mb(c[4])));
}

std::array<u64, 3> merged_stats() noexcept {
  return {g_counters.merged[0].exchange(0, kRelaxed), g_counters.merged[1].exchange(0, kRelaxed),
          g_counters.merged[2].exchange(0, kRelaxed)};
}
std::array<u64, 3> owned_copies() noexcept {
  return {g_counters.owned_live[0].load(kRelaxed), g_counters.owned_live[1].load(kRelaxed),
          g_counters.owned_live[2].load(kRelaxed)};
}
std::array<u64, 2> taken_copies() noexcept {
  return {g_counters.taken_live[0].load(kRelaxed), g_counters.taken_live[1].load(kRelaxed)};
}
std::array<u64, 2> uploaded_copies() noexcept {
  return {g_counters.uploaded_live[0].load(kRelaxed), g_counters.uploaded_live[1].load(kRelaxed)};
}

namespace detail {

std::vector<Job> copy_jobs(std::vector<std::tuple<usize, usize, usize>> copies) {
  std::vector<Job> jobs;
  std::vector<std::tuple<usize, usize, usize>> group;
  usize bytes = 0;
  const auto flush = [&] {
    if (group.empty()) return;
    jobs.emplace_back([group = std::exchange(group, {})] {
      // The caller's ranges: a host copy's mapping and its snapshot, which do not overlap.
      for (const auto& [src, dst, len] : group)
        std::memcpy(reinterpret_cast<u8*>(dst), reinterpret_cast<const u8*>(src), len);
    });
  };
  for (const auto& [src, dst, len] : copies) {
    for (usize at = 0; at < len;) {
      const usize n = std::min(kWideJob - bytes, len - at);
      group.emplace_back(src + at, dst + at, n);
      at += n;
      bytes += n;
      if (bytes >= kWideJob) {
        flush();
        bytes = 0;
      }
    }
  }
  flush();
  return jobs;
}

std::vector<std::vector<Range>> find_pieces(std::vector<ScanAt> scans) {
  // What a job finds: (which scan, its place among that scan's jobs, the pieces).
  struct Found {
    usize which;
    usize place;
    std::vector<Range> pieces;
  };
  // A job's part of a scan: the scan, then which and place.
  struct Part {
    ScanAt scan;
    usize which;
    usize place;
  };
  struct Shared {
    std::mutex lock;
    std::vector<Found> found;
  };
  const auto found = std::make_shared<Shared>();
  std::vector<Job> jobs;
  std::vector<Part> group;
  usize bytes = 0;
  const auto flush = [&] {
    if (group.empty()) return;
    jobs.emplace_back([found, group = std::exchange(group, {})] {
      std::vector<Found> mine;
      mine.reserve(group.size());
      for (const Part& p : group) {
        std::vector<Range> pieces;
        for (usize at = p.scan.from; at < p.scan.to;) {
          const usize n = std::min(kPiece - (p.scan.start + at) % kPiece, p.scan.to - at);
          // Inside the copy's mapping and its snapshot; nothing writes either
          // while a submission's results are compared.
          if (std::memcmp(reinterpret_cast<const u8*>(p.scan.data + at), reinterpret_cast<const u8*>(p.scan.before + at),
                          n) != 0)
            pieces.emplace_back(at, n);
          at += n;
        }
        mine.push_back(Found{p.which, p.place, std::move(pieces)});
      }
      std::lock_guard guard(found->lock);
      for (Found& f : mine) found->found.push_back(std::move(f));
    });
  };
  const usize count = scans.size();
  for (usize which = 0; which < count; ++which) {
    const ScanAt& s = scans[which];
    usize at = s.from;
    usize place = 0;
    while (at < s.to) {
      // Cut where pieces end, so that every job sees whole pieces.
      const usize room = std::max(kWideJob - bytes, kPiece);
      usize next = std::min(at + room, s.to);
      if (next < s.to) {
        next -= (s.start + next) % kPiece;
        if (next <= at) next = std::min(at + kPiece - (s.start + at) % kPiece, s.to);
      }
      group.push_back(Part{ScanAt{s.data, s.before, s.start, at, next}, which, place});
      bytes += next - at;
      place += 1;
      at = next;
      if (bytes >= kWideJob) {
        flush();
        bytes = 0;
      }
    }
  }
  flush();
  wide(std::move(jobs));
  std::vector<Found> all;
  {
    std::lock_guard guard(found->lock);
    all = std::move(found->found);
  }
  std::sort(all.begin(), all.end(),
            [](const Found& a, const Found& b) { return std::pair(a.which, a.place) < std::pair(b.which, b.place); });
  std::vector<std::vector<Range>> out(count);
  for (Found& f : all) out[f.which].insert(out[f.which].end(), f.pieces.begin(), f.pieces.end());
  return out;
}

usize store_runs(usize start, std::span<const u8> bytes, std::span<const Range> runs) {
  if (runs.empty()) return 0;
  const usize first = runs.front().first;
  const auto [last, n] = runs.back();
  struct Ctx {
    usize start;
    std::span<const u8> bytes;
    std::span<const Range> runs;
  } ctx{start, bytes, runs};
  const auto body = [](void* p) {
    const Ctx& c = *static_cast<Ctx*>(p);
    for (const auto& [a, m] : c.runs) {
      u8* to = reinterpret_cast<u8*>(c.start + a);
      if (g_hooks.write_mapped) {
        g_hooks.write_mapped(to, c.bytes.data() + a, m);
      } else {
        std::memcpy(to, c.bytes.data() + a, m);
      }
    }
  };
  if (g_hooks.our_write) {
    g_hooks.our_write(start + first, last + n - first, body, &ctx);
  } else {
    body(&ctx);
  }
  usize stored = 0;
  for (const auto& r : runs) stored += r.second;
  return stored;
}

void copy_reset() {
  g_hooks = CopyHooks{};
  auto zero = [](auto& a) {
    for (auto& v : a) v.store(0, kRelaxed);
  };
  zero(g_counters.live), zero(g_counters.owned_live), zero(g_counters.taken_live), zero(g_counters.uploaded_live);
  zero(g_counters.small), zero(g_counters.merge_settles), zero(g_counters.mapped), zero(g_counters.mapped_read);
  zero(g_counters.race), zero(g_counters.back_class), zero(g_counters.merged), zero(g_counters.card_bytes);
  zero(g_counters.card_stats), zero(g_counters.wide_pool), zero(g_race_said);
  g_prepared.store(0, kRelaxed);
  g_relay_fetched.store(0, kRelaxed);
  {
    std::lock_guard guard(g_carded_lock);
    g_carded.clear();
  }
  std::lock_guard guard(g_snaps_lock);
  g_snaps.clear();
}

}  // namespace detail

}  // namespace larp::gpu::shadow
