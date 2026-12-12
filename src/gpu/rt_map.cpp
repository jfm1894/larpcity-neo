// rt.rs's map (rt-5a of gpu-mods-a; larp-gpu rt.rs at 06c7b857). See gpu/rt_map.h.
#include "larp/gpu/rt_map.h"

#include <algorithm>

#include "larp/gpu/list.h"
#include "larp/gpu/pager.h"

namespace larp::gpu::rt {

namespace {

MapCalls g_calls;

void bump(usize i) { c(i).fetch_add(1, std::memory_order_relaxed); }

const Ready* is_made() { return g_calls.made != nullptr ? g_calls.made() : nullptr; }

std::optional<Chunks> chunks_of(const Held& span) {
  if (!span) return std::nullopt;
  return g_calls.span_chunks != nullptr ? g_calls.span_chunks(span) : Chunks{};
}

}  // namespace

const MapCalls& map_calls() noexcept { return g_calls; }
void set_map_calls(const MapCalls& calls) noexcept { g_calls = calls; }

// ---- Structure ----

u64 Structure::qword(const PostSlot& slot) noexcept {
  // The mapping of a buffer of at least `slot + 1` qwords, alive while the post-build buffer is; the card writes it
  // whole.
  const volatile u64* at = reinterpret_cast<const volatile u64*>(slot.first->data) + slot.second;
  return *at;
}

std::optional<u64> Structure::compacted_size() const noexcept {
  u64 n = 0;
  for (const std::optional<PostSlot>* s : {&updated, &compacted}) {
    if (!*s) continue;
    n = qword(**s);
    if (n != 0) break;
  }
  if (n == 0) return std::nullopt;
  return n <= size ? std::optional<u64>(n) : std::nullopt;
}

bool Structure::resized() const noexcept {
  const auto written = [](const std::optional<PostSlot>& slot) -> std::optional<u64> {
    if (!slot) return std::nullopt;
    const u64 n = qword(*slot);
    return n != 0 ? std::optional<u64>(n) : std::nullopt;
  };
  const std::optional<u64> update = written(updated);
  const std::optional<u64> build = written(compacted);
  return update && build && *update != *build;
}

// ---- MAP, SLOTS ----

std::shared_mutex& map_lock() noexcept {
  static std::shared_mutex m;
  return m;
}
std::optional<Map>& map_now() noexcept {
  static std::optional<Map> m;
  return m;
}
std::mutex& slots_lock() noexcept {
  static std::mutex m;
  return m;
}
std::map<u64, Slot>& slots_now() noexcept {
  static std::map<u64, Slot> s;
  return s;
}

bool size_copied(const list::HostList* l, usize to, usize from, u64 len) {
  if (len != 8) return false;
  std::optional<Slot> found;
  {
    const std::scoped_lock held(slots_lock());
    const auto it = slots_now().find(static_cast<u64>(from));
    if (it == slots_now().end()) return false;
    found = it->second;
  }
  if (g_calls.defer_write_mapped != nullptr) g_calls.defer_write_mapped(l, reinterpret_cast<u8*>(to), found->second, 8);
  if (g_calls.hold != nullptr) g_calls.hold(l, std::move(found->first));
  bump(kCPostGiven);
  return true;
}

// ---- the bottom levels ----

std::atomic<u64>& bottoms() noexcept {
  static std::atomic<u64> n{1};
  return n;
}

std::optional<Bottom> bottom(const Structure& s) {
  if (s.top) return std::nullopt;
  return Bottom{s.gpu, reinterpret_cast<usize>(s.resource.get()), reinterpret_cast<usize>(s.range.get()),
                chunks_of(s.span)};
}

void put(Map& m, u64 at, Structure s) {
  const std::optional<Bottom> now = bottom(s);
  std::optional<Structure> old;
  if (const auto it = m.find(at); it != m.end()) {
    old = std::move(it->second);
    it->second = std::move(s);
  } else {
    m.emplace(at, std::move(s));
  }
  const std::optional<Bottom> before = old ? bottom(*old) : std::nullopt;
  if (now != before) bottoms().fetch_add(1, std::memory_order_relaxed);
}

std::optional<Structure> gone(Map& m, u64 at) {
  const auto it = m.find(at);
  if (it == m.end()) return std::nullopt;
  std::optional<Structure> old(std::move(it->second));
  m.erase(it);
  if (!old->top) bottoms().fetch_add(1, std::memory_order_relaxed);
  return old;
}

LiveParts live_parts(const std::vector<LiveItem>& items, usize count) {
  LiveParts p;
  p.table.reserve(count * 2);
  p.offsets.reserve(count);
  p.buffers.reserve(count);
  p.leases.reserve(count);
  p.spans.reserve(count);
  p.ranges.reserve(count);
  for (const LiveItem& i : items) {
    if (i.top) continue;
    p.table.push_back(i.address);
    p.table.push_back(i.gpu);
    p.offsets.push_back(i.offset);
    p.buffers.push_back(*i.buffer);
    if (i.lease != nullptr) p.leases.push_back(*i.lease);
    if (i.span != nullptr) p.spans.push_back(*i.span);
    if (i.range != nullptr) p.ranges.push_back(*i.range);
  }
  return p;
}

std::atomic<u64>& tables() noexcept {
  static std::atomic<u64> n{0};
  return n;
}

namespace {
std::mutex g_live_lock;
std::optional<std::pair<u64, std::shared_ptr<Live>>> g_live;
}  // namespace

std::shared_ptr<Live> live() {
  const std::scoped_lock kept(g_live_lock);
  u64 at = 0;
  LiveParts p;
  {
    const std::shared_lock held(map_lock());
    const std::optional<Map>& m = map_now();
    at = bottoms().load(std::memory_order_relaxed);
    if (g_live && g_live->first == at) return g_live->second;
    usize count = 0;
    std::vector<LiveItem> items;
    if (m) {
      count = static_cast<usize>(std::count_if(m->begin(), m->end(), [](const auto& e) { return !e.second.top; }));
      items.reserve(m->size());
      for (const auto& [address, s] : *m) {
        items.push_back(LiveItem{s.top, address, s.gpu, s.range ? static_cast<u32>(s.range->at()) : kNone, &s.resource,
                                 s.lease ? &s.lease : nullptr, s.span ? &s.span : nullptr,
                                 s.range ? &s.range : nullptr});
      }
    }
    p = live_parts(items, count);
  }
  // (in the order of the title addresses: the map's)
  std::ranges::sort(p.buffers, {}, [](const HostRef& r) { return reinterpret_cast<usize>(r.get()); });
  const auto [first, last] = std::ranges::unique(p.buffers, {}, [](const HostRef& r) { return r.get(); });
  p.buffers.erase(first, last);
  auto out = std::make_shared<Live>();
  out->table = std::move(p.table);
  out->offsets = std::move(p.offsets);
  out->ranges = std::make_shared<std::vector<std::shared_ptr<Range>>>(std::move(p.ranges));
  out->holds = std::make_shared<Holds>(Holds{std::move(p.buffers), std::move(p.leases), std::move(p.spans)});
  tables().fetch_add(1, std::memory_order_relaxed);
  g_live = std::pair<u64, std::shared_ptr<Live>>{at, out};
  return out;
}

void live_forget() noexcept {
  std::optional<std::pair<u64, std::shared_ptr<Live>>> was;
  {
    const std::scoped_lock kept(g_live_lock);
    was.swap(g_live);
  }
}

void keep_holds(const list::HostList* list, const std::shared_ptr<Holds>& holds) {
  if (g_calls.first != nullptr && g_calls.first(list, reinterpret_cast<usize>(holds.get()))) {
    if (g_calls.hold != nullptr) g_calls.hold(list, holds);
  }
}

void keep_span(const list::HostList* list, const Held& span) {
  if (span && g_calls.first != nullptr && g_calls.first(list, reinterpret_cast<usize>(span.get()))) {
    if (g_calls.hold != nullptr) g_calls.hold(list, span);
  }
}

// ---- ends ----

void end_at(u64 at) {
  std::optional<Structure> was = with_map([at](std::optional<Map>& m) -> std::optional<Structure> {
    return m ? gone(*m, at) : std::nullopt;
  });
  bump(was ? kCFreed : kCFreedOther);
  ended(at, std::move(was));
}

void ended(u64 at, std::optional<Structure> was) {
  // The heap slots that show it keep it until the title writes them again.
  {
    const std::scoped_lock held(heap_slots_lock());
    std::optional<Slots>& s = heap_slots_now();
    if (s) {
      if (const auto it = s->built.find(at); it != s->built.end()) {
        Shown old = std::move(it->second);
        s->built.erase(it);
        if (g_calls.retire_shown != nullptr) g_calls.retire_shown(std::move(old));
      }
    }
  }
  was.reset();
}

namespace {
// The records named in [from, to) out of the map.
std::vector<std::pair<u64, Structure>> gone_in(u64 from, u64 to) {
  return with_map([from, to](std::optional<Map>& m) {
    std::vector<std::pair<u64, Structure>> out;
    if (!m) return out;
    std::vector<u64> names;
    for (auto it = m->lower_bound(from); it != m->end() && it->first < to; ++it) names.push_back(it->first);
    for (const u64 a : names) {
      if (std::optional<Structure> s = gone(*m, a)) out.emplace_back(a, std::move(*s));
    }
    return out;
  });
}
}  // namespace

void released(usize at, usize len) {
  if (is_made() == nullptr || len == 0) return;
  const u64 from = static_cast<u64>(at);
  const u64 to = static_cast<u64>(at) + static_cast<u64>(len);
  if (!with_map_read([](const std::optional<Map>& m) { return m.has_value(); })) return;
  for (auto& [name, s] : gone_in(from, to)) {
    bump(kCEndedWithMemory);
    if (!s.lease) bump(kCEndedUnleased);
    ended(name, std::move(s));
  }
}

void ended_in(u64 at, u64 len) {
  for (auto& [name, s] : gone_in(at, at + len)) ended(name, std::move(s));
}

void gone_at(u64 dest) {
  std::optional<Structure> was = with_map([dest](std::optional<Map>& m) -> std::optional<Structure> {
    return m ? gone(*m, dest) : std::nullopt;
  });
  was.reset();
}

// ---- the heap slots ----

std::mutex& heap_slots_lock() noexcept {
  static std::mutex m;
  return m;
}
std::optional<Slots>& heap_slots_now() noexcept {
  static std::optional<Slots> s;
  return s;
}

// ---- install ----

void install_map() noexcept {
  PoolCalls p = pool_calls();
  p.end_at = [](u64 at) { end_at(at); };
  p.ended_in = [](u64 at, u64 len) { ended_in(at, len); };
  p.gone_at = [](u64 dest) { gone_at(dest); };
  set_pool_calls(p);
  list::ListHooks l = list::list_hooks();
  l.rt_size_copied = [](const list::HostList* list, usize to, usize from, u64 len) {
    return size_copied(list, to, from, len);
  };
  list::set_list_hooks(l);
  pager::PagerHooks g = pager::pager_hooks();
  g.rt_released = [](usize address, usize len) { released(address, len); };
  pager::set_pager_hooks(g);
}

}  // namespace larp::gpu::rt
