// rt.rs's binding side (rt-5b of gpu-mods-a; larp-gpu rt.rs at 06c7b857). See gpu/rt_show.h.
#include "larp/gpu/rt_show.h"

#include <algorithm>
#include <mutex>
#include <string>
#include <vector>

#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/draw.h"

namespace larp::gpu::rt {

namespace {

ShowCalls g_calls;
std::array<std::array<std::atomic<u64>, 4>, kProgramsMost> g_p{};
std::array<std::atomic<u64>, 5> g_h{};

const Ready* is_made() { return map_calls().made != nullptr ? map_calls().made() : nullptr; }

void keep(const list::HostList* list, const HostRef& r) {
  if (g_calls.keep != nullptr) g_calls.keep(list, r);
}
void hold(const list::HostList* list, std::shared_ptr<void> thing) {
  if (map_calls().hold != nullptr) map_calls().hold(list, std::move(thing));
}
void retire_shown(Shown s) {
  if (map_calls().retire_shown != nullptr) map_calls().retire_shown(std::move(s));
}
std::optional<u64> view_at(u64 handle) {
  return g_calls.structure_view_at != nullptr ? g_calls.structure_view_at(handle) : std::nullopt;
}
void remake(u64 handle) {
  if (g_calls.remake != nullptr) g_calls.remake(handle);
}

// What a list keeps of a top level: its buffer, its span, what it holds.
void keep_top(const list::HostList* list, const HostRef& resource, const Held& span,
              const std::shared_ptr<Holds>& holds) {
  keep(list, resource);
  keep_span(list, span);
  if (holds) keep_holds(list, holds);
}

// Said once per hash (the Rust's SAID vectors).
bool first_said(std::mutex& lock, std::vector<std::string>& said, std::string_view hash) {
  const std::scoped_lock held(lock);
  if (std::ranges::find(said, hash) != said.end()) return false;
  said.emplace_back(hash);
  return true;
}

}  // namespace

const ShowCalls& show_calls() noexcept { return g_calls; }
void set_show_calls(const ShowCalls& calls) noexcept { g_calls = calls; }

std::atomic<u64>& p(usize program, usize what) noexcept { return g_p[program][what]; }
std::atomic<u64>& h(usize i) noexcept { return g_h[i]; }

std::optional<u64> hex(std::string_view hash) noexcept {
  if (!hash.empty() && hash.front() == '+') hash.remove_prefix(1);
  if (hash.empty()) return std::nullopt;
  u64 v = 0;
  for (const char ch : hash) {
    u64 d = 0;
    if (ch >= '0' && ch <= '9') {
      d = static_cast<u64>(ch - '0');
    } else if (ch >= 'a' && ch <= 'f') {
      d = static_cast<u64>(ch - 'a' + 10);
    } else if (ch >= 'A' && ch <= 'F') {
      d = static_cast<u64>(ch - 'A' + 10);
    } else {
      return std::nullopt;
    }
    if (v > (~u64{0} >> 4)) return std::nullopt;
    v = (v << 4) | d;
  }
  return v;
}

void count(std::string_view hash, usize what) {
  const std::optional<u64> v = hex(hash);
  if (!v || g_calls.program == nullptr) return;
  const std::optional<usize> k = g_calls.program(*v);
  if (k && *k < kProgramsMost) g_p[*k][what].fetch_add(1, std::memory_order_relaxed);
}

std::optional<std::pair<u64, u64>> structure(const list::HostList* list, std::optional<u64> title,
                                             std::string_view hash, u32 view) {
  (void)view;
  const Ready* ready = is_made();
  if (ready == nullptr) {
    count(hash, kPDropped);
    static std::once_flag once;
    std::call_once(once, [] {
      if (g_calls.said_dropped != nullptr) g_calls.said_dropped();
    });
    return std::nullopt;
  }
  const u64 pool = ready->copies.gpu;
  if (title) {
    // What the list keeps, taken under the map's lock as the Rust's look-up holds it.
    std::optional<std::pair<u64, u64>> found = with_map_read([&](const std::optional<Map>& m) {
      std::optional<std::pair<u64, u64>> out;
      if (!m) return out;
      const auto it = m->find(*title);
      if (it == m->end() || !it->second.top) return out;
      const Structure& s = it->second;
      keep_top(list, s.resource, s.span, s.holds);
      if (s.ranges) hold(list, s.ranges);
      u64 array = pool;
      if (s.range) {
        hold(list, s.range);
        array = pool + s.range->at();
      }
      out = std::pair<u64, u64>{s.gpu, array};
      return out;
    });
    if (found) {
      count(hash, kPBoundHost);
      return found;
    }
  }
  keep(list, ready->empty);
  count(hash, kPBoundEmpty);
  return std::pair<u64, u64>{ready->empty_gpu, pool};
}

HostRef show(u64 handle, u64 title, usize at) {
  const std::scoped_lock held(heap_slots_lock());
  std::optional<Slots>& slots = heap_slots_now();
  if (!slots) slots.emplace();
  Slots& s = *slots;
  std::optional<Shown> shown;
  if (const auto it = s.built.find(title); it != s.built.end()) {
    shown = it->second;
  } else if (const Ready* r = is_made()) {
    shown = Shown{r->empty, r->empty_gpu, nullptr, nullptr};
  }
  if (!shown) {
    h(kHUnready).fetch_add(1, std::memory_order_relaxed);
    s.by_handle.insert_or_assign(handle, std::pair<u64, std::optional<Shown>>{title, std::nullopt});
    return nullptr;
  }
  if (g_calls.make_view == nullptr || !g_calls.make_view(shown->gpu, at)) return nullptr;
  HostRef resource = shown->resource;
  // What it showed before goes once the submissions running now have finished.
  std::optional<Shown> old;
  if (const auto it = s.by_handle.find(handle); it != s.by_handle.end()) {
    old = std::move(it->second.second);
    it->second = std::pair<u64, std::optional<Shown>>{title, std::move(shown)};
  } else {
    s.by_handle.emplace(handle, std::pair<u64, std::optional<Shown>>{title, std::move(shown)});
  }
  if (old) retire_shown(std::move(*old));
  return resource;
}

void shown_built(const list::HostList* l, u64 dest, const HostRef& resource, u64 gpu, const Held& span,
                 const std::shared_ptr<Holds>& holds) {
  {
    const std::scoped_lock held(heap_slots_lock());
    std::optional<Slots>& slots = heap_slots_now();
    if (slots) {
      const auto b = slots->built.find(dest);
      if (b != slots->built.end() && b->second.gpu == gpu) {
        // Built in place: the slots show this buffer already, and keep what it holds now.
        std::vector<Shown*> now{&b->second};
        for (auto& kv : slots->by_handle) {
          if (kv.second.first == dest && kv.second.second) now.push_back(&*kv.second.second);
        }
        for (Shown* n : now) {
          if (n->gpu != gpu) continue;
          std::shared_ptr<Holds> old_holds = std::exchange(n->holds, holds);
          if (old_holds && g_calls.retire_holds != nullptr) g_calls.retire_holds(std::move(old_holds));
          Held old_span = std::exchange(n->span, span);
          if (old_span && g_calls.retire_span != nullptr) g_calls.retire_span(std::move(old_span));
        }
        return;
      }
    }
  }
  Shown shown{resource, gpu, span, holds};
  if (g_calls.defer_host != nullptr) {
    g_calls.defer_host(l, [dest, shown = std::move(shown)] {
      h(kHRetired).fetch_add(1, std::memory_order_relaxed);
      if (g_calls.retire_remake != nullptr) g_calls.retire_remake(Remake(dest, shown));
    });
  }
}

Remake::~Remake() {
  if (!shown) return;
  Shown now = std::move(*shown);
  shown.reset();
  h(kHRun).fetch_add(1, std::memory_order_relaxed);
  std::vector<u64> handles;
  {
    const std::scoped_lock held(heap_slots_lock());
    std::optional<Slots>& slots = heap_slots_now();
    if (!slots) slots.emplace();
    const u64 gpu = now.gpu;
    std::optional<Shown> old;
    if (const auto it = slots->built.find(dest); it != slots->built.end()) {
      old = std::move(it->second);
      it->second = std::move(now);
    } else {
      slots->built.emplace(dest, std::move(now));
    }
    if (old) retire_shown(std::move(*old));
    for (const auto& [handle, entry] : slots->by_handle) {
      if (entry.first == dest && (!entry.second || entry.second->gpu != gpu)) handles.push_back(handle);
    }
  }
  // Only a slot that still holds a view of this top level: one the title wrote with another view since leaves the
  // registry.
  std::vector<u64> stale;
  std::vector<u64> remade;
  for (const u64 handle : handles) (view_at(handle) == dest ? remade : stale).push_back(handle);
  if (!stale.empty()) {
    const std::scoped_lock held(heap_slots_lock());
    std::optional<Slots>& slots = heap_slots_now();
    if (slots) {
      for (const u64 handle : stale) {
        const auto it = slots->by_handle.find(handle);
        if (it == slots->by_handle.end()) continue;
        std::optional<Shown> old = std::move(it->second.second);
        slots->by_handle.erase(it);
        if (old) retire_shown(std::move(*old));
      }
    }
  }
  for (const u64 handle : remade) remake(handle);
}

bool heap_structures(const list::HostList* list, std::string_view hash) {
  if (is_made() == nullptr) {
    count(hash, kPDropped);
    return false;
  }
  h(kHDispatches).fetch_add(1, std::memory_order_relaxed);
  // A slot the title wrote with another view since is let go of here.
  std::vector<std::pair<u64, u64>> entries;
  {
    const std::scoped_lock held(heap_slots_lock());
    if (const std::optional<Slots>& s = heap_slots_now()) {
      for (const auto& [handle, entry] : s->by_handle) entries.emplace_back(handle, entry.first);
    }
  }
  std::vector<u64> stale;
  for (const auto& [handle, title] : entries) {
    if (view_at(handle) != title) stale.push_back(handle);
  }
  std::vector<u64> unmade;
  {
    const std::scoped_lock held(heap_slots_lock());
    std::optional<Slots>& slots = heap_slots_now();
    if (!slots) slots.emplace();
    for (const u64 handle : stale) {
      const auto it = slots->by_handle.find(handle);
      if (it == slots->by_handle.end()) continue;
      std::optional<Shown> old = std::move(it->second.second);
      slots->by_handle.erase(it);
      if (old) retire_shown(std::move(*old));
    }
    for (const auto& [handle, entry] : slots->by_handle) {
      if (!entry.second) unmade.push_back(handle);
    }
  }
  for (const u64 handle : unmade) remake(handle);
  std::vector<u64> titles;
  usize shown = 0;
  {
    const std::scoped_lock held(heap_slots_lock());
    if (const std::optional<Slots>& s = heap_slots_now()) {
      for (const auto& kv : s->by_handle) {
        const auto& [title, now] = kv.second;
        if (now) {
          shown += 1;
          keep_top(list, now->resource, now->span, now->holds);
        }
        if (std::ranges::find(titles, title) == titles.end()) titles.push_back(title);
      }
    }
  }
  with_map_read([&](const std::optional<Map>& m) {
    if (!m) return;
    for (const u64 title : titles) {
      const auto it = m->find(title);
      if (it != m->end() && it->second.top) keep_top(list, it->second.resource, it->second.span, it->second.holds);
    }
  });
  if (shown == 0) {
    h(kHNoneShown).fetch_add(1, std::memory_order_relaxed);
    static std::once_flag once;
    std::call_once(once, [hash] {
      if (g_calls.said_none_shown != nullptr) g_calls.said_none_shown(hash);
    });
  }
  return true;
}

std::optional<u64> pool() {
  const Ready* r = is_made();
  return r != nullptr ? std::optional<u64>(r->copies.gpu) : std::nullopt;
}

std::optional<u64> counters() {
  const Ready* r = is_made();
  return r != nullptr ? std::optional<u64>(r->counts_gpu) : std::nullopt;
}

void walks_bound(std::string_view hash) {
  count(hash, kPWalksBound);
  static std::mutex lock;
  static std::vector<std::string> said;
  if (first_said(lock, said, hash) && g_calls.said_walks != nullptr) g_calls.said_walks(hash);
}

void walks_unbuilt(std::string_view hash) {
  static std::mutex lock;
  static std::vector<std::string> said;
  if (first_said(lock, said, hash) && g_calls.said_unbuilt != nullptr) g_calls.said_unbuilt(hash);
}

void install_show() noexcept {
  draw::DrawHooks d = draw::draw_hooks();
  d.rt_walks_bound = [](std::string_view hash) { walks_bound(hash); };
  d.rt_heap_structures = [](const list::HostList* list, std::string_view hash) { return heap_structures(list, hash); };
  d.rt_walks_unbuilt = [](std::string_view hash) { walks_unbuilt(hash); };
  d.rt_structure = [](const list::HostList* list, std::optional<u64> title, std::string_view hash, u32 view) {
    return structure(list, title, hash, view);
  };
  d.rt_pool = [] { return pool(); };
  d.rt_counters = [] { return counters(); };
  draw::set_draw_hooks(d);
  descriptor::host::HostHooks hh = descriptor::host::host_hooks();
  hh.rt_show = [](u64 handle, u64 title, usize at) -> ID3D12Resource* {
    const HostRef r = show(handle, title, at);
    if (!r || show_calls().adopt == nullptr) return nullptr;
    return show_calls().adopt(r);
  };
  descriptor::host::set_host_hooks(hh);
}

}  // namespace larp::gpu::rt
