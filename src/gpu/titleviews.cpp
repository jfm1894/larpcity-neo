// titleviews.rs (rel-src 06c7b857): the title's views of its physical pages; see gpu/titleviews.h.
#include "larp/gpu/titleviews.h"

#include <iterator>
#include <map>
#include <mutex>
#include <set>
#include <utility>


namespace larp::gpu::titleviews {

namespace {

// A view: bytes, the section's handle, the offset in it.
struct Shape {
  usize bytes = 0;
  usize section = 0;
  u64 offset = 0;
};

struct Views {
  // By address.
  std::map<usize, Shape> views;
  // By section bytes, one block at a time (section, offset): the addresses of the views' blocks that show them.
  std::map<std::pair<usize, u64>, std::set<usize>> by_bytes;

  // Adds (or, with `add` false, removes) the blocks of the view at `at` to by_bytes. Views not aligned to
  // blocks are left out.
  void index(usize at, const Shape& w, bool add) {
    if (at % kAliasBlock != 0 || w.offset % kAliasBlock != 0) return;
    for (usize i = 0; i < w.bytes / kAliasBlock; ++i) {
      const std::pair<usize, u64> key{w.section, w.offset + static_cast<u64>(i * kAliasBlock)};
      const usize address = at + i * kAliasBlock;
      if (add) {
        by_bytes[key].insert(address);
      } else if (auto it = by_bytes.find(key); it != by_bytes.end()) {
        it->second.erase(address);
        if (it->second.empty()) by_bytes.erase(it);
      }
    }
  }

  // The view holding `at`: the last at or below it, if it reaches past it.
  [[nodiscard]] std::map<usize, Shape>::const_iterator holding(usize at) const {
    auto it = views.upper_bound(at);
    if (it == views.begin()) return views.end();
    --it;
    return it->first + it->second.bytes > at ? it : views.end();
  }
};

std::mutex g_lock;
Views g_views;
TitleviewsCalls g_calls;

}  // namespace

TitleviewsCalls titleviews_calls() noexcept { return g_calls; }
void set_titleviews_calls(const TitleviewsCalls& calls) noexcept { g_calls = calls; }

std::vector<usize> aliases_of_block(usize block) {
  std::lock_guard lock(g_lock);
  const Views& v = g_views;
  const auto view = v.holding(block);
  if (view == v.views.end()) return {};
  const std::pair<usize, u64> key{view->second.section, view->second.offset + static_cast<u64>(block - view->first)};
  std::vector<usize> out;
  if (auto it = v.by_bytes.find(key); it != v.by_bytes.end()) {
    for (const usize a : it->second) {
      if (a != block) out.push_back(a);
    }
  }
  return out;
}

void aliases_of_range(usize at, usize len, usize fewer_than, void (*each)(void*, usize), void* ctx) {
  std::lock_guard lock(g_lock);
  const Views& v = g_views;
  const usize first = at / kAliasBlock;
  const usize sum = at + len < at ? ~usize{0} : at + len;
  const usize end = sum / kAliasBlock + (sum % kAliasBlock != 0 ? 1 : 0);
  // The view the last block lay in: its base and shape.
  bool have = false;
  usize base = 0;
  Shape w;
  for (usize b = first; b < end; ++b) {
    const usize block = b * kAliasBlock;
    if (!(have && base <= block && base + w.bytes > block)) {
      const auto it = v.holding(block);
      have = it != v.views.end();
      if (have) {
        base = it->first;
        w = it->second;
      }
    }
    if (!have) continue;
    const auto set = v.by_bytes.find({w.section, w.offset + static_cast<u64>(block - base)});
    if (set == v.by_bytes.end()) continue;
    if (set->second.size() - (set->second.contains(block) ? 1 : 0) < fewer_than) {
      for (const usize a : set->second) {
        if (a != block) each(ctx, a);
      }
    }
  }
}

void title_memory_view(usize at, usize len, usize section, u64 offset) {
  {
    std::lock_guard lock(g_lock);
    Views& v = g_views;
    const Shape shape{len, section, offset};
    auto [it, fresh] = v.views.try_emplace(at, shape);
    if (!fresh) {
      const Shape old = it->second;
      it->second = shape;
      v.index(at, old, false);
    }
    v.index(at, shape, true);
  }
  // Writable from now on: guarded blocks at other addresses of these bytes are noted written (watch.rs; not under
  // our lock, which the guards take after their own).
  if (g_calls.views_mapped != nullptr) g_calls.views_mapped(at, len);
}

void views_gone(usize at, usize len) {
  std::lock_guard lock(g_lock);
  Views& v = g_views;
  if (v.views.empty()) return;
  const usize end = at + len < at ? ~usize{0} : at + len;
  std::vector<usize> gone;
  if (const auto first = v.holding(at); first != v.views.end()) gone.push_back(first->first);
  if (at != ~usize{0}) {
    for (auto it = v.views.lower_bound(at + 1); it != v.views.end() && it->first < end; ++it) gone.push_back(it->first);
  }
  for (const usize base : gone) {
    if (auto it = v.views.find(base); it != v.views.end()) {
      const Shape view = it->second;
      v.views.erase(it);
      v.index(base, view, false);
    }
  }
}

bool shown(usize at, usize len) {
  std::lock_guard lock(g_lock);
  const Views& v = g_views;
  const usize end = at + (len > 1 ? len : 1);
  const auto view = v.holding(at);
  if (view == v.views.end()) return false;
  usize reached = view->first + view->second.bytes;
  while (reached < end) {
    const auto next = v.views.find(reached);
    if (next == v.views.end()) return false;
    reached += next->second.bytes;
  }
  return true;
}

namespace detail {

void reset_for_tests() {
  std::lock_guard lock(g_lock);
  g_views.views.clear();
  g_views.by_bytes.clear();
}

std::vector<View> views_for_tests() {
  std::lock_guard lock(g_lock);
  std::vector<View> out;
  for (const auto& [at, w] : g_views.views) out.push_back({at, w.bytes, w.section, w.offset});
  return out;
}

std::vector<Shown> index_for_tests() {
  std::lock_guard lock(g_lock);
  std::vector<Shown> out;
  for (const auto& [key, set] : g_views.by_bytes) out.push_back({key.first, key.second, {set.begin(), set.end()}});
  return out;
}

}  // namespace detail

}  // namespace larp::gpu::titleviews
