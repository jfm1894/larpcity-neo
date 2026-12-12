// host.rs's plan of a submission's card work (gpu-host-12a; see host_plan.h).
#include "larp/gpu/shadow_copy.h"

#include "larp/gpu/host_plan.h"

#include <algorithm>
#include <mutex>
#include <unordered_map>

#include "larp/gpu/draw.h"
#include "larp/gpu/host_batch.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_touch.h"
#include "larp/gpu/shadow_lookup.h"
#include "larp/gpu/host_cardwork.h"

#include <d3d12.h>

namespace larp::gpu::host {

namespace {

PlanCalls g_calls = real_plan_calls();

const PlanCalls& c() noexcept { return g_calls; }

using ShadowRef = std::shared_ptr<shadow::Shadow>;
using Piece = std::tuple<ShadowRef, usize, usize>;

usize key(const ShadowRef& copy) noexcept { return reinterpret_cast<usize>(copy.get()); }

// One step of the submission, one list after another: (list, step index, step address, kind, the title bytes it
// touches, the copy pointer it names). Kinds: 0 copy (and its source second), 1 fill, 2 refresh, 3 other reads,
// 4 shader writes, 5 a step that may write title memory anywhere.
struct Item {
  usize list = 0;
  usize step_idx = 0;
  usize at = 0;
  u8 kind = 0;
  usize from = 0;
  usize to = 0;
  usize src = 0;
  usize shadow_ptr = 0;
};

// The buffers the card copies read and write: one list does them all, and a buffer is not both (each stays in one
// state there).
bool take(std::vector<usize>& reads, std::vector<usize>& writes, std::span<const usize> from, usize to) {
  for (const usize f : from) {
    if (std::ranges::find(writes, f) != writes.end() || f == to) return false;
  }
  if (std::ranges::find(reads, to) != reads.end()) return false;
  reads.insert(reads.end(), from.begin(), from.end());
  writes.push_back(to);
  return true;
}

bool contains(const std::vector<usize>& v, usize x) { return std::ranges::find(v, x) != v.end(); }

}  // namespace

const PlanCalls& plan_calls() noexcept { return g_calls; }

void set_plan_calls(const PlanCalls& calls) noexcept {
  const PlanCalls real = real_plan_calls();
  g_calls = calls;
  auto fill = [](auto& entry, auto real_entry) {
    if (entry == nullptr) entry = real_entry;
  };
  fill(g_calls.find, real.find);
  fill(g_calls.span, real.span);
  fill(g_calls.offset_in, real.offset_in);
  fill(g_calls.left, real.left);
  fill(g_calls.writes_stay, real.writes_stay);
  fill(g_calls.stale_why, real.stale_why);
  fill(g_calls.card_work, real.card_work);
  fill(g_calls.release, real.release);
}

PlanCalls real_plan_calls() noexcept {
  PlanCalls r;
  r.find = [](u64 address, u64 len) { return shadow::find(address, len); };
  r.span = [](const shadow::Shadow& copy) { return copy.span(); };
  r.offset_in = [](const shadow::Shadow& copy, u64 address) { return copy.offset_in(address); };
  r.left = [](const shadow::Shadow& copy, u64 address) { return copy.left(address); };
  r.writes_stay = [](const shadow::Shadow& copy) { return copy.writes_stay(); };
  r.stale_why = [](shadow::Shadow& copy, usize address, usize len) { return copy.stale_why(address, len); };
  r.card_work = [] { return card_work_there(); };
  r.release = [](void* object) { static_cast<IUnknown*>(object)->Release(); };
  return r;
}

PlanCounters& plan_counters() noexcept {
  static PlanCounters counters;
  return counters;
}

bool copy_late() { return late(); }

bool refresh_late() { return late(); }

bool planned(const Step& step) {
  const auto& p = late_plan().planned;
  return !p.empty() && p.contains(reinterpret_cast<usize>(&step));
}

ShadowRef clone_step_shadow(std::span<const list::HostList* const> runs, usize list, usize step_idx) {
  if (list >= runs.size()) return nullptr;
  const list::HostList& l = *runs[list];
  std::lock_guard lock(l.deferred_mu);
  if (step_idx >= l.deferred.copies.size()) return nullptr;
  const Step& step = l.deferred.copies[step_idx];
  switch (step.kind) {
    case Step::Kind::Refresh:
    case Step::Kind::Exact:
    case Step::Kind::GpuWrite:
      return step.copy;
    default:
      return nullptr;
  }
}

bool touches_other(std::span<const std::pair<usize, usize>> written,
                   std::span<const std::tuple<usize, usize, usize>> by_copy, usize copy, usize from, usize to) {
  return touches(written, from, to) && std::ranges::any_of(by_copy, [&](const auto& w) {
           const auto& [owner, a, b] = w;
           return owner != copy && a < to && b > from;
         });
}

std::optional<std::pair<ID3D12Resource*, u64>> fill_chunk(const list::HostList& list, usize dst, usize len) {
  std::lock_guard lock(list.scratch_mu);
  for (const auto& [chunk, size] : list.scratch_.chunks) {
    if (chunk.card && chunk.data <= dst && dst + len <= chunk.data + static_cast<usize>(size)) {
      return std::pair{chunk.buffer, static_cast<u64>(dst - chunk.data)};
    }
  }
  return std::nullopt;
}

void plan_card_order(std::span<const list::HostList* const> runs) {
  LatePlan& lp = late_plan();
  lp.planned.clear();
  lp.card_copies.clear();
  if (!(copy_late() || refresh_late() || fill_late())) return;
  // The card copies go in a list of the card's own work.
  const bool card = c().card_work();
  std::vector<shadow::Range> written;
  std::vector<std::tuple<usize, usize, usize>> by_copy;
  std::vector<std::pair<usize, ShadowRef>> owners;
  {
    std::lock_guard lock(line_mutex());
    const Line& line = line_locked();
    if (line.written.empty()) return;
    auto own = [&](const ShadowRef& shadow) {
      const usize k = key(shadow);
      if (std::ranges::none_of(owners, [&](const auto& o) { return o.first == k; })) owners.emplace_back(k, shadow);
    };
    for (const Late& item : line.line) {
      if (const Flight* flight = std::get_if<Flight>(&item)) {
        // (Closed ranges count as the copy's they came from.)
        for (const Declared& d : flight->back) own(d.first);
        for (const Closed& cl : flight->closed) own(cl.from);
      }
    }
    written = line.written;
    by_copy = line.by_copy;
  }
  auto any_written = [&](usize from, usize to) { return touches(written, from, to); };
  std::vector<Item> items;
  for (usize i = 0; i < runs.size(); ++i) {
    const list::HostList& l = *runs[i];
    std::lock_guard lock(l.deferred_mu);
    const std::vector<Step>& steps = l.deferred.copies;
    for (usize step_idx = 0; step_idx < steps.size(); ++step_idx) {
      const Step& step = steps[step_idx];
      const usize at = reinterpret_cast<usize>(&step);
      auto item = [&](u8 kind, usize from, usize len, usize src, usize shadow_ptr) {
        items.push_back(Item{i, step_idx, at, kind, from, from + len, src, shadow_ptr});
      };
      switch (step.kind) {
        case Step::Kind::Copy: item(0, step.dst, step.len, step.src, 0); break;
        case Step::Kind::Fill: item(1, step.src, step.len, step.dst, 0); break;
        case Step::Kind::Refresh: item(2, step.src, step.len, 0, key(step.copy)); break;
        case Step::Kind::Exact: item(3, step.src, step.len, 0, key(step.copy)); break;
        case Step::Kind::HostRead: item(3, step.src, step.len, 0, 0); break;
        case Step::Kind::GpuWrite: item(4, step.src, step.len, 0, key(step.copy)); break;
        case Step::Kind::Run: item(5, 0, 0, 0, 0); break;
        case Step::Kind::Host: break;
      }
    }
  }
  // The ranges each copy's shaders write in this submission (GpuWrite steps), by copy, as (list, from, to).
  std::unordered_map<usize, std::vector<std::tuple<usize, usize, usize>>> gpu_writes;
  for (const Item& t : items) {
    if (t.kind == 4 && t.shadow_ptr != 0) gpu_writes[t.shadow_ptr].emplace_back(t.list, t.from, t.to);
  }
  auto shaders_write = [&](usize copy, usize before_list, usize from, usize to) {
    const auto it = gpu_writes.find(copy);
    if (it == gpu_writes.end()) return false;
    return std::ranges::any_of(it->second, [&](const auto& w) {
      const auto& [l, a, b] = w;
      return l < before_list && a < to && from < b;
    });
  };
  // A step that may write title memory anywhere settles the submission whatever is planned.
  if (std::ranges::any_of(items, [](const Item& t) { return t.kind == 5; })) return;
  BatchCounters& counters = batch_counters();
  if (fill_late()) {
    u64 met = 0;
    for (const Item& t : items) {
      if (t.kind == 1 && any_written(t.from, t.to)) ++met;
    }
    counters.fill_late[3].fetch_add(met, std::memory_order_relaxed);
  }
  auto one_owner = [&](usize from, usize to) -> std::optional<usize> {
    std::optional<usize> first;
    for (const auto& [o, a, b] : by_copy) {
      if (!(a < to && from < b)) continue;
      if (!first) {
        first = o;
      } else if (o != *first) {
        return std::nullopt;
      }
    }
    return first;
  };
  // (Not the fed heap: the layer puts no copy of its own into it.)
  auto usable = [&](const shadow::Shadow& s, usize from, usize len) {
    return !c().writes_stay(s) && c().offset_in(s, from).has_value() && c().left(s, from) >= len;
  };
  // Reuse PLANNED's allocation (cleared above).
  std::unordered_map<usize, Planned> plan = std::move(lp.planned);
  lp.planned.clear();
  std::vector<usize> reads;
  std::vector<usize> writes;
  for (usize n = 0; n < items.size(); ++n) {
    const Item& t = items[n];
    if (t.kind == 1 && fill_late()) {
      const usize src = t.from;
      const usize len = t.to - t.from;
      const usize dst = t.src;
      if (!any_written(src, src + len)) continue;
      bool card_fill = false;
      if (const std::optional<usize> owner = one_owner(src, src + len)) {
        if (ShadowRef shadow = c().find(src, len); shadow != nullptr && key(shadow) == *owner &&
                                                   usable(*shadow, src, len)) {
          if (const std::optional<u64> from = c().offset_in(*shadow, src)) {
            if (const auto chunk = fill_chunk(*runs[t.list], dst, len)) {
              // The prelude runs after the submission's lists before this one: none of them may write the bytes
              // (the fill on the CPU takes them as they were before all lists).
              if (!shaders_write(*owner, t.list, src, src + len)) {
                Planned p;
                p.kind = Planned::Kind::Fill;
                p.source = std::move(shadow);
                p.chunk = chunk->first;
                p.at = chunk->second;
                p.from = *from;
                p.a = t.list;
                p.b = src;
                p.c = src + len;
                plan.insert_or_assign(t.at, std::move(p));
                card_fill = true;
              }
            }
          }
        }
      }
      if (!card_fill) {
        Planned p;
        p.kind = Planned::Kind::Wait;
        p.a = t.list;
        p.b = src;
        p.c = src + len;
        plan.insert_or_assign(t.at, std::move(p));
      }
    } else if (t.kind == 0 && copy_late() && card) {
      const usize dst = t.from;
      const usize src = t.src;
      const usize len = t.to - t.from;
      if (!any_written(src, src + len) && !any_written(dst, dst + len)) continue;
      // The copy on the card, or none (it settles) for the reason said.
      auto why = [&]() -> std::optional<Planned> {
        // Flights write its destination.
        if (touches(written, dst, dst + len)) return std::nullopt;
        // No host copy of its source, of its destination.
        ShadowRef source = c().find(src, len);
        if (source == nullptr) return std::nullopt;
        ShadowRef dest = c().find(dst, len);
        if (dest == nullptr) return std::nullopt;
        // The fed heap's copy, too short, or the same copy.
        if (!usable(*source, src, len) || !usable(*dest, dst, len) || key(source) == key(dest)) return std::nullopt;
        // Another copy's shaders write its source.
        for (const auto& [o, a, b] : by_copy) {
          if (a < src + len && src < b && o != key(source)) return std::nullopt;
        }
        // The other steps over the destination's bytes. One before the copy that reads them reads title memory as
        // it was before the copy, as on the CPU (title memory is not written now). A refresh after it of another
        // copy that holds them gets them from the source on the card too (the copy on the CPU would have put them
        // into title memory before that refresh read it); anything else after it that reads them, and anything
        // that writes them, keeps the settle.
        std::vector<Piece> extra;
        for (usize m = 0; m < items.size(); ++m) {
          if (m == n) continue;
          const Item& u = items[m];
          // Another title buffer copy after it reads its destination.
          if (m > n && u.kind == 0 && u.src < dst + len && dst < u.src + (u.to - u.from)) return std::nullopt;
          if (!(u.from < dst + len && dst < u.to)) continue;
          const usize c_ptr = u.shadow_ptr;
          if ((u.kind == 2 || u.kind == 4) && c_ptr != 0 && c_ptr == key(dest)) continue;
          // (Not a fill the plan may take to the card: that reads a copy's buffer after the card copies.)
          if (u.kind == 1 && m < n && !(fill_late() && any_written(u.from, u.to))) continue;
          if ((u.kind == 2 || u.kind == 3) && m < n) continue;
          if (u.kind == 2 && c_ptr != 0) {
            // Its source's copy holds its destination's bytes.
            if (c_ptr == key(source)) return std::nullopt;
            if (std::ranges::any_of(extra, [&](const Piece& e) { return key(std::get<0>(e)) == c_ptr; })) continue;
            // Another step of the submission touches its destination.
            ShadowRef other = clone_step_shadow(runs, u.list, u.step_idx);
            if (other == nullptr) return std::nullopt;
            // All the destination's bytes the copy holds.
            const auto [start, bytes] = c().span(*other);
            const usize a = std::max(dst, static_cast<usize>(start));
            const usize b = std::min(dst + len, static_cast<usize>(start + bytes));
            // Another copy over its destination is the fed heap's, or too short.
            if (a >= b || !usable(*other, a, b - a)) return std::nullopt;
            extra.emplace_back(std::move(other), a, b);
            continue;
          }
          // Another copy's shaders write its destination in this submission (4); another title buffer copy
          // writes its destination (0); a fill after it reads its destination (1); a texture, a read on the CPU or
          // an exact refresh after it reads its destination (3); another step of the submission touches its
          // destination (anything else).
          return std::nullopt;
        }
        // One list does the card copies: the source is read there, each destination written, none both.
        std::vector<usize> tos;
        tos.push_back(key(dest));
        for (const Piece& e : extra) tos.push_back(key(std::get<0>(e)));
        // Its copies meet another card copy of the list.
        if (std::ranges::any_of(tos, [&](usize to) { return to == key(source) || contains(reads, to); }) ||
            contains(writes, key(source))) {
          return std::nullopt;
        }
        const std::array<usize, 1> from{key(source)};
        for (const usize to : tos) take(reads, writes, from, to);
        Planned p;
        p.kind = Planned::Kind::Copy;
        p.source = std::move(source);
        p.dest = std::move(dest);
        p.a = src;
        p.b = len;
        p.pieces = std::move(extra);
        return p;
      };
      if (std::optional<Planned> p = why()) {
        plan.insert_or_assign(t.at, std::move(*p));
      } else {
        counters.card_order[2].fetch_add(1, std::memory_order_relaxed);
      }
    } else if (t.kind == 2 && refresh_late() && card) {
      if (t.shadow_ptr == 0) continue;
      const usize from = t.from;
      const usize to = t.to;
      const usize mine = t.shadow_ptr;
      if (!touches_other(written, by_copy, mine, from, to)) continue;
      const ShadowRef copy = clone_step_shadow(runs, t.list, t.step_idx);
      if (copy == nullptr) continue;
      auto why = [&]() -> std::optional<Planned> {
        // Any host copy: in the card's memory (the CPU's side stays as the refresh leaves it), or one the card reads
        // where the CPU writes it (a window in the PC's memory or mapped from the card's): either way the bytes are
        // closed to its refreshes until this flight lands, so the CPU writes nothing there that the card copy
        // wrote.
        std::vector<Piece> pieces;
        std::vector<usize> sources;
        for (const auto& [o, wa, wb] : by_copy) {
          if (!(o != mine && wa < to && from < wb)) continue;
          const usize a = std::max(wa, from);
          const usize b = std::min(wb, to);
          // A read-back writes those bytes.
          if (o == 0) return std::nullopt;
          // Two copies' shaders write the same bytes.
          for (const auto& [p, pc, pd] : by_copy) {
            if (p != o && pc < b && a < pd) return std::nullopt;
          }
          // The writing flight is being landed.
          const auto w = std::ranges::find_if(owners, [&](const auto& ow) { return ow.first == o; });
          if (w == owners.end()) return std::nullopt;
          ShadowRef source = w->second;
          // The fed heap's copy, or too short.
          if (!usable(*source, a, b - a) || !usable(*copy, a, b - a)) return std::nullopt;
          // Its own shaders write those bytes in this submission.
          if (shaders_write(mine, ~usize{0}, a, b)) return std::nullopt;
          sources.push_back(o);
          pieces.emplace_back(std::move(source), a, b);
        }
        // Its copies meet another card copy of the list.
        if (!take(reads, writes, sources, mine)) return std::nullopt;
        Planned p;
        p.kind = Planned::Kind::Refresh;
        p.pieces = std::move(pieces);
        return p;
      };
      if (std::optional<Planned> p = why()) {
        plan.insert_or_assign(t.at, std::move(*p));
      } else {
        counters.card_order[5].fetch_add(1, std::memory_order_relaxed);
      }
    }
  }
  lp.planned = std::move(plan);
}

bool recheck_plan() {
  // Whether the source piece [a, a + n) of `w` still holds bytes the title changed after the copy took them
  // (`kind`: 0 a copy, 1 a refresh, 2 a fill; counted in RECHECK).
  auto stale = [](shadow::Shadow& w, usize a, usize n, usize kind) {
    const std::optional<usize> why = c().stale_why(w, a, n);
    if (!why) return false;
    plan_counters().recheck[kind * 3 + *why].fetch_add(1, std::memory_order_relaxed);
    return true;
  };
  auto& p = late_plan().planned;
  const usize before = p.size();
  std::vector<std::pair<usize, Planned>> waits;
  for (auto it = p.begin(); it != p.end();) {
    Planned& planned = it->second;
    bool keep = true;
    switch (planned.kind) {
      case Planned::Kind::Copy: keep = !stale(*planned.source, planned.a, planned.b, 0); break;
      case Planned::Kind::Fill:
        if (stale(*planned.source, planned.b, planned.c - planned.b, 2)) {
          // On the CPU after all, once its flights have landed.
          Planned wait;
          wait.kind = Planned::Kind::Wait;
          wait.a = planned.a;
          wait.b = planned.b;
          wait.c = planned.c;
          waits.emplace_back(it->first, std::move(wait));
          keep = false;
        }
        break;
      case Planned::Kind::Refresh: {
        // Each piece looked at (and counted), not only up to the first stale one.
        bool any = false;
        for (const auto& [w, a, b] : planned.pieces) {
          const bool s = stale(*w, a, b - a, 1);
          any = s || any;
        }
        keep = !any;
        break;
      }
      case Planned::Kind::Wait: break;
    }
    it = keep ? std::next(it) : p.erase(it);
  }
  const usize dropped = before - p.size();
  batch_counters().card_order[6].fetch_add(dropped, std::memory_order_relaxed);
  for (auto& [at, wait] : waits) p.insert_or_assign(at, std::move(wait));
  return before > p.size();
}

void fill_plan_hooks() noexcept {
  draw::DrawHooks d = draw::draw_hooks();
  d.host_card_constants = [](u32 index) {
    plan_counters().card_constants.at(index).fetch_add(1, std::memory_order_relaxed);
  };
  d.host_constants_in_place = [] { plan_counters().constants_in_place.fetch_add(1, std::memory_order_relaxed); };
  draw::set_draw_hooks(d);
}

}  // namespace larp::gpu::host
