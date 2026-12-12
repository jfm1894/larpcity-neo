// refdiff gpu-rt-show <n>: rt.rs's rt-5a and rt-5b together (gpu/rt_map.h and gpu/rt_show.h): the map's cases of
// gpu-rt-map (tools/refdiff_gpu_rt_map.cpp, the same 14 operations) and structure, show, shown_built with its Remake,
// heap_structures, pool/counters with the H and P counts, walks_bound, walks_unbuilt and the slots' views, against
// the Rust's lines (gpu-mods-a's harness, src/gpu_rt_show.rs: rt.rs's items verbatim, Slots' HashMaps as BTreeMaps
// for one order). Stand-ins beside gpu-rt-map's: the list's keep " k" and deferred work " q" (run at its reset,
// " r"), the host (none one time in 16) and its view " c", descriptor's remake " M" and the view each slot holds
// (set by the driver), the site table (hashes 10..17 its programs 0..7), the warn lines " W". Ready (made: one case
// in ten not) has its pool at 0x40000000, its empty top level (resource 40) at 0xA0000000, its counts at 0xC0000000.
// Never two draws in one expression.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/rt.h"
#include "larp/gpu/rt_map.h"
#include "larp/gpu/rt_memory.h"
#include "larp/gpu/rt_show.h"

using namespace larp;
namespace rt = larp::gpu::rt;
namespace ls = larp::gpu::list;

namespace {

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
};

Mix g_mix{0x5274'4d41};
u32 r(u32 n) { return static_cast<u32>(g_mix.next() % n); }

std::string g_said;
template <class... T>
void say(std::format_string<T...> f, T&&... args) {
  g_said += std::format(f, std::forward<T>(args)...);
}

u64 g_next = 100;
u64 next_id() { return g_next++; }
bool g_made = false;
rt::Ready g_ready;

std::array<u64, 22> g_ops{};
std::array<u64, 8> g_seen{};

// A resource of id `id`: its raw pointer is the id; it owns nothing.
rt::HostRef resource(u64 id) { return rt::HostRef(std::shared_ptr<void>(), reinterpret_cast<void*>(id)); }
u64 id_of(const rt::HostRef& r) { return reinterpret_cast<u64>(r.get()); }

struct SpanStandIn {
  u64 id = 0;
  rt::Chunks c;
};

// What each lease, and each thing a list may hold, is (set where it is made).
std::map<const void*, u64> g_lease_id;
std::map<const void*, char> g_kind;

std::string holds_text(const rt::Holds& h) {
  std::string b, l, s;
  for (const rt::HostRef& x : h.buffers) b += std::format("{}{}", b.empty() ? "" : ",", id_of(x));
  for (const auto& x : h.leases) l += std::format("{}{}", l.empty() ? "" : ",", g_lease_id.at(x.get()));
  for (const auto& x : h.spans) s += std::format("{}{}", s.empty() ? "" : ",", static_cast<const SpanStandIn*>(x.get())->id);
  return b + "/" + l + "/" + s;
}

std::string label(const std::shared_ptr<void>& thing) {
  const auto it = g_kind.find(thing.get());
  if (it == g_kind.end()) return "?";
  switch (it->second) {
    case 'h': return "h" + holds_text(*static_cast<const rt::Holds*>(thing.get()));
    case 'v': return std::format("v{}", static_cast<const std::vector<std::shared_ptr<rt::Range>>*>(thing.get())->size());
    case 'g': return std::format("g{}", static_cast<const rt::Range*>(thing.get())->at());
    case 'p': return std::format("p{}", id_of(static_cast<const rt::PostBuild*>(thing.get())->resource));
    case 's': return std::format("s{}", static_cast<const SpanStandIn*>(thing.get())->id);
    default: return "?";
  }
}

struct FakeList {
  std::set<usize> firsts;
  std::vector<std::shared_ptr<void>> held;
  std::vector<std::move_only_function<void()>> later;
};
const ls::HostList* as_list(FakeList& l) { return reinterpret_cast<const ls::HostList*>(&l); }
FakeList& fake(const ls::HostList* l) { return *const_cast<FakeList*>(reinterpret_cast<const FakeList*>(l)); }

rt::MapCalls map_stand_ins() {
  rt::MapCalls c;
  c.made = []() -> const rt::Ready* { return g_made ? &g_ready : nullptr; };
  c.first = [](const ls::HostList* l, usize id) {
    const bool now = fake(l).firsts.insert(id).second;
    say(" f{}", now ? 1 : 0);
    return now;
  };
  c.hold = [](const ls::HostList* l, std::shared_ptr<void> thing) {
    say(" H{}", label(thing));
    fake(l).held.push_back(std::move(thing));
  };
  c.defer_write_mapped = [](const ls::HostList*, u8* to, usize at, usize bytes) {
    say(" D{:x}.{:x}.{}", reinterpret_cast<usize>(to), at, bytes);
  };
  c.span_chunks = [](const rt::Held& span) { return static_cast<const SpanStandIn*>(span.get())->c; };
  c.retire_shown = [](rt::Shown shown) { say(" Rw{:x}", shown.gpu); };
  return c;
}

std::map<u64, u64> g_views;

rt::ShowCalls show_stand_ins() {
  rt::ShowCalls c;
  c.program = [](u64 hash) -> std::optional<usize> {
    if (hash >= 0x10 && hash < 0x18) return static_cast<usize>(hash - 0x10);
    return std::nullopt;
  };
  c.keep = [](const ls::HostList*, const rt::HostRef& r) { say(" k{}", id_of(r)); };
  c.defer_host = [](const ls::HostList* l, std::move_only_function<void()> work) {
    say(" q");
    fake(l).later.push_back(std::move(work));
  };
  c.make_view = [](u64 gpu, usize at) {
    if (r(16) == 0) return false;
    say(" c0.11.1688.{:x}.{:x}", gpu, at);
    return true;
  };
  c.structure_view_at = [](u64 handle) -> std::optional<u64> {
    const auto it = g_views.find(handle);
    return it != g_views.end() ? std::optional<u64>(it->second) : std::nullopt;
  };
  c.remake = [](u64 handle) { say(" M{:x}", handle); };
  c.retire_holds = [](std::shared_ptr<rt::Holds> h) { say(" Rh{}", holds_text(*h)); };
  c.retire_span = [](rt::Held s) { say(" Rs{}", static_cast<const SpanStandIn*>(s.get())->id); };
  c.retire_remake = [](rt::Remake m) { say(" Rm{:x}", m.dest); };
  c.said_dropped = [] { say(" W"); };
  c.said_none_shown = [](std::string_view hash) { say(" W.{}", hash); };
  c.said_walks = [](std::string_view hash) { say(" W.{}", hash); };
  c.said_unbuilt = [](std::string_view hash) { say(" W.{}", hash); };
  return c;
}

std::string hash_of() {
  const u32 k = r(12);
  if (k < 8) return std::format("{:x}", 0x10 + k);
  if (k == 8) return "ff";
  if (k == 9) return "+11";
  if (k == 10) return "zz";
  return "";
}

// Leases are rt-3's, out of slabs of stand-in buffers (ids from 900).
u64 g_buffers = 900;
rt::PoolCalls pool_stand_ins() {
  rt::PoolCalls c;
  c.ready = [] { return true; };
  c.made = [] { return true; };
  c.buffer = [](u64, u32, const char*) { return resource(g_buffers++); };
  c.gpu = [](const rt::HostRef& b) { return id_of(b) << 26; };
  c.width = [](const rt::HostRef&) { return rt::kSlab; };
  return c;
}

struct World {
  std::vector<std::unique_ptr<std::array<u64, 8>>> data;
  std::vector<std::shared_ptr<rt::PostBuild>> posts;
  FakeList list;
};

u64 at_of(u32 k) { return 0x10000 + u64{k} * 0x100; }
u64 bottoms() { return rt::bottoms().load(); }

std::shared_ptr<rt::Live> live_seen() {
  std::shared_ptr<rt::Live> l = rt::live();
  g_kind[l->holds.get()] = 'h';
  g_kind[l->ranges.get()] = 'v';
  return l;
}

std::optional<rt::PostSlot> post_slot(const World& w) {
  if (r(2) != 0) return std::nullopt;
  const u32 p = r(4);
  const u32 slot = r(8);
  return rt::PostSlot{w.posts[p], slot};
}

rt::Structure new_structure(const World& w) {
  rt::Structure s;
  s.top = r(3) == 0;
  s.resource = resource(1 + u64{r(6)});
  s.gpu = 0x10'0000 + u64{r(64)} * 0x1000;
  s.size = 256 * (1 + u64{r(64)});
  if (r(2) == 0) {
    std::optional<rt::Lease> l = rt::Lease::take(256);
    s.lease = std::make_shared<rt::Lease>(std::move(*l));
    g_lease_id[s.lease.get()] = next_id();
  }
  if (r(2) == 0) {
    const u64 c0 = r(4);
    const u32 c1 = r(8);
    const u32 c2 = c1 + r(4);
    auto sp = std::make_shared<SpanStandIn>(SpanStandIn{next_id(), rt::Chunks{c0, c1, c2}});
    g_kind[sp.get()] = 's';
    s.span = sp;
  }
  s.updatable = r(2) == 0;
  if (s.top && r(2) == 0) s.holds = live_seen()->holds;
  if (r(2) == 0) {
    s.range = std::make_shared<rt::Range>(u64{r(1024)} * 16, 0, 0, false);
    g_kind[s.range.get()] = 'g';
  }
  if (s.top && r(2) == 0) s.ranges = live_seen()->ranges;
  s.compactable = r(2) == 0;
  s.compacted = post_slot(w);
  s.updated = post_slot(w);
  return s;
}

std::optional<rt::Structure*> at_in(std::optional<rt::Map>& m, u64 at) {
  if (!m) return std::nullopt;
  const auto it = m->find(at);
  if (it == m->end()) return std::nullopt;
  return &it->second;
}

void one_case(World& w) {
  g_made = r(10) != 0;
  const u32 op = r(22);
  ++g_ops[op];
  say("{}", op);
  switch (op) {
    case 0:
    case 1: {
      const u64 at = at_of(r(24));
      rt::Structure s = new_structure(w);
      const bool top = s.top;
      rt::with_map([&](std::optional<rt::Map>& m) {
        if (!m) m.emplace();
        rt::put(*m, at, std::move(s));
      });
      say(" P{:x}.{}.{}", at, top ? 1 : 0, bottoms());
      break;
    }
    case 2: {
      const u64 at = at_of(r(24));
      rt::with_map([&](std::optional<rt::Map>& m) {
        if (!m) m.emplace();
        const std::optional<rt::Structure*> o = at_in(m, at);
        if (!o) {
          say(" A-");
          return;
        }
        const rt::Structure& old = **o;
        rt::Structure s;
        s.resource = old.resource;
        s.gpu = old.gpu;
        s.size = old.size + 256;
        s.lease = old.lease;
        s.span = old.span;
        s.top = old.top;
        s.updatable = !old.updatable;
        s.holds = old.holds;
        s.range = r(4) == 0 ? std::make_shared<rt::Range>(16, 0, 0, false) : old.range;
        if (s.range != old.range) g_kind[s.range.get()] = 'g';
        s.ranges = old.ranges;
        s.compactable = old.compactable;
        s.compacted = old.compacted;
        rt::put(*m, at, std::move(s));
        say(" A{:x}.{}", at, bottoms());
      });
      break;
    }
    case 3: {
      const u64 at = at_of(r(24));
      std::optional<rt::Structure> g =
          rt::with_map([&](std::optional<rt::Map>& m) { return m ? rt::gone(*m, at) : std::nullopt; });
      if (g) {
        say(" G{:x}.{}.{}", at, g->top ? 1 : 0, bottoms());
      } else {
        say(" G-.{}", bottoms());
      }
      break;
    }
    case 4: {
      const std::shared_ptr<rt::Live> l = live_seen();
      std::string t, o, rg;
      for (const u64 v : l->table) t += std::format("{}{:x}", t.empty() ? "" : ",", v);
      for (const u32 v : l->offsets) o += std::format("{}{}", o.empty() ? "" : ",", v);
      for (const auto& v : *l->ranges) rg += std::format("{}{}", rg.empty() ? "" : ",", v->at());
      say(" L{}.[{}][{}]{}.[{}]", rt::tables().load(), t, o, holds_text(*l->holds), rg);
      break;
    }
    case 5: {
      const u64 at = at_of(r(24));
      std::shared_ptr<rt::Holds> holds;
      if (r(2) == 0) {
        holds = live_seen()->holds;
      } else {
        holds = rt::with_map_read([&](const std::optional<rt::Map>& m) -> std::shared_ptr<rt::Holds> {
          if (!m) return nullptr;
          const auto it = m->find(at);
          return it != m->end() ? it->second.holds : nullptr;
        });
      }
      if (holds) {
        say(" Kh");
        rt::keep_holds(as_list(w.list), holds);
      } else {
        say(" Kh-");
      }
      break;
    }
    case 6: {
      const u64 at = at_of(r(24));
      const rt::Held span = rt::with_map_read([&](const std::optional<rt::Map>& m) -> rt::Held {
        if (!m) return nullptr;
        const auto it = m->find(at);
        return it != m->end() ? it->second.span : nullptr;
      });
      say(" Ks{}", span ? 1 : 0);
      rt::keep_span(as_list(w.list), span);
      break;
    }
    case 7: {
      const u64 at = at_of(r(24));
      say(" E{:x}", at);
      rt::end_at(at);
      say(" .{}.{}.{}", rt::c(rt::kCFreed).load(), rt::c(rt::kCFreedOther).load(), bottoms());
      break;
    }
    case 8: {
      usize at = static_cast<usize>(at_of(r(24)));
      at += usize{r(3)} * 0x40;
      const usize len = usize{r(8)} * 0x100;
      say(" X{:x}.{:x}", at, len);
      rt::released(at, len);
      say(" .{}.{}.{}", rt::c(rt::kCEndedWithMemory).load(), rt::c(rt::kCEndedUnleased).load(), bottoms());
      break;
    }
    case 9: {
      const usize to = 0x5000 + usize{r(100)} * 8;
      const usize from = 0x9000 + usize{r(6)} * 8;
      const u64 len = r(4) == 0 ? u64{r(16)} : 8;
      say(" Z{:x}.{:x}.{}", to, from, len);
      const bool given = rt::size_copied(as_list(w.list), to, from, len);
      ++g_seen[given ? 1 : 0];
      say(" ={}.{}", given ? 1 : 0, rt::c(rt::kCPostGiven).load());
      break;
    }
    case 10: {
      const u64 from = 0x9000 + u64{r(4)} * 8;
      const u32 p = r(4);
      const usize at = 0x7000 + usize{r(64)} * 8;
      {
        const std::scoped_lock held(rt::slots_lock());
        rt::slots_now().insert_or_assign(from, rt::Slot{w.posts[p], at});
      }
      say(" S{:x}.{}.{:x}", from, p, at);
      break;
    }
    case 11: {
      if (r(2) == 0) {
        const u32 p = r(4);
        const u32 k = r(8);
        u64 v = 0;
        if (r(3) != 0) {
          v = u64{r(5)} * 0x100;
          v += r(2);
        }
        (*w.data[p])[k] = v;
        say(" W{}.{}.{:x}", p, k, v);
      } else {
        const u64 at = at_of(r(24));
        rt::with_map_read([&](const std::optional<rt::Map>& m) {
          const rt::Structure* s = nullptr;
          if (m) {
            if (const auto it = m->find(at); it != m->end()) s = &it->second;
          }
          if (s == nullptr) {
            say(" C?");
            return;
          }
          const std::optional<u64> c = s->compacted_size();
          ++g_seen[2 + (c ? 1 : 0)];
          ++g_seen[4 + (s->resized() ? 1 : 0)];
          if (c) {
            say(" C{:x}.{}", *c, s->resized() ? 1 : 0);
          } else {
            say(" C-.{}", s->resized() ? 1 : 0);
          }
        });
      }
      break;
    }
    case 12: {
      const u64 at = at_of(r(24));
      const u64 gpu = 0x20'0000 + u64{r(64)} * 0x1000;
      rt::Shown shown{resource(1 + u64{r(6)}), gpu, nullptr, nullptr};
      {
        const std::scoped_lock held(rt::heap_slots_lock());
        std::optional<rt::Slots>& s = rt::heap_slots_now();
        if (!s) s.emplace();
        s->built.insert_or_assign(at, std::move(shown));
      }
      say(" B{:x}.{:x}", at, gpu);
      break;
    }
    case 14: {
      std::optional<u64> title;
      if (r(4) != 0) title = at_of(r(24));
      const std::string hash = hash_of();
      const u32 view = r(4);
      say(" T{}.{}", hash, view);
      const std::optional<std::pair<u64, u64>> t = rt::structure(as_list(w.list), title, hash, view);
      if (t) {
        say(" ={:x}.{:x}", t->first, t->second);
      } else {
        say(" =-");
      }
      break;
    }
    case 15: {
      const u64 handle = 0x500 + u64{r(8)};
      const u64 title = at_of(r(24));
      const usize at = 0x8000 + usize{r(32)} * 0x20;
      say(" Y{:x}.{:x}", handle, title);
      const rt::HostRef got = rt::show(handle, title, at);
      if (got) {
        say(" ={}", id_of(got));
      } else {
        say(" =-");
      }
      break;
    }
    case 16: {
      const u64 dest = at_of(r(24));
      const rt::HostRef res = resource(1 + u64{r(6)});
      std::optional<u64> was;
      {
        const std::scoped_lock held(rt::heap_slots_lock());
        const std::optional<rt::Slots>& s = rt::heap_slots_now();
        if (s) {
          if (const auto it = s->built.find(dest); it != s->built.end()) was = it->second.gpu;
        }
      }
      u64 gpu = 0;
      if (was && r(2) == 0) {
        gpu = *was;
      } else {
        gpu = 0x30'0000 + u64{r(64)} * 0x1000;
      }
      rt::Held span;
      if (r(2) == 0) {
        const u64 c0 = r(4);
        const u32 c1 = r(8);
        const u32 c2 = c1 + r(4);
        auto sp = std::make_shared<SpanStandIn>(SpanStandIn{next_id(), rt::Chunks{c0, c1, c2}});
        g_kind[sp.get()] = 's';
        span = sp;
      }
      std::shared_ptr<rt::Holds> holds;
      if (r(2) == 0) holds = live_seen()->holds;
      say(" U{:x}.{:x}", dest, gpu);
      rt::shown_built(as_list(w.list), dest, res, gpu, span, holds);
      break;
    }
    case 17: {
      const std::string hash = hash_of();
      say(" Q{}", hash);
      const bool b = rt::heap_structures(as_list(w.list), hash);
      say(" ={}", b ? 1 : 0);
      break;
    }
    case 18: {
      const std::optional<u64> pool = rt::pool();
      if (pool) {
        say(" O{:x}", *pool);
      } else {
        say(" O-");
      }
      const std::optional<u64> counts = rt::counters();
      if (counts) {
        say(".{:x}", *counts);
      } else {
        say(".-");
      }
      const usize k = r(8);
      std::string hs, ps;
      for (usize i = 0; i < 5; ++i) hs += std::format("{}{}", i == 0 ? "" : ".", rt::h(i).load());
      for (usize i = 0; i < 4; ++i) ps += std::format("{}{}", i == 0 ? "" : ".", rt::p(k, i).load());
      say(" h{} p{}.{}", hs, k, ps);
      break;
    }
    case 19: {
      const std::string hash = hash_of();
      say(" J{}", hash);
      rt::walks_bound(hash);
      break;
    }
    case 20: {
      const std::string hash = hash_of();
      say(" j{}", hash);
      rt::walks_unbuilt(hash);
      break;
    }
    case 21: {
      const u64 handle = 0x500 + u64{r(8)};
      if (r(3) == 0) {
        g_views.erase(handle);
        say(" u{:x}.-", handle);
      } else {
        const u64 t = at_of(r(24));
        g_views.insert_or_assign(handle, t);
        say(" u{:x}.{:x}", handle, t);
      }
      break;
    }
    default: {
      std::vector<std::move_only_function<void()>> later = std::move(w.list.later);
      w.list.later.clear();
      say(" r{}", later.size());
      for (auto& f : later) f();
      FakeList old = std::move(w.list);
      w.list = FakeList{};
      say(" N{}.{}", old.firsts.size(), old.held.size());
      break;
    }
  }
}

}  // namespace

int gpu_rt_show_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-rt-show") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  const rt::MapCalls saved = rt::map_calls();
  const rt::PoolCalls saved_pool = rt::pool_calls();
  const rt::ShowCalls saved_show = rt::show_calls();
  rt::set_map_calls(map_stand_ins());
  rt::set_show_calls(show_stand_ins());
  g_ready.copies.gpu = 0x4000'0000;
  g_ready.empty = resource(40);
  g_ready.empty_gpu = 0xA000'0000;
  g_ready.counts_gpu = 0xC000'0000;
  rt::set_pool_calls(pool_stand_ins());
  rt::set_pool(std::nullopt);
  {
    World w;
    for (u64 k = 0; k < 4; ++k) {
      w.data.push_back(std::make_unique<std::array<u64, 8>>());
      auto p = std::make_shared<rt::PostBuild>(rt::PostBuild{resource(50 + k), reinterpret_cast<u8*>(w.data.back()->data())});
      g_kind[p.get()] = 'p';
      w.posts.push_back(std::move(p));
    }
    for (u64 k = 0; k < n; ++k) {
      g_said.clear();
      one_case(w);
      if (g_said.size() <= 4000) {
        std::printf("c%llu:%s\n", static_cast<unsigned long long>(k), g_said.c_str());
      } else {
        u64 h = 0xcbf2'9ce4'8422'2325ull;
        for (const char ch : g_said) {
          h ^= static_cast<u8>(ch);
          h *= 0x100'0000'01b3ull;
        }
        std::printf("c%llu:%s\n", static_cast<unsigned long long>(k), std::format("#{:x}.{}", h, g_said.size()).c_str());
      }
    }
    std::fprintf(stderr, "ops");
    for (const u64 o : g_ops) std::fprintf(stderr, " %llu", static_cast<unsigned long long>(o));
    std::fprintf(stderr, "; seen");
    for (const u64 o : g_seen) std::fprintf(stderr, " %llu", static_cast<unsigned long long>(o));
    std::fprintf(stderr, "; map %llu tables %llu bottoms %llu\n",
                 static_cast<unsigned long long>(
                     rt::with_map_read([](const std::optional<rt::Map>& m) { return m ? m->size() : usize{0}; })),
                 static_cast<unsigned long long>(rt::tables().load()), static_cast<unsigned long long>(bottoms()));
    g_said.clear();
    // The records, the slots and the heap slots' records go before the stand-ins do.
    rt::with_map([](std::optional<rt::Map>& m) { m.reset(); });
    rt::live_forget();
    {
      const std::scoped_lock held(rt::slots_lock());
      rt::slots_now().clear();
    }
    {
      const std::scoped_lock held(rt::heap_slots_lock());
      rt::heap_slots_now().reset();
    }
  }
  rt::set_map_calls(saved);
  rt::set_show_calls(saved_show);
  rt::set_pool_calls(saved_pool);
  return 0;
}
