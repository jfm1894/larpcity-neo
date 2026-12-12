// refdiff gpu-rt-map <n>: rt.rs's rt-5a (gpu/rt_map.h: Structure with compacted_size/resized, PostBuild, the map,
// SLOTS and size_copied, BOTTOMS, bottom, put, gone, live_parts, live, keep_holds, keep_span, end_at, ended,
// released, the heap slots' records) against the Rust's lines (gpu-mods-a's harness, src/gpu_rt_map.rs: rt.rs's
// items verbatim). Both sides run the same stand-ins: a host list that says its first() answers " f", what it holds
// " H" (holds by content, post-build buffers by resource, spans by id) and its deferred writes " D"; host::retire
// " R"; Ready made or not (one case in ten not). Resources are ids 1..6 (their raw pointer is the id, so buffers sort
// alike), post-build buffers 50..53, leases and spans ids from 100 (one counter). A case: Ready, then one of 14
// operations (put, put again over the same bottom, gone, live, keep_holds, keep_span, end_at, released,
// size_copied, a slot answered, a post-build qword written or a compacted size read, a heap slot's record, a new
// list) and what it changed. Never two draws in one expression.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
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

std::array<u64, 14> g_ops{};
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
    case 'p': return std::format("p{}", id_of(static_cast<const rt::PostBuild*>(thing.get())->resource));
    case 's': return std::format("s{}", static_cast<const SpanStandIn*>(thing.get())->id);
    default: return "?";
  }
}

struct FakeList {
  std::set<usize> firsts;
  std::vector<std::shared_ptr<void>> held;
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
  if (r(2) == 0) s.range = std::make_shared<rt::Range>(u64{r(1024)} * 16, 0, 0, false);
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
  const u32 op = r(14);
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
    default: {
      FakeList old = std::move(w.list);
      w.list = FakeList{};
      say(" N{}.{}", old.firsts.size(), old.held.size());
      break;
    }
  }
}

}  // namespace

int gpu_rt_map_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-rt-map") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  const rt::MapCalls saved = rt::map_calls();
  const rt::PoolCalls saved_pool = rt::pool_calls();
  rt::set_map_calls(map_stand_ins());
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
  rt::set_pool_calls(saved_pool);
  return 0;
}
