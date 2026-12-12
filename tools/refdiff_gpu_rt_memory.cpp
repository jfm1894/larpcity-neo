// refdiff gpu-rt-memory <n>: rt.rs's rt-3 (gpu/rt_memory.h: pool_bytes, Runs, the pool and allocate, triangles_of,
// copy_len, the slabs' leases, structure_buffer, block, freed, range_at, placed, window_opened) against the Rust's
// lines (gpu-mods-a's harness, src/gpu_rt_memory.rs: rt.rs's items verbatim). Both sides run the same stand-ins,
// each saying what it is asked and drawing its answer from the case's stream at the ask: a reserved buffer
// " S<size>.<chunk>.<state>.<class>" (none one time in four), its span " P<id>.<at>.<len>" (none one time in eight),
// a whole one " H<class>", rt-4's buffer " U<size>.<state>" (none one time in sixteen), the host's notes " B", names
// " N", retirements " R" (a slab) and " K" (a block), the window " M" (as the case says: never, one in three,
// always), the title's arena " A"/" O", the records' ends " E"/" Z"/" G"/" D", the lines " W"/" T" with their fields.
// Buffers are 64 MiB apart in card addresses. A case: ready/made/window " f", now and then a new pool " n", 1 to 3
// operations, then the pool, slabs, blocks, live buffers and spans, records and counters. A case's line over 4,000
// bytes is its FNV-1a hash and length. State lives over the whole run, as the Rust's statics. Never two draws in
// one expression.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/rt_memory.h"

using namespace larp;
namespace rt = larp::gpu::rt;

namespace {


struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

Mix g_mix{0};
u32 r(u32 n) { return g_mix.below(n); }
u64 next() { return g_mix.next(); }

std::string g_said;
template <class... T>
void say(std::format_string<T...> f, T&&... args) {
  g_said += std::format(f, std::forward<T>(args)...);
}

void fnv(u64& h, const u8* bytes, usize len) {
  for (usize k = 0; k < len; ++k) {
    h ^= bytes[k];
    h *= 0x100'0000'01b3ull;
  }
}

u64 g_next_res = 0;
u64 g_live_res = 0;
u64 g_live_spans = 0;
bool g_ready = false;
bool g_made = false;
u8 g_meets = 0;
std::map<u64, u64> g_map;

struct Res {
  u64 id;
  u64 gpu;
  u64 width;
};
struct SparseSi {
  u64 id;
  rt::HostRef res;
};
const Res& res(const rt::HostRef& r) { return *static_cast<const Res*>(r.get()); }
const SparseSi& si(const rt::Reserved& r) { return *static_cast<const SparseSi*>(r.get()); }
u64 round_up(u64 v, u64 step) { return (v + step - 1) / step * step; }

rt::HostRef made_res(u64 width) {
  const u64 id = g_next_res++;
  ++g_live_res;
  return rt::HostRef(new Res{id, 0x10'0000'0000ull + id * 0x400'0000ull, width}, [](void* p) {
    --g_live_res;
    delete static_cast<Res*>(p);
  });
}

rt::Reserved sparse_make(u64 size, u64 chunk, u32 state, larp::gpu::sparse::Class k) {
  say(" S{}.{}.{:x}.{}", size, chunk, state, static_cast<u32>(k));
  if (r(4) == 0) return nullptr;
  rt::HostRef b = made_res(round_up(size, chunk));
  const u64 id = res(b).id;
  return std::make_shared<SparseSi>(SparseSi{id, std::move(b)});
}

rt::PoolCalls stand_ins() {
  rt::PoolCalls c;
  c.ready = [] { return g_ready; };
  c.made = [] { return g_made; };
  c.sparse_make = sparse_make;
  c.sparse_span = [](const rt::Reserved& s, u64 at, u64 len) -> rt::Held {
    say(" P{}.{}.{}", si(s).id, at, len);
    if (r(8) == 0) return nullptr;
    ++g_live_spans;
    return rt::Held(new int(0), [](void* p) {
      --g_live_spans;
      delete static_cast<int*>(p);
    });
  };
  c.sparse_resource = [](const rt::Reserved& s) { return si(s).res; };
  c.sparse_whole = [](larp::gpu::sparse::Class k) { say(" H{}", static_cast<u32>(k)); };
  c.buffer = [](u64 size, u32 state, const char*) -> rt::HostRef {
    say(" U{}.{:x}", size, state);
    if (r(16) == 0) return nullptr;
    return made_res(round_up(size, 65536));
  };
  c.note_buffer = [](const char* what, const rt::HostRef& b, u64 size) { say(" B{}.{}.{}", what, res(b).id, size); };
  c.name = [](const rt::HostRef& b, const std::string& text) { say(" N{}:{}", res(b).id, text); };
  c.gpu = [](const rt::HostRef& b) { return res(b).gpu; };
  c.width = [](const rt::HostRef& b) { return res(b).width; };
  c.meets_window = [](u64 gpu, u64 width) {
    say(" M{:x}.{}", gpu, width);
    if (g_meets == 0) return false;
    if (g_meets == 1) return r(3) == 0;
    return true;
  };
  c.in_arena = [](u64 at) {
    say(" A{:x}", at);
    return r(4) == 0;
  };
  c.handed_out = [](u64 at) -> u64 {
    say(" O{:x}", at);
    if (r(3) == 0) return 0;
    const u64 k = r(64);
    return (k + 1) * 256;
  };
  c.retire = [](rt::HostRef b) { say(" R{}", res(b).id); };
  c.retire_block = [](rt::HostRef b, rt::Reserved s) {
    if (s) {
      say(" K{}.{}", res(b).id, si(s).id);
    } else {
      say(" K{}.-", res(b).id);
    }
  };
  c.end_at = [](u64 at) { say(" E{:x}", at); };
  c.arrays_end = [](u64 at, u64 len) { say(" Z{:x}.{}", at, len); };
  c.ended_in = [](u64 at, u64 len) {
    std::vector<u64> names;
    for (auto it = g_map.lower_bound(at); it != g_map.end() && it->first < at + len; ++it) names.push_back(it->first);
    std::vector<u64> ended;
    for (const u64 a : names) {
      say(" G{:x}", a);
      if (g_map.erase(a) > 0) ended.push_back(a);
    }
    for (const u64 a : ended) say(" D{:x}", a);
  };
  c.gone_at = [](u64 dest) {
    say(" G{:x}", dest);
    g_map.erase(dest);
  };
  c.said_aside = [](usize tries, u64 size) { say(" W.{}.{}", tries, size); };
  c.said_block_title = [](u64 size) { say(" W.{}", size); };
  c.said_freed_neither = [](u64 at) { say(" W.{:#x}", at); };
  c.said_larger = [](u64 at, u64 need, u64 range, const char* what) { say(" W.{:#x}.{}.{}.{}", at, need, range, what); };
  c.said_met = [](u64 n) { say(" W.{}", n); };
  c.said_block_made = [](u64 at, u64 size) { say(" T.{:#x}.{}", at, size); };
  return c;
}

struct World {
  std::vector<std::shared_ptr<rt::Range>> ranges;
  std::vector<rt::Lease> leases;
  std::vector<u64> blocks;
  u64 next_title = 0;
};

constexpr std::array<std::optional<std::string_view>, 14> kValues = {
    std::nullopt, "", "64", " 8 ", "+16", "0", "4096", "4095", "abc", "1\t", "\xE3\x80\x80" "32\xC2\xA0", "-5", "1",
    "99999999999999999999999"};

std::array<u64, 15> g_ops{};

rt::GeometryDesc geometry() {
  constexpr std::array<i32, 3> kFormats = {0, 57, 42};
  rt::GeometryDesc d;
  d.vertex_count = 0;
  if (r(4) != 0) d.vertex_count = r(3000);
  d.vertex_start = 0;
  if (r(5) != 0) d.vertex_start = next();
  d.index_format = kFormats[r(3)];
  d.index_count = r(3000);
  d.vertex_format = 6;
  d.vertex_stride = 12;
  return d;
}

u64 title_block(void* ctx, u64 s) {
  World& w = *static_cast<World*>(ctx);
  say(" T{}", s);
  if (r(4) == 0) return 0;
  w.next_title += 0x1000;
  return 0x7000'0000ull + w.next_title;
}

bool block_alive(u64 at) {
  return rt::with_blocks([at](const rt::Blocks& b) { return b.by_gpu.contains(at); });
}

void one_case(World& w, bool first) {
  const bool ready = r(4) != 0;
  const bool made = r(4) != 0;
  constexpr std::array<u8, 8> kMeets = {0, 0, 0, 0, 0, 0, 1, 2};
  const u8 meets = kMeets[r(8)];
  g_ready = ready;
  g_made = made;
  g_meets = meets;
  say(" f{}{}{}", ready ? 1 : 0, made ? 1 : 0, meets);
  if (w.ranges.empty() && (first || r(64) == 0)) {
    constexpr std::array<u64, 3> kSizes = {u64{1} << 16, u64{1} << 20, u64{4} << 20};
    const u64 size = kSizes[r(3)];
    rt::Reserved sparse;
    if (r(2) == 0) sparse = sparse_make(size, rt::kPoolChunk, rt::kStateUnordered, larp::gpu::sparse::Class::Positions);
    rt::set_pool(rt::Pool(size, std::move(sparse)));
    say(" n{}", size);
  }
  const u32 ops = 1 + r(3);
  for (u32 o = 0; o < ops; ++o) {
    const u32 k = r(15);
    ++g_ops[k];
    switch (k) {
      case 0: {
        const u64 len = 1 + u64{r(4096)};
        rt::Runs runs(len);
        const u32 steps = r(12);
        std::vector<std::pair<u64, u64>> taken;
        for (u32 s = 0; s < steps; ++s) {
          if (taken.empty() || r(3) != 0) {
            const u64 l = 1 + u64{r(512)};
            if (const std::optional<u64> at = runs.take(l)) {
              say(" t{}", *at);
              taken.emplace_back(*at, l);
            } else {
              say(" t-");
            }
          } else {
            const usize i = r(static_cast<u32>(taken.size()));
            const auto [at, l] = taken[i];
            taken.erase(taken.begin() + static_cast<std::ptrdiff_t>(i));
            runs.give(at, l);
            say(" g{}", at);
          }
        }
        say(" [");
        for (const auto& [a, l] : runs.free()) say(".{}:{}", a, l);
        say("]");
        break;
      }
      case 1: {
        const std::optional<std::string_view> v = kValues[r(14)];
        say(" b{}", rt::pool_bytes_of(v));
        break;
      }
      case 2:
      case 3: {
        u64 len = r(200000);
        if (r(3) == 0) len = r(64);
        const u64 triangles = r(5000);
        const bool array = r(3) == 0;
        if (std::shared_ptr<rt::Range> got = rt::allocate(len, triangles, array)) {
          say(" a{}.{}.{}", got->at(), got->len(), got->span() ? 1 : 0);
          w.ranges.push_back(std::move(got));
        } else {
          say(" a-");
        }
        break;
      }
      case 4:
        if (!w.ranges.empty()) {
          const usize i = r(static_cast<u32>(w.ranges.size()));
          w.ranges.erase(w.ranges.begin() + static_cast<std::ptrdiff_t>(i));
          say(" d{}", i);
        }
        break;
      case 5: {
        const u32 n = r(5);
        std::vector<rt::GeometryDesc> g;
        for (u32 j = 0; j < n; ++j) g.push_back(geometry());
        const auto [bytes, triangles] = rt::copy_len(g);
        say(" c{}.{}", bytes, triangles);
        for (const rt::GeometryDesc& d : g) say(".{}", rt::triangles_of(d));
        break;
      }
      case 6:
      case 7: {
        u64 size = r(300000);
        if (r(6) == 0) size = rt::kSlabOwn + u64{r(1u << 22)};
        if (std::optional<rt::Lease> l = rt::Lease::take(size)) {
          say(" l{}.{}.{}.{:x}", l->slab(), l->at(), l->len(), l->gpu());
          w.leases.push_back(std::move(*l));
          l.reset();
          if (w.leases.size() > 40) {
            rt::Lease gone = std::move(w.leases.front());
            w.leases.erase(w.leases.begin());
          }
        } else {
          say(" l-");
        }
        break;
      }
      case 8:
        if (!w.leases.empty()) {
          const usize i = r(static_cast<u32>(w.leases.size()));
          {
            rt::Lease gone = std::move(w.leases[i]);
            w.leases.erase(w.leases.begin() + static_cast<std::ptrdiff_t>(i));
          }
          say(" e{}", i);
        }
        break;
      case 9: {
        const u64 size = 1 + u64{r(1u << 20)};
        const bool reserved = r(2) == 0;
        if (auto got = rt::structure_buffer(size, "a structure buffer", reserved)) {
          if (got->second) {
            say(" s{}.{}", res(got->first).id, si(got->second).id);
          } else {
            say(" s{}.-", res(got->first).id);
          }
        } else {
          say(" s-");
        }
        break;
      }
      case 10: {
        if (w.blocks.size() >= 24) {
          say(" k!");
          break;
        }
        const u64 size = 1 + u64{r(1u << 22)};
        const u64 at = rt::block(size, &w, title_block);
        say(" k{:x}", at);
        if (at != 0) {
          w.blocks.push_back(at);
          if (r(2) == 0) {
            const u64 off = 256 * u64{r(16)};
            g_map.insert_or_assign(at, at);
            g_map.insert_or_assign(at + off, at + off);
          }
        }
        break;
      }
      case 11:
      case 12: {
        const u32 c = r(5);
        u64 at = 0;
        if (c == 1) {
          at = next();
        } else if (c == 2 || c == 3) {
          if (w.blocks.empty()) {
            at = next();
          } else {
            const usize i = r(static_cast<u32>(w.blocks.size()));
            at = w.blocks[i];
            if (made) w.blocks.erase(w.blocks.begin() + static_cast<std::ptrdiff_t>(i));
          }
        } else if (c == 4) {
          if (!w.blocks.empty()) {
            const usize i = r(static_cast<u32>(w.blocks.size()));
            at = w.blocks[i] + 256;
          }
        }
        const bool f = rt::freed(at);
        if (at != 0 && block_alive(at) && std::find(w.blocks.begin(), w.blocks.end(), at) == w.blocks.end()) {
          w.blocks.push_back(at);
        }
        say(" x{:x}.{}", at, f ? 1 : 0);
        break;
      }
      case 13: {
        u64 dest = 0;
        if (w.blocks.empty()) {
          dest = next();
        } else {
          const usize i = r(static_cast<u32>(w.blocks.size()));
          u64 off = 0;
          if (r(4) != 0) off = 256 * u64{r(64)};
          dest = w.blocks[i] + off;
        }
        const u64 need = r(1u << 21);
        if (r(2) == 0) g_map.insert_or_assign(dest, dest);
        if (auto got = rt::placed(dest, need, "build")) {
          say(" p{}.{}", res(got->first).id, got->second ? 1 : 0);
        } else {
          say(" p-");
        }
        break;
      }
      default: {
        const u64 base = 0x10'0000'0000ull + u64{r(64)} * 0x400'0000ull;
        const u64 len = u64{r(4)} * 0x400'0000ull + 1;
        rt::window_opened(base, len);
        say(" o{}", rt::met_at_open().load());
        break;
      }
    }
  }
  const auto c = [](usize i) { return rt::c(i).load(); };
  rt::with_pool([](const rt::Pool* p) {
    if (p != nullptr) {
      say(" |P{}.{}.{}.{}.{}.{}.{}.{}.{}", p->size, p->used, p->most, p->copies, p->copy_bytes, p->triangles, p->arrays,
          p->array_bytes, p->free.free().size());
    }
  });
  rt::with_slabs([](const rt::Slabs& s) {
    say(" S{}.{}.{}.{}", s.by_id.size(), s.leases, s.leased, s.next);
    for (const auto& [id, b] : s.by_id) say(".{}:{}:{}", id, b.used, b.free.free().size());
  });
  rt::with_blocks([](const rt::Blocks& b) {
    say(" B{}.{}", b.by_gpu.size(), b.title.size());
    for (const auto& [g, k] : b.by_gpu) say(".{:x}:{}:{}:{}", g, k.len, k.width, k.arena ? 1 : 0);
  });
  say(" L{}.{} m{}", g_live_res, g_live_spans, g_map.size());
  say(" C{}.{}.{}.{}.{}.{}.{}.{}.{}.{}.{}", c(rt::kCSlabsMade), c(rt::kCSlabsReleased), c(rt::kCBlocksMade),
      c(rt::kCBlocksReleased), c(rt::kCBlocksTitle), c(rt::kCLarger), c(rt::kCUnplaced), c(rt::kCFreedNeither),
      c(rt::kCAside), rt::pos(rt::kXRefused).load(), rt::pos(rt::kXArraysRefused).load());
}

}  // namespace

int gpu_rt_memory_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-rt-memory") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  const rt::PoolCalls saved = rt::pool_calls();
  rt::set_pool_calls(stand_ins());
  g_mix = Mix{0x5274'6d33};
  g_map.clear();
  {
    World w;
    for (u64 k = 0; k < n; ++k) {
      g_said.clear();
      one_case(w, k == 0);
      if (g_said.size() <= 4000) {
        std::printf("%llu:%s\n", static_cast<unsigned long long>(k), g_said.c_str());
      } else {
        u64 h = 0xcbf2'9ce4'8422'2325ull;
        fnv(h, reinterpret_cast<const u8*>(g_said.data()), g_said.size());
        std::printf("%llu:%s\n", static_cast<unsigned long long>(k), std::format("#{:x}.{}", h, g_said.size()).c_str());
      }
    }
    std::fprintf(stderr, "ops");
    for (const u64 o : g_ops) std::fprintf(stderr, " %llu", static_cast<unsigned long long>(o));
    std::fprintf(stderr, "; met %llu\n", static_cast<unsigned long long>(rt::met_at_open().load()));
    g_said.clear();
  }
  rt::set_pool(std::nullopt);
  rt::set_pool_calls(saved);
  return 0;
}
