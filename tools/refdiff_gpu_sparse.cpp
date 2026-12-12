// refdiff gpu-sparse <n>: sparse.rs (gpu/sparse.h) against the Rust's (refdiff-rs gpu_sparse.rs, sparse.rs lines
// 68-589 verbatim, the same driver). One world across the cases: at most 8 owners of reserved buffers and 24 spans.
// Each case: 1-10 steps drawn from one stream (a buffer made " N" on one of eight chunks, a span taken " P", a span
// dropped " d", an owner dropped " o", a send " Z", the clock moved " t", the tier asked again " R" or a buffer made
// whole " w", a span's chunks " c"), the stand-ins drawing their answers from a second stream seeded at each step;
// then the tier, PENDING, every buffer with its chunks, the chunks to map, the idle ones, the dead buffers and the
// eight counts of each class. Stand-ins say every ask: the host " h", the tier query " cf", the environment " ev",
// Wine " ow", the switch " sw", CreateReservedResource " cr", heaps::tiles " tt", a piece given back " tg", retire
// " rr"/" ra", tiles_send " ts", UpdateTileMappings " um", geometry_tiles_sent " gs", tracing " I[..]"/" W[..]".
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/sparse.h"

namespace {

using namespace larp;
namespace sp = larp::gpu::sparse;

struct Mix {
  u64 s = 0;
  u64 next() {
    s += 0x9e37'79b9'7f4a'7c15ull;
    u64 z = s;
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

Mix g_mix;    // the driver's
Mix g_stand;  // the stand-ins' (sb::MIX)
std::string g_said;
u32 g_ids = 0;
u64 g_now = 0;

u32 r(u32 n) { return g_stand.below(n); }
u32 next_id() { return ++g_ids; }

usize resource_raw(u32 id) {
  const usize scr = (usize{id} * 0x9e37) & 0xfff;
  return ((scr << 24) | usize{id}) << 4;
}
u32 resource_id(const void* raw) { return static_cast<u32>((reinterpret_cast<usize>(raw) >> 4) & 0xff'ffff); }
usize heap_raw(u32 id) { return 0x7000'0000 + usize{id} * 0x40; }
u32 heap_id(const void* raw) { return static_cast<u32>((reinterpret_cast<usize>(raw) - 0x7000'0000) / 0x40); }

sp::HostRef fake_resource(u32 id) { return sp::HostRef(reinterpret_cast<void*>(resource_raw(id)), [](void*) {}); }

struct FakeTiles {
  u32 id;
};

// ---- stand-ins ----
bool host_present() {
  g_said += " h";
  if (r(16) == 0) {
    g_said += "=-";
    return false;
  }
  return true;
}

std::optional<i32> tiled_resources_tier() {
  g_said += " cf";
  if (r(10) == 0) {
    g_said += "=E";
    return std::nullopt;
  }
  const u32 k = r(8);
  const i32 tier = k == 0 ? 0 : k == 1 ? 1 : k == 2 ? 3 : 2;
  g_said += std::format("={}", tier);
  return tier;
}

std::optional<std::string> env(const char*) {
  g_said += " ev";
  const u32 k = r(16);
  const char* v = k == 0 ? "0" : k == 1 ? "1" : k == 2 ? "yes" : nullptr;
  if (v == nullptr) {
    g_said += "=-";
    return std::nullopt;
  }
  g_said += std::format("=[{}]", v);
  return std::string(v);
}

bool on_wine() {
  g_said += " ow";
  const bool on = r(8) == 0;
  g_said += on ? "=y" : "=n";
  return on;
}

bool switch_on(const char*) {
  g_said += " sw";
  const bool on = r(8) == 0;
  g_said += on ? "=y" : "=n";
  return on;
}

sp::Created create_reserved(u64 width, u32 state) {
  g_said += std::format(" cr{:x}.{:x}", width, state);
  const u32 k = r(16);
  if (k == 0) {
    g_said += "=E";
    return {static_cast<i32>(0x80070057u), nullptr};
  }
  if (k == 1) {
    g_said += "=0";
    return {0, nullptr};
  }
  const u32 id = next_id();
  g_said += std::format("=R{}", id);
  return {0, fake_resource(id)};
}

std::optional<sp::Piece> tiles(gpu::hostmem::Pool pool, u64 len) {
  g_said += std::format(" tt{}.{:x}", static_cast<usize>(pool), len);
  if (r(14) == 0) {
    g_said += "=-";
    return std::nullopt;
  }
  const u32 id = next_id();
  const u32 heap = 1 + r(3);
  const u64 at = u64{r(64)} * 65536;
  g_said += std::format("=T{}h{}@{:x}", id, heap, at);
  sp::Piece p;
  p.held = sp::HostRef(new FakeTiles{id}, [](void* t) {
    auto* f = static_cast<FakeTiles*>(t);
    g_said += std::format(" tg{}", f->id);
    delete f;
  });
  p.heap = reinterpret_cast<void*>(heap_raw(heap));
  p.at = at;
  return p;
}

u64 now_us() { return g_now; }

void retire_buffer(sp::HostRef&& resource) {
  g_said += std::format(" rr{}", resource_id(resource.get()));
  resource.reset();
}

void retire(std::vector<sp::HostRef>&& ended, std::vector<sp::Piece>&& back) {
  g_said += " ra[";
  for (const sp::HostRef& e : ended) g_said += std::format("R{},", resource_id(e.get()));
  g_said += "][";
  for (const sp::Piece& t : back) g_said += std::format("T{},", static_cast<FakeTiles*>(t.held.get())->id);
  g_said += "]";
  for (sp::HostRef& e : ended) e.reset();
  for (sp::Piece& t : back) t.held.reset();
}

void tiles_send(bool unmap, const std::function<void(void*)>& run) {
  g_said += std::format(" ts{}", unmap ? 1 : 0);
  run(reinterpret_cast<void*>(usize{0x5000}));
}

void geometry_tiles_sent() { g_said += " gs"; }

void update_tile_mappings(void*, void* resource, std::span<const u32> xs, std::span<const u32> sizes, void* heap,
                          std::span<const u32> flags, std::span<const u32> offsets, std::span<const u32> counts) {
  if (heap != nullptr) {
    g_said += std::format(" um R{}.H{}[", resource_id(resource), heap_id(heap));
  } else {
    g_said += std::format(" um R{}.H-[", resource_id(resource));
  }
  for (usize i = 0; i < xs.size(); ++i) {
    g_said += std::format("{}.{}.{}.{}.{},", xs[i], sizes[i], flags[i], offsets[i], counts[i]);
  }
  g_said += "]";
}

void log(bool warn, const std::string& text) { g_said += std::format(" {}[{}]", warn ? 'W' : 'I', text); }

// ---- driver ----
constexpr u64 kChunks[8] = {65536, 65536, 131072, 196608, u64{4} << 20, 0, 98304, 1000};

u64 size_for(u64 chunk) {
  const u64 step = chunk == 0 ? 65536 : chunk;
  const u32 k = g_mix.below(9);
  if (k == 0) return 0;
  if (k == 1) return 1 + u64{g_mix.below(0x60000)};
  if (k <= 5) {
    const u64 blocks = 1 + u64{g_mix.below(12)};
    const u64 less = g_mix.below(3);
    const u64 full = blocks * step;
    return full > less * 4096 ? full - less * 4096 : 0;
  }
  if (k == 6) {
    const u64 low = g_mix.below(0x1000);
    return ~u64{0} - low;
  }
  if (k == 7) return step * (u64{0xffff'ffff} + 1);
  const u64 more = 1 + u64{g_mix.below(0x1000)};
  return step * 20 + more;
}

u64 at_for(u64 width, u64 chunk) {
  const u32 k = g_mix.below(8);
  if (k <= 3) return g_mix.below(static_cast<u32>(std::min<u64>(width, 0x7fff'ffff)));
  if (k == 4) {
    const u64 back = g_mix.below(0x100);
    return width > 1 + back ? width - (1 + back) : 0;
  }
  if (k == 5) {
    const u64 past = g_mix.below(4);
    return width + past;
  }
  const u64 c = g_mix.below(8);
  return chunk * c;
}

u64 len_for(u64 chunk) {
  const u32 k = g_mix.below(6);
  if (k == 0) return 0;
  if (k == 1) return 1 + u64{g_mix.below(0x1000)};
  if (k == 2 || k == 3) {
    const u64 c = 1 + u64{g_mix.below(3)};
    return chunk * c;
  }
  if (k == 4) return ~u64{0};
  return 1 + u64{g_mix.below(0x40000)};
}

sp::Class class_of(u32 k) { return k == 0 ? sp::Class::Positions : k == 1 ? sp::Class::Structures : sp::Class::Geometry; }

void dump() {
  g_said += std::format(" | T{} p{}", sp::detail::tier_word(), sp::detail::pending() ? 1 : 0);
  sp::detail::inspect([](const sp::detail::Registry& r) {
    g_said += std::format(" n{}", r.next);
    for (const auto& [id, e] : r.buffers) {
      g_said += std::format(" B{}:R{}.{:x}.{:x}.{}{}{{", id, resource_id(e.resource.get()), e.chunk, e.width,
                            static_cast<usize>(e.cls), e.dead ? "d" : "");
      for (const auto& [c, k] : e.chunks) {
        g_said += std::format("{}:{},T{},{}", c, k.users, static_cast<FakeTiles*>(k.tiles.held.get())->id,
                              k.mapped ? 1 : 0);
        g_said += k.idle_at ? std::format(",{};", *k.idle_at) : std::string(",-;");
      }
      g_said += "}";
    }
    g_said += " M[";
    for (const auto& [id, c] : r.to_map) g_said += std::format("{}.{},", id, c);
    g_said += "] I[";
    for (const auto& [at, id, c] : r.idle) g_said += std::format("{}.{}.{},", at, id, c);
    g_said += "] D[";
    for (const u64 id : r.dead) g_said += std::format("{},", id);
    g_said += "] K";
  });
  for (usize i = 0; i < sp::kClasses; ++i) {
    for (const u64 v : sp::detail::counts(static_cast<sp::Class>(i))) g_said += std::format("{:x},", v);
    g_said += ";";
  }
}

void one_case(std::vector<std::shared_ptr<sp::Sparse>>& owners, std::vector<sp::Span>& spans) {
  const u32 ops = 1 + g_mix.below(10);
  for (u32 op = 0; op < ops; ++op) {
    const u32 kind = g_mix.below(20);
    if (kind <= 2) {
      if (owners.size() >= 8) {
        g_said += " N!";
        continue;
      }
      const usize ci = g_mix.below(8);
      const u64 chunk = kChunks[ci];
      const u64 size = size_for(chunk);
      const sp::Class cls = class_of(g_mix.below(3));
      const u32 state = g_mix.below(4) * 0x800;
      g_said += std::format(" N{:x}.{:x}.{}", size, chunk, static_cast<usize>(cls));
      g_stand.s = g_mix.next();
      std::shared_ptr<sp::Sparse> s = sp::Sparse::make(size, chunk, state, cls);
      if (s) {
        g_said += std::format("=S{}", s->id());
        owners.push_back(std::move(s));
      } else {
        g_said += "=-";
      }
    } else if (kind <= 9) {
      if (owners.empty()) {
        g_said += " P!";
        continue;
      }
      const usize i = g_mix.below(static_cast<u32>(owners.size()));
      const u64 width = owners[i]->width();
      const u64 chunk = owners[i]->chunk();
      const u64 at = at_for(width, chunk);
      const u64 len = len_for(chunk);
      g_said += std::format(" P{}.{:x}.{:x}", owners[i]->id(), at, len);
      g_stand.s = g_mix.next();
      std::optional<sp::Span> s = owners[i]->span(at, len);
      if (s) {
        const auto [id, first, last] = s->chunks();
        g_said += std::format("=[{},{}]", first, last);
        if (spans.size() < 24) {
          spans.push_back(std::move(*s));
        } else {
          g_said += "x";
          s.reset();
        }
      } else {
        g_said += "=-";
      }
    } else if (kind <= 12) {
      if (spans.empty()) {
        g_said += " d!";
        continue;
      }
      const usize i = g_mix.below(static_cast<u32>(spans.size()));
      g_said += std::format(" d{}", i);
      g_stand.s = g_mix.next();
      sp::Span s = std::move(spans[i]);
      spans.erase(spans.begin() + static_cast<std::ptrdiff_t>(i));
    } else if (kind <= 14) {
      if (owners.empty()) {
        g_said += " o!";
        continue;
      }
      const usize i = g_mix.below(static_cast<u32>(owners.size()));
      g_said += std::format(" o{}", i);
      g_stand.s = g_mix.next();
      std::shared_ptr<sp::Sparse> s = std::move(owners[i]);
      owners.erase(owners.begin() + static_cast<std::ptrdiff_t>(i));
    } else if (kind <= 16) {
      g_said += " Z";
      g_stand.s = g_mix.next();
      sp::send();
    } else if (kind == 17) {
      const u32 k = g_mix.below(4);
      u64 add = 0;
      if (k == 0) {
        add = 1;
      } else if (k == 1) {
        add = g_mix.below(1'000'000);
      } else if (k == 2) {
        add = 2'000'000;
      } else {
        add = 1'999'999;
      }
      g_now += add;
      g_said += std::format(" t{}", g_now);
    } else if (kind == 18) {
      const u32 k = g_mix.below(4);
      if (k == 0) {
        g_said += " R";
        sp::detail::reset_tier();
      } else {
        const sp::Class cls = class_of(k - 1);
        g_said += std::format(" w{}", static_cast<usize>(cls));
        sp::whole(cls);
      }
    } else {
      if (spans.empty()) {
        g_said += " c!";
        continue;
      }
      const usize i = g_mix.below(static_cast<u32>(spans.size()));
      const auto [id, first, last] = spans[i].chunks();
      g_said += std::format(" c{}.{}.{}", id, first, last);
    }
  }
  dump();
}

}  // namespace

int gpu_sparse_run(int argc, char** argv) {
  if (argc < 3 || std::string(argv[1]) != "gpu-sparse") return -1;
  const u64 n = std::strtoull(argv[2], nullptr, 10);
  const sp::SparseCalls before = sp::sparse_calls();
  sp::SparseCalls c;
  c.host_present = host_present;
  c.tiled_resources_tier = tiled_resources_tier;
  c.env = env;
  c.on_wine = on_wine;
  c.switch_on = switch_on;
  c.create_reserved = create_reserved;
  c.tiles = tiles;
  c.now_us = now_us;
  c.retire_buffer = retire_buffer;
  c.retire = retire;
  c.tiles_send = tiles_send;
  c.geometry_tiles_sent = geometry_tiles_sent;
  c.update_tile_mappings = update_tile_mappings;
  c.log = log;
  sp::set_sparse_calls(c);
  sp::detail::reset_tier();
  g_mix.s = 0x5ba7'5e06;
  {
    std::vector<std::shared_ptr<sp::Sparse>> owners;
    std::vector<sp::Span> spans;
    for (u64 k = 0; k < n; ++k) {
      g_said.clear();
      one_case(owners, spans);
      std::printf("%llu:%s\n", static_cast<unsigned long long>(k), g_said.c_str());
    }
    spans.clear();
    owners.clear();
  }
  sp::set_sparse_calls(before);
  return 0;
}
