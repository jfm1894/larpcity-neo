// refdiff gpu-rt-record <n>: rt.rs's recording of host structure builds, rt-7 (gpu/rt_record.h: record_jobs,
// post_build, give_sizes, ARRAYS/arrays_end, instance_array, write_copies), on rt-6's calls (built, rehydrated,
// copied, record, place_transforms, ...), rt-2's description side and rt-5a's map, against the Rust's lines
// (gpu-mods-a's harness, src/gpu_rt_record.rs: rt.rs's items verbatim). Stand-ins say what they are asked: title
// memory (a 16 KiB image at 0x100000, a read failing one time in 64), four host copies over it (" F" find, " U"
// refresh, " E" card writes; ids 200..203, redrawn each case), the title list's recording (" L", not one of ours one
// time in eight), its List4 cast (" 4") and commands (" b" barriers, " C" copy, " B" bind, " q" constants, " v" root
// UAV, " r" root SRV, " d" dispatch, " A" build, " y" buffer copy), " n" noted barrier, " k" keep, " H" hold, " Z"
// scratch, " u" used_pipeline, " K" cardzones, " D" deferred write, " X" host_compute_lost, Ready (made: eleven cases
// in twelve), " p" placed, " a" allocate, " l" Lease::take, " g" range_at, " M" buffer, " V" shown_built, " Q" the
// host's shared scratch, " m" names, " h"/" x" pieces, " e" bufobj, " o" regions, " G" the device's prebuild, " Y"
// pieces' readable copy, " P" packed_indices and " W" the warn lines. Each case ends with the counters changed
// (" |i+d", positions " |xi+d") and the map's size, bottoms and arrays (" ~"). Never two draws in one expression.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
#include "larp/gpu/rt_jobs.h"
#include "larp/gpu/rt_map.h"
#include "larp/gpu/rt_memory.h"
#include "larp/gpu/rt_ready.h"
#include "larp/gpu/rt_record.h"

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

Mix g_mix{0x5274'4a36};
u32 r(u32 n) { return static_cast<u32>(g_mix.next() % n); }

std::string g_said;
template <class... T>
void say(std::format_string<T...> f, T&&... args) {
  g_said += std::format(f, std::forward<T>(args)...);
}

u64 fnv(u64 h, const void* p, usize n) {
  const auto* b = static_cast<const u8*>(p);
  for (usize k = 0; k < n; ++k) {
    h ^= b[k];
    h *= 0x100'0000'01b3ull;
  }
  return h;
}
constexpr u64 kFnv = 0xcbf2'9ce4'8422'2325ull;

u64 g_next = 100;
u64 next_id() { return g_next++; }
bool g_made = false;
rt::Ready g_ready;
std::array<u64, 10> g_ops{};

// A resource of id `id`: its raw pointer is the id; it owns nothing.
rt::HostRef resource(u64 id) { return rt::HostRef(std::shared_ptr<void>(), reinterpret_cast<void*>(id)); }
u64 id_of(const rt::HostRef& x) { return reinterpret_cast<u64>(x.get()); }

struct SpanStandIn {
  u64 id = 0;
  rt::Chunks c;
};
std::map<const void*, char> g_kind;

std::string label(const std::shared_ptr<void>& thing) {
  const auto it = g_kind.find(thing.get());
  // (what MapCalls::hold is given but a span: what a top level holds, by keep_holds)
  if (it == g_kind.end()) return std::format("h{}", static_cast<const rt::Holds*>(thing.get())->buffers.size());
  if (it->second == 's') return std::format("s{}", static_cast<const SpanStandIn*>(thing.get())->id);
  return "?";
}

// ---- title memory ----

constexpr u64 kMemAt = 0x10'0000;
constexpr usize kMemLen = 0x4000;
std::vector<u8> g_mem;

bool read_into(u64 at, std::span<u8> dst) {
  if (r(64) == 0) return false;
  if (at < kMemAt || at - kMemAt + dst.size() > g_mem.size()) return false;
  std::memcpy(dst.data(), g_mem.data() + (at - kMemAt), dst.size());
  return true;
}
void w32(u64 at, u32 v) { std::memcpy(g_mem.data() + (at - kMemAt), &v, 4); }
void w64(u64 at, u64 v) { std::memcpy(g_mem.data() + (at - kMemAt), &v, 8); }

// ---- the host copies ----

struct ShadowStandIn {
  u64 id = 0;
  u64 start = 0;
  u64 len = 0;
  u64 gpu_base = 0;
  bool own = false;
  bool up = false;
};
std::vector<std::shared_ptr<ShadowStandIn>> g_shadows;

// ---- the list ----

struct FakeList {
  std::set<usize> firsts;
  std::vector<std::shared_ptr<void>> held;
  std::vector<std::vector<u8>> scratches;
};
FakeList g_list;
const ls::HostList* as_list(FakeList& l) { return reinterpret_cast<const ls::HostList*>(&l); }
FakeList& fake(const ls::HostList* l) { return *const_cast<FakeList*>(reinterpret_cast<const FakeList*>(l)); }
int g_state = 0;

// " b<barrier>,...": a UAV barrier its resource's id (0: every resource), a transition "t<id>:<before>:<after>".
void say_barriers(std::span<const rt::Barrier> b) {
  std::string ids;
  for (const rt::Barrier& x : b) {
    if (!ids.empty()) ids += ",";
    if (x.type == rt::kBarrierTransition) {
      const auto [before, after] = rt::transition_states(x);
      ids += std::format("t{}:{:x}:{:x}", reinterpret_cast<u64>(x.resource), before, after);
    } else {
      ids += std::to_string(reinterpret_cast<u64>(x.resource));
    }
  }
  say(" b{}", ids);
}

// The shared scratch buffers made (Host::shared_scratch): resource id, its bytes.
struct MappedStandIn {
  u64 id = 0;
  std::vector<u64> bytes;
};
std::vector<std::unique_ptr<MappedStandIn>> g_mapped;
std::string mapped_name(const u8* at) {
  for (const auto& m : g_mapped) {
    const auto* base = reinterpret_cast<const u8*>(m->bytes.data());
    if (at >= base && at < base + m->bytes.size() * 8) return std::format("{}+{}", m->id, at - base);
  }
  return "?";
}
u64 mapped_qword(const u8* at) {
  for (const auto& m : g_mapped) {
    const auto* base = reinterpret_cast<const u8*>(m->bytes.data());
    if (at >= base && at + 8 <= base + m->bytes.size() * 8) return m->bytes[static_cast<usize>(at - base) / 8];
  }
  return ~u64{0};
}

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
  c.span_chunks = [](const rt::Held& span) { return static_cast<const SpanStandIn*>(span.get())->c; };
  return c;
}

rt::JobCalls job_stand_ins() {
  rt::JobCalls c;
  c.ready = []() -> const rt::Ready* { return g_made ? &g_ready : nullptr; };
  c.made = []() -> const rt::Ready* { return g_made ? &g_ready : nullptr; };
  c.prebuild = [](const rt::Ready&, const rt::Inputs& in, rt::PrebuildInfo& info) {
    say(" G{}.{:x}.{}.{}", in.type, in.flags, in.num_descs, in.descs_layout);
    if (in.type == 0) {
      say(" i{:x}", in.instance_descs);
    } else {
      u64 h = kFnv;
      for (u32 k = 0; k < in.num_descs; ++k) h = fnv(h, in.geometry_descs + k, 56);
      say(" g{:x}", h);
    }
    constexpr std::array<u64, 6> kResults{0, 256, 512, 4096, 65536, u64{1} << 20};
    info.result = kResults[r(6)];
    info.scratch = r(3) == 0 ? 0 : u64{r(5000)};
    info.update_scratch = r(1000);
  };
  c.placed = [](u64 dest, u64 need, const char* what) -> std::optional<std::pair<rt::HostRef, rt::Held>> {
    say(" p{:x}.{}.{}", dest, need, std::strlen(what));
    if (r(8) == 0) {
      say("=-");
      return std::nullopt;
    }
    rt::HostRef block = resource(1 + u64{r(6)});
    rt::Held span;
    if (r(2) == 0) {
      const u64 c0 = r(4);
      const u32 c1 = r(8);
      const u32 c2 = c1 + r(4);
      auto s = std::make_shared<SpanStandIn>(SpanStandIn{next_id(), rt::Chunks{c0, c1, c2}});
      g_kind[s.get()] = 's';
      span = s;
    }
    say("={}.{}", id_of(block),
        span ? std::to_string(static_cast<const SpanStandIn*>(span.get())->id) : std::string("-"));
    return std::pair<rt::HostRef, rt::Held>(block, span);
  };
  c.allocate = [](u64 len, u64 triangles, bool array) -> std::shared_ptr<rt::Range> {
    say(" a{}.{}.{}", len, triangles, array ? 1 : 0);
    if (r(4) == 0) {
      say("=-");
      return nullptr;
    }
    const u64 at = u64{r(1024)} * 16;
    say("={}", at);
    return std::make_shared<rt::Range>(at, len, triangles, array);
  };
  c.find = [](u64 at, u64 len) -> std::optional<rt::Copy> {
    say(" F{:x}.{}", at, len);
    if (r(16) == 0) {
      say("=-");
      return std::nullopt;
    }
    for (const auto& s : g_shadows) {
      if (s->start <= at && at < s->start + s->len) {
        say("={}", s->id);
        rt::Copy copy;
        copy.shadow = s;
        copy.owned = s->own;
        copy.start = s->start;
        copy.len = s->len;
        copy.gpu_base = s->gpu_base;
        return copy;
      }
    }
    say("=-");
    return std::nullopt;
  };
  c.refresh = [](const ls::HostList*, const rt::Copy& copy, u64 at, u64 len) {
    say(" U{}.{:x}.{}", static_cast<const ShadowStandIn*>(copy.shadow.get())->id, at, len);
  };
  c.with_recording = [](usize list, const std::function<void(const ls::HostList*, ls::RecordState*)>& body) {
    say(" L{:x}", list);
    if (r(8) == 0) {
      say("-");
      return false;
    }
    body(as_list(g_list), reinterpret_cast<ls::RecordState*>(&g_state));
    return true;
  };
  c.list4 = [](const ls::HostList* l) -> void* {
    say(" 4");
    if (r(16) == 0) {
      say("-");
      return nullptr;
    }
    return const_cast<void*>(static_cast<const void*>(l));
  };
  c.barriers = [](void*, std::span<const rt::Barrier> b) {
    std::string ids;
    say_barriers(b);
  };
  c.copy_structure = [](void*, u64 dest, u64 source, u32 mode) { say(" C{:x}.{:x}.{}", dest, source, mode); };
  c.bind = [](const rt::Pass& p, const ls::HostList*) { say(" B{}.{}", id_of(p.root), id_of(p.pso)); };
  c.constants = [](const ls::HostList*, u32 index, std::span<const u32> values, u32 offset) {
    std::string v;
    for (const u32 x : values) v += std::format("{}{}", v.empty() ? "" : ",", x);
    say(" q{}.{}:{}.{}", index, values.size(), v, offset);
  };
  c.root_uav = [](const ls::HostList*, u32 index, u64 gpu) { say(" v{}.{:x}", index, gpu); };
  c.dispatch = [](const ls::HostList*, u32 x, u32 y, u32 z) { say(" d{}.{}.{}", x, y, z); };
  c.noted_barrier = [](const ls::HostList*) { say(" n"); };
  c.keep = [](const ls::HostList*, const rt::HostRef& x) { say(" k{}", id_of(x)); };
  c.hold_ranges = [](const ls::HostList* l, std::array<std::shared_ptr<rt::Range>, 2> ranges) {
    say(" Ha{},{}", ranges[0]->at(), ranges[1]->at());
    fake(l).held.push_back(std::make_shared<std::array<std::shared_ptr<rt::Range>, 2>>(std::move(ranges)));
  };
  c.scratch = [](const ls::HostList* l, u64 len) -> std::optional<std::pair<u64, u8*>> {
    say(" Z{}", len);
    if (r(8) == 0) {
      say("=-");
      return std::nullopt;
    }
    const u64 gpu = 0x9000'0000 + u64{r(16)} * 0x100;
    say("={:x}", gpu);
    FakeList& f = fake(l);
    f.scratches.emplace_back(len, u8{0});
    return std::pair<u64, u8*>(gpu, f.scratches.back().data());
  };
  c.host_compute_lost = [](ls::RecordState*) { say(" X"); };
  c.pieces_readable = [](u64 at, u64 len) -> u64 {
    say(" Y{:x}.{}", at, len);
    return r(4) == 0 ? at + 0x100 : at;
  };
  c.packed_indices = [](u64 ib) -> u64 {
    say(" P{:x}", ib);
    const u64 n = r(4) == 0 ? 0 : 16 * (1 + u64{r(64)});
    say("={}", n);
    return n;
  };
  c.record_jobs = [](const rt::Ready& ready, const ls::HostList* l, std::vector<rt::Job> jobs, bool rehydrate) {
    return rt::record_jobs(ready, l, std::move(jobs), rehydrate);
  };
  c.said_scratch_not_owned = [](u64 at) { say(" W.{:#x}", at); };
  c.said_post_other = [](u32 kind, u64 dest) { say(" W.{}.{:#x}", kind, dest); };
  c.said_copy_other = [](u32 mode) { say(" W.{}", mode); };
  return c;
}

rt::RecordCalls record_stand_ins() {
  rt::RecordCalls c;
  c.buffer = [](u64 size, u32 state, const char* what) -> rt::HostRef {
    say(" M{}.{:x}.{}", size, state, what);
    if (r(8) == 0) {
      say("=-");
      return {};
    }
    const u64 id = next_id();
    say("={}", id);
    return resource(id);
  };
  c.gpu = [](const rt::HostRef& b) -> u64 { return id_of(b) << 20; };
  c.name = [](const rt::HostRef& b, const char* text) { say(" m{}:{}", id_of(b), text); };
  c.list_barriers = [](const ls::HostList*, std::span<const rt::Barrier> b) { say_barriers(b); };
  c.root_srv = [](const ls::HostList*, u32 index, u64 gpu) { say(" r{}.{:x}", index, gpu); };
  c.build = [](void*, const rt::BuildDesc& d, const rt::PostbuildDesc* info) {
    const rt::Inputs& in = d.inputs;
    say(" A{:x}.{:x}.{:x}.{}.{:x}.{}.{}", d.dest, d.source, d.scratch, in.type, in.flags, in.num_descs, in.descs_layout);
    if (in.type == 0) {
      say(" i{:x}", in.instance_descs);
    } else {
      u64 h = kFnv;
      for (u32 k = 0; k < in.num_descs; ++k) h = fnv(h, in.geometry_descs + k, 56);
      say(" g{:x}", h);
    }
    if (info != nullptr) {
      say("/{:x}.{}", info->dest, info->type);
    } else {
      say("/-");
    }
  };
  c.copy_region = [](const ls::HostList*, const rt::HostRef& dest, u64 at, const rt::HostRef& source, u64 from,
                     u64 bytes) { say(" y{}.{:x}.{}.{}.{}", id_of(dest), at, id_of(source), from, bytes); };
  c.used_pipeline = [](const ls::HostList*, const char* name) { say(" u{}", name); };
  c.zone_own = [](const ls::HostList*, const char* name) { say(" K{}", name); };
  c.defer_write_mapped = [](const ls::HostList*, u64 dest, const u8* from, usize bytes) {
    say(" D{:x}.{}.{}={:x}", dest, mapped_name(from), bytes, mapped_qword(from));
  };
  c.hold_range = [](const ls::HostList* l, std::shared_ptr<rt::Range> range) {
    say(" Hr{}", range->at());
    fake(l).held.push_back(std::move(range));
  };
  c.hold_lease = [](const ls::HostList* l, std::shared_ptr<rt::Lease> lease) {
    say(" Hl{}", lease->slab());
    fake(l).held.push_back(std::move(lease));
  };
  c.hold_ranges = [](const ls::HostList* l, std::shared_ptr<std::vector<std::shared_ptr<rt::Range>>> ranges) {
    say(" Hv{}", ranges->size());
    fake(l).held.push_back(std::move(ranges));
  };
  c.lease_take = [](u64 size) -> std::shared_ptr<rt::Lease> {
    say(" l{}", size);
    if (r(4) == 0) {
      say("=-");
      return nullptr;
    }
    const u64 res = 30 + u64{r(4)};
    const u64 gpu = 0x3000'0000 + u64{r(256)} * 0x1000;
    const u64 len = size + 256 * u64{r(3)};
    const u64 id = next_id();
    say("={}.{}.{:x}.{}", id, res, gpu, len);
    return std::make_shared<rt::Lease>(rt::Lease::standing(resource(res), gpu, len, id));
  };
  c.range_given = [](u64 dest) -> std::optional<u64> {
    say(" g{:x}", dest);
    if (r(4) == 0) {
      say("=-");
      return std::nullopt;
    }
    const u64 len = 256 * u64{r(64)};
    say("={}", len);
    return len;
  };
  c.shown_built = [](const ls::HostList*, u64 dest, const rt::HostRef& res, u64 gpu, const rt::Held& span,
                     const std::shared_ptr<rt::Holds>& holds) {
    say(" V{:x}.{}.{:x}.{}.{}", dest, id_of(res), gpu,
        span ? std::to_string(static_cast<const SpanStandIn*>(span.get())->id) : std::string("-"),
        holds ? std::to_string(holds->buffers.size()) : std::string("-"));
  };
  c.has_host = [] { return true; };
  c.shared_scratch = [](u64 size) -> std::optional<std::pair<rt::HostRef, u8*>> {
    say(" Q{}", size);
    if (r(8) == 0) {
      say("=-");
      return std::nullopt;
    }
    const u64 id = next_id();
    say("={}", id);
    auto m = std::make_unique<MappedStandIn>();
    m->id = id;
    m->bytes.assign(static_cast<usize>((size + 7) / 8), 0xA5A5'A5A5'A5A5'A5A5ull);
    u8* data = reinterpret_cast<u8*>(m->bytes.data());
    g_mapped.push_back(std::move(m));
    return std::pair<rt::HostRef, u8*>(resource(id), data);
  };
  c.pieces_holds = [](u64 at, u64 len) {
    const bool h = r(16) == 0;
    say(" h{:x}.{}={}", at, len, h ? 1 : 0);
    return h;
  };
  c.pieces_refused = [](u64 at, u64 len) { say(" x{:x}.{}", at, len); };
  c.bufobj_destination = [](usize at, usize) { say(" e{:x}", at); };
  c.regions_owned = [](usize at, usize) {
    const bool owned = r(4) == 0;
    say(" o{:x}={}", at, owned ? 1 : 0);
    return owned;
  };
  c.copy_uploaded = [](const rt::Copy& copy) { return static_cast<const ShadowStandIn*>(copy.shadow.get())->up; };
  c.gpu_writes = [](const ls::HostList*, const rt::Copy& copy, u64 at, u64 len) {
    say(" E{}.{:x}.{}", static_cast<const ShadowStandIn*>(copy.shadow.get())->id, at, len);
  };
  c.copy_buffer = [](const rt::Copy& copy) {
    return resource(static_cast<const ShadowStandIn*>(copy.shadow.get())->id);
  };
  return c;
}

// ---- the driver (the Rust's driver.rs) ----

struct World {
  std::vector<std::unique_ptr<std::array<u64, 8>>> data;
  std::vector<std::shared_ptr<rt::PostBuild>> posts;
};

u64 at_of(u32 k) { return 0x2000'0000 + u64{k} * 0x100; }
u64 bottoms() { return rt::bottoms().load(); }
u64 copy_start(u32 k) { return kMemAt + 0x1000 + u64{k} * 0xC00; }

u64 buf() {
  if (r(32) == 0) return 0x6000'0000;
  const u32 k = r(4);
  const u64 n = r(0xC0);
  const u64 off = r(8) == 0 ? 2 : 0;
  return copy_start(k) + 16 * n + off;
}

void write_geometry(u64 g) {
  const u32 kind = r(16) == 0 ? 1 : 0;
  const u32 flags = r(4);
  u64 transform = 0;
  switch (r(4)) {
    case 0: {
      const u64 t = kMemAt + 0x800 + u64{r(16)} * 0x40;
      for (u64 k = 0; k < 12; ++k) {
        const u32 v = r(1000);
        w32(t + k * 4, v);
      }
      transform = t;
      break;
    }
    case 1:
      transform = 0x5000'0000;
      break;
    default:
      break;
  }
  constexpr std::array<u32, 6> kIf{0, 57, 42, 53, 53, 7};
  constexpr std::array<u32, 6> kVf{6, 16, 16, 10, 28, 2};
  constexpr std::array<u64, 6> kStride{12, 8, 16, 6, 0x800c, 2};
  const u32 index_format = kIf[r(6)];
  const u32 vertex_format = kVf[r(6)];
  const u32 indices = r(40);
  const u32 vertices = r(5) == 0 ? 0 : 1 + r(30);
  const u64 ib = buf();
  const u64 vb = buf();
  const u64 stride = kStride[r(6)];
  w32(g, kind);
  w32(g + 4, flags);
  w64(g + 8, transform);
  w32(g + 16, index_format);
  w32(g + 20, vertex_format);
  w32(g + 24, indices);
  w32(g + 28, vertices);
  w64(g + 32, ib);
  w64(g + 40, vb);
  w64(g + 48, stride);
}

void write_inputs(u64 at, u64 slot) {
  const u32 kind = r(3) == 0 ? 0 : 1;
  u32 flags = r(64);
  if (r(4) == 0) flags |= 0x100;
  const u32 count = r(32) == 0 ? 0x20000 : r(4);
  const u32 layout = r(16) == 0 ? 1 : 0;
  const u64 descs = kind == 0 ? buf() : kMemAt + 0x400 + slot * 0x100;
  w32(at, kind);
  w32(at + 4, flags);
  w32(at + 8, count);
  w32(at + 12, layout);
  w64(at + 16, descs);
  if (kind == 1) {
    for (u64 k = 0; k < std::min<u32>(count, 4); ++k) write_geometry(descs + k * 56);
  }
}

u64 dest_of() { return r(6) == 0 ? 0 : at_of(r(16)); }

std::optional<rt::PostSlot> post_slot(const World& w) {
  if (r(2) != 0) return std::nullopt;
  const u32 p = r(4);
  const u32 slot = r(8);
  return rt::PostSlot{w.posts[p], slot};
}

std::string post_name(const World& w, const std::optional<rt::PostSlot>& p) {
  if (!p) return "-";
  // (one of the world's, else a post-build buffer of a call's: its resource's id)
  for (usize k = 0; k < w.posts.size(); ++k) {
    if (w.posts[k] == p->first) return std::format("{}:{}", k, p->second);
  }
  return std::format("m{}:{}", id_of(p->first->resource), p->second);
}

void said_structure(const World& w, u64 at) {
  rt::with_map_read([&](const std::optional<rt::Map>& m) {
    const auto it = m ? m->find(at) : rt::Map::const_iterator{};
    if (!m || it == m->end()) {
      say(" =-");
      return;
    }
    const rt::Structure& s = it->second;
    const std::string range =
        s.range ? std::format("{}:{}:{}:{}", s.range->at(), s.range->len(), s.range->triangles(), s.range->array() ? 1 : 0)
                : std::string("-");
    const std::string span =
        s.span ? std::to_string(static_cast<const SpanStandIn*>(s.span.get())->id) : std::string("-");
    say(" ={:x}.{}.{}.{}.{}.{}.{}.{}.{}.{}.{}.{}", s.gpu, s.size, id_of(s.resource), s.top ? 1 : 0, s.updatable ? 1 : 0,
        s.compactable ? 1 : 0, post_name(w, s.compacted), post_name(w, s.updated), range, span, s.holds ? 1 : 0,
        s.ranges ? 1 : 0);
  });
}

void one_case(World& w) {
  g_made = r(12) != 0;
  g_mem.assign(kMemLen, 0);
  g_shadows.clear();
  for (u32 k = 0; k < 4; ++k) {
    const u64 len = r(4) == 0 ? 0x400 : 0xC00;
    const u64 mis = r(4) == 0 ? u64{r(64)} * 4 : 0;
    const bool own = r(2) == 0;
    const bool up = r(4) == 0;
    g_shadows.push_back(std::make_shared<ShadowStandIn>(
        ShadowStandIn{200 + u64{k}, copy_start(k), len, 0x8000'0000 + u64{k} * 0x10'0000 + mis, own, up}));
  }
  const u32 op = r(10);
  ++g_ops[op];
  say("{}", op);
  const auto* mem = reinterpret_cast<const u8*>(kMemAt);
  switch (op) {
    case 0:
    case 1:
    case 2: {
      const u32 count = r(32) == 0 ? 5000 : r(4);
      for (u64 i = 0; i < std::min<u32>(count, 3); ++i) {
        const u64 d = kMemAt + i * 80;
        const u64 dest = dest_of();
        w64(d, dest);
        write_inputs(d + 8, i);
        u64 scratch = 0;
        switch (r(5)) {
          case 0:
            break;
          case 1:
            scratch = kMemAt + 0x10;
            break;
          default: {
            const u32 k = r(4);
            const u64 n = r(12);
            const u64 off = r(4) == 0 ? 16 : 0;
            scratch = copy_start(k) + 0x100 * n + off;
            break;
          }
        }
        w64(d + 0x28, scratch);
        const u32 n = r(4);
        const u64 at = kMemAt + 0x100 + i * 0x40;
        w32(d + 0x30, n);
        const u64 p = r(8) == 0 ? 0 : at;
        w64(d + 0x38, p);
        for (u64 k = 0; k < n; ++k) {
          // (a destination in a host copy's range three times in eight)
          u64 pd = 0;
          const u32 where = r(8);
          if (where >= 1 && where <= 3) {
            const u32 kc = r(4);
            pd = copy_start(kc) + 8 * u64{r(0x180)};
          } else if (where > 3) {
            pd = at_of(r(16));
          }
          const u32 kind = r(5) == 0 ? r(8) : 0;
          w64(at + k * 16, pd);
          w32(at + k * 16 + 8, kind);
        }
      }
      const usize list = 0x7000 + usize{r(4)};
      say(" !b{}", count);
      rt::built(list, count, mem);
      break;
    }
    case 3: {
      const u32 count = r(32) == 0 ? 5000 : r(4);
      for (u64 i = 0; i < std::min<u32>(count, 3); ++i) {
        const u64 d = kMemAt + i * 48;
        const u64 dest = dest_of();
        w64(d, dest);
        write_inputs(d + 8, i);
      }
      const usize list = 0x7000 + usize{r(4)};
      say(" !r{}", count);
      rt::rehydrated(list, count, mem, nullptr);
      break;
    }
    case 4: {
      const u64 dest = at_of(r(16));
      const u64 source = r(4) == 0 ? dest : at_of(r(16));
      constexpr std::array<u32, 5> kModes{0, 1, 1, 2, 4};
      const u32 mode = kModes[r(5)];
      const usize list = 0x7000 + usize{r(4)};
      say(" !c{:x}.{:x}.{}", dest, source, mode);
      rt::copied(list, dest, source, mode);
      said_structure(w, dest);
      break;
    }
    case 5: {
      const u64 at = at_of(r(16));
      rt::Structure s;
      s.top = r(3) == 0;
      s.resource = resource(1 + u64{r(6)});
      // (at its name one time in four, as a structure the title allocated)
      s.gpu = r(4) == 0 ? at : 0x10'0000 + u64{r(64)} * 0x1000;
      s.size = 256 * (1 + u64{r(64)});
      if (r(2) == 0) {
        const u64 c0 = r(4);
        const u32 c1 = r(8);
        const u32 c2 = c1 + r(4);
        auto sp = std::make_shared<SpanStandIn>(SpanStandIn{next_id(), rt::Chunks{c0, c1, c2}});
        g_kind[sp.get()] = 's';
        s.span = sp;
      }
      s.updatable = r(2) == 0;
      if (r(4) == 0) s.holds = std::make_shared<rt::Holds>();
      if (r(2) == 0) {
        const u64 len = 16 * (1 + u64{r(256)});
        const u64 triangles = r(100);
        const u64 rat = u64{r(1024)} * 16;
        s.range = std::make_shared<rt::Range>(rat, len, triangles, s.top);
      }
      s.compactable = r(2) == 0;
      s.compacted = post_slot(w);
      s.updated = post_slot(w);
      const bool top = s.top;
      rt::with_map([&](std::optional<rt::Map>& m) {
        if (!m) m.emplace();
        rt::put(*m, at, std::move(s));
      });
      const u32 k = r(4);
      const u32 slot = r(8);
      const u64 a = r(4);
      const u64 b = r(64);
      (*w.data[k])[slot] = a * 256 * b;
      say(" !S{:x}.{}.{}:{}={}", at, top ? 1 : 0, k, slot, a * 256 * b);
      said_structure(w, at);
      break;
    }
    case 6: {
      const u32 n = r(6);
      std::vector<std::pair<usize, u32>> items;
      usize idx = 0;
      for (u32 k = 0; k < n; ++k) {
        idx += 1 + usize{r(3)};
        const u32 v = r(100);
        items.emplace_back(idx, v);
      }
      usize cursor = 0;
      const u32 q = r(6);
      usize index = 0;
      say(" !i{}.{}", n, q);
      for (u32 k = 0; k < q; ++k) {
        index += r(3);
        const u32* v = rt::next_indexed(items, cursor, index);
        if (v != nullptr) {
          say(".{}", *v);
        } else {
          say(".-");
        }
      }
      say(" c{}", cursor);
      break;
    }
    case 8: {
      // (the asks so far forgotten one time in two)
      const bool clear = r(2) == 0;
      const u64 size = 256 * u64{r(64)};
      const u32 count = r(8);
      say(" !A{}.{}.{}", clear ? 1 : 0, size, count);
      rt::TopAsks& asks = rt::top_asks();
      const std::scoped_lock held(asks.lock);
      if (clear) asks.by_size.clear();
      asks.by_size[size] = count;
      break;
    }
    case 9: {
      const u64 at = at_of(r(16));
      const u64 len = 0x100 * u64{r(3)};
      say(" !E{:x}.{}", at, len);
      rt::arrays_end(at, len);
      const std::scoped_lock held(rt::arrays_lock());
      for (const auto& [dest, range] : rt::arrays_now()) say(" ^{:x}={}", dest, range->at());
      break;
    }
    default: {
      FakeList old = std::exchange(g_list, FakeList{});
      say(" !N{}.{}.{}", old.firsts.size(), old.held.size(), old.scratches.size());
      break;
    }
  }
}

}  // namespace

int gpu_rt_record_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-rt-record") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  const rt::RtCalls saved_rt = rt::rt_calls();
  const rt::MapCalls saved_map = rt::map_calls();
  const rt::JobCalls saved_jobs = rt::job_calls();
  const rt::RecordCalls saved_record = rt::record_calls();
  rt::RtCalls rc = saved_rt;
  rc.read_into = [](u64 at, std::span<u8> dst) { return read_into(at, dst); };
  rt::set_rt_calls(rc);
  rt::set_map_calls(map_stand_ins());
  rt::set_job_calls(job_stand_ins());
  rt::set_record_calls(record_stand_ins());
  rt::set_pool(std::nullopt);
  g_ready.device = resource(60);
  g_ready.copies.copy = rt::Pass{resource(61), resource(62)};
  g_ready.copies.triangles = rt::Pass{resource(69), resource(70)};
  g_ready.copies.instances = rt::Pass{resource(71), resource(72)};
  g_ready.decode = rt::Pass{resource(65), resource(66)};
  g_ready.positions = rt::Pass{resource(67), resource(68)};
  g_ready.counts = resource(64);
  g_ready.counts_gpu = 0xC000'0000;
  g_ready.copies.pool = resource(63);
  g_ready.copies.gpu = 0x4000'0000;
  g_ready.empty_gpu = 0xE000'0000;
  {
    World w;
    for (u64 k = 0; k < 4; ++k) {
      w.data.push_back(std::make_unique<std::array<u64, 8>>());
      w.posts.push_back(std::make_shared<rt::PostBuild>(
          rt::PostBuild{resource(50 + k), reinterpret_cast<u8*>(w.data.back()->data())}));
    }
    std::array<u64, rt::kCCount> c0{};
    std::array<u64, rt::kPosCount> p0{};
    for (u64 k = 0; k < n; ++k) {
      g_said.clear();
      for (usize i = 0; i < rt::kCCount; ++i) c0[i] = rt::c(i).load();
      for (usize i = 0; i < rt::kPosCount; ++i) p0[i] = rt::pos(i).load();
      one_case(w);
      for (usize i = 0; i < rt::kCCount; ++i) {
        if (const u64 d = rt::c(i).load() - c0[i]; d != 0) say(" |{}+{}", i, d);
      }
      for (usize i = 0; i < rt::kPosCount; ++i) {
        if (const u64 d = rt::pos(i).load() - p0[i]; d != 0) say(" |x{}+{}", i, d);
      }
      const usize size = rt::with_map_read([](const std::optional<rt::Map>& m) { return m ? m->size() : usize{0}; });
      const usize arrays = [] {
        const std::scoped_lock held(rt::arrays_lock());
        return rt::arrays_now().size();
      }();
      say(" ~{}.{}.{}", size, bottoms(), arrays);
      if (g_said.size() <= 4000) {
        std::printf("c%llu:%s\n", static_cast<unsigned long long>(k), g_said.c_str());
      } else {
        std::printf("c%llu:#%s\n", static_cast<unsigned long long>(k),
                    std::format("{:x}.{}", fnv(kFnv, g_said.data(), g_said.size()), g_said.size()).c_str());
      }
    }
    std::fprintf(stderr, "ops");
    for (const u64 o : g_ops) std::fprintf(stderr, " %llu", static_cast<unsigned long long>(o));
    std::fprintf(stderr, "; map %llu bottoms %llu\n",
                 static_cast<unsigned long long>(
                     rt::with_map_read([](const std::optional<rt::Map>& m) { return m ? m->size() : usize{0}; })),
                 static_cast<unsigned long long>(bottoms()));
    std::fprintf(stderr, "c");
    for (usize i = 0; i < rt::kCCount; ++i) std::fprintf(stderr, " %llu", static_cast<unsigned long long>(rt::c(i).load()));
    std::fprintf(stderr, "\n");
    g_said.clear();
    // The records, the copies and the list go before the stand-ins do.
    rt::with_map([](std::optional<rt::Map>& m) { m.reset(); });
    rt::live_forget();
    {
      const std::scoped_lock held(rt::arrays_lock());
      rt::arrays_now().clear();
    }
    {
      rt::TopAsks& asks = rt::top_asks();
      const std::scoped_lock held(asks.lock);
      asks.by_size.clear();
    }
    {
      const std::scoped_lock held(rt::slots_lock());
      rt::slots_now().clear();
    }
    rt::copies_now().clear();
    g_list = FakeList{};
    g_shadows.clear();
  }
  rt::set_rt_calls(saved_rt);
  rt::set_map_calls(saved_map);
  rt::set_job_calls(saved_jobs);
  rt::set_record_calls(saved_record);
  g_mapped.clear();
  return 0;
}
