// refdiff gpu-rt-ready <n>: rt.rs's rt-4 (gpu/rt_ready.h: ready, made, make_ready, make_copies, make_empty, buffer,
// uav_barrier(_for), pass, Pass::bind, decoded_indices, the HLSL texts and the counts' dwords) against the Rust's
// lines (gpu-mods-a's harness, src/gpu_rt_ready.rs: rt.rs's items verbatim). Both sides run the same stand-ins,
// each saying what it is asked and drawing its answer from the case's stream at the ask: the builder's hooks " h",
// the host " o", the tier " t", the casts " Q"/" q", the compiler " X<len>.<fnv>" (fails one time in sixteen, with
// an error text one time in two; no code one time in 24), root signatures " R" and pipelines " L" (fail one in
// sixteen), the reserved pool " S", heaps " Hp", committed buffers " Cr" (fail one in eight, none one in sixteen),
// the counts' mapping " M", the prebuild " P", the list " n", the build " Bd", keep/close/execute, binds, the
// notes, names and lines. Objects are ids from 100 (one counter), a card address the id << 26. A case: one of nine
// operations, then the tier and no-memory counters, the pool, the counts' mapping. A case's line over 4,000 bytes is
// its FNV-1a hash and length. RT_READY_SEED (decimal) changes the stream (the default's first ready() makes Ready;
// 1383347282 is one whose first ready() does not). Never two draws in one expression.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <format>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/rt_ready.h"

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

u64 g_next = 100;
u64 new_id() { return g_next++; }
rt::HostRef ref(u64 id) { return rt::HostRef(reinterpret_cast<void*>(static_cast<usize>(id)), [](void*) {}); }
u64 id(const rt::HostRef& r) { return static_cast<u64>(reinterpret_cast<usize>(r.get())); }

std::vector<u8> g_shared;
std::map<u64, u64> g_blob_len;

rt::HostRef cast_as(const char* tag) {
  say(" {}", tag);
  if (r(16) == 0) {
    say("-");
    return nullptr;
  }
  const u64 k = new_id();
  say("{}", k);
  return ref(k);
}

rt::ReadyCalls ready_stand_ins() {
  rt::ReadyCalls c;
  c.hooked = [] {
    const bool v = r(3) != 0;
    say(" h{}", v ? 1 : 0);
    return v;
  };
  c.host_device = []() -> rt::HostRef {
    const bool none = r(12) == 0;
    say(" o{}", none ? 0 : 1);
    return none ? nullptr : ref(1);
  };
  c.raytracing_tier = [](const rt::HostRef&) -> std::optional<i32> {
    const u32 k = r(8);
    std::optional<i32> t;
    if (k == 1) {
      t = 10;
    } else if (k >= 2) {
      const u32 b = r(2);
      t = 11 + static_cast<i32>(b);
    }
    if (t) say(" t{}", *t);
    else say(" t-");
    return t;
  };
  c.device5 = [](const rt::HostRef&) { return cast_as("Q"); };
  c.shared_buffer = [](u64 size) -> std::optional<std::pair<rt::HostRef, u8*>> {
    say(" M{}", size);
    if (r(10) == 0) {
      say("-");
      return std::nullopt;
    }
    const u64 k = new_id();
    say("={}", k);
    g_shared.assign(static_cast<usize>(size), 0xAB);
    return std::pair<rt::HostRef, u8*>(ref(k), g_shared.data());
  };
  c.heaps_buffer = [](const rt::HostRef&, u64 size, u32 state) -> rt::HostRef {
    say(" Hp{}.{}", size, state);
    if (r(2) == 0) {
      const u64 k = new_id();
      say("={}", k);
      return ref(k);
    }
    say("-");
    return nullptr;
  };
  c.made_at = [](const char* what, u64 size) { say(" m{}.{}", what, size); };
  c.committed = [](const rt::HostRef&, u64 width, u32 state) -> std::expected<rt::HostRef, std::string> {
    say(" Cr{}.{}", width, state);
    if (r(8) == 0) {
      say("!");
      return std::unexpected(std::format("{:#010x}", 0x8007'000Eu));
    }
    if (r(16) == 0) {
      say("~");
      return rt::HostRef();
    }
    const u64 k = new_id();
    say("={}", k);
    return ref(k);
  };
  c.hostmem_committed = [](const rt::HostRef& b) { say(" c{}", id(b)); };
  c.prebuild = [](const rt::HostRef&, const rt::Inputs& in, rt::PrebuildInfo& info) {
    say(" P{}.{}.{}", in.type, in.descs_layout, in.num_descs);
    info.result = r(5000);
    info.scratch = r(600);
  };
  c.new_list = []() -> rt::HostRef {
    say(" n");
    if (r(12) == 0) {
      say("-");
      return nullptr;
    }
    const u64 k = new_id();
    say("{}", k);
    return ref(k);
  };
  c.list4 = [](const rt::HostRef&) { return cast_as("q"); };
  c.build = [](const rt::HostRef&, const rt::BuildDesc& d) {
    say(" Bd{}.{}.{}.{}.{}.{}", d.dest, d.inputs.type, d.inputs.descs_layout, d.inputs.num_descs, d.source, d.scratch);
  };
  c.keep = [](const rt::HostRef&, const rt::HostRef& o) { say(" Kp{}", id(o)); };
  c.close = [](const rt::HostRef& l) { say(" Cl{}", id(l)); };
  c.execute = [](const rt::HostRef& l) { say(" Ex{}", id(l)); };
  c.compile = [](std::string_view source) {
    rt::Compiled out;
    u64 h = 0xcbf2'9ce4'8422'2325ull;
    fnv(h, reinterpret_cast<const u8*>(source.data()), source.size());
    say(" X{}.{:x}", source.size(), h);
    if (r(16) == 0) {
      say(" !");
      out.failed = true;
      if (r(2) == 0) {
        new_id();  // the error blob's, as the Rust stand-in makes one
        out.errors = std::format("bad{}", source.size());
      }
      return out;
    }
    if (r(24) == 0) {
      say(" ~");
      return out;
    }
    const u64 n = 100 + r(900);
    const u64 k = new_id();
    say(" c{}.{}", k, n);
    g_blob_len[k] = n;
    out.code = ref(k);
    return out;
  };
  c.root_signature = [](const rt::HostRef&, std::span<const rt::RootParam> params) -> rt::HostRef {
    say(" R");
    for (usize k = 0; k < params.size(); ++k) {
      const char* sep = k == 0 ? "" : ",";
      const rt::RootParam& p = params[k];
      if (p.kind == rt::RootParam::Kind::Constants) say("{}c{}.{}", sep, p.reg, p.values);
      else if (p.kind == rt::RootParam::Kind::Srv) say("{}s{}", sep, p.reg);
      else say("{}u{}", sep, p.reg);
    }
    if (r(16) == 0) {
      say("!");
      return nullptr;
    }
    const u64 k = new_id();
    say("={}", k);
    return ref(k);
  };
  c.pipeline = [](const rt::HostRef&, const rt::HostRef& root,
                  const rt::HostRef& code) -> std::expected<rt::HostRef, std::string> {
    say(" L{}.{}", id(root), g_blob_len[id(code)]);
    if (r(16) == 0) {
      say("!");
      return std::unexpected(std::format("{:#010x}", 0x8007'0057u));
    }
    const u64 k = new_id();
    say("={}", k);
    return ref(k);
  };
  c.set_root = [](void*, const rt::HostRef& root) { say(" Sr{}", id(root)); };
  c.set_pipeline = [](void*, const rt::HostRef& pso) { say(" Sp{}", id(pso)); };
  c.said_off = [] { say(" W"); };
  c.said_tier = [](i32 t) { say(" I.t{}", t); };
  c.said_tier_low = [] { say(" W"); };
  c.said_no_pool = [](u64 mb) { say(" W.{}", mb); };
  c.said_on = [](u64 mb) { say(" I.{}", mb); };
  c.said_no_buffer = [](const std::string& e, u64 size) { say(" W.{}.{}", e, size); };
  c.said_compile = [](const char* what, const std::string& e) { say(" W.{}.{}", what, e); };
  c.said_no_pipeline = [](const char* what, const std::string& e) { say(" W.{}.{}", what, e); };
  return c;
}

rt::PoolCalls pool_stand_ins() {
  rt::PoolCalls c;
  c.sparse_make = [](u64 size, u64 chunk, u32 state, larp::gpu::sparse::Class) -> rt::Reserved {
    say(" S{}.{}.{}", size, chunk, state);
    if (r(4) == 0) {
      say("-");
      return nullptr;
    }
    const u64 k = new_id();
    say("={}", k);
    return ref(k);
  };
  c.sparse_resource = [](const rt::Reserved& s) { return ref(id(s)); };
  c.sparse_whole = [](larp::gpu::sparse::Class) { say(" H"); };
  c.note_buffer = [](const char* what, const rt::HostRef& b, u64 size) { say(" B{}.{}.{}", what, id(b), size); };
  c.name = [](const rt::HostRef& b, const std::string& text) { say(" N{}:{}", id(b), text); };
  c.gpu = [](const rt::HostRef& b) { return id(b) << 26; };
  c.env_pool_mb = []() -> std::optional<std::string> {
    if (r(3) == 0) return std::nullopt;
    const u32 mb = 1 + r(4095);
    return std::to_string(mb);
  };
  return c;
}

void pass_said(const rt::Pass& p) { say("{}/{}", id(p.root), id(p.pso)); }

void copies_said(const rt::Copies& c) {
  say(" ={}.{}.", id(c.pool), c.gpu);
  pass_said(c.triangles);
  say(".");
  pass_said(c.copy);
  say(".");
  pass_said(c.instances);
}

void ready_said(const rt::Ready* r) {
  if (r == nullptr) {
    say(" =-");
    return;
  }
  say(" ={}.", id(r->device));
  pass_said(r->decode);
  say(".");
  pass_said(r->positions);
  say(".{}.{}.{}.{}", id(r->empty), r->empty_gpu, id(r->counts), r->counts_gpu);
  copies_said(r->copies);
}

void barrier_said(const rt::Barrier& b) {
  if (b.resource != nullptr) say(" U{}.{}.{}", b.type, b.flags, static_cast<u64>(reinterpret_cast<usize>(b.resource)));
  else say(" U{}.{}.-", b.type, b.flags);
}

constexpr std::array<rt::RootShape, 4> kShapes = {rt::kDecodeRoot, rt::kInstancesRoot, rt::kTrianglesRoot,
                                                  rt::kCopyRoot};
constexpr std::array<u32, 3> kStates = {rt::kStateUnordered, rt::kStateStructures, 0};
constexpr std::array<const char*, 3> kWhats = {"a", "ray tracing scratch", "ray tracing structure"};

std::array<u64, 9> g_ops{};
std::array<u64, 2> g_made{};

void one_case() {
  const std::array<std::string_view, 5> sources = {rt::kDecode, rt::kPositions, rt::kInstances, rt::kTriangles,
                                                   rt::kCopy};
  const u32 op = r(9);
  ++g_ops[op];
  say("op{}", op);
  switch (op) {
    case 0:
    case 1: {
      const std::optional<rt::Ready> made = rt::make_ready();
      ++g_made[made ? 1 : 0];
      ready_said(made ? &*made : nullptr);
      break;
    }
    case 2: {
      const rt::HostRef dev = ref(new_id());
      const u32 mb = 1 + r(64);
      const std::optional<rt::Copies> c = rt::make_copies(dev, u64{mb} << 20);
      if (c) copies_said(*c);
      else say(" =-");
      break;
    }
    case 3: {
      const u32 k = r(4);
      u64 size = 0;
      if (k == 1) size = r(300);
      else if (k == 2) size = r(1 << 20);
      else if (k == 3) size = u64{r(1 << 20)} << 12;
      const u32 state = kStates[r(3)];
      const char* what = kWhats[r(3)];
      const rt::HostRef b = rt::buffer(size, state, what);
      if (b) say(" ={}", id(b));
      else say(" =-");
      break;
    }
    case 4: {
      const rt::HostRef dev = ref(new_id());
      const u32 s = r(5);
      const u32 k = r(4);
      const std::optional<rt::Pass> p = rt::pass(dev, "w", sources[s], kShapes[k]);
      if (p) {
        say(" =");
        pass_said(*p);
      } else {
        say(" =-");
      }
      break;
    }
    case 5: {
      const rt::HostRef dev = ref(new_id());
      const rt::HostRef b = rt::make_empty(dev);
      if (b) say(" ={}", id(b));
      else say(" =-");
      break;
    }
    case 6: {
      barrier_said(rt::uav_barrier());
      const rt::HostRef res = ref(new_id());
      barrier_said(rt::uav_barrier_for(res));
      break;
    }
    case 7: {
      u32 t = 0;
      if (r(4) == 0) t = r(4);
      else t = r(100'000);
      say(" d{}.{}", t, rt::decoded_indices(t));
      rt::Pass p;
      p.root = ref(new_id());
      p.pso = ref(new_id());
      const u64 list = new_id();
      rt::bind(p, reinterpret_cast<void*>(static_cast<usize>(list)));
      break;
    }
    default: {
      const rt::Ready* got = rt::ready();
      say(" r{}", got != nullptr ? 1 : 0);
      say(" d{}", rt::made() != nullptr ? 1 : 0);
      if (got != nullptr) say(" e{}", got->empty_gpu);
      break;
    }
  }
  say(" |t{}.m{}", rt::tier().load(), rt::c(rt::kCNoMemory).load());
  rt::with_pool([](const rt::Pool* p) {
    if (p == nullptr) say(" p-");
    else if (p->reserved) say(" p{}.{}", p->size, id(p->reserved));
    else say(" p{}.-", p->size);
    return 0;
  });
  if (!g_shared.empty()) {
    usize nonzero = 0;
    for (const u8 b : g_shared) nonzero += b != 0 ? 1 : 0;
    say(" z{}.{}", g_shared.size(), nonzero);
  }
}

}  // namespace

int gpu_rt_ready_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-rt-ready") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  const rt::ReadyCalls saved = rt::ready_calls();
  const rt::PoolCalls saved_pool = rt::pool_calls();
  rt::set_ready_calls(ready_stand_ins());
  rt::set_pool_calls(pool_stand_ins());
  u64 seed = 0x5274'3459;
  if (const char* v = std::getenv("RT_READY_SEED"); v != nullptr && *v != '\0') seed = std::strtoull(v, nullptr, 10);
  g_mix = Mix{seed};
  {
    u64 h = 0xcbf2'9ce4'8422'2325ull;
    for (const std::string_view s : {rt::kDecode, rt::kPositions, rt::kInstances, rt::kTriangles, rt::kCopy}) {
      fnv(h, reinterpret_cast<const u8*>(s.data()), s.size());
    }
    std::printf("%s\n", std::format("texts {} {} {} {} {} #{:x} counts {} {} {}", rt::kDecode.size(),
                                    rt::kPositions.size(), rt::kInstances.size(), rt::kTriangles.size(),
                                    rt::kCopy.size(), h, rt::kCountDwords, rt::kPositionCountsAt, rt::kCountsDwords)
                            .c_str());
  }
  for (u64 k = 0; k < n; ++k) {
    g_said.clear();
    g_shared.clear();
    one_case();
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
  std::fprintf(stderr, "; make_ready none %llu some %llu\n", static_cast<unsigned long long>(g_made[0]),
               static_cast<unsigned long long>(g_made[1]));
  g_said.clear();
  rt::set_pool(std::nullopt);
  rt::set_ready_calls(saved);
  rt::set_pool_calls(saved_pool);
  return 0;
}
