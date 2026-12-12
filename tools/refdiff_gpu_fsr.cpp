// refdiff gpu-fsr <n>: fsr.rs (gpu/fsr.h) against the Rust's (refdiff-rs gpu_fsr.rs: fsr.rs lines 30-509 verbatim, the
// same driver). The runtime's entry points are stand-ins that say what they are handed (" Cc" the creation's chain,
// with the message callback called on one of the texts; " Cx" destroy; " Cq" a query's copy; " Cd" a dispatch's
// description) and answer as drawn; so are the loader's (" pf" prepare, " vs" versions, " bk" backend, " pv"
// provider, " rs" resource), the host's video memory line (" vm"), the title list's host list and state (" ws",
// " af", " ho" hold, " rl" the held let go in order), cardzones (" own"), host_side (" hs"), the transitions (" tt"),
// dlss's host copies (" ir"/" or"), sharpen (" sh"), dlssfg (" fg") and env (" ev"). A world (" w", one case in 24)
// forgets the variables read and the runtimes prepared and running. Then 1-8 steps, each with the stand-ins'
// answers drawn first: prepare " pp", ready/version " rv", create " cr" into one of 4 slots, drop " dr", query " qu",
// dispatch " di", release " rl", legacy_state " ls", the parsers " pa", message " ms"; then the counters.
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/fsr.h"

namespace {

using namespace larp;
namespace fs = larp::gpu::fsr;
namespace fx = larp::gpu::ffx;
using larp::gpu::object::This;
using larp::gpu::list::HostList;
using larp::gpu::list::RecordState;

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

struct St {
  std::array<bool, 2> api{};
  bool backend = false;
  u32 create_r = 0;
  bool null_ctx = false;
  u32 msg = 0, msg_kind = 0, provider = 0, destroy_r = 0, query_r = 0, dispatch_r = 0;
  bool ws = false;
  u32 hs_mask = 0, res_mask = 0, sharp = 0;
  bool host = false;
  std::array<u32, 2> prep{}, vers{};
  u32 ae = 0, pe = 0;
};

Mix g_mix;
std::string g_said;
St g_st;
u64 g_next_ctx = 0;
std::vector<std::shared_ptr<void>> g_held;

constexpr std::array<const char*, 8> kAe{"0", " off ", "FALSE", "no", "1", "on", " true ", "No"};
constexpr std::array<const char*, 19> kPe{"0.25", " 1.0 ", "0",   "-0.25", "NaN",   "inf",  "invalid",
                                          "2",    "1e3",   "+0.5", "1e-3", ".5",    "5.",   "3.4e38",
                                          "1e39", "1e-40", "+-1",  "",     "0.1"};
constexpr std::array<f32, 6> kFloats{0.0f, 0.5f, -0.25f, 1.0f, 3.5f, 0.001f};
constexpr std::array<u32, 13> kStates{0, 1, 2, 4, 8, 12, 0x10, 0x20, 0x40, 0x100, 0x200, 0x3FF, 6};
constexpr std::array<u64, 5> kQueries{fx::kQueryUpscaleJitterPhaseCount, fx::kQueryUpscaleJitterOffset,
                                      fx::kQueryUpscaleGpuMemory, fx::kDispatchUpscale, 0x99};
constexpr std::array<f32, 4> kSharp{0.0f, 0.25f, 1.0f, -0.5f};

void said(const std::string& s) { g_said += s; }
usize addr(const void* p) { return reinterpret_cast<usize>(p); }
u32 bits(f32 v) { return std::bit_cast<u32>(v); }

std::u16string text(u32 i) {
  switch (i) {
    case 0: return u"";
    case 1: return u"bad input  ";
    case 2: return u"warné\t  ";
    case 3: return std::u16string{char16_t(0xD800), u'x', u' '};
    case 4: return u"fine　";
    case 5: return std::u16string{u'a', char16_t(0xD83D), char16_t(0xDE00), char16_t(0xDC00)};
    default: return u"line\nnext\n";
  }
}

// ---- the runtime's stand-in entry points ----
u32 __cdecl rt_create(fx::Context* context, fx::Header* header, const void*) {
  const St s = g_st;
  said(" Cc");
  const fx::Header* node = header;
  int k = 0;
  while (node != nullptr && k < 12) {
    const fx::Header h = *node;
    said(std::format(" {:x}", h.kind));
    if (h.kind == fx::kCreateBackendDx12) {
      said(std::format("d{:x}", addr(reinterpret_cast<const fx::BackendDx12*>(node)->device)));
    } else if (h.kind == fx::kCreateUpscaleVersion) {
      said(std::format("v{:x}", reinterpret_cast<const fs::UpscaleVersion*>(node)->version));
    } else if (h.kind == fx::kCreateUpscale) {
      const auto* c = reinterpret_cast<const fs::CreateUpscale*>(node);
      said(std::format("f{:x},{}x{},{}x{},{}", c->flags, c->max_render[0], c->max_render[1], c->max_upscale[0],
                       c->max_upscale[1], c->message != nullptr ? 1 : 0));
      if (c->message != nullptr && s.msg < 8) {
        if (s.msg == 7) {
          c->message(s.msg_kind, nullptr);
        } else {
          const std::u16string t = text(s.msg);
          c->message(s.msg_kind, t.c_str());
        }
      }
    }
    node = h.next;
    ++k;
  }
  ++g_next_ctx;
  *context = s.null_ctx ? nullptr : reinterpret_cast<fx::Context>(0xC000 + g_next_ctx);
  return s.create_r;
}
u32 __cdecl rt_destroy(fx::Context* context, const void*) {
  said(std::format(" Cx{:x}", addr(*context)));
  return g_st.destroy_r;
}
u32 __cdecl rt_configure(fx::Context*, const fx::Header*) { return 0; }
u32 __cdecl rt_query(fx::Context* context, fx::Header* header) {
  const u64* w = reinterpret_cast<const u64*>(header);
  said(std::format(" Cq{:x}:{:x},{:x},{:x},{:x},{:x}", addr(*context), w[0], w[1], w[2], w[3], w[4]));
  return g_st.query_r;
}
u32 __cdecl rt_dispatch(fx::Context* context, const fx::Header* header) {
  const auto& d = *reinterpret_cast<const fs::DispatchUpscale*>(header);
  said(std::format(" Cd{:x}:{:x},{},{:x}", addr(*context), d.header.kind, d.header.next == nullptr ? 1 : 0,
                   addr(d.command_list)));
  for (const fx::Resource& r : d.resources) {
    const fx::ResourceDescription& e = r.description;
    said(std::format(" [{:x} {} {} {} {} {} {} {} {} {:x}]", addr(r.resource), e.kind, e.format, e.width, e.height,
                     e.depth, e.mip_count, e.flags, e.usage, r.state));
  }
  said(std::format(" {:x},{:x},{:x},{:x},{}x{},{}x{},{},{:x},{:x},{:x},{},{:x},{:x},{:x},{:x},{:x}", bits(d.jitter[0]),
                   bits(d.jitter[1]), bits(d.vectors_scale[0]), bits(d.vectors_scale[1]), d.render[0], d.render[1],
                   d.upscale[0], d.upscale[1], d.sharpen, bits(d.sharpness), bits(d.frame_ms), bits(d.pre_exposure),
                   d.reset, bits(d.planes[0]), bits(d.planes[1]), bits(d.fov), bits(d.meters), d.flags));
  return g_st.dispatch_r;
}
const fx::Api kApi{rt_create, rt_destroy, rt_configure, rt_query, rt_dispatch};

ID3D12Resource* host_copy(const char* tag, This self) {
  said(std::format(" {}{:x}", tag, addr(self)));
  if (self == nullptr) return nullptr;
  const usize i = (addr(self) >> 4) & 7;
  if (((g_st.res_mask >> i) & 1) == 0) return nullptr;
  return reinterpret_cast<ID3D12Resource*>(addr(self) + 0x5'0000);
}

fs::FsrCalls stand_in_calls() {
  fs::FsrCalls c;
  c.env = [](const char* name) -> std::optional<std::string> {
    said(std::format(" ev{}", std::string_view(name).substr(9)));
    const std::string_view n(name);
    if (n == "LARP_FSR_AUTO_EXPOSURE") {
      if (g_st.ae < kAe.size()) return std::string(kAe[g_st.ae]);
      return std::nullopt;
    }
    if (n == "LARP_FSR_PRE_EXPOSURE") {
      if (g_st.pe < kPe.size()) return std::string(kPe[g_st.pe]);
      return std::nullopt;
    }
    return std::nullopt;
  };
  c.prepare = [](fx::Library l) -> std::expected<std::string, std::string> {
    const u32 li = static_cast<u32>(l);
    said(std::format(" pf{}", li));
    if (g_st.prep[li] == 0) return std::unexpected(std::format("no runtime {}", li));
    return std::format("loaded {} from fsr{}", fx::name(l), li);
  };
  c.versions = [](fx::Library l, u64 kind) {
    const u32 li = static_cast<u32>(l);
    said(std::format(" vs{}{:x}", li, kind));
    std::vector<std::pair<u64, std::string>> v;
    if (g_st.vers[li] == 1) {
      v.emplace_back(1, "3.1.4");
    } else if (g_st.vers[li] != 0) {
      v.emplace_back(7, "4.0.0");
      v.emplace_back(1, "3.1.4");
    }
    return v;
  };
  c.api = [](fx::Library l) -> const fx::Api* { return g_st.api[static_cast<usize>(l)] ? &kApi : nullptr; };
  c.backend = []() -> std::optional<fx::BackendDx12> {
    said(" bk");
    if (!g_st.backend) return std::nullopt;
    fx::BackendDx12 b;
    b.header.kind = fx::kCreateBackendDx12;
    b.device = reinterpret_cast<void*>(0xD3D);
    return b;
  };
  c.provider = [](fx::Library l, fx::Context* context) -> std::optional<std::string> {
    said(std::format(" pv{}{:x}", static_cast<u32>(l), addr(*context)));
    switch (g_st.provider) {
      case 0: return std::nullopt;
      case 1: return std::string("FSR 3.1.4");
      default: return std::string("FSR 4.0.0 ML");
    }
  };
  c.resource = [](ID3D12Resource* h, u32 state) {
    said(std::format(" rs{:x},{:x}", addr(h), state));
    const u32 r = static_cast<u32>(addr(h));
    fx::Resource out;
    out.resource = h;
    out.description = {r & 3, (r >> 4) & 0xFF, r & 0xFFF, r >> 8, 1, 1, r & 7, state};
    out.state = state;
    return out;
  };
  c.log_video_memory = [](const char* when) {
    if (g_st.host) said(std::format(" vm[{}]", when));
  };
  c.with_state = [](This title_list, const fs::StateBody& body) {
    const bool on = g_st.ws;
    said(std::format(" ws{:x}={}", addr(title_list), on ? 1 : 0));
    if (on) body(reinterpret_cast<const HostList*>(0x5100), reinterpret_cast<RecordState*>(0x5200));
  };
  c.cardzones_own = [](const HostList*, const char* name) { said(std::format(" own[{}]", name)); };
  c.host_side = [](This self) {
    const usize i = (addr(self) >> 4) & 7;
    const bool on = ((g_st.hs_mask >> i) & 1) != 0;
    said(std::format(" hs{:x}={}", addr(self), on ? 1 : 0));
    return on;
  };
  c.title_transition = [](const HostList*, usize resource, u32 sub, u32 from, u32 to) {
    said(std::format(" tt{:x},{:x},{:x},{:x}", resource, sub, from, to));
  };
  c.input_resource = [](const HostList*, This self) { return host_copy("ir", self); };
  c.output_resource = [](const HostList*, This self) { return host_copy("or", self); };
  c.command_list = [](const HostList*) { return reinterpret_cast<void*>(0xC0FFEE); };
  c.sharpen_strength = [] {
    said(" sh");
    return kSharp[g_st.sharp];
  };
  c.after_foreign = [](RecordState*, const HostList*) { said(" af"); };
  c.hold = [](const HostList*, std::shared_ptr<void> thing) {
    said(" ho");
    g_held.push_back(std::move(thing));
  };
  c.dlssfg_dispatched = [](const HostList*, This title_list, const fs::Dispatched& d) {
    said(std::format(" fg{:x},{:x},{:x},{}x{},{}x{},{:x},{:x},{:x},{:x},{},{:x},{:x},{:x},{}{}{}", addr(title_list),
                     addr(d.depth), addr(d.vectors), d.render[0], d.render[1], d.upscale[0], d.upscale[1],
                     bits(d.vectors_scale[0]), bits(d.vectors_scale[1]), bits(d.jitter[0]), bits(d.jitter[1]),
                     d.reset ? 1 : 0, bits(d.planes[0]), bits(d.planes[1]), bits(d.fov), d.depth_inverted ? 1 : 0,
                     d.vectors_jittered ? 1 : 0, d.vectors_at_output ? 1 : 0));
  };
  c.log = [](int level, const std::string& t) {
    g_said += std::format(" {}[{}]", level >= 3 ? 'E' : level == 2 ? 'W' : level == 1 ? 'I' : 'D', t);
  };
  return c;
}

fx::Library lib() { return g_mix.below(2) == 0 ? fx::Library::Amd : fx::Library::Ditto; }
f32 float_of() { return kFloats[g_mix.below(6)]; }

void stand(St& s) {
  const bool a0 = g_mix.below(10) != 0;
  const bool a1 = g_mix.below(10) != 0;
  s.api = {a0, a1};
  s.backend = g_mix.below(8) != 0;
  const u32 k = g_mix.below(8);
  constexpr std::array<u32, 8> kCreate{0, 0, 0, 0, 0, 1, 6, 0};
  s.create_r = kCreate[k];
  s.null_ctx = k == 7;
  s.msg = g_mix.below(10);
  s.msg_kind = g_mix.below(3);
  s.provider = g_mix.below(3);
  s.destroy_r = g_mix.below(4) == 0 ? 1 : 0;
  constexpr std::array<u32, 4> kQuery{0, 0, 1, 2};
  s.query_r = kQuery[g_mix.below(4)];
  constexpr std::array<u32, 5> kDispatch{0, 0, 0, 1, 6};
  s.dispatch_r = kDispatch[g_mix.below(5)];
  s.ws = g_mix.below(6) != 0;
  s.hs_mask = g_mix.below(128);
  if (g_mix.below(8) == 0) {
    s.res_mask = g_mix.below(128);
  } else {
    s.res_mask = 127;
  }
  s.sharp = g_mix.below(4);
  s.host = g_mix.below(3) != 0;
}

void world() {
  fs::detail::reset_for_tests();
  St s = g_st;
  const u32 p0 = g_mix.below(4);
  const u32 p1 = g_mix.below(4);
  s.prep = {p0, p1};
  const u32 v0 = g_mix.below(3);
  const u32 v1 = g_mix.below(3);
  s.vers = {v0, v1};
  s.ae = g_mix.below(9);
  s.pe = g_mix.below(20);
  g_st = s;
  said(std::format(" w{}{}{}{},{},{}", p0, p1, v0, v1, s.ae, s.pe));
}

void release() {
  std::vector<std::shared_ptr<void>> held = std::move(g_held);
  g_held.clear();
  said(std::format(" rl{}", held.size()));
  for (auto& h : held) h.reset();
}

void do_create(std::array<fs::Context, 4>& slots) {
  const fx::Library l = lib();
  const usize s = g_mix.below(4);
  const u32 flags = g_mix.below(128);
  const u32 r0 = g_mix.below(4096);
  const u32 r1 = g_mix.below(4096);
  const u32 u0 = g_mix.below(4096);
  const u32 u1 = g_mix.below(4096);
  const usize n = g_mix.below(11);
  std::array<fs::UpscaleVersion, 10> nodes{};
  for (usize i = 0; i < n; ++i) {
    const u32 k = g_mix.below(4);
    const u32 v = g_mix.below(0x7FFF'FFFF);
    nodes[i].header.kind = k == 1 ? fx::kCreateBackendDx12 : k == 2 ? 0x77 : fx::kCreateUpscaleVersion;
    nodes[i].version = v;
  }
  for (usize i = 0; i < n; ++i) nodes[i].header.next = i + 1 < n ? &nodes[i + 1].header : nullptr;
  fs::CreateUpscale title;
  title.header.kind = fx::kCreateUpscale;
  title.header.next = n > 0 ? &nodes[0].header : nullptr;
  title.flags = flags;
  title.max_render[0] = r0;
  title.max_render[1] = r1;
  title.max_upscale[0] = u0;
  title.max_upscale[1] = u1;
  said(std::format(" cr{}{}", static_cast<u32>(l), s));
  auto [c, r] = fs::create(l, reinterpret_cast<const u8*>(&title));
  said(std::format("={}{}", r, c.runtime ? 1 : 0));
  slots[s] = std::move(c);
}

void do_query(std::array<fs::Context, 4>& slots) {
  const usize s = g_mix.below(4);
  const usize q = g_mix.below(5);
  std::array<u64, 5> desc{};
  desc[0] = kQueries[q];
  desc[1] = 0xABCD;
  for (usize i = 2; i < 5; ++i) desc[i] = g_mix.below(1000);
  said(std::format(" qu{}{}", s, q));
  const std::optional<u32> r = fs::query(slots[s], reinterpret_cast<u8*>(desc.data()));
  if (r) {
    said(std::format("={}", *r));
  } else {
    said("=-");
  }
}

void do_dispatch(std::array<fs::Context, 4>& slots) {
  const usize s = g_mix.below(4);
  fs::DispatchUpscale d;
  for (usize i = 0; i < 7; ++i) {
    const u32 r = g_mix.below(6);
    const u32 st = kStates[g_mix.below(13)];
    d.resources[i].resource = r == 0 ? nullptr : reinterpret_cast<void*>(0x1000 + i * 16 + usize{r} * 0x100);
    d.resources[i].state = st;
    d.resources[i].description.kind = static_cast<u32>(0x11 * i);
  }
  d.jitter[0] = float_of();
  d.jitter[1] = float_of();
  d.vectors_scale[0] = float_of();
  d.vectors_scale[1] = float_of();
  d.render[0] = g_mix.below(4096);
  d.render[1] = g_mix.below(4096);
  d.upscale[0] = g_mix.below(4096);
  d.upscale[1] = g_mix.below(4096);
  d.sharpen = static_cast<u8>(g_mix.below(2));
  d.sharpness = float_of();
  d.frame_ms = float_of();
  d.pre_exposure = float_of();
  d.reset = static_cast<u8>(g_mix.below(3));
  d.planes[0] = float_of();
  d.planes[1] = float_of();
  d.fov = float_of();
  d.meters = float_of();
  d.flags = g_mix.below(256);
  const u32 ctx_flags = g_mix.below(16);
  const usize t = g_mix.below(4);
  const This title_list = t == 0 ? nullptr : reinterpret_cast<This>(0x7000 + t * 0x10);
  d.header.kind = fx::kDispatchUpscale;
  d.header.next = reinterpret_cast<fx::Header*>(0xEE);
  d.command_list = reinterpret_cast<void*>(0xBB);
  said(std::format(" di{}{:x}", s, ctx_flags));
  const u32 r = fs::dispatch(slots[s], ctx_flags, reinterpret_cast<const u8*>(&d), title_list);
  said(std::format("={}", r));
}

void one_case(std::array<fs::Context, 4>& slots) {
  if (g_mix.below(24) == 0) {
    world();
    said(" Z");
  }
  const u32 steps = 1 + g_mix.below(8);
  for (u32 step = 0; step < steps; ++step) {
    St s = g_st;
    stand(s);
    g_st = s;
    switch (g_mix.below(16)) {
      case 0: {
        const fx::Library l = lib();
        said(std::format(" pp{}", static_cast<u32>(l)));
        const auto p = fs::prepare(l);
        if (p) {
          said(std::format("=o:{}", *p));
        } else {
          said(std::format("=e:{}", p.error()));
        }
        break;
      }
      case 1: {
        const fx::Library l = lib();
        const bool r = fs::ready(l);
        said(std::format(" rv{}{}", static_cast<u32>(l), r ? 1 : 0));
        const std::optional<std::string> v = fs::version(l);
        said(std::format("={}", v ? *v : std::string("-")));
        break;
      }
      case 2:
      case 3:
      case 4: do_create(slots); break;
      case 5: {
        const usize i = g_mix.below(4);
        said(std::format(" dr{}", i));
        slots[i] = fs::Context{};
        break;
      }
      case 6:
      case 7: do_query(slots); break;
      case 8:
      case 9:
      case 10:
      case 11: do_dispatch(slots); break;
      case 12: release(); break;
      case 13: {
        const u32 x = g_mix.below(1024);
        said(std::format(" ls{:x}={:x}", x, fs::detail::legacy_state(x)));
        break;
      }
      case 14: {
        const usize a = g_mix.below(9);
        const usize p = g_mix.below(20);
        const std::optional<std::string_view> av =
            a < kAe.size() ? std::optional<std::string_view>(kAe[a]) : std::nullopt;
        const std::optional<std::string_view> pv =
            p < kPe.size() ? std::optional<std::string_view>(kPe[p]) : std::nullopt;
        const bool w = fs::parse_without_auto_exposure(av);
        const std::optional<f32> e = fs::parse_pre_exposure(pv);
        said(std::format(" pa{}{}", w ? 1 : 0, e ? std::format("{:x}", bits(*e)) : std::string("-")));
        break;
      }
      default: {
        const u32 k = g_mix.below(3);
        const u32 t = g_mix.below(8);
        said(std::format(" ms{}{}", k, t));
        if (t == 7) {
          fs::detail::message(k, nullptr);
        } else {
          const std::u16string tx = text(t);
          fs::detail::message(k, tx.c_str());
        }
        break;
      }
    }
  }
  const fs::detail::Counts c = fs::detail::counts();
  said(std::format(" |{},{},{},{},{},{}", c.created, c.destroyed, c.refused, c.evaluated, c.failed, c.skipped));
}

}  // namespace

int gpu_fsr_run(int argc, char** argv) {
  if (argc < 3 || std::string(argv[1]) != "gpu-fsr") return -1;
  const u64 n = std::strtoull(argv[2], nullptr, 10);
  const fs::FsrCalls before = fs::fsr_calls();
  fs::set_fsr_calls(stand_in_calls());
  g_mix.s = 0xf5a0'0001;
  std::array<fs::Context, 4> slots{};
  g_said.clear();
  world();
  for (u64 k = 0; k < n; ++k) {
    if (k > 0) g_said.clear();
    one_case(slots);
    std::printf("%llu:%s\n", static_cast<unsigned long long>(k), g_said.c_str());
  }
  // The contexts and holds go with the stand-ins still in place (what they say is not printed).
  for (auto& s : slots) s = fs::Context{};
  release();
  fs::detail::reset_for_tests();
  fs::set_fsr_calls(before);
  return 0;
}
