// refdiff gpu-dlss-ngx <n>: dlss.rs part 2 (gpu/dlss_ngx.h: NGX's core loaded and made ready, its parameter maps'
// layout probed, the title's FidelityFX contexts made, destroyed, queried and dispatched for DLSS or FSR) against the
// Rust's (refdiff-rs gpu_dlss_ngx.rs: dlss.rs verbatim but its uses, tests and diagnostics report; the same driver).
// NGX's core is stood in on both sides by functions that say what they get. A parameter map's table has a true layout
// (0 and 1 as kLayouts; 2: layout 0 without its f32 Get, so that neither reads back), the core's for most maps and
// another for one map in nine: every slot has the kind its layout gives it, or none (" x"). The probe and a map of
// another layout call slots with another kind of argument: a slot that reads its value from another register than
// the caller wrote (an f32 in xmm2 where it reads r8, or the other way; the caller's kind is known by the name) keeps
// nothing and says "?". The world (" Z", one case in 24: NGX forgotten, the variables, registry, core, its answers)
// is drawn, then prepare (" P+"/" P-"); then 1-4 steps, each with the stand-ins' answers drawn first: the upscaler
// asked and taken " au", create " cc", destroy " dc", query " q", dispatch " dp", the host lists' holds let go " rh",
// calls with null pointers " nu", prepare again or model_folder " mf"; then the counts. Lines said " E[..]" / " W[..]"
// / " I[..]" / " D[..]".
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/dlss.h"
#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/fsr.h"

namespace {

using namespace larp;
namespace dl = larp::gpu::dlss;
namespace fs = larp::gpu::fsr;
namespace fx = larp::gpu::ffx;
using larp::gpu::list::HostList;
using larp::gpu::list::RecordState;
using larp::gpu::object::This;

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

struct World {
  std::optional<std::string> path, log, preset, jitter;
  std::array<std::optional<std::string>, 3> reg;
  u32 lib_ok = 0, missing = 0, init_r = 0, log_msg = 0, core_t = 0, cap_k = 0;
  std::optional<i32> avail, old, init_res;
  std::optional<std::string> beside;
  std::string temp;
  std::array<bool, 2> fsr{};
  std::array<u32, 2> ver{};
};
struct St {
  bool host = false;
  u32 alloc = 0, create_k = 0, eval_r = 0, release_r = 0;
  bool ws = false;
  u32 hs_mask = 0, alias_mask = 0, ta_mask = 0, fsr_k = 0, fsr_q = 0, fsr_d = 0;
};

Mix g_mix;
std::string g_said;
World g_w;
St g_st;
std::array<u64, 4> g_next{};
u32 g_tried = 0;
std::vector<std::shared_ptr<void>> g_held;

void said(const std::string& s) { g_said += s; }
u64 next(usize i) { return ++g_next[i]; }

usize role(This self) { return (((reinterpret_cast<usize>(self) >> 8) & 0xF) - 1) % 5; }

// ---- the parameter maps ----
struct SbMap {
  const usize* vtable;
  u64 id;
  u32 t;
  std::vector<std::pair<std::string, u64>> vals;
};

constexpr std::array<std::string_view, 9> kFNames{"larp.probe.f32", "Jitter.Offset.X", "Jitter.Offset.Y",
                                                  "MV.Scale.X",     "MV.Scale.Y",      "Sharpness",
                                                  "DLSS.Pre.Exposure", "DLSS.Exposure.Scale", "FrameTimeDeltaInMsec"};
constexpr std::array<std::string_view, 5> kPNames{"Color", "Output", "Depth", "MotionVectors", "ExposureTexture"};

char name_kind(std::string_view name) {
  for (const auto n : kFNames)
    if (n == name) return 'F';
  for (const auto n : kPNames)
    if (n == name) return 'P';
  return 'I';
}

char kind(u32 t, usize i) {
  const dl::Layout& l = dl::kLayouts[t == 1 ? 1 : 0];
  if (t == 2 && i == l.get_f32) return 'X';
  const std::array<std::pair<usize, char>, 8> at{{{l.set_u32, 'u'},
                                                  {l.set_i32, 'i'},
                                                  {l.set_f32, 'f'},
                                                  {l.set_d3d12, 'r'},
                                                  {l.set_pointer, 'p'},
                                                  {l.get_u32, 'U'},
                                                  {l.get_i32, 'I'},
                                                  {l.get_f32, 'F'}}};
  for (const auto& [a, k] : at)
    if (a == i) return k;
  return 'X';
}

SbMap& map_of(const dl::Params* p) { return *reinterpret_cast<SbMap*>(const_cast<dl::Params*>(p)); }

void keep(dl::Params* p, usize i, const char* name, std::optional<u64> value) {
  SbMap& map = map_of(p);
  const std::string n(name);
  const char k = kind(map.t, i);
  if (value) {
    said(std::format(" s{}{}:{}={:x}", i, k, n, *value));
    bool found = false;
    for (auto& e : map.vals) {
      if (e.first == n) {
        e.second = *value;
        found = true;
        break;
      }
    }
    if (!found) map.vals.emplace_back(n, *value);
  } else {
    said(std::format(" s{}{}:{}=?", i, k, n));
  }
}

template <usize I>
u32 set_int(dl::Params* p, const char* name, u32 v) {
  const bool ok = name_kind(name) != 'F';
  keep(p, I, name, ok ? std::optional<u64>(v) : std::nullopt);
  return 1;
}
template <usize I>
u32 set_f32(dl::Params* p, const char* name, f32 v) {
  const bool ok = name_kind(name) == 'F';
  keep(p, I, name, ok ? std::optional<u64>(std::bit_cast<u32>(v)) : std::nullopt);
  return 1;
}
template <usize I>
u32 set_ptr(dl::Params* p, const char* name, usize v) {
  std::optional<u64> value;
  const char k = name_kind(name);
  if (k == 'P') value = static_cast<u64>(v);
  else if (k == 'I') value = static_cast<u64>(v) & 0xFFFF'FFFFull;
  keep(p, I, name, value);
  return 1;
}
template <usize I>
u32 get_any(dl::Params* p, const char* name, u32* out) {
  const SbMap& map = map_of(p);
  const std::string n(name);
  const char k = kind(map.t, I);
  for (const auto& e : map.vals) {
    if (e.first == n) {
      said(std::format(" g{}{}:{}={:x}", I, k, n, e.second));
      *out = static_cast<u32>(e.second);
      return 1;
    }
  }
  said(std::format(" g{}{}:{}-", I, k, n));
  return 0xBAD0'0000u;
}
template <usize I>
u32 other(dl::Params*, const char* name, usize) {
  said(std::format(" x{}:{}", I, name));
  return 0xBAD0'0000u;
}

template <usize... I>
std::array<std::array<usize, 17>, 3> make_tables(std::index_sequence<I...>) {
  const std::array<usize, 17> si{reinterpret_cast<usize>(&set_int<I>)...};
  const std::array<usize, 17> sf{reinterpret_cast<usize>(&set_f32<I>)...};
  const std::array<usize, 17> sp{reinterpret_cast<usize>(&set_ptr<I>)...};
  const std::array<usize, 17> g{reinterpret_cast<usize>(&get_any<I>)...};
  const std::array<usize, 17> x{reinterpret_cast<usize>(&other<I>)...};
  std::array<std::array<usize, 17>, 3> out{};
  for (u32 t = 0; t < 3; ++t) {
    for (usize i = 0; i < 17; ++i) {
      switch (kind(t, i)) {
        case 'u':
        case 'i': out[t][i] = si[i]; break;
        case 'f': out[t][i] = sf[i]; break;
        case 'r':
        case 'p': out[t][i] = sp[i]; break;
        case 'U':
        case 'I':
        case 'F': out[t][i] = g[i]; break;
        default: out[t][i] = x[i]; break;
      }
    }
  }
  return out;
}
const std::array<std::array<usize, 17>, 3>& tables() {
  static const auto t = make_tables(std::make_index_sequence<17>{});
  return t;
}

u32 layout_of(u64 id) {
  const u32 core = g_w.core_t;
  if ((id * 7 + 3) % 9 == 0) return (core + 1 + static_cast<u32>(id % 2)) % 3;
  return core;
}

dl::Params* new_map(std::vector<std::pair<std::string, u64>> vals) {
  const u64 id = next(0);
  const u32 t = layout_of(id);
  said(std::format(" m{}t{}", id, t));
  auto* m = new SbMap{tables()[t].data(), id, t, std::move(vals)};  // leaks, as the Rust's
  return reinterpret_cast<dl::Params*>(m);
}

// ---- NGX's core ----
const std::array<std::string_view, 5> kMessages{std::string_view("hello  \n"), std::string_view("bad \xff\xfe utf8\r\n"),
                                                std::string_view("\xe2\x82 cut \xe2\x82"), std::string_view(""),
                                                std::string_view("plain")};

std::string utf8_of(const char16_t* p) {
  std::string out;
  for (; *p; ++p) {
    const u32 c = *p;
    if (c < 0x80) {
      out += static_cast<char>(c);
    } else if (c < 0x800) {
      out += static_cast<char>(0xC0 | (c >> 6));
      out += static_cast<char>(0x80 | (c & 0x3F));
    } else {
      out += static_cast<char>(0xE0 | (c >> 12));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (c & 0x3F));
    }
  }
  return out;
}

u32 sb_init(const char* project, i32 engine, const char* engine_version, const char16_t* data_path, void* device,
            u32 version, const dl::CommonInfo* info) {
  std::string paths;
  for (u32 k = 0; k < info->path_count; ++k) paths += "|" + utf8_of(info->paths[k]);
  said(std::format(" in[{}|{}|{}|{}|{:x}|{:x}|{}{}|{}|{}|{}|{}]", project, engine, engine_version, utf8_of(data_path),
                   reinterpret_cast<usize>(device), version, info->path_count, paths, info->paths == nullptr ? 1 : 0,
                   info->log ? 1 : 0, info->log_level, info->other_sinks_off ? 1 : 0));
  if (info->log) {
    const usize m = g_w.log_msg;
    if (m < kMessages.size()) {
      const std::string b(kMessages[m]);
      info->log(b.c_str(), 2, 1);
    } else {
      info->log(nullptr, 2, 1);
    }
  }
  return g_w.init_r;
}
u32 sb_capability(dl::Params** out) {
  said(std::format(" cp{}", g_w.cap_k));
  if (g_w.cap_k == 1) return 0xBAD0'0000u;
  if (g_w.cap_k == 2) {
    *out = nullptr;
    return 1;
  }
  std::vector<std::pair<std::string, u64>> vals;
  const std::array<std::pair<const char*, std::optional<i32>>, 3> named{{{"SuperSampling.Available", g_w.avail},
                                                                         {"SuperSampling.NeedsUpdatedDriver", g_w.old},
                                                                         {"SuperSampling.FeatureInitResult", g_w.init_res}}};
  for (const auto& [n, v] : named)
    if (v) vals.emplace_back(n, static_cast<u64>(static_cast<u32>(*v)));
  *out = new_map(std::move(vals));
  return 1;
}
u32 sb_allocate(dl::Params** out) {
  const u32 a = g_st.alloc;
  said(std::format(" al{}", a));
  if (a == 1) return 0xBAD0'0000u;
  if (a == 2) {
    *out = nullptr;
    return 1;
  }
  *out = new_map({});
  return 1;
}
u32 sb_destroy(dl::Params* p) {
  said(std::format(" xd{}", map_of(p).id));
  return 1;
}
u32 sb_create(void* list, i32 feature, dl::Params* p, void** handle) {
  const u32 k = g_st.create_k;
  said(std::format(" cf{:x},{},{}={}", reinterpret_cast<usize>(list), feature, map_of(p).id, k));
  if (k == 1) return 0xBAD0'0000u;
  if (k == 2) {
    *handle = nullptr;
    return 1;
  }
  *handle = reinterpret_cast<void*>(static_cast<usize>(0xF000 + next(1)));
  return 1;
}
u32 sb_evaluate(void* list, const void* handle, const dl::Params* p, const void* progress) {
  const u32 r = g_st.eval_r;
  said(std::format(" ev{:x},{:x},{},{}={:x}", reinterpret_cast<usize>(list), reinterpret_cast<usize>(handle),
                   map_of(p).id, progress == nullptr ? 1 : 0, r));
  return r;
}
u32 sb_release(void* handle) {
  const u32 r = g_st.release_r;
  said(std::format(" rl{:x}={:x}", reinterpret_cast<usize>(handle), r));
  return r;
}

const std::array<std::pair<std::string_view, usize>, 7>& exports() {
  static const std::array<std::pair<std::string_view, usize>, 7> e{{
      {"NVSDK_NGX_D3D12_Init_ProjectID", reinterpret_cast<usize>(&sb_init)},
      {"NVSDK_NGX_D3D12_GetCapabilityParameters", reinterpret_cast<usize>(&sb_capability)},
      {"NVSDK_NGX_D3D12_AllocateParameters", reinterpret_cast<usize>(&sb_allocate)},
      {"NVSDK_NGX_D3D12_DestroyParameters", reinterpret_cast<usize>(&sb_destroy)},
      {"NVSDK_NGX_D3D12_CreateFeature", reinterpret_cast<usize>(&sb_create)},
      {"NVSDK_NGX_D3D12_EvaluateFeature", reinterpret_cast<usize>(&sb_evaluate)},
      {"NVSDK_NGX_D3D12_ReleaseFeature", reinterpret_cast<usize>(&sb_release)},
  }};
  return e;
}

// ---- the stand-ins' calls ----
std::optional<std::string> sv(const char* v) { return v ? std::optional<std::string>(v) : std::nullopt; }

void install_calls() {
  dl::DlssCalls c;
  c.ngx_ready = [] { return dl::ngx() != nullptr; };
  c.fsr_ready = [](dl::Library l) { return g_w.fsr[static_cast<usize>(l)]; };
  c.fsr_version = [](dl::Library l) -> std::optional<std::string> {
    switch (g_w.ver[static_cast<usize>(l)]) {
      case 1: return std::string("3.1.4");
      case 2: return std::string("2.0.0");
      default: return std::nullopt;
    }
  };
  c.env = [](const char* name) -> std::optional<std::string> {
    const std::string_view n(name);
    if (n == "LARP_DLSS_PATH") return g_w.path;
    if (n == "LARP_DLSS_LOG") return g_w.log;
    if (n == "LARP_DLSS_PRESET") return g_w.preset;
    if (n == "LARP_DLSS_JITTER") return g_w.jitter;
    return std::nullopt;
  };
  c.i18n_text = [](std::string_view key) { return std::format("<{}>", key); };
  c.i18n_format = [](std::string_view key, std::span<const std::string> args) {
    std::string s = std::format("<{}", key);
    for (const auto& a : args) s += std::format("|{}", a);
    return s + ">";
  };
  c.log = [](int level, const std::string& text) {
    g_said += std::format(" {}[{}]", level >= 3 ? 'E' : level == 2 ? 'W' : level == 1 ? 'I' : 'D', text);
  };
  dl::set_dlss_calls(c);

  dl::NgxCalls n;
  n.host_device = []() -> void* { return g_st.host ? reinterpret_cast<void*>(0xD3D0) : nullptr; };
  n.registry_text = [](const char* key, const char* value) -> std::optional<std::string> {
    const std::string_view k(key);
    const usize i = k == "SYSTEM\\CurrentControlSet\\Services\\nvlddmkm\\Parameters\\NGXCore" ? 0
                    : k == "SYSTEM\\CurrentControlSet\\Services\\nvlddmkm\\NGXCore"          ? 1
                                                                                             : 2;
    said(std::format(" rg{}[{}]", i, value));
    return g_w.reg[i];
  };
  n.load_library = [](const std::string& path) -> usize {
    const u32 i = g_tried;
    ++g_tried;
    said(std::format(" ll[{}]", path));
    if (i == g_w.lib_ok) return static_cast<usize>(0x7100'0000ull + next(3) * 0x1000);
    return 0;
  };
  n.get_proc = [](usize module, const char* name) -> usize {
    said(std::format(" gp{:x}[{}]", module, name));
    const auto& all = exports();
    for (usize i = 0; i < all.size(); ++i) {
      if (all[i].first == name) return i == g_w.missing ? 0 : all[i].second;
    }
    std::abort();
  };
  n.beside_exe = []() -> std::optional<std::string> {
    said(" bx");
    return g_w.beside;
  };
  n.temp_dir = [] { return g_w.temp; };
  n.log_video_memory = [](const char* when) {
    if (g_st.host) said(std::format(" vm[{}]", when));
  };
  n.with_state = [](This title_list, const fs::StateBody& body) {
    const bool on = g_st.ws;
    said(std::format(" ws{:x}={}", reinterpret_cast<usize>(title_list), on ? 1 : 0));
    if (on) body(reinterpret_cast<const HostList*>(0x5100), reinterpret_cast<RecordState*>(0x5200));
  };
  n.alias_of = [](This self) -> This {
    const bool on = ((g_st.alias_mask >> role(self)) & 1) != 0;
    said(std::format(" ao{:x}={}", reinterpret_cast<usize>(self), on ? 1 : 0));
    return on ? reinterpret_cast<This>(reinterpret_cast<usize>(self) + 0x10000) : nullptr;
  };
  n.texture_alias = [](const HostList*, This resource, This source) {
    const bool on = ((g_st.ta_mask >> role(resource)) & 1) != 0;
    said(std::format(" ta{:x},{:x}={}", reinterpret_cast<usize>(resource), reinterpret_cast<usize>(source), on ? 1 : 0));
    return on;
  };
  n.list_uses = [](const HostList*, This resource, u32 state) {
    said(std::format(" lu{:x},{:x}", reinterpret_cast<usize>(resource), state));
  };
  n.host_resource = [](This self) -> ID3D12Resource* {
    const usize r = role(self);
    const bool on = ((g_st.hs_mask >> r) & 1) != 0;
    said(std::format(" hr{:x}={}", reinterpret_cast<usize>(self), on ? 1 : 0));
    return on ? reinterpret_cast<ID3D12Resource*>(0xA000'1100ull + 0x100 * r) : nullptr;
  };
  n.cardzones_own = [](const HostList*, const char* name) { said(std::format(" own[{}]", name)); };
  n.command_list = [](const HostList*) { return reinterpret_cast<void*>(0xC0FFEE); };
  n.after_foreign = [](RecordState*, const HostList*) { said(" af"); };
  n.hold = [](const HostList*, std::shared_ptr<void> thing) {
    said(" ho");
    g_held.push_back(std::move(thing));
  };
  n.sharpen_record = [](const HostList*, RecordState*, ID3D12Resource* out, bool hdr) {
    said(std::format(" sh{:x},{}", reinterpret_cast<usize>(out), hdr ? 1 : 0));
  };
  n.dlssfg_dispatched = [](const HostList*, This title_list, const fs::Dispatched& d) {
    said(std::format(" dg{:x}[{:x},{:x},{}x{},{}x{},{:08x},{:08x},{:08x},{:08x},{},{:08x},{:08x},{:08x},{}{}{}]",
                     reinterpret_cast<usize>(title_list), reinterpret_cast<usize>(d.depth),
                     reinterpret_cast<usize>(d.vectors), d.render[0], d.render[1], d.upscale[0], d.upscale[1],
                     std::bit_cast<u32>(d.vectors_scale[0]), std::bit_cast<u32>(d.vectors_scale[1]),
                     std::bit_cast<u32>(d.jitter[0]), std::bit_cast<u32>(d.jitter[1]), d.reset ? 1 : 0,
                     std::bit_cast<u32>(d.planes[0]), std::bit_cast<u32>(d.planes[1]), std::bit_cast<u32>(d.fov),
                     d.depth_inverted ? 1 : 0, d.vectors_jittered ? 1 : 0, d.vectors_at_output ? 1 : 0));
  };
  n.fsr_create = [](fx::Library library, const u8*) -> std::pair<fs::Context, u32> {
    const u32 k = g_st.fsr_k;
    said(std::format(" fc{}={}", static_cast<u32>(library), k));
    if (k == 1) return {fs::Context{}, 1};
    const u64 id = next(2);
    return {fs::Context{std::shared_ptr<fs::Runtime>(reinterpret_cast<fs::Runtime*>(static_cast<usize>(0x1000 + id)),
                                                     [id](fs::Runtime*) { said(std::format(" fx{}", id)); })},
            0};
  };
  n.fsr_query = [](const fs::Context& ctx, u8*) -> std::optional<u32> {
    const u32 q = g_st.fsr_q;
    const u64 id = ctx.runtime ? reinterpret_cast<usize>(ctx.runtime.get()) - 0x1000 : 0;
    said(std::format(" fq{}", id));
    if (!ctx.runtime) return std::nullopt;
    if (q == 0) return std::nullopt;
    if (q == 1) return 0u;
    return 6u;
  };
  n.fsr_dispatch = [](const fs::Context& ctx, u32 flags, const u8*, This title_list) -> u32 {
    const u32 d = g_st.fsr_d;
    const u64 id = ctx.runtime ? reinterpret_cast<usize>(ctx.runtime.get()) - 0x1000 : 0;
    said(std::format(" fd{},{:x},{:x}", id, flags, reinterpret_cast<usize>(title_list)));
    return d;
  };
  dl::set_ngx_calls(n);
}

// ---- the driver ----
const std::array<const char*, 5> kPaths{nullptr, "", "  ", "D:\\models\\dlss", "C:\\Larp\\bin\\dlss\\"};
const std::array<const char*, 4> kLogs{nullptr, "1", "0", " 1"};
const std::array<const char*, 6> kPresets{nullptr, "", "b", "15", "x", "16"};
const std::array<const char*, 4> kJitters{nullptr, "negate", " NEGATE ", "no"};
const std::array<const char*, 3> kRegs{"C:\\Drv\\NGX", "C:\\Drv\\NGX\\", "D:\\x"};
constexpr std::array<u32, 8> kInitRs{1, 1, 1, 1, 1, 1, 0xBAD0'0000u, 0xBAD0'0005u};
constexpr std::array<std::optional<i32>, 6> kAvails{1, 1, 1, std::nullopt, 0, 2};
constexpr std::array<std::optional<i32>, 5> kOlds{std::nullopt, 0, 0, std::nullopt, 1};
constexpr std::array<std::optional<i32>, 4> kInitRes{std::nullopt, 0, -1, static_cast<i32>(0xBAD0'0002u)};
constexpr std::array<u32, 6> kEvalRs{1, 1, 1, 1, 0xBAD0'0000u, 0xBAD0'000Eu};
constexpr std::array<f32, 8> kFloats{0.0f, 0.25f, -0.125f, 1.0f, 0.3f, -0.4375f, 2.5f, 1e-7f};
constexpr std::array<std::array<u32, 2>, 5> kSizes{{{1280, 720}, {1920, 1080}, {960, 540}, {2560, 1440}, {0, 0}}};
constexpr std::array<std::array<u32, 2>, 3> kUps{{{1920, 1080}, {2560, 1440}, {1280, 720}}};
constexpr u64 kCreateUpscale = 0x0001'0000;
constexpr u64 kDispatchUpscale = 0x0001'0001;
constexpr u64 kQueryPhaseCount = 0x0001'0004;
constexpr u64 kQueryJitterOffset = 0x0001'0005;
constexpr u64 kQueryGpuMemory = 0x0001'0008;

void world() {
  dl::detail::forget_ngx_for_tests();
  World w;
  u32 a = g_mix.below(5);
  w.path = sv(kPaths[a]);
  a = g_mix.below(4);
  w.log = sv(kLogs[a]);
  a = g_mix.below(6);
  w.preset = sv(kPresets[a]);
  a = g_mix.below(4);
  w.jitter = sv(kJitters[a]);
  for (usize i = 0; i < 3; ++i) {
    a = g_mix.below(6);
    w.reg[i] = a < 3 ? std::optional<std::string>(kRegs[a]) : std::nullopt;
  }
  a = g_mix.below(8);
  w.lib_ok = a < 5 ? 0 : a < 7 ? 1 : 5;
  a = g_mix.below(10);
  if (a == 0) w.missing = g_mix.below(7);
  else w.missing = 7;
  a = g_mix.below(8);
  w.init_r = kInitRs[a];
  w.log_msg = g_mix.below(6);
  a = g_mix.below(10);
  w.core_t = a == 0 ? 2 : a % 2;
  a = g_mix.below(12);
  w.cap_k = a == 0 ? 1 : a == 1 ? 2 : 0;
  a = g_mix.below(6);
  w.avail = kAvails[a];
  a = g_mix.below(5);
  w.old = kOlds[a];
  a = g_mix.below(4);
  w.init_res = kInitRes[a];
  a = g_mix.below(2);
  w.beside = a == 0 ? std::nullopt : std::optional<std::string>("C:\\larp\\dlss");
  a = g_mix.below(2);
  w.temp = a == 0 ? "C:\\Temp" : "C:\\T\xc3\xabmp\\";
  a = g_mix.below(2);
  const u32 b = g_mix.below(2);
  w.fsr = {a == 1, b == 1};
  a = g_mix.below(3);
  const u32 b2 = g_mix.below(3);
  w.ver = {a, b2};
  said(" Z");
  g_w = std::move(w);
}

void stand() {
  St s;
  s.host = g_mix.below(16) != 0;
  u32 a = g_mix.below(14);
  s.alloc = a == 0 ? 1 : a == 1 ? 2 : 0;
  a = g_mix.below(12);
  s.create_k = a == 0 ? 1 : a == 1 ? 2 : 0;
  a = g_mix.below(6);
  s.eval_r = kEvalRs[a];
  a = g_mix.below(5);
  s.release_r = a == 0 ? 0xBAD0'0000u : 1;
  s.ws = g_mix.below(10) != 0;
  a = g_mix.below(6);
  if (a == 0) s.hs_mask = g_mix.below(32);
  else s.hs_mask = 31;
  s.alias_mask = g_mix.below(32);
  s.ta_mask = g_mix.below(32);
  a = g_mix.below(5);
  s.fsr_k = a == 0 ? 1 : 0;
  s.fsr_q = g_mix.below(3);
  a = g_mix.below(4);
  s.fsr_d = a == 0 ? 1 : 0;
  g_st = s;
}

void do_prepare() {
  g_tried = 0;
  const auto r = dl::prepare();
  if (r) said(std::format(" P+[{}]", *r));
  else said(std::format(" P-[{}]", r.error()));
}

void w32(std::vector<u8>& b, usize at, u32 v) { std::memcpy(b.data() + at, &v, 4); }
void w64(std::vector<u8>& b, usize at, u64 v) { std::memcpy(b.data() + at, &v, 8); }

void do_create(std::array<void*, 4>& slots) {
  const usize s = g_mix.below(4);
  if (slots[s]) {
    const u32 r = dl::destroy_context(&slots[s], nullptr);
    said(std::format(" dc{}={}", s, r));
  }
  std::vector<u8> d(0x30, 0);
  u32 a = g_mix.below(16);
  w64(d, 0, a == 0 ? 0x0001'0002 : kCreateUpscale);
  a = g_mix.below(64);
  const u32 b = g_mix.below(8);
  w32(d, 0x10, a | (b == 0 ? 0x80u : 0u));
  a = g_mix.below(5);
  const auto mr = kSizes[a];
  a = g_mix.below(3);
  const auto mu = kUps[a];
  w32(d, 0x14, mr[0]);
  w32(d, 0x18, mr[1]);
  w32(d, 0x1C, mu[0]);
  w32(d, 0x20, mu[1]);
  const u32 r = dl::create_context(&slots[s], d.data(), nullptr);
  said(std::format(" cc{}={},{}", s, r, slots[s] ? 1 : 0));
}

void do_destroy(std::array<void*, 4>& slots) {
  const usize s = g_mix.below(4);
  const u32 r = dl::destroy_context(&slots[s], nullptr);
  said(std::format(" dc{}={}", s, r));
}

void do_query(std::array<void*, 4>& slots) {
  const usize s = g_mix.below(5);
  const u32 k = g_mix.below(9);
  std::vector<u8> d(0x30, 0);
  i32 count = -7;
  f32 x = 9.0f;
  f32 y = 9.0f;
  std::array<u64, 2> mem{~0ull, ~0ull};
  u32 a = g_mix.below(8);
  const bool null_out = a == 0;
  if (k <= 2) {
    w64(d, 0, kQueryPhaseCount);
    a = g_mix.below(6);
    const u32 render = std::array<u32, 6>{0, 1280, 960, 1477, 1920, 7}[a];
    a = g_mix.below(4);
    const u32 display = std::array<u32, 4>{1920, 2560, 1080, 0}[a];
    w32(d, 0x10, render);
    w32(d, 0x14, display);
    w64(d, 0x18, null_out ? 0 : reinterpret_cast<u64>(&count));
  } else if (k <= 5) {
    w64(d, 0, kQueryJitterOffset);
    a = g_mix.below(80);
    const i32 index = static_cast<i32>(a) - 20;
    a = g_mix.below(40);
    const i32 count_in = static_cast<i32>(a) - 4;
    w32(d, 0x10, static_cast<u32>(index));
    w32(d, 0x14, static_cast<u32>(count_in));
    a = g_mix.below(3);
    w64(d, 0x18, null_out && a != 1 ? 0 : reinterpret_cast<u64>(&x));
    w64(d, 0x20, null_out && a != 0 ? 0 : reinterpret_cast<u64>(&y));
  } else if (k <= 7) {
    w64(d, 0, kQueryGpuMemory);
    w64(d, 0x10, null_out ? 0 : reinterpret_cast<u64>(mem.data()));
  } else {
    w64(d, 0, 0x0001'0099);
  }
  u32 r = 0;
  if (s == 4) {
    a = g_mix.below(2);
    if (a == 0) r = dl::query(nullptr, d.data());
    else r = dl::query(&slots[0], nullptr);
  } else {
    r = dl::query(&slots[s], d.data());
  }
  said(std::format(" q{},{}={} {} {:08x} {:08x} {:x} {:x}", s, k, r, count, std::bit_cast<u32>(x),
                   std::bit_cast<u32>(y), mem[0], mem[1]));
}

void do_dispatch(std::array<void*, 4>& slots) {
  const usize s = g_mix.below(4);
  std::vector<u8> d(0x1B0, 0);
  u32 a = g_mix.below(20);
  w64(d, 0, a == 0 ? 0x0001'0003 : kDispatchUpscale);
  a = g_mix.below(3);
  w64(d, 0x10, 0x7000 + static_cast<u64>(a));
  constexpr std::array<usize, 5> kAt{0x18, 0x48, 0x78, 0xA8, 0x138};
  for (usize r = 0; r < 5; ++r) {
    a = g_mix.below(static_cast<u32>(r) * 2 + 10);
    w64(d, kAt[r], a == 0 ? 0 : 0x100 * (static_cast<u64>(r) + 1) + 0x1000);
  }
  for (const usize at : {0x168u, 0x16Cu, 0x170u, 0x174u, 0x190u, 0x194u, 0x19Cu, 0x1A0u, 0x1A4u}) {
    a = g_mix.below(8);
    w32(d, at, std::bit_cast<u32>(kFloats[a]));
  }
  a = g_mix.below(5);
  const auto rs = kSizes[a];
  a = g_mix.below(3);
  const auto up = kUps[a];
  w32(d, 0x178, rs[0]);
  w32(d, 0x17C, rs[1]);
  w32(d, 0x180, up[0]);
  w32(d, 0x184, up[1]);
  a = g_mix.below(8);
  d[0x198] = a == 0 ? 1 : a == 1 ? 2 : 0;
  a = g_mix.below(12);
  w32(d, 0x1AC, a == 0 ? 0x4 : 0);
  a = g_mix.below(30);
  u32 r = 0;
  if (a == 0) r = dl::dispatch(nullptr, d.data());
  else if (a == 1) r = dl::dispatch(&slots[s], nullptr);
  else r = dl::dispatch(&slots[s], d.data());
  said(std::format(" dp{}={}", s, r));
}

void release_holds() {
  std::vector<std::shared_ptr<void>> held = std::move(g_held);
  g_held.clear();
  said(std::format(" rh{}", held.size()));
  for (auto& h : held) h.reset();
}

void one_case(std::array<void*, 4>& slots, bool first) {
  u32 a = g_mix.below(24);
  if (first || a == 0) {
    world();
    stand();
    do_prepare();
  }
  const u32 n = g_mix.below(4) + 1;
  for (u32 step = 0; step < n; ++step) {
    stand();
    const u32 k = g_mix.below(20);
    if (k == 0) {
      a = g_mix.below(5);
      dl::ask_upscaler(a == 4 ? std::nullopt : std::optional<u32>(a));
      dl::resetting();
      said(std::format(" au{}", a));
    } else if (k <= 3) {
      do_create(slots);
    } else if (k <= 5) {
      do_destroy(slots);
    } else if (k <= 8) {
      do_query(slots);
    } else if (k <= 15) {
      do_dispatch(slots);
    } else if (k <= 17) {
      release_holds();
    } else if (k == 18) {
      a = g_mix.below(4);
      u32 r = 0;
      const std::array<u8, 8> empty_desc{};
      const std::array<u8, 8> dispatch_desc{0x01, 0, 1, 0, 0, 0, 0, 0};
      if (a == 0) {
        r = dl::create_context(nullptr, empty_desc.data(), nullptr);
      } else if (a == 1) {
        r = dl::create_context(&slots[0], nullptr, nullptr);
      } else if (a == 2) {
        r = dl::destroy_context(nullptr, nullptr);
      } else {
        void* empty = nullptr;
        r = dl::dispatch(&empty, dispatch_desc.data());
      }
      said(std::format(" nu{}={}", a, r));
    } else {
      a = g_mix.below(3);
      if (a == 0) {
        do_prepare();
      } else if (const auto f = dl::model_folder()) {
        said(std::format(" mf+[{}]", *f));
      } else {
        said(" mf-");
      }
    }
  }
  const dl::detail::Counts c = dl::detail::counts();
  said(std::format(" |{} {} {} {} {} {} {} {} {} {} {}", c.created, c.released, c.evaluated, c.failed, c.resets,
                   c.skipped, c.no_exposure, c.queries[0], c.queries[1], c.queries[2], c.queries[3]));
}

}  // namespace

int gpu_dlss_ngx_run(int argc, char** argv) {
  if (argc < 3 || std::string(argv[1]) != "gpu-dlss-ngx") return -1;
  const u64 n = std::strtoull(argv[2], nullptr, 10);
  const dl::DlssCalls before = dl::dlss_calls();
  const dl::NgxCalls before_ngx = dl::ngx_calls();
  install_calls();
  g_mix.s = 0xd155'0002;
  std::array<void*, 4> slots{};
  for (u64 k = 0; k < n; ++k) {
    g_said.clear();
    one_case(slots, k == 0);
    std::printf("%llu:%s\n", static_cast<unsigned long long>(k), g_said.c_str());
  }
  dl::detail::forget_ngx_for_tests();
  dl::set_ngx_calls(before_ngx);
  dl::set_dlss_calls(before);
  return 0;
}
