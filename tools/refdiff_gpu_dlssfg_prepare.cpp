// refdiff mode gpu-dlssfg-prepare: dlssfg.rs's prepare and the generators' answers (larp-gpu 06c7b857: prepare,
// available_dlss/mvfg/fsr/ditto) against the Rust's own lines on stand-ins (gpu-mods-c rs/ crate). Per case: what an
// earlier prepare kept, give-ups, what is asked, the camera hook, NGX's core (a fake parameter map read through its
// table as the core's is) and AMD's and DittoSR's runtimes are drawn; prepare's lines and what it kept are said, and
// one case in four prepares again. Every call the module makes outside itself (DlssfgCalls) says itself where the
// Rust's stand-in does; nothing in the stand-ins draws. Never two draws of the Mix in one expression.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/dlssfg.h"

using namespace larp;
namespace fg = larp::gpu::dlssfg;
namespace dl = larp::gpu::dlss;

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
std::string g_out;
u32 g_way = 0;
u32 g_add = 0;
u32 g_ngx_k = 0;
u32 g_cap_result = 1;
bool g_cap_null = false;
std::array<std::optional<u64>, 6> g_vals{};
bool g_mf = false;
u32 g_dv = 0;
std::array<std::expected<std::string, std::string>, 2> g_fp{};
u32 g_fvn = 0;

u32 r(u32 n) { return g_mix.below(n); }

template <class... A>
void said(std::format_string<A...> f, A&&... a) {
  g_out += std::format(f, std::forward<A>(a)...);
}

constexpr std::array<const char*, 6> kNames{
    "FrameGeneration.Available",           "FrameGeneration.NeedsUpdatedDriver",
    "FrameGeneration.FeatureInitResult",   "FrameGeneration.MinDriverVersionMajor",
    "FrameGeneration.MinDriverVersionMinor", "DLSSG.MultiFrameCountMax"};

u32 get_any(const char* kind, const char* name, u64* out) {
  usize i = 0;
  while (i < kNames.size() && std::strcmp(kNames[i], name) != 0) ++i;
  if (i == kNames.size()) std::abort();
  const std::optional<u64> v = g_vals[i];
  said(" g{}{}", kind, i);
  if (!v) return 0xBAD0'0000u;
  *out = *v;
  return 1;
}
u32 geti(const dl::Params*, const char* name, u64* out) { return get_any("i", name, out); }
u32 getu(const dl::Params*, const char* name, u64* out) { return get_any("u", name, out); }

// One fake parameter map per layout: its table holds the two Get overloads read.
std::array<std::array<usize, 17>, 2> g_vtables{};
std::array<dl::Params, 2> g_params{};
std::array<dl::Ngx, 2> g_ngx{};

u32 cap(dl::Params** out) {
  said(" cap");
  *out = g_cap_null ? nullptr : &g_params[g_ngx_k - 1];
  return g_cap_result;
}
u32 des(dl::Params*) {
  said(" destroy");
  return 1;
}

void make_core() {
  for (usize k = 0; k < 2; ++k) {
    const dl::Layout& layout = dl::kLayouts[k];
    g_vtables[k][layout.get_i32] = reinterpret_cast<usize>(&geti);
    g_vtables[k][layout.get_u32] = reinterpret_cast<usize>(&getu);
    g_params[k].vtable = g_vtables[k].data();
    g_ngx[k].capability = cap;
    g_ngx[k].destroy = des;
    g_ngx[k].layout = layout;
  }
}

void set_calls() {
  fg::DlssfgCalls c;
  c.effective_max_generated = [](u32 raw) {
    const u32 v = g_way == 0 ? raw : g_way == 1 ? std::min(raw, 1u) : g_way == 2 ? raw + g_add : 0;
    said(" emg{}={}", raw, v);
    return v;
  };
  c.mfg_status_note = []() -> std::optional<std::string> {
    said(" note0");
    return std::nullopt;
  };
  c.slfg_status = []() -> std::optional<std::string> {
    said(" slfg0");
    return std::nullopt;
  };
  c.upscaler_on = [] {
    said(" on0");
    return false;
  };
  c.env = [](const char* name) -> std::optional<std::string> {
    said(" env{}=-", name);
    return std::nullopt;
  };
  c.i18n_text = [](std::string_view key) { return std::format("<{}>", key); };
  c.i18n_format = [](std::string_view key, std::span<const std::string>) { return std::format("<{}>", key); };
  c.dlssg_version = [] {
    const u32 v = g_dv;
    said(" dv{}", v);
    return std::format("version words {}", v);
  };
  c.log = [](int level, const std::string& text) {
    said(" {}<{}>", level >= 3 ? "error" : level == 2 ? "warn" : level == 1 ? "info" : "debug", text);
  };
  c.ngx = []() -> const dl::Ngx* {
    const u32 k = g_ngx_k;
    said(" ngx{}", k);
    return k == 0 ? nullptr : &g_ngx[k - 1];
  };
  c.model_folder_named = [] {
    const bool v = g_mf;
    said(" mf{}", v ? 1 : 0);
    return v;
  };
  c.unlock_loaded_providers = [] { said(" unlock"); };
  c.ffx_prepare = [](larp::gpu::ffx::Library library) -> std::expected<std::string, std::string> {
    const usize i = static_cast<usize>(library);
    const std::expected<std::string, std::string> v = g_fp[i];
    said(" fp{}={}", i, v ? 1 : 0);
    return v;
  };
  c.ffx_versions = [](larp::gpu::ffx::Library library, u64 create_desc_type) {
    const usize i = static_cast<usize>(library);
    const u32 n = g_fvn;
    said(" fv{}:{:x}:{}", i, create_desc_type, n);
    std::vector<std::pair<u64, std::string>> out;
    for (u32 k = 0; k < n; ++k) out.emplace_back(u64{k} + 7, std::format("1.{}.{}", k, n));
    return out;
  };
  fg::set_dlssfg_calls(c);
}

std::optional<fg::Camera> camera() {
  said(" camera read");
  return std::nullopt;
}

std::optional<u64> val() {
  const u32 k = r(8);
  switch (k) {
    case 0: return std::nullopt;
    case 1: return u64{0};
    case 2: return u64{1};
    case 3: return u64{0xdead'beef'0000'0001ull};
    case 4: return u64{0xffff'ffffull};
    case 5: {
      const u32 v = r(9);
      return u64{v};
    }
    case 6: return u64{0xBAD0'0005ull};
    default: return u64{0x8000'0003ull};
  }
}

std::array<std::optional<u64>, 6> vals() {
  std::array<std::optional<u64>, 6> v{};
  const u32 a = r(3);
  v[0] = a == 0 ? val() : std::optional<u64>(1);
  const u32 b = r(3);
  v[1] = b == 0 ? val() : b == 1 ? std::nullopt : std::optional<u64>(0);
  v[2] = val();
  v[3] = val();
  v[4] = val();
  const u32 c = r(3);
  if (c == 0) {
    v[5] = val();
  } else if (c == 1) {
    v[5] = std::nullopt;
  } else {
    const u32 m = r(8);
    v[5] = u64{m};
  }
  return v;
}

std::string ov(const std::optional<u64>& v) { return v ? std::format("{:x}", *v) : std::string("-"); }

void kept() {
  fg::detail::State& s = fg::detail::state();
  for (const fg::Generator g : fg::kAllGenerators) {
    const auto* o = s.offered[fg::index(g)].get();
    std::string t;
    if (o == nullptr) {
      t = "-";
    } else if (o->has_value()) {
      t = std::format("ok{}", **o);
    } else {
      t = std::format("err[{}]", o->error());
    }
    said(" k{}={}", fg::index(g), t);
  }
  std::string fv = "-";
  if (const std::vector<std::string>* v = s.fsr_versions.get()) {
    fv.clear();
    for (usize i = 0; i < v->size(); ++i) {
      if (i > 0) fv += '|';
      fv += (*v)[i];
    }
  }
  said(" fvs={}", fv);
}

void say_lines(const std::vector<std::string>& lines) {
  for (const std::string& l : lines) said(" L[{}]", l);
}

void one_case() {
  fg::detail::State& s = fg::detail::state();
  for (usize g = 0; g < 4; ++g) {
    const u32 k = r(10);
    if (k == 0) {
      (void)s.offered[g].set(std::unexpected(std::format("before {}", g)));
    } else if (k == 1) {
      const u32 v = r(7);
      (void)s.offered[g].set(v);
    }
    const u32 u = r(10);
    if (u == 0) (void)s.gave_up[g].set(std::format("failed {}", g));
    said(" o{}={},{}", g, k, u);
  }
  const u32 fv = r(8);
  if (fv == 0) (void)s.fsr_versions.set(std::vector<std::string>{"pre.1", "pre.0"});
  const u32 a = r(6);
  s.asked.store(a, std::memory_order_relaxed);
  const u32 ag = r(6);
  s.asked_generator.store(ag, std::memory_order_relaxed);
  const u32 way = r(4);
  const u32 add = r(3);
  g_way = way;
  g_add = add;
  const u32 cam = r(3);
  if (cam != 0) fg::set_camera_source(camera);
  const u32 nk = r(3);
  g_ngx_k = nk;
  const u32 code = r(5);
  const u32 null = r(6);
  g_cap_result = code == 0 ? 0xBAD0'0001u : code == 1 ? 0xBAD0'00ABu : 1u;
  g_cap_null = null == 0;
  const std::array<std::optional<u64>, 6> v = vals();
  g_vals = v;
  const u32 mf = r(2);
  g_mf = mf == 1;
  const u32 dv = r(3);
  g_dv = dv;
  const u32 fa = r(4);
  const u32 fd = r(4);
  const u32 fvn = r(4);
  g_fp[0] = fa == 0 ? std::expected<std::string, std::string>(std::unexpected(std::format("no runtime {}", fvn)))
                    : std::expected<std::string, std::string>(std::string("loaded"));
  g_fp[1] = fd == 0 ? std::expected<std::string, std::string>(std::unexpected(std::string("no ditto")))
                    : std::expected<std::string, std::string>(std::string("loaded"));
  g_fvn = fvn;
  said(" fv{} a{} ag{} emg{},{} cam{} n{} code{} null{} v{},{},{},{},{},{} mf{} dv{} fp{},{},{}", fv, a, ag, way, add,
       cam, nk, code, null, ov(v[0]), ov(v[1]), ov(v[2]), ov(v[3]), ov(v[4]), ov(v[5]), mf, dv, fa, fd, fvn);
  say_lines(fg::prepare());
  kept();
  const u32 again = r(4);
  if (again == 0) {
    said(" again");
    say_lines(fg::prepare());
    kept();
  }
}

void run(u32 n) {
  make_core();
  set_calls();
  for (u32 c = 0; c < n; ++c) {
    g_mix.s = 0x5eed'f3a0ull ^ (u64{c} << 20);
    fg::detail::reset_for_tests();
    said("c{}:", c);
    one_case();
    g_out += '\n';
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  std::fflush(stdout);
}

}  // namespace

int gpu_dlssfg_prepare_run(int argc, char** argv) {
  if (argc < 3 || std::string_view(argv[1]) != "gpu-dlssfg-prepare") return -1;
  run(static_cast<u32>(std::strtoul(argv[2], nullptr, 10)));
  return 0;
}
