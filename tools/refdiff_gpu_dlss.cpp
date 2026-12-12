// refdiff gpu-dlss <n>: dlss.rs's choice of upscaler and its texts (gpu/dlss.h) against the Rust's (refdiff-rs
// gpu_dlss.rs: dlss.rs's ranges verbatim, the same driver). One world at a time (" Z", one case in 24: asked, taken,
// missing, hooked and not used back to the start's); the stand-ins (NGX ready, FSR ready and its version per
// runtime) drawn " w". Then 1-10 steps from one stream: ask_upscaler " au", missing " mi", ask_scale " as",
// reset_hooked " rh", render_thread_hooked " rt", not_used " nu" / live " li", status " st[..]", render_frame_begins
// " fb" (the request byte), upscaler/on " up", resetting " rs", answers " an", render_size " sz", result texts " rc",
// the preset " pp"/" pr"/" pn", the jitter/upscaler/folder variables " nj", a history " hn"/" hs"/" he", mode_picked
// " mp", halton " ha", perf_quality " pq"; then what is asked and taken. i18n stands in as "<key|args>"; lines said
// " D[..]" / " I[..]" / " W[..]".
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <optional>
#include <string>

#include "larp/core/base.h"
#include "larp/gpu/dlss.h"

namespace {

using namespace larp;
namespace dl = larp::gpu::dlss;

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

Mix g_mix;
std::string g_said;
std::atomic<u32> g_byte{0};
bool g_ngx = false;
std::array<bool, 2> g_fsr{};
std::array<u32, 2> g_ver{};
std::optional<std::string> g_preset;

constexpr std::array<u32, 6> kUpscalers{0, 1, 2, 3, 4, 99};
constexpr std::array<double, 10> kScales{0.5, 0.333, 0.667, 0.58, 1.0, 0.25, 0.0, 1.5, -0.5, 0.77};
constexpr std::array<std::string_view, 3> kWhys{"no NGX core (_nvngx.dll)", "no fsr\\amd_fidelityfx_loader_dx12.dll", ""};
constexpr std::array<i32, 8> kSides{1, 15, 16, 17, 31, 1920, 7680, 8192};
constexpr std::array<std::string_view, 14> kPresets{"",   " ",  "M",  "a",  "o",   "P",  "0",
                                                    "15", "16", "x",  " c ", "-1", "07", "AB"};
constexpr std::array<std::string_view, 7> kWords{"negate", "NEGATE", " negate ", "", "x", "off", " 0 "};
constexpr std::array<f32, 10> kRatios{1.0f, 0.98f, 0.979f, 0.667f, 0.65f, 0.6f, 0.57f, 0.5f, 0.49f, 0.333f};

void said(const std::string& s) { g_said += s; }

std::optional<std::string_view> word() {
  const u32 w = g_mix.below(8);
  if (w == 7) return std::nullopt;
  return kWords[w];
}

void stand_ins() {
  const bool n = g_mix.below(2) == 1;
  const bool a = g_mix.below(2) == 1;
  const bool d = g_mix.below(2) == 1;
  const u32 va = g_mix.below(3);
  const u32 vd = g_mix.below(3);
  g_ngx = n;
  g_fsr = {a, d};
  g_ver = {va, vd};
  said(std::format(" w{}{}{}{}{}", n ? 1 : 0, a ? 1 : 0, d ? 1 : 0, va, vd));
}

void world() {
  dl::detail::reset_for_tests();
  stand_ins();
}

void one_case(dl::History& history) {
  if (g_mix.below(24) == 0) {
    world();
    history.next_dispatch.store(0);
    said(" Z");
  }
  const u32 steps = 1 + g_mix.below(10);
  for (u32 s = 0; s < steps; ++s) {
    const u32 pick = g_mix.below(20);
    if (pick <= 1) {
      const u32 w = g_mix.below(7);
      said(std::format(" au{}", w));
      dl::ask_upscaler(w == 6 ? std::nullopt : std::optional<u32>(kUpscalers[w]));
    } else if (pick == 2) {
      const u32 u = g_mix.below(5);
      const u32 w = g_mix.below(3);
      said(std::format(" mi{}{}", u, w));
      dl::missing(u, kWhys[w]);
    } else if (pick == 3) {
      const u32 i = g_mix.below(10);
      said(std::format(" as{}", i));
      dl::ask_scale(kScales[i]);
    } else if (pick == 4) {
      const bool on = g_mix.below(3) != 0;
      said(std::format(" rh{}", on ? 1 : 0));
      dl::reset_hooked(on ? reinterpret_cast<usize>(&g_byte) : 0);
    } else if (pick == 5) {
      said(" rt");
      dl::render_thread_hooked();
    } else if (pick == 6) {
      const u32 k = g_mix.below(8);
      if (k == 0) {
        const u32 w = g_mix.below(3);
        said(std::format(" nu{}", w));
        dl::not_used(kWhys[w]);
      } else {
        said(std::format(" li{}", dl::live() ? 1 : 0));
      }
    } else if (pick <= 8) {
      const std::string st = dl::status();
      said(std::format(" st[{}]", st));
    } else if (pick == 9) {
      dl::render_frame_begins();
      said(std::format(" fb{}", g_byte.exchange(0)));
    } else if (pick == 10) {
      const u32 u = dl::upscaler();
      const bool o = dl::on();
      said(std::format(" up{}{}", u, o ? 1 : 0));
    } else if (pick == 11) {
      said(" rs");
      dl::resetting();
    } else if (pick == 12) {
      said(std::format(" an{}", dl::answers() ? 1 : 0));
    } else if (pick == 13) {
      const u32 a = g_mix.below(9);
      const u32 b = g_mix.below(9);
      i32 w = 0;
      if (a == 8) {
        w = 1 + static_cast<i32>(g_mix.below(9000));
      } else {
        w = kSides[a];
      }
      i32 h = 0;
      if (b == 8) {
        h = 1 + static_cast<i32>(g_mix.below(9000));
      } else {
        h = kSides[b];
      }
      const auto [x, y] = dl::render_size(w, h);
      said(std::format(" sz{}x{}={}x{}", w, h, x, y));
    } else if (pick == 14) {
      stand_ins();
    } else if (pick == 15) {
      const u32 k = g_mix.below(4);
      u32 code = 0;
      if (k == 0) {
        code = 0xBAD0'0000u + g_mix.below(20);
      } else if (k == 1) {
        code = g_mix.below(3);
      } else if (k == 2) {
        code = 0xBAD0'0000u | g_mix.below(0x10'0000);
      } else {
        code = static_cast<u32>(g_mix.next());
      }
      const u32 i = g_mix.below(3);
      const std::optional<i32> init = i == 0 ? std::nullopt : std::optional<i32>(static_cast<i32>(code));
      said(std::format(" rc{}[{}][{}]", dl::succeeded(code) ? 1 : 0, dl::result_text(code), dl::init_result_text(init)));
    } else if (pick == 16) {
      const u32 i = g_mix.below(15);
      const std::optional<std::string_view> v = i == 14 ? std::nullopt : std::optional<std::string_view>(kPresets[i]);
      const u32 n = g_mix.below(20);
      const dl::Preset p = dl::parse_preset(v);
      if (p.ok) {
        said(std::format(" pp{}={}", i, p.preset));
      } else {
        said(std::format(" pp{}!{}", i, p.refused));
      }
      g_preset = v ? std::optional<std::string>(std::string(*v)) : std::nullopt;
      const u32 pr = dl::preset();
      said(std::format(" pr{} pn{}", dl::preset_name(pr), dl::preset_name(n)));
    } else if (pick == 17) {
      const auto a = word();
      const auto b = word();
      const auto c = word();
      const bool nj = dl::parse_negate_jitter(a);
      const bool wf = dl::wanted_for(b);
      const auto folder = dl::folder_of(c ? std::optional<std::string>(std::string(*c)) : std::nullopt);
      said(std::format(" nj{}{}{}", nj ? 1 : 0, wf ? 1 : 0, folder.value_or("-")));
    } else if (pick == 18) {
      const u32 k = g_mix.below(5);
      const u64 d = g_mix.below(6);
      if (k <= 1) {
        const bool t = g_mix.below(2) == 1;
        said(std::format(" hn{}{}", d, history.needs_reset(d, t) ? 1 : 0));
      } else if (k == 2) {
        said(std::format(" hs{}{}", d, history.skipped(d) ? 1 : 0));
      } else {
        u32 r = 0;
        if (g_mix.below(3) == 0) {
          r = 0xBAD0'0004u;
        } else {
          r = g_mix.below(2);
        }
        history.evaluated(d, r);
        said(std::format(" he{}={}", d, history.next_dispatch.load()));
      }
    } else {
      const u32 k = g_mix.below(3);
      if (k == 0) {
        const u32 p = g_mix.below(3);
        const u32 a = g_mix.below(3);
        dl::mode_picked(p, a);
        said(std::format(" mp{}{}={}", p, a, dl::detail::forced()));
      } else if (k == 1) {
        const i32 i = static_cast<i32>(g_mix.below(40));
        const i32 b = 2 + static_cast<i32>(g_mix.below(2));
        said(std::format(" ha{},{}={:08x}", i, b, std::bit_cast<u32>(dl::halton(i, b))));
      } else {
        const f32 r = kRatios[g_mix.below(10)];
        said(std::format(" pq{}", dl::perf_quality(r)));
      }
    }
  }
  const dl::detail::Raw raw = dl::detail::raw();
  said(std::format(" |{:x} {:x} {:x}", raw.asked_upscaler, raw.asked_scale, raw.taken));
}

}  // namespace

int gpu_dlss_run(int argc, char** argv) {
  if (argc < 3 || std::string(argv[1]) != "gpu-dlss") return -1;
  const u64 n = std::strtoull(argv[2], nullptr, 10);
  const dl::DlssCalls before = dl::dlss_calls();
  dl::DlssCalls c;
  c.ngx_ready = [] { return g_ngx; };
  c.fsr_ready = [](dl::Library l) { return g_fsr[static_cast<usize>(l)]; };
  c.fsr_version = [](dl::Library l) -> std::optional<std::string> {
    switch (g_ver[static_cast<usize>(l)]) {
      case 1: return std::string("3.1.4");
      case 2: return std::string("2.0.0");
      default: return std::nullopt;
    }
  };
  c.env = [](const char* name) -> std::optional<std::string> {
    if (std::string_view(name) == "LARP_DLSS_PRESET") return g_preset;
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
  g_mix.s = 0xd155'0001;
  dl::History history;
  g_said.clear();
  world();
  for (u64 k = 0; k < n; ++k) {
    if (k > 0) g_said.clear();
    one_case(history);
    std::printf("%llu:%s\n", static_cast<unsigned long long>(k), g_said.c_str());
  }
  dl::detail::reset_for_tests();
  dl::set_dlss_calls(before);
  return 0;
}
