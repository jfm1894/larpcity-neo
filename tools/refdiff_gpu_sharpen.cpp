// refdiff gpu-sharpen <n>: sharpen.rs's portable part (gpu/sharpen.h) against the Rust's (refdiff-rs gpu_sharpen.rs:
// sharpen.rs's ranges verbatim, the same driver). One world at a time (" Z", one case in 24: the strength, the given-up
// why, the last DLSS evaluation and the stand-in upscaler back to the start's). Then 1-8 steps from one stream: ask
// " ak" (the strength's bits after it), give_up " gu" (one in six) or whether given up " gq", the last DLSS
// evaluation noted " nd", the upscaler dlss answers with " u", status " st[..]", config of a drawn sharpness and size
// " cf" or of the strength asked " cs" (the 28 words in hex), source " so" (its length and FNV-1a 64); then the state.
// i18n stands in as "<key|args>"; lines said " W[..]".
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <span>
#include <string>
#include <string_view>

#include "larp/core/base.h"
#include "larp/gpu/sharpen.h"

namespace {

using namespace larp;
namespace sh = larp::gpu::sharpen;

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
u32 g_upscaler = 0;
// The last DLSS evaluation as noted (the module's own is not readable from outside).
u64 g_last = 0;
bool g_hdr = false;

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr std::array<double, 16> kAsks{0.0,   1.0, 0.5,   0.25, -0.5, 1.5,          kNan, kInf, -kInf,
                                       -0.0,  0.333, 0.75, 1e-9, 0.9999999999, 0.1, 1e-300};
constexpr std::array<std::string_view, 4> kWhys{"its heap or root signature (0x80070057)",
                                                "its pipeline, HDR true (compile)",
                                                "a copy of the output (1920x1080, format 10: Err)", ""};
constexpr std::array<u32, 10> kSides{0, 1, 3, 16, 1080, 1920, 2160, 3840, 16384, 0xFFFF'FFFFu};
constexpr std::array<u64, 4> kFrames{0, 1, 2, ~u64{0}};
constexpr std::array<f32, 12> kSharps{0.0f,
                                      1.0f,
                                      0.5f,
                                      0.25f,
                                      0.75f,
                                      -1.0f,
                                      2.0f,
                                      std::numeric_limits<f32>::quiet_NaN(),
                                      std::numeric_limits<f32>::infinity(),
                                      -0.0f,
                                      0.4999999f,
                                      0.5000001f};
constexpr std::array<u32, 5> kUpscalers{0, 1, 2, 3, 99};

void said(const std::string& s) { g_said += s; }

u64 fnv(std::string_view b) {
  u64 h = 0xcbf2'9ce4'8422'2325ull;
  for (const char x : b) {
    h ^= static_cast<u8>(x);
    h *= 0x100'0000'01b3ull;
  }
  return h;
}

void world() {
  sh::detail::reset_for_tests();
  g_last = 0;
  g_hdr = false;
  g_upscaler = 0;
}

f32 sharpness() {
  const u32 k = g_mix.below(4);
  if (k == 0) {
    const u32 i = g_mix.below(12);
    return kSharps[i];
  }
  if (k == 1) {
    const u32 b = static_cast<u32>(g_mix.next());
    return std::bit_cast<f32>(b);
  }
  const u32 n = g_mix.below(1001);
  return static_cast<f32>(n) / 1000.0f;
}

void say_config(const sh::Config& c) {
  std::array<u32, 28> words{};
  static_assert(sizeof(words) == sizeof(c));
  std::memcpy(words.data(), &c, sizeof(c));
  said("=");
  for (const u32 w : words) said(std::format("{:08x}", w));
}

void one_case() {
  if (g_mix.below(24) == 0) {
    world();
    said(" Z");
  }
  const u32 steps = 1 + g_mix.below(8);
  for (u32 s = 0; s < steps; ++s) {
    const u32 pick = g_mix.below(16);
    if (pick <= 2) {
      const u32 i = g_mix.below(16);
      sh::ask(kAsks[i]);
      said(std::format(" ak{}={:08x}", i, std::bit_cast<u32>(sh::strength())));
    } else if (pick == 3) {
      if (g_mix.below(6) == 0) {
        const u32 w = g_mix.below(4);
        said(std::format(" gu{}", w));
        sh::give_up(std::string(kWhys[w]));
      } else {
        said(std::format(" gq{}", sh::given_up() ? 1 : 0));
      }
    } else if (pick <= 5) {
      const u32 f = g_mix.below(4);
      const u32 h = g_mix.below(2);
      g_last = kFrames[f];
      g_hdr = h == 1;
      sh::detail::note_dlss(g_last, g_hdr);
      said(std::format(" nd{}{}", f, h));
    } else if (pick <= 7) {
      const u32 u = g_mix.below(5);
      g_upscaler = kUpscalers[u];
      said(std::format(" u{}", u));
    } else if (pick <= 10) {
      const std::string st = sh::status();
      said(std::format(" st[{}]", st));
    } else if (pick <= 13) {
      const f32 sharp = sharpness();
      const u32 w = g_mix.below(10);
      const u32 h = g_mix.below(10);
      const bool hdr = g_mix.below(2) == 1;
      said(std::format(" cf{:08x},{},{},{}", std::bit_cast<u32>(sharp), kSides[w], kSides[h], hdr ? 1 : 0));
      say_config(sh::config(sharp, kSides[w], kSides[h], hdr));
    } else if (pick == 14) {
      const bool hdr = g_mix.below(2) == 1;
      const std::string src = sh::source(hdr);
      said(std::format(" so{}={},{:016x}", hdr ? 1 : 0, src.size(), fnv(src)));
    } else {
      const u32 w = g_mix.below(10);
      const bool hdr = g_mix.below(2) == 1;
      said(std::format(" cs{},{}", kSides[w], hdr ? 1 : 0));
      say_config(sh::config(sh::strength(), kSides[w], 1080, hdr));
    }
  }
  said(std::format(" |{:08x} {} {} {} {}", std::bit_cast<u32>(sh::strength()), sh::given_up() ? 1 : 0, g_last,
                   g_hdr ? 1 : 0, g_upscaler));
}

}  // namespace

int gpu_sharpen_run(int argc, char** argv) {
  if (argc < 3 || std::string(argv[1]) != "gpu-sharpen") return -1;
  const u64 n = std::strtoull(argv[2], nullptr, 10);
  const sh::SharpenCalls before = sh::sharpen_calls();
  sh::SharpenCalls c;
  c.i18n_text = [](std::string_view key) { return std::format("<{}>", key); };
  c.i18n_format = [](std::string_view key, std::span<const std::string> args) {
    std::string s = std::format("<{}", key);
    for (const auto& a : args) s += std::format("|{}", a);
    return s + ">";
  };
  c.upscaler = [] { return g_upscaler; };
  c.log = [](int level, const std::string& text) {
    g_said += std::format(" {}[{}]", level >= 3 ? 'E' : level == 2 ? 'W' : level == 1 ? 'I' : 'D', text);
  };
  sh::set_sharpen_calls(c);
  g_mix.s = 0x5ba7'0001;
  g_said.clear();
  world();
  for (u64 k = 0; k < n; ++k) {
    if (k > 0) g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(k), g_said.c_str());
  }
  sh::detail::reset_for_tests();
  sh::set_sharpen_calls(before);
  return 0;
}
