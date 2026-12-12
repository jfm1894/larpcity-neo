// refdiff gpu-halves: the C++ halves (gpu-host-g7) against halves.rs over a stand-in View and HostShader, the same
// driver as the Rust's (seed 0x4057_0607): views of every kind with formats and dimensions around the 16-bit ones,
// their twin and what looked makes of them (the warning said once), and translations' debug lines.
#include <cstdio>
#include <cstdlib>
#include <format>
#include <string>
#include <string_view>

#include "larp/gpu/halves.h"

using namespace larp;
namespace hv = larp::gpu::halves;
namespace ds = larp::gpu::descriptor;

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

std::string g_out;
void say(const std::string& s) {
  g_out += "  ";
  g_out += s;
  g_out += '\n';
}

constexpr u32 kFormats[16] = {0, 10, 14, 12, 34, 38, 36, 54, 59, 57, 2, 41, 7, 255, 1000, 9};
constexpr u32 kDims[7] = {1, 1, 1, 0, 2, 4, 11};

u32 format(Mix& m) { return m.below(5) == 0 ? m.below(300) : kFormats[m.below(16)]; }
u32 dim(Mix& m) { return m.below(6) == 0 ? m.below(20) : kDims[m.below(7)]; }

template <usize N>
std::array<u32, N> words(Mix& m) {
  std::array<u32, N> w{};
  for (usize i = 0; i < N; ++i) w[i] = m.below(4) == 0 ? static_cast<u32>(m.next()) : m.below(16);
  w[0] = format(m);
  w[1] = dim(m);
  return w;
}

template <usize N>
std::string said_words(const std::array<u32, N>& w) {
  std::string s;
  for (const u32 x : w) s += std::format(" {:x}", x);
  return s;
}

std::string said(const ds::View& v) {
  if (const auto* c = std::get_if<ds::Constant>(&v)) return std::format("C {:x} {}", c->address, c->size);
  if (const auto* s = std::get_if<ds::Shader>(&v)) {
    return std::format("S {}", s->resource) + (s->desc ? said_words(*s->desc) : std::string(" -"));
  }
  if (const auto* u = std::get_if<ds::Unordered>(&v)) {
    return std::format("U {} {}", u->resource, u->counter) + (u->desc ? said_words(*u->desc) : std::string(" -"));
  }
  if (std::holds_alternative<ds::Sampler>(v)) return "Z";
  if (std::holds_alternative<ds::ConsoleSampler>(v)) return "K";
  const auto& p = std::get<ds::Placed>(v);
  return std::format("P {}", p.unordered ? 1 : 0) + said_words(p.resource) + " /" + said_words(p.desc);
}

std::string said(const std::optional<ds::View>& v) { return v ? said(*v) : std::string("-"); }

constexpr std::string_view kStages[6] = {"vs", "ps", "cs", "gs", "hs", "ds"};

void one_case(Mix& m, u64 c) {
  say(std::format("{}:", c));
  const u32 n = 1 + m.below(6);
  for (u32 i = 0; i < n; ++i) {
    if (m.below(4) == 3) {
      const std::string hash = std::format("{:016x}", m.next());
      const std::string_view stage = kStages[m.below(6)];
      gpu::HostShader host;
      const u32 places = m.below(3) == 0 ? 0 : m.below(6);
      for (u32 k = 0; k < places; ++k) {
        const u8 root = static_cast<u8>(m.below(256));
        host.half_views.emplace_back(root, m.below(64));
      }
      host.half_accesses = m.below(1000);
      say(std::format("translated {} {} {}", stage, hash, places));
      hv::translated(hash, stage, host);
      continue;
    }
    std::optional<ds::View> view;
    switch (m.below(7)) {
      case 0: {
        const u64 a = m.next();
        view = ds::Constant{a, m.below(65536)};
        break;
      }
      case 1: {
        const usize r = m.below(100);
        std::optional<std::array<u32, 10>> d;
        if (m.below(4) != 0) d = words<10>(m);
        view = ds::Shader{r, d};
        break;
      }
      case 2: {
        const usize r = m.below(100);
        const usize k = m.below(100);
        std::optional<std::array<u32, 10>> d;
        if (m.below(4) != 0) d = words<10>(m);
        view = ds::Unordered{r, k, d};
        break;
      }
      case 3: view = ds::Sampler{}; break;
      case 4: view = ds::ConsoleSampler{}; break;
      case 5: {
        const bool u = m.below(2) == 1;
        std::array<u32, 14> r = words<14>(m);
        r[0] = dim(m);
        view = ds::Placed{u, r, words<16>(m)};
        break;
      }
      default: break;
    }
    say("v " + said(view));
    if (view) say("t " + said(hv::twin(*view)));
    say("l " + said(hv::looked(view ? &*view : nullptr)));
  }
}

}  // namespace

int gpu_halves_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-halves") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1000;
  const hv::HalvesCalls saved = hv::halves_calls();
  hv::set_halves_calls(hv::HalvesCalls{[](const std::string& t) { say("W " + t); },
                                       [](const std::string& t) { say("D " + t); }});
  hv::detail::reset_once();
  Mix m{0x4057'0607};
  for (u64 c = 0; c < n; ++c) {
    one_case(m, c);
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  hv::set_halves_calls(saved);
  return 0;
}
