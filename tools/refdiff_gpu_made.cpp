// refdiff gpu-made: the C++ made (gpu-host-g4) against made.rs over stand-ins (the caller's place from a table, the
// heaps' counts and the log from the driver), the same driver as the Rust's (seed 0x4057_0604): objects made at
// sites of seven places and seven kinds, then the line at a choice of frames (none among them).
#include <cstdio>
#include <cstdlib>
#include <format>
#include <string>
#include <string_view>

#include "larp/gpu/made.h"

using namespace larp;
namespace md = larp::gpu::made;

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

struct Place {
  std::string_view file;
  u32 line;
  u32 col;
};
constexpr Place kSites[7] = {{"crates/larp-gpu/src/host.rs", 7825, 9}, {"crates/larp-gpu/src/host.rs", 7825, 13},
                             {"C:\\b\\src\\heaps.rs", 197, 5},        {"allocators.rs", 243, 13},
                             {"", 1, 1},                              {"a/b/", 40, 2},
                             {"x\\y/z.rs", 14352, 9}};
constexpr std::string_view kWhats[7] = {"list",           "copy list",           "upload buffer", "read-back buffer",
                                        "heap of placed buffers", "neighbour", "card-mapped buffer"};
constexpr f64 kFrames[7] = {0.0, 1.0, 3.0, 7.5, 300.0, 0.1, 299.0};
std::array<u64, 5> g_counts{};

void one_case(Mix& m, u64 c) {
  say(std::format("{}:", c));
  const u32 n = m.below(m.below(6) == 0 ? 400 : 30);
  for (u32 i = 0; i < n; ++i) {
    const Place& p = kSites[m.below(7)];
    const std::string_view what = kWhats[m.below(7)];
    u64 bytes = 0;
    switch (m.below(6)) {
      case 0: bytes = 0; break;
      case 1: bytes = 512 * u64{m.below(8)}; break;
      case 2: bytes = 65536; break;
      case 3: bytes = m.next() >> 20; break;
      default: bytes = m.below(1u << 24); break;
    }
    md::at(what, bytes, p.file, p.line, p.col);
  }
  const u64 c0 = m.next() >> 40;
  const u64 c1 = m.below(9);
  const u64 c2 = m.below(3);
  const u64 c3 = m.below(50);
  const u64 c4 = m.below(7);
  g_counts = {c0, c1, c2, c3, c4};
  if (m.below(4) != 0) md::log(kFrames[m.below(7)]);
}

}  // namespace

int gpu_made_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-made") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1000;
  const md::MadeCalls saved = md::made_calls();
  md::set_made_calls(md::MadeCalls{[] { return g_counts; }, [](const std::string& t) { say("D " + t); }});
  md::detail::reset();
  Mix m{0x4057'0604};
  for (u64 c = 0; c < n; ++c) {
    one_case(m, c);
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  md::detail::reset();
  md::set_made_calls(saved);
  return 0;
}
