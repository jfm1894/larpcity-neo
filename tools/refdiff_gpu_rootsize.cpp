// refdiff gpu-rootsize: the C++ rootsize (gpu-host-g7) against rootsize.rs over a stand-in frame number, the same
// driver as the Rust's (seed 0x4057_0608): setters' sizes learned and binds of both kinds at a few addresses, frames
// moving on, some of it on a second thread (each thread carries its own), the setters hooked at some point.
#include <cstdio>
#include <cstdlib>
#include <format>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

#include "larp/gpu/rootsize.h"

using namespace larp;
namespace rz = larp::gpu::rootsize;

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

std::mutex g_mu;
std::string g_out;
void say(const std::string& s) {
  const std::lock_guard lock(g_mu);
  g_out += "  ";
  g_out += s;
  g_out += '\n';
}

u64 g_frame = 0;

u64 address(Mix& m) {
  constexpr u64 kPool[5] = {0, 0x1000, 0x2000, 0xffff'0000'1000, 0x3000};
  return m.below(8) == 0 ? m.next() : kPool[m.below(5)];
}
u64 size(Mix& m) {
  switch (m.below(4)) {
    case 0: return 0;
    case 1: return 64;
    default: return m.below(1u << 20);
  }
}

void op(Mix& m, bool other) {
  const char* const who = other ? "o " : "";
  switch (m.below(10)) {
    case 0:
      if (m.below(40) == 0) {
        rz::hooked();
        say(std::format("{}hooked", who));
      }
      break;
    case 1:
    case 2:
    case 3: {
      const bool compute = m.below(2) == 1;
      const u64 a = address(m);
      const u64 s = size(m);
      rz::learned(compute, a, s);
      say(std::format("{}learned {} {:x} {}", who, compute ? 1 : 0, a, s));
      break;
    }
    case 4:
    case 5:
    case 6: {
      const bool compute = m.below(2) == 1;
      const bool uav = m.below(5) == 0;
      const u32 slot = m.below(8);
      const u64 a = address(m);
      const std::optional<u64> got = rz::bound(compute, uav, slot, a);
      say(std::format("{}bound {} {} {} {:x} -> {}", who, compute ? 1 : 0, uav ? 1 : 0, slot, a,
                      got ? std::to_string(*got) : std::string("-")));
      break;
    }
    case 7: g_frame += m.below(3); break;
    case 8: g_frame += 1; break;
    default: {
      if (other) break;
      const u32 n = 1 + m.below(4);
      std::thread t([&m, n] {
        for (u32 i = 0; i < n; ++i) op(m, true);
      });
      t.join();
      break;
    }
  }
}

}  // namespace

int gpu_rootsize_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-rootsize") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1000;
  const rz::RootsizeCalls saved = rz::rootsize_calls();
  rz::set_rootsize_calls(rz::RootsizeCalls{[] { return g_frame; }});
  rz::detail::reset();
  g_frame = 0;
  Mix m{0x4057'0608};
  for (u64 c = 0; c < n; ++c) {
    say(std::format("{}: frame {}", c, g_frame));
    const u32 ops = 1 + m.below(12);
    for (u32 i = 0; i < ops; ++i) op(m, false);
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  rz::detail::reset();
  rz::set_rootsize_calls(saved);
  return 0;
}
