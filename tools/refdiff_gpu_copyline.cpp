// refdiff gpu-copyline: the C++ copy_line (gpu-host-g10) against host.rs's (1047-1080) over list_pools()'s counters
// and a stand-in cardzones::times, the same driver as the Rust's (seed 0x4057_060a): counts added, sometimes none,
// then the line at frames from none to 299, at info or debug.
#include <cstdio>
#include <cstdlib>
#include <format>
#include <string>
#include <string_view>

#include "larp/gpu/host_lists.h"
#include "larp/gpu/meter_wiring.h"

using namespace larp;
namespace gh = larp::gpu::host;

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

bool g_times = false;
constexpr f64 kFrames[6] = {1.0, 60.0, 299.0, 0.5, 7.25, 0.0};

void one_case(Mix& m, u64 c) {
  say(std::format("{}:", c));
  gh::ListPools& p = gh::list_pools();
  const u32 rounds = 1 + m.below(3);
  for (u32 r = 0; r < rounds; ++r) {
    const bool zero = m.below(4) == 0;
    for (usize i = 0; i < 2 * gh::kCopyClasses + 2; ++i) {
      u64 v = 0;
      if (zero || m.below(3) == 0) v = 0;
      else if (m.below(2) == 0) v = m.below(100);
      else v = m.next() >> 24;
      p.copy_counts[i].fetch_add(v, std::memory_order_relaxed);
    }
    for (usize i = 0; i < 2; ++i) {
      const u64 v = zero || m.below(2) == 0 ? 0 : m.below(50);
      p.copy_waits[i].fetch_add(v, std::memory_order_relaxed);
    }
    if (m.below(3) != 0) {
      g_times = m.below(2) == 1;
      const f64 frames = m.below(5) == 0 ? static_cast<f64>(m.below(1000)) / 8.0 : kFrames[m.below(6)];
      say(std::format("line {}", frames));
      gh::copy_line(frames);
    }
  }
}

}  // namespace

int gpu_copyline_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-copyline") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1000;
  const gh::CopyLineCalls saved = gh::copy_line_calls();
  gh::set_copy_line_calls(gh::CopyLineCalls{[] { return g_times; }, [](bool info, const std::string& t) {
                                              say((info ? "I " : "D ") + t);
                                            }});
  gh::ListPools& p = gh::list_pools();
  for (auto& x : p.copy_counts) x.store(0);
  for (auto& x : p.copy_waits) x.store(0);
  Mix m{0x4057'060a};
  for (u64 c = 0; c < n; ++c) {
    one_case(m, c);
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  for (auto& x : p.copy_counts) x.store(0);
  for (auto& x : p.copy_waits) x.store(0);
  gh::set_copy_line_calls(saved);
  return 0;
}
