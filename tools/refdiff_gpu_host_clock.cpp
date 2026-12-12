// refdiff gpu-host-clock <n>: host.rs's clock and RAM statics (gpu/host_clock.h, gpu-switch G1) against the Rust's
// lines (gpu-switch's crate rs/, src/gpu_host_clock.rs: now_ms, COARSE_MS, tick, moment, note_used, long_ago,
// available_physical_ram, ram_idle_ms, host_ram_floor_mb/_from, host_ram_ok_for, host_ram_ok verbatim). Both sides
// run the same stand-ins, each saying what it is asked: the clock " in" (nanoseconds the driver moves), the frame
// count " fr", GlobalMemoryStatusEx " ms" (fails in one of 8 asks), the variable " ev<name>" (set once at the start,
// read once by the first host_ram_ok). One process-wide run, as the statics are: the clock's start, the coarse clock
// and the floor are set by the first case that reaches them. Never two draws in one expression.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <optional>
#include <string>

#include "larp/gpu/host_clock.h"
#include "larp/gpu/host_pure.h"

using namespace larp;
namespace hc = larp::gpu::host;

namespace {

struct Mix {
  u64 s;
  u64 next() {
    s += 0x9e37'79b9'7f4a'7c15ull;
    u64 z = s;
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

std::string g_said;
u64 g_clock_ns = 0;
u64 g_frame = 0;
bool g_mem_ok = true;
u64 g_avail = 0;
std::optional<std::string> g_floor_var;

u64 instant_ns() {
  g_said += " in";
  return g_clock_ns;
}
u64 frame() {
  g_said += " fr";
  return g_frame;
}
bool memory_status(u64* avail) {
  g_said += " ms";
  if (!g_mem_ok) return false;
  *avail = g_avail;
  return true;
}
std::optional<std::string> env(const char* name) {
  g_said += std::format(" ev{}", name);
  return g_floor_var;
}

std::atomic<u64> g_used[4];

void one_case(Mix& m) {
  const u32 steps = 1 + m.below(6);
  for (u32 j = 0; j < steps; ++j) {
    const u32 what = m.below(9);
    g_said += std::format(" *{}", what);
    switch (what) {
      case 0: {
        const u64 ms = m.below(3000);
        const u64 ns = m.below(1'000'000);
        g_clock_ns += ms * 1'000'000 + ns;
        break;
      }
      case 1: {
        const u64 by = m.below(3);
        g_frame += by;
        break;
      }
      case 2:
        hc::tick();
        g_said += std::format(" c{}", hc::detail::coarse_ms());
        break;
      case 3: {
        const u64 now = hc::moment();
        g_said += std::format(" m{:x}", now);
        break;
      }
      case 4: {
        const usize i = m.below(4);
        hc::note_used(g_used[i]);
        g_said += std::format(" u{}:{:x}", i, g_used[i].load());
        break;
      }
      case 5: {
        const usize i = m.below(4);
        const u64 ms = m.below(20'000);
        const u64 frames = m.below(6);
        const u64 then = g_used[i].load();
        g_said += std::format(" a{}", hc::long_ago(then, ms, frames) ? 1 : 0);
        break;
      }
      case 6: {
        const bool ok = m.below(8) != 0;
        const u64 mib = m.below(8192);
        g_mem_ok = ok;
        g_avail = mib << 20;
        const std::optional<u64> avail = hc::available_physical_ram();
        g_said += avail ? std::format(" r{}", *avail) : std::string(" r-");
        g_said += std::format(" i{}", hc::ram_idle_ms(hc::available_physical_ram()));
        break;
      }
      case 7: g_said += std::format(" k{}", hc::host_ram_ok() ? 1 : 0); break;
      default: g_said += std::format(" n{}", hc::now_ms()); break;
    }
  }
}

}  // namespace

int gpu_host_clock_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-host-clock") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  const hc::ClockCalls saved = hc::clock_calls();
  hc::ClockCalls c;
  c.instant_ns = instant_ns;
  c.frame = frame;
  c.memory_status = memory_status;
  c.env = env;
  hc::set_clock_calls(c);
  hc::detail::reset_clock_for_tests();
  Mix m{0x61c1'0c4a};
  switch (m.below(6)) {
    case 0: g_floor_var.reset(); break;
    case 1: g_floor_var = "512"; break;
    case 2: g_floor_var = " 0 "; break;
    case 3: g_floor_var = "soon"; break;
    case 4: g_floor_var = "4096"; break;
    default: g_floor_var = "99999999999"; break;
  }
  const u64 start = m.below(1000);
  g_clock_ns = start * 1'000'000'007ull;
  for (u64 k = 0; k < n; ++k) {
    g_said.clear();
    one_case(m);
    std::printf("%llu:%s\n", static_cast<unsigned long long>(k), g_said.c_str());
  }
  hc::set_clock_calls(saved);
  hc::detail::reset_clock_for_tests();
  return 0;
}
