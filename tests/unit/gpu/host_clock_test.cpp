// host.rs's clock and RAM statics (gpu/host_clock.h, gpu-switch G1): the
// clock from its first call, the coarse clock only moving on, moments and
// how long ago they were, a note stored only when it changes, the RAM floor
// read once, the RAM gate, and fill_clock_hooks() setting its own entries of
// shadow's tables only. Every table replaced is put back. The refdiff mode
// gpu-host-clock runs the same against the Rust's lines.
#include <atomic>
#include <optional>
#include <string>

#include "check.h"
#include "larp/gpu/host_clock.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

using namespace larp;
namespace hc = larp::gpu::host;
namespace sh = larp::gpu::shadow;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

u64 g_ns = 0;
u64 g_frames = 0;
bool g_ok = true;
u64 g_avail = 0;
int g_env_reads = 0;
std::optional<std::string> g_var;

hc::ClockCalls stand_ins() {
  hc::ClockCalls c;
  c.instant_ns = [] { return g_ns; };
  c.frame = [] { return g_frames; };
  c.memory_status = [](u64* avail) {
    if (!g_ok) return false;
    *avail = g_avail;
    return true;
  };
  c.env = [](const char*) {
    ++g_env_reads;
    return g_var;
  };
  return c;
}

// Puts the clock's table and statics back at the end of a test.
struct Restore {
  hc::ClockCalls calls = hc::clock_calls();
  ~Restore() {
    hc::set_clock_calls(calls);
    hc::detail::reset_clock_for_tests();
  }
};

}  // namespace

TEST(gpu_host_clock_now_ms_and_the_coarse_clock) {
  Restore restore;
  hc::set_clock_calls(stand_ins());
  hc::detail::reset_clock_for_tests();
  g_ns = 5'000'000'000ull;
  g_frames = 0;
  CK(hc::now_ms() == 0);  // the start is the first call
  g_ns += 1'999'999;      // milliseconds truncate
  CK(hc::now_ms() == 1);
  CK(hc::detail::coarse_ms() == 0);
  // Not moved yet: moment reads the clock itself.
  g_ns += 250'000'000;  // 251 ms
  CK(hc::moment() == 2);
  hc::tick();
  CK(hc::detail::coarse_ms() == 251);
  g_ns += 1'000'000'000;  // the clock moves on, the coarse clock does not until a tick
  g_frames = 3;
  CK(hc::moment() == ((u64{3} << 32) | 2));
  hc::tick();
  CK(hc::moment() == ((u64{3} << 32) | 12));
}

TEST(gpu_host_clock_note_used_and_long_ago) {
  Restore restore;
  hc::set_clock_calls(stand_ins());
  hc::detail::reset_clock_for_tests();
  g_ns = 0;
  g_frames = 10;
  std::atomic<u64> used{0};
  hc::note_used(used);
  CK(used.load() == (u64{10} << 32));
  // 3 s and 2 frames later: long ago for 3,000 ms and 2 frames, not for 3,100 ms or 3 frames.
  g_ns += 3'000'000'000ull;
  g_frames += 2;
  CK(hc::long_ago(used.load(), 3000, 2));
  CK(!hc::long_ago(used.load(), 3100, 2));
  CK(!hc::long_ago(used.load(), 3000, 3));
  hc::note_used(used);
  CK(used.load() == ((u64{12} << 32) | 30));
  // A moment ahead of now is not long ago (saturating).
  CK(!hc::long_ago((u64{20} << 32) | 99, 0, 1));
  CK(hc::long_ago((u64{20} << 32) | 99, 0, 0));
}

TEST(gpu_host_clock_ram_floor_read_once_and_the_gate) {
  Restore restore;
  hc::set_clock_calls(stand_ins());
  hc::detail::reset_clock_for_tests();
  g_env_reads = 0;
  g_var = "512";
  g_ok = true;
  g_avail = u64{600} << 20;
  CK(hc::available_physical_ram() == std::optional<u64>(u64{600} << 20));
  CK(hc::host_ram_ok());
  g_avail = u64{511} << 20;
  CK(!hc::host_ram_ok());
  // Read once: a later value is not seen.
  g_var = "0";
  CK(!hc::host_ram_ok() && hc::host_ram_floor_mb() == 512 && g_env_reads == 1);
  // RAM that cannot be asked counts as room.
  g_ok = false;
  CK(!hc::available_physical_ram() && hc::host_ram_ok());
  hc::detail::reset_clock_for_tests();
  g_var.reset();
  CK(hc::host_ram_floor_mb() == 768 && g_env_reads == 2);
}

TEST(gpu_host_clock_fill_clock_hooks_sets_its_own_entries) {
  Restore restore;
  const sh::LookupHooks lookup_saved = sh::lookup_hooks();
  const sh::CopyHooks copy_saved = sh::copy_hooks();
  hc::set_clock_calls(stand_ins());
  hc::detail::reset_clock_for_tests();
  // Another's entry stays.
  sh::LookupHooks before = lookup_saved;
  before.say = [](const std::string&) {};
  before.host_ram_ok = nullptr;
  sh::set_lookup_hooks(before);
  hc::fill_clock_hooks();
  const sh::LookupHooks& l = sh::lookup_hooks();
  const sh::CopyHooks& c = sh::copy_hooks();
  CK(l.say == before.say);
  CK(l.host_ram_ok != nullptr && l.note_used != nullptr && l.long_ago != nullptr && l.ram_idle_ms != nullptr &&
     l.now_ms != nullptr);
  CK(c.moment != nullptr && c.note_used != nullptr);
  g_ns = 0;
  g_frames = 7;
  g_ok = true;
  g_avail = u64{3} << 30;
  CK(l.ram_idle_ms() == 5000);
  CK(c.moment() == (u64{7} << 32));
  std::atomic<u64> used{0};
  l.note_used(used);
  CK(used.load() == (u64{7} << 32) && !l.long_ago(used.load(), 0, 1));
  sh::set_lookup_hooks(lookup_saved);
  sh::set_copy_hooks(copy_saved);
}
