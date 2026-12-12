// refdiff gpu-safecopy <n>: safecopy.rs (gpu/safecopy.h, gpu-mods-a-2)
// against the Rust's lines (gpu-mods-a's harness, src/gpu_safecopy.rs:
// NOT_IN_PLACE, not_in_place, how, NOT_STEP, STEP, Step, step, step_read,
// copy_known, read verbatim). Both sides run the same stand-ins, each saying
// what it is asked and drawing its answer from the case's stream at the ask:
// the handler's installing " in", the routine " cp<len>" (a fault one time in
// eight), regions::in_committed_heap " ch<at>.<len>", watch's
// title_memory_reading_now " rn" (none one time in four) and its end " rd",
// titleviews::shown " sh", watch::read_only_why " ro" (0-3).
// A case: 1-4 operations of a step opened (where none is) or closed, a read,
// or a copy_known, of a range of 0-15 bytes or up to 1 MiB; after each the
// thread's step state " t", and at the case's end the counts by why " N".
// Never two draws in one expression.
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <string>
#include <utility>

#include "larp/gpu/safecopy.h"

using namespace larp;
namespace sc = larp::gpu::safecopy;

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
u32 r(u32 n) { return g_mix.below(n); }

std::string g_said;
template <class... T>
void say(std::format_string<T...> f, T&&... args) {
  g_said += std::format(f, std::forward<T>(args)...);
}

struct Asks {
  void install() { say(" in"); }
  bool copy(u8*, const u8*, usize len) {
    say(" cp{}", len);
    return r(8) != 0;
  }
  bool in_committed_heap(usize at, usize len) {
    say(" ch{:x}.{}", at, len);
    return r(4) == 0;
  }
  bool reading_now(usize, usize) {
    say(" rn");
    return r(4) != 0;
  }
  void read_done(usize, usize) { say(" rd"); }
  bool shown(usize, usize) {
    say(" sh");
    return r(3) == 0;
  }
  u8 read_only_why(usize, usize) {
    say(" ro");
    return static_cast<u8>(r(4));
  }
};

std::pair<usize, usize> place() {
  const u32 hi = r(1 << 16);
  const u32 lo = r(1 << 16);
  const usize at = 0x1'0000'0000ull + (usize{hi} << 16) + usize{lo};
  const u32 k = r(4);
  const usize len = k == 0 ? usize{r(16)} : 1 + usize{r(1 << 20)};
  return {at, len};
}

std::unique_ptr<sc::Step> g_held;

void one_case() {
  Asks a;
  const u32 ops = 1 + r(4);
  for (u32 o = 0; o < ops; ++o) {
    switch (r(6)) {
      case 0:
        if (!g_held) {
          say(" |+s");
          g_held.reset(new sc::Step(sc::step()));
        }
        break;
      case 1:
        say(" |-s");
        g_held.reset();
        break;
      case 2:
      case 3:
      case 4: {
        const auto [at, len] = place();
        u8 dst[1] = {};
        say(" |R");
        const bool done = sc::read_by(a, reinterpret_cast<const u8*>(at), dst, len);
        say(" ={}", done ? 1 : 0);
        break;
      }
      default: {
        const auto [at, len] = place();
        u8 dst[1] = {};
        say(" |K");
        const bool done = sc::copy_known_by(a, reinterpret_cast<const u8*>(at), dst, len);
        say(" ={}", done ? 1 : 0);
        break;
      }
    }
    say(" t{}", static_cast<unsigned>(sc::detail::step_now()));
  }
  say(" N");
  for (const auto& row : sc::not_in_place_counts())
    say(" {}.{}", row[0].load(std::memory_order_relaxed), row[1].load(std::memory_order_relaxed));
}

}  // namespace

int gpu_safecopy_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-safecopy") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  g_mix = Mix{0x5afe'c0b1};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  g_held.reset();
  return 0;
}
