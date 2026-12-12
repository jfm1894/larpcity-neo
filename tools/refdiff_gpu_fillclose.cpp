// refdiff gpu-fillclose <n>: fillclose.rs's AtClose (gpu/fillclose.h, gpu-mods-a-5) against the Rust's lines
// (gpu-mods-a's harness, src/gpu_fillclose.rs: AtClose's struct and impl and host.rs's Reuse for Vec verbatim). Both
// sides run the same stand-ins, each saying what it is asked and drawing its answer from the case's stream at the
// ask: regions::in_execute_read " x<at>.<len>" (true three times in four), safecopy::step's scope " s(" ... " )",
// host::copy_mapped " c<dst>.<src>.<len>.<title_dst>".
// Three lists' AtClose live over the whole run. A case: 1-6 operations on one of them: hold (a fill from a
// FillTable view half the time, else from any of the six; sources at the top of the address space one time in
// eight; 0, 16-4096 or up to 1 MiB bytes) " |H", run closed or not " |R", reuse " |U", is_empty " |E", one time in
// 256 a bulk of 16,000 holds " |B" (so a reuse lets the capacity go), a fresh AtClose " |N"; at the case's end each
// list's fills' count and a sum of them in order " L". Never two draws in one expression.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <string>
#include <string_view>
#include <utility>

#include "larp/gpu/fillclose.h"

using namespace larp;
namespace fc = larp::gpu::fillclose;
using larp::gpu::list::StepFrom;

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

constexpr std::array<StepFrom, 6> kFroms{StepFrom::CopyRegion, StepFrom::CopyResource, StepFrom::FillTable,
                                          StepFrom::FillRoot,   StepFrom::FillUpload,   StepFrom::FillFootprint};

fc::FillcloseCalls stand_ins() {
  fc::FillcloseCalls c;
  c.in_execute_read = [](usize at, usize len) {
    say(" x{:x}.{}", at, len);
    return r(4) != 0;
  };
  c.stepped = [](void (*body)(void*), void* context) {
    say(" s(");
    body(context);
    say(" )");
  };
  c.copy_mapped = [](u8* dst, const u8* src, usize len, bool title_dst) {
    say(" c{:x}.{:x}.{}.{}", reinterpret_cast<usize>(dst), reinterpret_cast<usize>(src), len, title_dst ? 1 : 0);
  };
  return c;
}

void one_case(std::array<fc::AtClose, 3>& lists) {
  const u32 ops = 1 + r(6);
  for (u32 o = 0; o < ops; ++o) {
    const usize k = r(3);
    const u32 op = r(16);
    if (op < 8) {
      const u32 page = r(1 << 20);
      const usize dst = usize{page} * 256;
      const u32 kind = r(8);
      usize src = 0;
      if (kind == 0) {
        const u32 hi = r(1 << 16);
        src = ~usize{0} - hi;
      } else {
        const u32 p = r(1 << 24);
        src = usize{p} * 16;
      }
      const u32 lk = r(8);
      usize len = 0;
      if (lk == 0) {
        len = 0;
      } else if (lk < 6) {
        const u32 n = r(256);
        len = 16 * (1 + usize{n});
      } else {
        const u32 n = r(1 << 20);
        len = 1 + usize{n};
      }
      StepFrom from = StepFrom::FillTable;
      if (r(2) != 0) {
        const u32 i = r(6);
        from = kFroms[i];
      }
      say(" |H{}.{:x}.{:x}.{}.{}", k, dst, src, len, static_cast<u32>(from));
      const bool held = lists[k].hold(dst, src, len, from);
      say(" ={}", held ? 1 : 0);
    } else if (op < 11) {
      const bool closed = r(2) == 0;
      say(" |R{}.{}", k, closed ? 1 : 0);
      lists[k].run(closed);
    } else if (op == 11) {
      say(" |U{}", k);
      lists[k].reuse();
    } else if (op == 12) {
      say(" |E{}={}", k, lists[k].is_empty() ? 1 : 0);
    } else if (op == 13) {
      if (r(256) == 0) {
        say(" |B{}", k);
        for (usize i = 0; i < 16000; ++i) (void)lists[k].hold(i * 256, 0x1000 + i * 16, 16, StepFrom::FillTable);
      }
    } else {
      say(" |N{}", k);
      lists[k] = fc::AtClose{};
    }
  }
  for (usize k = 0; k < lists.size(); ++k) {
    u64 sum = 0;
    for (const fc::Fill& f : lists[k].fills()) {
      for (const usize v : {f.dst, f.src, f.len}) sum = sum * 31 + v;
    }
    say(" L{}:{}.{:x}", k, lists[k].fills().size(), sum);
  }
}

}  // namespace

int gpu_fillclose_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-fillclose") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  const fc::FillcloseCalls saved = fc::fillclose_calls();
  fc::set_fillclose_calls(stand_ins());
  g_mix = Mix{0xf111'c105};
  std::array<fc::AtClose, 3> lists;
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case(lists);
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  fc::set_fillclose_calls(saved);
  return 0;
}
