// refdiff gpu-titleviews <n>: titleviews.rs (gpu/titleviews.h) against the Rust's (refdiff-rs gpu_titleviews.rs,
// the same lines verbatim, the same driver). Each case: the views forgotten one time in three, then 1-24 asks drawn
// from one stream (views mapped " V", gone " G", a block's aliases " B", a range's " A" under one of seven bounds,
// shown " S"; watch::views_mapped said " vm"), then every view and the whole index by section bytes. Addresses at
// blocks, pages and bytes of 48 blocks, at the alias 0x600000000 lower, and near the top of the address space.
#include <cstdio>
#include <cstdlib>
#include <format>
#include <string>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/titleviews.h"

namespace {

using namespace larp;
namespace tv = larp::gpu::titleviews;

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

constexpr usize kBase = 0x7400'0000'0000;
constexpr usize kB = tv::kAliasBlock;
constexpr usize kMax = ~usize{0};
constexpr usize kFewer[7] = {0, 1, 2, 3, 4, 64, kMax};

usize addr(bool high_ok) {
  const u32 kind = g_mix.below(16);
  if (high_ok && kind == 15) {
    const usize blocks = g_mix.below(4);
    const usize low = g_mix.below(0x1000);
    return kMax - 1 - blocks * kB - low;
  }
  const usize block = g_mix.below(48);
  if (kind <= 8) return kBase + block * kB;
  if (kind == 9 || kind == 10) {
    const usize page = g_mix.below(16);
    return kBase + block * kB + page * 0x1000;
  }
  if (kind == 11) {
    const usize byte = g_mix.below(static_cast<u32>(kB));
    return kBase + block * kB + byte;
  }
  return kBase - 0x6'0000'0000 + block * kB;
}

usize length() {
  const u32 kind = g_mix.below(8);
  if (kind == 0) return 0;
  if (kind == 1) return 1 + usize{g_mix.below(0x3000)};
  if (kind <= 5) return (1 + usize{g_mix.below(12)}) * kB;
  if (kind == 6) {
    const usize blocks = 1 + usize{g_mix.below(12)};
    const usize pages = g_mix.below(4);
    return blocks * kB + pages * 0x1000;
  }
  return (1 + usize{g_mix.below(64)}) * kB;
}

void say_list(const std::vector<usize>& list) {
  g_said += '[';
  for (usize i = 0; i < list.size(); ++i) {
    if (i > 0) g_said += ',';
    g_said += std::format("{:x}", list[i]);
  }
  g_said += ']';
}

void views_mapped(usize at, usize len) { g_said += std::format(" vm{:x},{:x}", at, len); }

void one_case() {
  const u32 reset = g_mix.below(3);
  if (reset == 0) {
    tv::detail::reset_for_tests();
    g_said += " R";
  }
  const u32 ops = 1 + g_mix.below(24);
  for (u32 k = 0; k < ops; ++k) {
    const u32 op = g_mix.below(12);
    if (op <= 3) {
      const usize at = addr(false);
      // A view is never empty (shown would not end on one).
      usize len = length();
      if (len < 1) len = 1;
      const usize section = 0x5ec0 + usize{g_mix.below(3)};
      const u32 kind = g_mix.below(4);
      const u64 blocks = g_mix.below(32);
      u64 offset = blocks * kB;
      if (kind == 3) {
        const u64 pages = g_mix.below(16);
        offset = blocks * kB + pages * 0x1000;
      }
      g_said += std::format(" V{:x},{:x},{:x},{:x}", at, len, section, offset);
      tv::title_memory_view(at, len, section, offset);
    } else if (op == 4) {
      const usize at = addr(true);
      const u32 big = g_mix.below(16);
      const usize len = big == 0 ? kMax : 1 + length();
      g_said += std::format(" G{:x},{:x}", at, len);
      tv::views_gone(at, len);
    } else if (op == 5 || op == 6) {
      const usize at = addr(true);
      const u32 aligned = g_mix.below(4);
      const usize block = aligned == 0 ? at : at / kB * kB;
      g_said += std::format(" B{:x}=", block);
      say_list(tv::aliases_of_block(block));
    } else if (op <= 9) {
      const usize at = addr(true);
      const u32 big = g_mix.below(16);
      const usize len = big == 0 && at > kMax / 2 ? kMax : length();
      const usize fewer_than = kFewer[g_mix.below(7)];
      std::vector<usize> out;
      tv::aliases_of_range(at, len, fewer_than, [&](usize a) { out.push_back(a); });
      g_said += std::format(" A{:x},{:x},{:x}=", at, len, fewer_than);
      say_list(out);
    } else {
      const usize at = addr(false);
      const usize len = length();
      const bool s = tv::shown(at, len);
      g_said += std::format(" S{:x},{:x}={}", at, len, s ? 1 : 0);
    }
  }
  const auto views = tv::detail::views_for_tests();
  g_said += std::format(" |{}", views.size());
  for (const auto& v : views) g_said += std::format(" {:x}:{:x}:{:x}:{:x}", v.at, v.bytes, v.section, v.offset);
  const auto index = tv::detail::index_for_tests();
  g_said += std::format(" |{}", index.size());
  for (const auto& e : index) {
    g_said += std::format(" {:x}:{:x}=", e.section, e.offset);
    say_list(e.at);
  }
}

}  // namespace

int gpu_titleviews_run(int argc, char** argv) {
  if (argc < 3 || std::string(argv[1]) != "gpu-titleviews") return -1;
  const u64 n = std::strtoull(argv[2], nullptr, 10);
  const tv::TitleviewsCalls before = tv::titleviews_calls();
  tv::TitleviewsCalls c;
  c.views_mapped = views_mapped;
  tv::set_titleviews_calls(c);
  tv::detail::reset_for_tests();
  g_mix.s = 0x7171'e5e5;
  for (u64 k = 0; k < n; ++k) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(k), g_said.c_str());
  }
  tv::detail::reset_for_tests();
  tv::set_titleviews_calls(before);
  return 0;
}
