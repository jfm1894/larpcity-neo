// titleviews.rs's tests (a range gives what its blocks give; a range no view holds has no aliases), shown and
// views_gone, and install()'s wiring (Windows).
#include <vector>

#include "check.h"
#include "larp/gpu/titleviews.h"
#if defined(_WIN32)
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/safecopy.h"
#endif

using namespace larp;
namespace tv = larp::gpu::titleviews;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

constexpr usize kB = tv::kAliasBlock;

// What aliases_of_range gives, as the blocks' own answers would.
std::vector<usize> by_block(usize at, usize len, usize fewer_than) {
  std::vector<usize> out;
  for (usize b = at / kB; b < (at + len + kB - 1) / kB; ++b) {
    const std::vector<usize> aliases = tv::aliases_of_block(b * kB);
    if (aliases.size() < fewer_than) out.insert(out.end(), aliases.begin(), aliases.end());
  }
  return out;
}

std::vector<usize> by_range(usize at, usize len, usize fewer_than) {
  std::vector<usize> out;
  tv::aliases_of_range(at, len, fewer_than, [&](usize a) { out.push_back(a); });
  return out;
}

// Maps without telling the write guards.
struct Quiet {
  tv::TitleviewsCalls before = tv::titleviews_calls();
  Quiet() {
    tv::set_titleviews_calls({});
    tv::detail::reset_for_tests();
  }
  ~Quiet() {
    tv::detail::reset_for_tests();
    tv::set_titleviews_calls(before);
  }
};

}  // namespace

TEST(titleviews_a_range_gives_what_its_blocks_give) {
  Quiet q;
  const usize section = 0x5ec7'1001, base = 0x7400'0000'0000;
  tv::title_memory_view(base, 8 * kB, section, 0);
  tv::title_memory_view(base + 16 * kB, 8 * kB, section, 4 * kB);
  tv::title_memory_view(base + 30 * kB + 0x1000, 2 * kB, section, 0);
  for (usize i = 0; i < 5; ++i) tv::title_memory_view(base + (40 + i) * kB, kB, section, 2 * kB);
  const usize ranges[][2] = {{base, 8 * kB}, {base + 16 * kB, 8 * kB}, {base + 4 * kB + 0x10, 20 * kB}, {base, 46 * kB},
                             {base + 29 * kB, 3 * kB}};
  for (const auto& r : ranges) {
    for (const usize fewer_than : {usize{5}, usize{6}, usize{64}}) {
      CK(by_range(r[0], r[1], fewer_than) == by_block(r[0], r[1], fewer_than));
    }
  }
  std::vector<usize> want;
  for (usize i = 4; i < 8; ++i) want.push_back(base + i * kB);
  CK(by_range(base + 16 * kB, 4 * kB, 64) == want);
}

TEST(titleviews_a_range_no_view_holds_has_no_aliases) {
  Quiet q;
  CK(by_range(0x7500'0000'0000, 8 * kB, 64).empty());
}

TEST(titleviews_shown_and_gone) {
  Quiet q;
  const usize base = 0x7600'0000'0000;
  tv::title_memory_view(base, 2 * kB, 7, 0);
  tv::title_memory_view(base + 2 * kB, kB, 7, 2 * kB);
  tv::title_memory_view(base + 4 * kB, kB, 7, 0);
  CK(tv::shown(base, 3 * kB) && tv::shown(base + kB + 5, 0) && !tv::shown(base, 4 * kB));
  CK(tv::aliases_of_block(base + 4 * kB) == std::vector<usize>{base});
  tv::views_gone(base + kB, 1);
  CK(!tv::shown(base, 1) && tv::shown(base + 2 * kB, kB) && tv::aliases_of_block(base + 4 * kB).empty());
  CK(tv::detail::index_for_tests().size() == 2);
  tv::views_gone(base, 8 * kB);
  CK(tv::detail::views_for_tests().empty() && tv::detail::index_for_tests().empty());
}

#if defined(_WIN32)
TEST(titleviews_install_fills_the_callers_tables) {
  const tv::TitleviewsCalls t0 = tv::titleviews_calls();
  const auto s0 = gpu::safecopy::safecopy_hooks();
  const auto h0 = gpu::heapfeed::heapfeed_hooks();
  tv::install();
  CK(tv::titleviews_calls().views_mapped != nullptr);
  CK(gpu::safecopy::safecopy_hooks().titleviews_shown == &tv::shown);
  CK(gpu::heapfeed::heapfeed_hooks().titleviews_shown == &tv::shown);
  // Others' entries kept.
  CK(gpu::safecopy::safecopy_hooks().read_only_why == s0.read_only_why);
  gpu::safecopy::set_safecopy_hooks(s0);
  gpu::heapfeed::set_heapfeed_hooks(h0);
  tv::set_titleviews_calls(t0);
}
#endif
