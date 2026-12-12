// Port of larp-gpu titleviews.rs (rel-src 06c7b857), the release's code.
//
// The title's views of its physical pages, as the runtime maps them (hle xmem: each allocation of physical pages
// a section, each mapping a view of consecutive pages of it): which title memory views show now (`shown`, what
// makes a range readable in place) and which other addresses show the same bytes (`aliases_of_block`,
// `aliases_of_range`, for watch.rs's write guards). The title maps the same physical pages at more than one
// address (a video decoder's planes: once for the card, once 0x600000000 lower for the decoder), and the guards
// must guard every address a block shows at.
//
// The one outside call, watch::views_mapped after a view is mapped, is a `TitleviewsCalls` entry; install() sets
// it and fills titleviews.rs's entries in safecopy's and heapfeed's tables (watch's are in its real_watch_calls()).
#pragma once

#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::titleviews {

// The unit of the index by section bytes: the write guards' block.
inline constexpr usize kAliasBlock = usize{64} << 10;

struct TitleviewsCalls {
  // watch::views_mapped(at, len): blocks guarded at other addresses of these bytes are noted written.
  void (*views_mapped)(usize at, usize len) = nullptr;
};
[[nodiscard]] TitleviewsCalls titleviews_calls() noexcept;
void set_titleviews_calls(const TitleviewsCalls& calls) noexcept;

// The other addresses (block starts) whose views show the same section bytes as the block at `block` (a block
// start), if a view holds it; in address order.
[[nodiscard]] std::vector<usize> aliases_of_block(usize block);
// For each block of [at, at + len) (block starts, from the one `at` lies in): the other addresses that show its
// bytes, as aliases_of_block gives them, where they are fewer than `fewer_than` (else none), each given to
// `each(ctx, address)`. Called under the views' lock.
void aliases_of_range(usize at, usize len, usize fewer_than, void (*each)(void*, usize), void* ctx);
template <class F>
void aliases_of_range(usize at, usize len, usize fewer_than, F&& each) {
  aliases_of_range(at, len, fewer_than, [](void* c, usize a) { (*static_cast<F*>(c))(a); }, &each);
}
// The runtime mapped [at, at + len) as a view of `section` from `offset` on. Call after title_memory_remapped of
// the range.
void title_memory_view(usize at, usize len, usize section, u64 offset);
// What [at, at + len) showed is gone: the views that touch it are forgotten.
void views_gone(usize at, usize len);
// Whether views the runtime mapped show every byte of [at, at + len) now. Holds only while the caller excludes
// changes of the mapping over the range (watch's title_memory_reading_now).
[[nodiscard]] bool shown(usize at, usize len);

// Sets TitleviewsCalls' real entry and safecopy's and heapfeed's titleviews_shown, each table read first
// (titleviews_win.cpp, Windows).
void install();

namespace detail {
// Forgets every view (tests and the refdiff).
void reset_for_tests();
// The views (at, bytes, section, offset) and the index ((section, offset), addresses), in order.
struct View {
  usize at, bytes, section;
  u64 offset;
};
struct Shown {
  usize section;
  u64 offset;
  std::vector<usize> at;
};
[[nodiscard]] std::vector<View> views_for_tests();
[[nodiscard]] std::vector<Shown> index_for_tests();
}  // namespace detail

}  // namespace larp::gpu::titleviews
