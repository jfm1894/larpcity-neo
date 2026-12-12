// watch.rs in the running program (watch-4): the guards on real view memory (a section's view, which the kernel
// cannot write-watch), the registered handler taking the title's first write to a guarded block, our writes
// opening the guards first, the journal over write-watched memory, and install()'s wiring of the callers' tables.
#include <cstring>

#include "check.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/safecopy.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/watch.h"
#include "larp/gpu/watch_install.h"
#include "larp/hle/gpu_hooks.h"

#include <windows.h>

using namespace larp;
namespace gw = larp::gpu::watch;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

// The real calls but those into other modules.
gw::WatchCalls kernel_only() {
  gw::WatchCalls c = gw::real_watch_calls();
  c.finals_written = nullptr;
  c.finals_remapped = nullptr;
  c.texevents_ours = nullptr;
  c.bufobj_layer_writes = nullptr;
  c.heapfeed_layer_wrote = nullptr;
  c.on_wine = [] { return false; };
  c.env_guard_hot = []() -> std::optional<std::string> { return std::nullopt; };
  c.info = nullptr;
  return c;
}

u32 protection_of(const void* at) {
  MEMORY_BASIC_INFORMATION m{};
  VirtualQuery(at, &m, sizeof m);
  return m.Protect;
}

bool has_page(const gw::Written& w, usize page, u64 asking) {
  for (const auto& [p, a] : w.second) {
    if (p == page && a == asking) return true;
  }
  return false;
}

}  // namespace

TEST(watch_guards_real_view_memory_and_take_the_first_write) {
  gw::detail::reset_for_tests();
  const gw::WatchCalls before = gw::watch_calls();
  gw::set_watch_calls(kernel_only());
  constexpr usize kBlocks = 4;
  HANDLE section = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0,
                                      static_cast<DWORD>(kBlocks * gw::kBlock), nullptr);
  CK(section != nullptr);
  auto* view = static_cast<u8*>(MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, kBlocks * gw::kBlock));
  CK(view != nullptr);
  const usize base = reinterpret_cast<usize>(view);
  const usize page0 = base / gw::kPage;
  // Not write-watched: guarded, every block reported written, then read-only.
  const auto first = gw::writes(base, base + kBlocks * gw::kBlock);
  CK(first.has_value() && first->first == 1u && first->second.size() == kBlocks);
  CK(protection_of(view) == PAGE_READONLY && protection_of(view + 3 * gw::kBlock) == PAGE_READONLY);
  CK(gw::read_only_why(base, kBlocks * gw::kBlock) == 0);
  // Nothing written since: nothing new.
  const auto second = gw::writes(base, base + kBlocks * gw::kBlock);
  CK(second.has_value() && second->first == 2u && !has_page(*second, page0 + 2, 2));
  // The title's write faults into the handler, which opens the block and lets the write run again.
  view[2 * gw::kBlock + 5] = 0x5a;
  CK(view[2 * gw::kBlock + 5] == 0x5a && protection_of(view + 2 * gw::kBlock) == PAGE_READWRITE);
  CK(gw::read_only_why(base + 2 * gw::kBlock, 1) == 2);
  const auto third = gw::writes(base, base + kBlocks * gw::kBlock);
  CK(third.has_value() && has_page(*third, page0 + 2, 3) && !has_page(*third, page0 + 1, 3));
  CK(protection_of(view + 2 * gw::kBlock) == PAGE_READONLY);
  // Our write opens the block before the bytes go in: no fault, and it reads written.
  gw::our_write(base + gw::kBlock, 16, [&] { std::memset(view + gw::kBlock, 0x11, 16); });
  CK(view[gw::kBlock + 15] == 0x11 && protection_of(view + gw::kBlock) == PAGE_READWRITE);
  const auto fourth = gw::writes(base, base + kBlocks * gw::kBlock);
  CK(fourth.has_value() && has_page(*fourth, page0 + 1, 4) && !has_page(*fourth, page0 + 3, 4));
  // opening: every guarded block given write access back at once.
  const gw::Run all[1] = {{base, kBlocks * gw::kBlock}};
  gw::opening(all);
  CK(protection_of(view) == PAGE_READWRITE && protection_of(view + 3 * gw::kBlock) == PAGE_READWRITE);
  view[3 * gw::kBlock] = 1;
  // The runtime remapped it: forgotten.
  gw::title_memory_remapped(base, kBlocks * gw::kBlock);
  CK(gw::read_only_why(base, gw::kBlock) == 3);
  UnmapViewOfFile(view);
  CloseHandle(section);
  gw::set_watch_calls(before);
  gw::detail::reset_for_tests();
}

TEST(watch_journal_over_write_watched_memory) {
  gw::detail::reset_for_tests();
  const gw::WatchCalls before = gw::watch_calls();
  gw::set_watch_calls(kernel_only());
  constexpr usize kBlocks = 8;
  auto* mem = static_cast<u8*>(
      VirtualAlloc(nullptr, kBlocks * gw::kPage, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE));
  CK(mem != nullptr);
  const usize base = reinterpret_cast<usize>(mem);
  const usize page0 = base / gw::kPage;
  (void)gw::writes(base, base + kBlocks * gw::kPage);
  mem[3 * gw::kPage + 7] = 9;
  const auto w = gw::writes(base, base + kBlocks * gw::kPage);
  CK(w.has_value() && has_page(*w, page0 + 3, w->first) && !has_page(*w, page0 + 4, w->first));
  // One asking for the submission: the journal answers its ranges, our writes told to it.
  mem[6 * gw::kPage] = 1;
  const gw::Run ranges[2] = {{base, base + gw::kPage}, {base + 5 * gw::kPage, base + 7 * gw::kPage}};
  gw::ask_once(ranges);
  CK(gw::kept());
  const auto a = gw::asked(base + 5 * gw::kPage, base + 7 * gw::kPage);
  CK(a.has_value() && has_page(*a, page0 + 6, a->first));
  gw::wrote(base, 10);
  const auto b = gw::asked(base, base + gw::kPage);
  CK(b.has_value() && has_page(*b, page0, b->first) && b->first > a->first);
  CK(!gw::asked(base + 7 * gw::kPage, base + 8 * gw::kPage).has_value());
  gw::ask_once_end();
  CK(!gw::kept() && !gw::asked(base, base + gw::kPage).has_value());
  VirtualFree(mem, 0, MEM_RELEASE);
  gw::set_watch_calls(before);
  gw::detail::reset_for_tests();
}

TEST(watch_install_fills_the_callers_tables) {
  const gw::WatchCalls before = gw::watch_calls();
  const auto d0 = gpu::draw::draw_hooks();
  const auto m0 = gpu::host::memory_calls();
  const auto c0 = gpu::shadow::copy_hooks();
  const auto s0 = gpu::safecopy::safecopy_hooks();
  gw::install();
  CK(gw::watch_calls().get_write_watch != nullptr && gw::watch_calls().add_handler != nullptr);
  CK(gpu::draw::draw_hooks().title_memory_reading != nullptr && gpu::draw::draw_hooks().title_memory_read_done != nullptr);
  CK(gpu::host::memory_calls().watch_writing != nullptr && gpu::host::memory_calls().watch_written != nullptr);
  const auto& c = gpu::shadow::copy_hooks();
  CK(c.writes != nullptr && c.asked != nullptr && c.opening != nullptr && c.our_write != nullptr);
  const auto s = gpu::safecopy::safecopy_hooks();
  CK(s.title_memory_reading_now != nullptr && s.title_memory_read_done != nullptr && s.read_only_why != nullptr);
  // Others' entries kept.
  CK(gpu::draw::draw_hooks().safecopy_copy_known == d0.safecopy_copy_known);
  CK(c.pieces_gpu_written == c0.pieces_gpu_written);
  hle::GpuHooks h;
  gw::fill_gpu_hooks(h);
  CK(h.title_memory_reading != nullptr && h.title_memory_remapping_done != nullptr && h.kernel_wrote != nullptr);
  CK(h.title_memory_view != nullptr && h.title_sleep == nullptr);
  CK(gw::watch_calls().aliases_of_block != nullptr && gw::watch_calls().aliases_of_range != nullptr &&
     gw::watch_calls().views_gone != nullptr);
  gpu::draw::set_draw_hooks(d0);
  gpu::host::set_memory_calls(m0);
  gpu::shadow::set_copy_hooks(c0);
  gpu::safecopy::set_safecopy_hooks(s0);
  gw::set_watch_calls(before);
}
