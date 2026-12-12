// watch.rs in the running program (watch-4): watch::install() sets WatchCalls' real entries (the kernel's memory
// calls, the two vectored handlers registered ahead of the others, finals, texevents, bufobj, heapfeed, on_wine, a
// steady clock, LARP_GUARD_HOT, the log, titleviews' views) and fills
// watch.rs's entries in the tables that ask it: draw's, host_memory's, shadow's copy and safecopy's. Each table is
// read first: the entries others filled are kept. fill_gpu_hooks() gives the runtime's entries (hle::GpuHooks) for
// the switch-on; the Rust layer fills that table until then.
#include "larp/gpu/watch.h"

#include <chrono>
#include <cstdlib>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/bufobj.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/finals.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/safecopy.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/texevents.h"
#include "larp/gpu/titleviews.h"
#include "larp/gpu/watch_install.h"
#include "larp/hle/gpu_hooks.h"

#include <windows.h>

namespace larp::gpu::watch {

namespace {

LONG CALLBACK veh_write(EXCEPTION_POINTERS* info) {
  const EXCEPTION_RECORD* r = info->ExceptionRecord;
  const usize what = r->NumberParameters >= 1 ? r->ExceptionInformation[0] : 0;
  const usize at = r->NumberParameters >= 2 ? r->ExceptionInformation[1] : 0;
  return on_write(static_cast<u32>(r->ExceptionCode), r->NumberParameters, what, at);
}

LONG CALLBACK veh_gap(EXCEPTION_POINTERS* info) {
  const EXCEPTION_RECORD* r = info->ExceptionRecord;
  const usize what = r->NumberParameters >= 1 ? r->ExceptionInformation[0] : 0;
  const usize at = r->NumberParameters >= 2 ? r->ExceptionInformation[1] : 0;
  return on_gap(static_cast<u32>(r->ExceptionCode), r->NumberParameters, what, at);
}

}  // namespace

WatchCalls real_watch_calls() {
  WatchCalls c;
  c.get_write_watch = [](u32 flags, usize base, usize size, usize* found, usize* count, u32* granularity) -> u32 {
    ULONG_PTR n = *count;
    ULONG g = 0;
    const UINT rc = GetWriteWatch(flags, reinterpret_cast<void*>(base), size, reinterpret_cast<void**>(found), &n, &g);
    *count = static_cast<usize>(n);
    *granularity = g;
    return rc;
  };
  c.virtual_query = [](usize at, Region* info) -> usize {
    MEMORY_BASIC_INFORMATION m{};
    const SIZE_T n = VirtualQuery(reinterpret_cast<const void*>(at), &m, sizeof m);
    info->base = reinterpret_cast<usize>(m.BaseAddress);
    info->size = m.RegionSize;
    info->state = m.State;
    info->protect = m.Protect;
    info->type = m.Type;
    return n;
  };
  c.virtual_protect = [](usize at, usize size, u32 protection, u32* old) {
    DWORD was = 0;
    const BOOL ok = VirtualProtect(reinterpret_cast<void*>(at), size, protection, &was);
    *old = was;
    return ok != 0;
  };
  c.add_handler = [](u32 which) { AddVectoredExceptionHandler(1, which == 0 ? veh_write : veh_gap); };
  c.finals_written = [](usize at, usize len, bool copy_back) { finals::written(at, len, copy_back); };
  c.finals_remapped = [](usize at, usize len) { finals::remapped(at, len); };
  c.texevents_ours = [](usize at, usize len) { texevents::ours(at, len); };
  c.bufobj_layer_writes = [](usize at, usize len) { bufobj::layer_writes(at, len); };
  c.heapfeed_layer_wrote = [](usize at, usize len) { heapfeed::layer_wrote(at, len); };
  c.aliases_of_block = [](usize block) { return titleviews::aliases_of_block(block); };
  c.aliases_of_range = [](usize at, usize len, usize fewer_than, void (*f)(void*, usize), void* ctx) {
    titleviews::aliases_of_range(at, len, fewer_than, f, ctx);
  };
  c.views_gone = [](usize at, usize len) { titleviews::views_gone(at, len); };
  c.on_wine = [] { return host::on_wine(); };
  c.env_guard_hot = []() -> std::optional<std::string> {
    char* v = nullptr;
    usize n = 0;
    if (_dupenv_s(&v, &n, "LARP_GUARD_HOT") != 0 || v == nullptr) return std::nullopt;
    std::string s(v);
    std::free(v);
    return s;
  };
  c.now_ns = [] {
    return static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
  };
  c.info = [](const std::string& line) { log_text(Level::Info, "gpu", line); };
  return c;
}

void fill_hooks() {
  draw::DrawHooks d = draw::draw_hooks();
  d.title_memory_reading = reading_by_range;
  d.title_memory_read_done = read_done_by_range;
  draw::set_draw_hooks(d);

  host::MemoryCalls m = host::memory_calls();
  m.watch_writing = writing;
  m.watch_written = written;
  host::set_memory_calls(m);

  shadow::CopyHooks copy = shadow::copy_hooks();
  copy.writes = [](usize from, usize to) -> std::optional<shadow::Writes> {
    auto w = watch::writes(from, to);
    if (!w) return std::nullopt;
    return shadow::Writes{w->first, std::move(w->second)};
  };
  copy.asked = [](usize from, usize to) -> std::optional<shadow::Writes> {
    auto w = watch::asked(from, to);
    if (!w) return std::nullopt;
    return shadow::Writes{w->first, std::move(w->second)};
  };
  copy.opening = [](std::span<const shadow::Range> pieces) {
    std::vector<Run> runs(pieces.begin(), pieces.end());
    watch::opening(runs);
  };
  copy.our_write = [](usize start, usize len, void (*body)(void*), void* ctx) {
    watch::our_write(start, len, [&] { body(ctx); });
  };
  shadow::set_copy_hooks(copy);

  safecopy::SafecopyHooks sc = safecopy::safecopy_hooks();
  sc.title_memory_reading_now = reading_now_by_range;
  sc.title_memory_read_done = read_done_by_range;
  sc.read_only_why = read_only_why;
  safecopy::set_safecopy_hooks(sc);
}

void fill_gpu_hooks(hle::GpuHooks& h) {
  h.kernel_write_begins = [](uptr at, usize len) { kernel_write_begins(at, len); };
  h.kernel_wrote = [](uptr at, usize len) { kernel_wrote(at, len); };
  h.title_memory_reading = [](uptr at, usize len) { reading_by_range(at, len); };
  h.title_memory_read_done = [](uptr at, usize len) { read_done_by_range(at, len); };
  h.title_memory_remapping = [](uptr at, usize len) { remapping_by_range(at, len); };
  h.title_memory_remapping_done = [](uptr at, usize len) { remapping_done_by_range(at, len); };
  h.title_memory_remapped = [](uptr at, usize len) { title_memory_remapped(at, len); };
  h.title_memory_view_again = [](uptr at, usize len) { title_memory_view_again(at, len); };
  h.title_memory_view = [](uptr at, usize len, uptr section, u64 offset) {
    titleviews::title_memory_view(at, len, section, offset);
  };
}

void install() {
  set_watch_calls(real_watch_calls());
  fill_hooks();
}

}  // namespace larp::gpu::watch
