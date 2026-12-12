// wcdemand's real calls (VirtualAlloc/VirtualFree, the clock, queue::presented, regions::is_wc_heap, the vectored
// exception handler, the log) and fill_wcdemand_hooks (gpu-host-g5). See wcdemand.h.
#include "larp/gpu/wcdemand.h"

#include <chrono>
#include <format>
#include <system_error>

#include "larp/core/log.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/regions.h"

#include <windows.h>

namespace larp::gpu::wcdemand {

namespace {

// The handler for an access of the heap outside a live allocation: the page committed and the instruction run
// again, or the search goes on.
LONG CALLBACK outside(EXCEPTION_POINTERS* info) {
  const EXCEPTION_RECORD& r = *info->ExceptionRecord;
  return outside_access(static_cast<i32>(r.ExceptionCode), r.NumberParameters,
                        r.NumberParameters >= 2 ? r.ExceptionInformation[0] : 0,
                        r.NumberParameters >= 2 ? r.ExceptionInformation[1] : 0,
                        reinterpret_cast<uptr>(r.ExceptionAddress))
             ? EXCEPTION_CONTINUE_EXECUTION
             : EXCEPTION_CONTINUE_SEARCH;
}

bool figures_hook(hostmem::WcDemand* out) {
  const std::optional<Figures> f = figures();
  if (!f) return false;
  out->counts = f->counts;
  out->a_frame = f->a_frame;
  return true;
}

}  // namespace

WcCalls real_wc_calls() noexcept {
  WcCalls c;
  c.commit = [](uptr at, usize len, u32 protect) {
    return VirtualAlloc(reinterpret_cast<void*>(at), len, MEM_COMMIT, protect) != nullptr;
  };
  c.decommit = [](uptr at, usize len) {
    // Whole pages of the heap's reservation that no live allocation reaches.
#pragma warning(suppress : 6250)
    VirtualFree(reinterpret_cast<void*>(at), len, MEM_DECOMMIT);
  };
  c.now_ns = []() -> u64 {
    return static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
  };
  c.presented = [] { return queue::presented(); };
  c.is_wc_heap = [](u32 kind, u64 flags, u32 protect) { return regions::is_wc_heap(kind, flags, protect); };
  c.add_handler = [] { AddVectoredExceptionHandler(1, &outside); };
  c.last_error = []() -> std::string {
    const DWORD e = GetLastError();
    return std::format("{} (os error {})", std::system_category().message(static_cast<int>(e)), e);
  };
  c.say = [](Level level, const std::string& text) {
    log_text(level == Level::Error ? larp::Level::Error : larp::Level::Warn, "larp_gpu::wcdemand", text);
  };
  return c;
}

void fill_wcdemand_hooks() noexcept {
  hostmem::HostmemHooks h = hostmem::hostmem_hooks();
  h.wcdemand_figures = &figures_hook;
  hostmem::set_hostmem_hooks(h);
}

}  // namespace larp::gpu::wcdemand
