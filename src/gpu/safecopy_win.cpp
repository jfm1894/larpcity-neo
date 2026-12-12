// safecopy.rs with the system and the layer's modules (gpu-mods-a-2): the vectored handler that sends a fault at
// the routine's copy instruction (safecopy_read.asm) to its failure return, copy_known, read over regions.rs and
// SafecopyHooks, and install(). See gpu/safecopy.h.
#include "larp/gpu/safecopy.h"

#include <mutex>

#include "larp/gpu/draw.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/regions.h"

#include <windows.h>

extern "C" {
// Copies `len` bytes from `src` to `dst`; 0 if done, 1 if a page faulted (part of `dst` may be written).
larp::u32 larp_cpp_read_in_place(larp::u8* dst, const larp::u8* src, larp::usize len);
// The copy instruction, and where a fault in it goes on.
extern const larp::u8 larp_cpp_read_in_place_at;
extern const larp::u8 larp_cpp_read_in_place_fault;
}

namespace larp::gpu::safecopy {

namespace {

LONG CALLBACK on_fault(EXCEPTION_POINTERS* info) {
  const DWORD code = info->ExceptionRecord->ExceptionCode;
  if (code != static_cast<DWORD>(EXCEPTION_ACCESS_VIOLATION) && code != static_cast<DWORD>(EXCEPTION_IN_PAGE_ERROR))
    return EXCEPTION_CONTINUE_SEARCH;
  CONTEXT* context = info->ContextRecord;
  if (context->Rip != reinterpret_cast<DWORD64>(&larp_cpp_read_in_place_at)) return EXCEPTION_CONTINUE_SEARCH;
  // Not expected (the source is known readable, the destination is ours): the kernel reads the range, as it
  // would have.
  context->Rip = reinterpret_cast<DWORD64>(&larp_cpp_read_in_place_fault);
  return EXCEPTION_CONTINUE_EXECUTION;
}

// The handler, first of the process's, once.
void install_handler() {
  static std::once_flag once;
  std::call_once(once, [] { AddVectoredExceptionHandler(1, &on_fault); });
}

bool copy_in_place(u8* dst, const u8* src, usize len) { return larp_cpp_read_in_place(dst, src, len) == 0; }

// What read asks, of regions.rs and SafecopyHooks.
struct Real {
  SafecopyHooks h = safecopy_hooks();
  void install() { install_handler(); }
  bool in_committed_heap(usize at, usize len) { return regions::in_committed_heap(at, len); }
  bool copy(u8* dst, const u8* src, usize len) { return copy_in_place(dst, src, len); }
  bool reading_now(usize at, usize len) { return h.title_memory_reading_now != nullptr && h.title_memory_reading_now(at, len); }
  void read_done(usize at, usize len) {
    if (h.title_memory_read_done != nullptr) h.title_memory_read_done(at, len);
  }
  bool shown(usize at, usize len) { return h.titleviews_shown != nullptr && h.titleviews_shown(at, len); }
  u8 read_only_why(usize at, usize len) { return h.read_only_why != nullptr ? h.read_only_why(at, len) : u8{3}; }
};

}  // namespace

bool copy_known(const u8* src, u8* dst, usize len) noexcept {
  Real a;
  return copy_known_by(a, src, dst, len);
}

bool read(const u8* src, u8* dst, usize len) noexcept {
  Real a;
  return read_by(a, src, dst, len);
}

void install() noexcept {
  draw::DrawHooks d = draw::draw_hooks();
  d.safecopy_copy_known = &copy_known;
  draw::set_draw_hooks(d);
  heapfeed::HeapfeedHooks f = heapfeed::heapfeed_hooks();
  f.safecopy_copy_known = &copy_known;
  heapfeed::set_heapfeed_hooks(f);
  host::MemoryCalls m = host::memory_calls();
  m.safecopy_read = &read;
  m.safecopy_not_in_place = &not_in_place;
  m.safecopy_step_read = &step_read;
  host::set_memory_calls(m);
}

}  // namespace larp::gpu::safecopy
