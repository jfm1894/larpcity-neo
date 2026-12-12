// made's real calls (heaps::counts, the log) and fill_made_hooks (gpu-host-g4). See made.h.
#include "larp/gpu/made.h"

#include "larp/core/log.h"
#include "larp/gpu/allocators.h"
#include "larp/gpu/heaps.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_lists.h"
#include "larp/gpu/host_scratch.h"
#include "larp/gpu/rt_ready.h"
#include "larp/gpu/texheap.h"

namespace larp::gpu::made {

namespace {

void made_at(const char* what, u64 bytes, const std::source_location& caller) {
  at(what, bytes, caller.file_name(), caller.line(), caller.column());
}

}  // namespace

MadeCalls real_made_calls() noexcept {
  MadeCalls c;
  c.heaps_counts = [] { return heaps::counts(); };
  c.debug = [](const std::string& text) { log_text(larp::Level::Debug, "larp_gpu::made", text); };
  return c;
}

void fill_made_hooks() noexcept {
  allocators::AllocatorsHooks a = allocators::allocators_hooks();
  a.made_at = &made_at;
  allocators::set_allocators_hooks(a);

  heaps::HeapsHooks h = heaps::heaps_hooks();
  h.made_at = &made_at;
  heaps::set_heaps_hooks(h);

  texheap::TexheapHooks t = texheap::texheap_hooks();
  t.made_at = &made_at;
  texheap::set_texheap_hooks(t);

  host::BufferCalls b = host::buffer_calls();
  b.made_at = &made_at;
  host::set_buffer_calls(b);

  host::ScratchCalls s = host::scratch_calls();
  s.made_at = &made_at;
  host::set_scratch_calls(s);

  // Asked without the caller's place: counted at the table's name.
  host::ListsCalls l = host::lists_calls();
  l.made_at = [](const char* what, u64 bytes) { at(what, bytes, "host_lists", 0, 0); };
  host::set_lists_calls(l);

  rt::ReadyCalls r = rt::ready_calls();
  r.made_at = [](const char* what, u64 size) { at(what, size, "rt_ready", 0, 0); };
  rt::set_ready_calls(r);
}

}  // namespace larp::gpu::made
