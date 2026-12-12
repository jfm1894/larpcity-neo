// fillclose.rs's AtClose (hold, run, is_empty, reuse) and install(). See gpu/fillclose.h.
#include "larp/gpu/fillclose.h"

#include <utility>

#include "larp/gpu/host_batch.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/safecopy.h"

namespace larp::gpu::fillclose {

namespace {

FillcloseCalls g_calls = real_fillclose_calls();

struct OneFill {
  const FillcloseCalls* c;
  const Fill* fill;
};

}  // namespace

const FillcloseCalls& fillclose_calls() noexcept { return g_calls; }

void set_fillclose_calls(const FillcloseCalls& calls) noexcept {
  const FillcloseCalls real = real_fillclose_calls();
  g_calls = calls;
  if (g_calls.in_execute_read == nullptr) g_calls.in_execute_read = real.in_execute_read;
  if (g_calls.stepped == nullptr) g_calls.stepped = real.stepped;
  if (g_calls.copy_mapped == nullptr) g_calls.copy_mapped = real.copy_mapped;
}

FillcloseCalls real_fillclose_calls() noexcept {
  FillcloseCalls r;
  r.in_execute_read = [](usize at, usize len) { return regions::in_execute_read(at, len); };
  r.stepped = [](void (*body)(void*), void* context) {
    const safecopy::Step read = safecopy::step();
    body(context);
  };
  r.copy_mapped = [](u8* dst, const u8* src, usize len, bool title_dst) {
    host::copy_mapped(dst, src, len, title_dst);
  };
  return r;
}

bool AtClose::hold(usize dst, usize src, usize len, list::StepFrom from) {
  if (from != list::StepFrom::FillTable) return false;
  if (!g_calls.in_execute_read(src, len)) return false;
  fills_.push_back(Fill{dst, src, len});
  return true;
}

void AtClose::run(bool closed) {
  (void)closed;
  if (fills_.empty()) return;
  for (const Fill& f : fills_) {
    // Its source in place where views the runtime mapped show it (safecopy::read), as the step at submission
    // reads it.
    OneFill one{&g_calls, &f};
    g_calls.stepped(
        [](void* context) {
          const auto* o = static_cast<const OneFill*>(context);
          o->c->copy_mapped(reinterpret_cast<u8*>(o->fill->dst), reinterpret_cast<const u8*>(o->fill->src),
                            o->fill->len, false);
        },
        &one);
  }
  fills_.clear();
}

void AtClose::reuse() {
  if (fills_.capacity() > kKeepBytes / sizeof(Fill)) {
    std::vector<Fill>().swap(fills_);
  } else {
    fills_.clear();
  }
}

void install() noexcept {
  host::BatchCalls b = host::batch_calls();
  b.at_close_empty = [](const list::HostList& list) { return list.deferred.at_close.is_empty(); };
  b.at_close_run = [](const list::HostList& list, bool at_close) { list.deferred.at_close.run(at_close); };
  host::set_batch_calls(b);
  host::HostListCalls h = host::host_list_calls();
  h.deferred_at_close = [](const list::HostList& list) { list.deferred.at_close.run(true); };
  host::set_host_list_calls(h);
}

}  // namespace larp::gpu::fillclose
