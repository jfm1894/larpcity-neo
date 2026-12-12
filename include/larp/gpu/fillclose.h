// fillclose.rs (gpu-mods-a-5): fills of table constant views done at the list's close, on the thread that records
// it, instead of by the submitting thread at submission. A fill the close does not take stays a step of the
// submission.
//
// A table's constant view reads its bytes from the list's scratch memory, filled from title memory (draw.rs's
// table_constants). A fill whose source lies in the transient pool, the one reservation labelled GPU execute-read
// (regions::in_execute_read), is done when the title closes the list (HostList::close, at the title's Close or at a
// cut): the GPU never writes that memory, so no title copy, shader or flight changes it and no step of a submission
// orders against it; its pages are reused only once the GPU passed the submission that released them; the title's
// upload functions write a range before they bind it; and what the title hands its callers to write is written by
// the recording context before it closes the list.
//
// The Deferred (host_defer.h) holds a list's AtClose as `at_close`. install() fills BatchCalls at_close_empty/
// at_close_run and HostListCalls::deferred_at_close from it.
//
// Differences from the Rust: what it asks outside (regions::in_execute_read, safecopy::step's scope,
// host::copy_mapped) are `FillcloseCalls` entries; the diagnostics (COUNTS, the check's kept bytes, check(), line())
// and the profiler zone are not here (no-ops in the release build).
#pragma once

#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/list.h"

namespace larp::gpu::fillclose {

// A fill held for the close: destination in the list's scratch memory, source in title memory, bytes.
struct Fill {
  usize dst = 0;
  usize src = 0;
  usize len = 0;
};

// What AtClose asks outside this file.
struct FillcloseCalls {
  // regions::in_execute_read.
  bool (*in_execute_read)(usize at, usize len) = nullptr;
  // `body(context)` run while a safecopy::step() lives.
  void (*stepped)(void (*body)(void*), void* context) = nullptr;
  // host::copy_mapped.
  void (*copy_mapped)(u8* dst, const u8* src, usize len, bool title_dst) = nullptr;
};
[[nodiscard]] const FillcloseCalls& fillclose_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_fillclose_calls(const FillcloseCalls& calls) noexcept;
[[nodiscard]] FillcloseCalls real_fillclose_calls() noexcept;

// The most bytes of capacity the fills keep across a reset (host.rs's KEEP_BYTES).
inline constexpr usize kKeepBytes = usize{256} << 10;

// A list's fills held for its close.
class AtClose {
 public:
  // Whether a fill of `len` bytes from `src` (made by `from`) is held for the close, then held; else it stays a
  // step of the submission.
  bool hold(usize dst, usize src, usize len, list::StepFrom from);
  // The held fills, done now on this thread: at the list's close, or (`closed` false) by the submission for a list
  // that came to it without one.
  void run(bool closed);
  // Whether no fill is held.
  [[nodiscard]] bool is_empty() const noexcept { return fills_.empty(); }
  // At the list's reset: emptied, the capacity kept up to kKeepBytes.
  void reuse();
  // The fills held, in their order (tests, refdiff).
  [[nodiscard]] const std::vector<Fill>& fills() const noexcept { return fills_; }

 private:
  std::vector<Fill> fills_;
};

// Fills BatchCalls at_close_empty/at_close_run and HostListCalls::deferred_at_close (the Deferred's at_close, with
// the list's deferred_mu held); every other entry of those tables is kept.
void install() noexcept;

}  // namespace larp::gpu::fillclose
