// host.rs's checks of a submission against the line of flights before it is prepared (gpu-host-12b1; host.rs 5914-5925
// LATE_STATS/LATE_WAITED, 6709-6901 join_ranges, join_copy_ranges, flying, late_blocked, blocked_by_steps, blocked_by,
// stale_under_flights): whether what the submission's lists do on the CPU reads or writes title memory the flights in
// the air may still write, and whether a refresh would leave the title's bytes behind a flight's writes. And what the
// queues and fences ask of the line (gpu-host-12b2; host.rs 6903-6918 late_signal, 6995-7091 late_met, settle_now,
// settle_for_fence, settle_for_suspend, set_line_landing): a fence signal put behind the flights, a value wait met by
// a flight's bottom-of-pipe write, the flights settled for a reason. fill_settle_hooks() hands the last to queue's and
// fence's tables.
//
// Not here: the profiler zone (late_blocked's); queues::met_at (diagnostics only).
//
// Differences from the Rust: the host copy's writes_pending and merge_under_writes, ValueWait's holds_for and met, and
// the host's settle (host(), the submitted lock taken in submitzones' Lock zone, Host::settle) are `SettleCalls`
// entries; the real settle does nothing until host.rs's submission (Host::settle) is ported; join_ranges/
// join_copy_ranges take the ranges to add as a span (the Rust's IntoIterator); a list's steps are read with its
// deferred_mu held, as the Rust's deferred() guard; late_met lists the writes it looks at before going over them (the
// Rust's lazy chain sees the same flights in the same order).
#pragma once

#include <array>
#include <atomic>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/object.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/shadow.h"

namespace larp::gpu::host {

// What the settle's checks call outside host_settle.cpp. Unset: the real ones.
struct SettleCalls {
  // Shadow::writes_pending: whether shaders may be writing the copy (ranges declared and not put back).
  bool (*writes_pending)(shadow::Shadow& copy) = nullptr;
  // Shadow::merge_under_writes: the title's changed bytes of [address, address + len) put in beside the flights'
  // writes, at most `runs_left` runs; whether a settle is still due.
  bool (*merge_under_writes)(shadow::Shadow& copy, usize address, usize len, usize& runs_left) = nullptr;
  // ValueWait::holds_for and ValueWait::met (queue's).
  bool (*holds_for)(const queue::ValueWait& wait, u64 value) = nullptr;
  bool (*wait_met)(const queue::ValueWait& wait) = nullptr;
  // With a host: its submitted lock taken (in submitzones' Lock zone) and Host::settle(submitted, why). The real one
  // does nothing until host.rs's submission is ported.
  void (*settle)(usize why) = nullptr;
};
[[nodiscard]] const SettleCalls& settle_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_settle_calls(const SettleCalls& calls) noexcept;
[[nodiscard]] SettleCalls real_settle_calls() noexcept;

// LATE_STATS, since the last frame-rate line: submissions sent without a wait; settles; settles by reason (WHY_SYNC..;
// 3, 9 and 11 unused); microseconds settles waited for the card; value waits met by a flight's bottom-of-pipe write;
// fence signals set behind flights; then the settles for title memory read, by what read it (a buffer copy, a fill of
// upload memory, another host copy).
[[nodiscard]] std::array<std::atomic<u64>, 18>& late_stats() noexcept;
// LATE_WAITED, since the last frame-rate line: the microseconds settles waited for the card, by why (the WHY_ places).
[[nodiscard]] std::array<std::atomic<u64>, 11>& late_waited() noexcept;

// `ranges` with `more` (empty ones left out), in order, joined where they overlap or touch.
void join_ranges(std::vector<std::pair<usize, usize>>& ranges, std::span<const std::pair<usize, usize>> more);
// (owner, from, to) ranges with `more` (empty ones left out) joined per owner where they overlap or touch.
void join_copy_ranges(std::vector<std::tuple<usize, usize, usize>>& ranges,
                      std::span<const std::tuple<usize, usize, usize>> more);

// Whether anything is in the air (late, and a settle under way or a flight in the line).
[[nodiscard]] bool flying();

// With flights in the air (late): why `runs` cannot be prepared before they are settled (WHY_READ, WHY_RUN), if so.
[[nodiscard]] std::optional<usize> late_blocked(std::span<const list::HostList* const> runs);

// blocked_by over one list's steps against `written` (joined) and `by_copy` (per owner): (reason, the LATE_STATS place
// of the read), WHY_RUN taking precedence over an earlier WHY_READ.
[[nodiscard]] std::optional<std::pair<usize, std::optional<usize>>> blocked_by_steps(
    std::span<const std::pair<usize, usize>> written, std::span<const std::tuple<usize, usize, usize>> by_copy,
    std::span<const Step> steps);

// late_blocked against `written` and `by_copy`; `count`: whether the kind of read is counted (LATE_STATS).
[[nodiscard]] std::optional<usize> blocked_by(std::span<const std::pair<usize, usize>> written,
                                              std::span<const std::tuple<usize, usize, usize>> by_copy,
                                              std::span<const list::HostList* const> runs, bool count);

// With flights in the air, after the submission's write-watch asking: whether `runs` refresh a range of a host copy
// that a flight's shaders may write and that the title wrote since it was last copied, where the title's bytes could
// not be put in beside the flights' writes.
[[nodiscard]] bool stale_under_flights(std::span<const list::HostList* const> runs);

// A fence signal on a queue (late): put behind the flights in the air, if there are any, and set when they are
// settled. Whether it was; if not the caller sets the fence now.
bool late_signal(object::This fence, u64 value);

// A queue stands at `wait`, which memory does not meet now (late): whether it is met once the flights in the air have
// run. A flight's bottom-of-pipe write of a value that meets it says yes without a wait for the card; if the flights
// may write the value some other way they are settled and memory is asked again. If met: per host queue the fence
// value it waits behind (0: none).
[[nodiscard]] std::optional<std::array<u64, 2>> late_met(const queue::ValueWait& wait);

// Settles the flights in the air, if any, for reason `why` (one of the WHY_ places). Not from inside a submission.
void settle_now(usize why);
// settle_now for a fence the title blocks on.
void settle_for_fence();
// settle_now for a queue the title suspends: what it was given has run when the call returns.
void settle_for_suspend();

// For tests: marks the line as being landed (a settle then waits), or done and tells the waiters.
void set_line_landing(bool landing);

// Fills queue's host_late_signal/host_late_met/host_settle_for_suspend and fence's host_settle_for_fence.
void fill_settle_hooks() noexcept;

}  // namespace larp::gpu::host
