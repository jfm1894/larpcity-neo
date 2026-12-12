// host.rs's retirement of host objects (port of larp-gpu host.rs at
// 06c7b857, lines 139-488, 1082-1086, 1580-1836, 1850-1885): objects the
// title lets go of while a submission may still use them wait for every
// submission running then to finish (`retire`), the submit guards that make a
// submission's start and the objects retired meanwhile agree (the registering
// word, the idle retire gate, the window of submissions not yet started),
// `bury` when submissions finish, the reaper thread that lets release-only
// objects go off the submitting thread (`retire_release`, `reap_now`),
// `retired_waiting` for the memory line, the trail of what was done to the
// host's objects and the submitting thread's phase.
//
// The Rust's statics are the members of one `Retirement` (`retirement()` is
// the program's; tests and the refdiff make or reset their own). A retired
// object is a `Retired`, a move-only holder of any object (the Rust's
// `Box<dyn Any + Send>`): the object is boxed at once, where the Rust boxes it
// only when it has to wait. The C++ cannot see the reaper's thread fail to
// start (no exceptions), which the Rust answers by letting go inline. The
// Rust's test hooks (#[cfg(test)]) are always compiled here: one thread-local
// read each where they are asked.
//
// The private-data diagnostics on resources (host.rs 1366-1579: `Gone`,
// `watch_shown`, `let_go_at_null`, `shown_after_let_go`) are `GoneHooks`,
// filled by host_gone.h's fill_gone_hooks(). gpu-host-3: nothing of the running program calls
// these until the parts of host.rs that do are ported.
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/host_pure.h"

struct ID3D12Resource;

namespace larp::gpu::host {

// A retired object, let go when this is (moved-from: holds nothing).
class Retired {
 public:
  Retired() noexcept = default;
  template <class T>
    requires(!std::is_same_v<std::decay_t<T>, Retired>)
  explicit Retired(T&& object) : held_(std::make_unique<Holder<std::decay_t<T>>>(std::forward<T>(object))) {}
  Retired(Retired&&) noexcept = default;
  Retired& operator=(Retired&&) noexcept = default;
  Retired(const Retired&) = delete;
  Retired& operator=(const Retired&) = delete;
  ~Retired() = default;
  [[nodiscard]] explicit operator bool() const noexcept { return held_ != nullptr; }
  // Lets the object go now.
  void reset() noexcept { held_.reset(); }

 private:
  struct Base {
    virtual ~Base() = default;
  };
  template <class T>
  struct Holder final : Base {
    template <class U>
    explicit Holder(U&& v) : value(std::forward<U>(v)) {}
    T value;
  };
  std::unique_ptr<Base> held_;
};

// A release-only object waiting for submission `at`, of about `bytes` upload
// bytes (`ReleaseEntry`).
struct ReleaseEntry {
  u64 at = 0;
  usize bytes = 0;
  Retired object;
};

// Submissions between the submit guard's entry and STARTED's advance, and
// what was retired while one was (`SubmitWindow`).
struct SubmitWindow {
  std::vector<u64> active;
  u64 retired_contiguous = 0;
  std::vector<u64> retired_out_of_order;
  std::vector<std::pair<u64, Retired>> pending_retired;
  std::vector<ReleaseEntry> pending_release;

  void complete_token(u64 token);
  // What waited for tokens up to `retired_contiguous`, in its order.
  [[nodiscard]] std::pair<std::vector<Retired>, std::vector<ReleaseEntry>> drain_ready();
};

// Batches over this many upload bytes in the reaper are let go inline.
inline constexpr usize REAPER_BYTE_BUDGET = usize{64} * 1024 * 1024;
// The reaper's channel's places.
inline constexpr usize REAPER_PLACES = 64;

class Retirement;

// One unit of the idle retire gate, held while an idle `retire` lets its
// object go (`IdleRetireGateGuard`).
class IdleRetireGate {
 public:
  explicit IdleRetireGate(Retirement& r) noexcept : r_(&r) {}
  IdleRetireGate(IdleRetireGate&& o) noexcept : r_(std::exchange(o.r_, nullptr)) {}
  IdleRetireGate& operator=(IdleRetireGate&&) = delete;
  ~IdleRetireGate();

 private:
  Retirement* r_;
};

// A submission between the submit guard's entry and STARTED's advance
// (`ActiveGuard`): `advance_started` starts it; dropped without, it is
// abandoned.
class ActiveGuard {
 public:
  ActiveGuard(ActiveGuard&& o) noexcept : r_(o.r_), token_(std::exchange(o.token_, std::nullopt)) {}
  ActiveGuard& operator=(ActiveGuard&& o) noexcept;
  ActiveGuard(const ActiveGuard&) = delete;
  ActiveGuard& operator=(const ActiveGuard&) = delete;
  ~ActiveGuard() { abandon(); }
  // STARTED's new value (the submission's number).
  u64 advance_started() &&;
  [[nodiscard]] std::optional<u64> token() const noexcept { return token_; }

 private:
  friend class Retirement;
  ActiveGuard(Retirement& r, u64 token) noexcept : r_(&r), token_(token) {}
  void abandon() noexcept;
  Retirement* r_;
  std::optional<u64> token_;
};

class Retirement {
 public:
  Retirement() = default;
  Retirement(const Retirement&) = delete;
  Retirement& operator=(const Retirement&) = delete;
  // Lets the reaper go (what it holds is let go first) and waits for it.
  ~Retirement();

  // Drops `object` once every submission running now has finished: at once
  // if none is.
  void retire(Retired object);
  // As `retire`, for release-only objects (no side effect on drop but freeing):
  // let go on the reaper when LARP_OPT_RELEASE_HELD is on and within budget.
  void retire_release(usize bytes, Retired object);
  // Lets an already settled release-only object go on the reaper (when on and
  // within budget), else inline.
  void reap_now(usize bytes, Retired object);
  // Drops what waited for submissions up to `finished`: RETIRED inline
  // always, RETIRED_RELEASE on the reaper when on and within budget.
  void bury(u64 finished);
  // The objects that wait for a submission to finish now.
  [[nodiscard]] usize retired_waiting();
  // (STARTED, FINISHED).
  [[nodiscard]] std::pair<u64, u64> submissions() const noexcept {
    return {started.load(std::memory_order_acquire), finished.load(std::memory_order_acquire)};
  }

  [[nodiscard]] ActiveGuard enter_submit_guard();
  [[nodiscard]] std::optional<IdleRetireGate> try_enter_idle_retire_gate();
  void stamp_ready_retirements(u64 stamp, std::vector<Retired> ready_retired,
                               std::vector<ReleaseEntry> ready_release);

  // Whether release-only objects go to the reaper (perf_flags::opt_release_held).
  bool (*release_held)() = nullptr;

  // The Rust's statics; the tests and the refdiff read and reset them.
  std::atomic<u64> registering{0};      // REGISTERING
  std::atomic<u64> started{0};          // STARTED
  std::atomic<u64> finished{0};         // FINISHED
  std::atomic<usize> retired_queued{0}; // RETIRED_QUEUED
  std::atomic<usize> reaper_bytes{0};   // REAPER_BYTES
  // RETIREMENTS: let go at once, kept until a running submission finished.
  std::array<std::atomic<u64>, 2> retirements{};
  std::mutex window_lock;
  SubmitWindow window;  // SUBMIT_WINDOW
  std::mutex retired_lock;
  std::vector<std::pair<u64, Retired>> retired;  // RETIRED
  std::mutex release_lock;
  std::vector<ReleaseEntry> retired_release;  // RETIRED_RELEASE

 private:
  struct Reaper {
    std::mutex lock;
    std::condition_variable ready;
    std::deque<std::pair<usize, std::vector<ReleaseEntry>>> queue;
    bool closed = false;
    std::thread thread;
  };
  // The reaper, started at the first ask (`reaper_tx`).
  Reaper& reaper();
  // `try_send`: false (the batch left in place) when the channel is full.
  bool try_send(usize bytes, std::vector<ReleaseEntry>& batch);
  void reap(Reaper& r);
  bool held() const;

  std::once_flag reaper_once_;
  std::unique_ptr<Reaper> reaper_;
};

// The program's.
[[nodiscard]] Retirement& retirement();

template <class T>
void retire(T&& object) {
  retirement().retire(Retired(std::forward<T>(object)));
}
template <class T>
void retire_release(usize bytes, T&& object) {
  retirement().retire_release(bytes, Retired(std::forward<T>(object)));
}
template <class T>
void reap_now(usize bytes, T&& object) {
  retirement().reap_now(bytes, Retired(std::forward<T>(object)));
}
inline void bury(u64 finished) { retirement().bury(finished); }
[[nodiscard]] inline std::pair<u64, u64> submissions() noexcept { return retirement().submissions(); }
[[nodiscard]] inline u64 finished() noexcept { return retirement().finished.load(std::memory_order_acquire); }
[[nodiscard]] inline u64 started() noexcept { return retirement().started.load(std::memory_order_acquire); }
[[nodiscard]] inline usize retired_waiting() { return retirement().retired_waiting(); }
[[nodiscard]] inline ActiveGuard enter_submit_guard() { return retirement().enter_submit_guard(); }

// ---- the trail and the submitting phase (host.rs 1825-1885) ----

// The entries the trail keeps.
inline constexpr usize TRAIL_MOST = 96;
struct TrailEntry {
  u64 at = 0;  // now_us
  u32 thread = 0;
  std::string what;
};
// Microseconds since the first call.
[[nodiscard]] u64 now_us() noexcept;
// The calling thread, as the log's other lines name threads.
[[nodiscard]] u32 thread_id() noexcept;
// Notes something done to the host's objects (TRAIL), at `at` by `thread`.
void trail_at(u64 at, u32 thread, std::string what);
inline void trail(std::string what) { trail_at(now_us(), thread_id(), std::move(what)); }
// The trail, oldest first.
[[nodiscard]] std::vector<TrailEntry> trail_entries();
void trail_clear();
// What the submitting thread is doing (0 nothing, 1 preparing a submission,
// 2 waiting for the card, 3 copying back), the lists of that submission and
// since when (now_us): SUBMITTING.
struct Submitting {
  u64 phase = 0;
  u64 lists = 0;
  u64 since = 0;
};
void submitting_at(u64 phase, usize lists, u64 now);
inline void submitting(u64 phase, usize lists) { submitting_at(phase, lists, now_us()); }
[[nodiscard]] Submitting submitting_state() noexcept;
void submitting_reset() noexcept;
// What the submitting thread is doing now and for how long, at `now`.
[[nodiscard]] std::string submitting_now_at(u64 now);
[[nodiscard]] inline std::string submitting_now() { return submitting_now_at(now_us()); }

// ---- private data on host objects (host_gone.h) ----

// host.rs 1366-1579 (COM private data on resources, `diagnostics` builds):
// host_gone.h's fill_gone_hooks() fills them (host-21); unfilled, nothing is said.
struct GoneHooks {
  // Gone::attach: logs `what` and `shape` when the host destroys `object`.
  void (*attach)(ID3D12Resource* object, const char* what, std::string shape) = nullptr;
  // watch_shown (crate::shows).
  void (*watch_shown)(ID3D12Resource* object, std::string shape) = nullptr;
  // let_go_at_null: `others` answers (how many, the first) of the heap's slots keeping it.
  void (*let_go_at_null)(ID3D12Resource* texture, u32 slot, u64 handle, std::string_view showed,
                         std::function<std::pair<usize, std::vector<u32>>()> others) = nullptr;
  // shown_after_let_go.
  void (*shown_after_let_go)(ID3D12Resource* texture, u32 slot, std::string_view by) = nullptr;
};
[[nodiscard]] GoneHooks& gone_hooks() noexcept;

// ---- the Rust's test hooks ----
namespace detail {
enum class GuardHookStage : u8 { BlockedOnRetireGate, BeforeLock, AfterLock, AfterActivePush };
// Run once, on this thread, at `stage` of the next enter_submit_guard.
void set_enter_submit_guard_hook(GuardHookStage stage, std::move_only_function<void()> hook);
// Run once at the next retire/retire_release's entry on this thread.
void set_retire_entry_hook(std::move_only_function<void()> hook);
// Run once in try_enter_idle_retire_gate after it saw no submitter.
void set_retire_after_zero_reg_hook(std::move_only_function<void()> hook);
void clear_thread_hooks();
}  // namespace detail

}  // namespace larp::gpu::host
