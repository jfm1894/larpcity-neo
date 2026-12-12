// host.rs's Batch and Gathered, a submission's refreshes of host copies gathered per copy (gpu-host-10; host.rs
// 13597-13838: WIDE_FROM, WIDE_REFRESH, Batch, Gathered, entry/add/add_exact/has/flush_one/update/title_written/flush),
// and the list's run of its Deferred at the submission that feeds one (HostList::run_deferred, 13350-13594, with
// copy_on_card, 12698-12737, taken from gpu-host-9b2 because it needs the Batch and no copyback type). The data of
// the card's plan these read (CardCopy, Planned, the submitting thread's PLANNED and CARD_COPIES, 6198-6246; the
// counters CARD_ORDER and FILL_LATE) are here too until gpu-host-12a's planning, which fills them, lands.
//
// Differences from the Rust: every call outside this file is a `BatchCalls` entry (the host copy's update,
// take_exact, writing, closing, offset_in, carded, unwatched; shadow::wide_run; watch.rs's kept/ask_ahead/
// ask_ahead_done/wrote/ask_once_end; host::copy_mapped; safecopy::step's scope; the clock; fillclose's at_close);
// Ask is the u32 the Step holds, unused here as in the Rust without diagnostics; a planned fill's scratch chunk is
// borrowed (the list's scratch holds it, as CardFill says) where the Rust clones it; the profiler zones, vmcalls
// phases and diagnostics counts are not here (no-ops in the release build).
#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "larp/core/base.h"

struct ID3D12Resource;

namespace larp::gpu::shadow {
struct Shadow;
}  // namespace larp::gpu::shadow
namespace larp::gpu::list {
struct HostList;
}  // namespace larp::gpu::list

namespace larp::gpu::host {

// What Batch and run_deferred call outside host_batch.cpp. Unset: the real ones.
struct BatchCalls {
  // std::time::Instant: microseconds of a steady clock.
  u64 (*now_us)() = nullptr;
  // The host copy's update (the bytes copied), take_exact (ranges, bytes copied, bytes left to shaders), writing,
  // closing, offset_in, carded, unwatched.
  usize (*update)(shadow::Shadow& copy, usize address, usize len) = nullptr;
  std::array<usize, 3> (*take_exact)(shadow::Shadow& copy, std::span<const std::pair<usize, usize>> ranges) = nullptr;
  void (*writing)(shadow::Shadow& copy, usize address, usize len) = nullptr;
  void (*closing)(shadow::Shadow& copy, usize address, usize len) = nullptr;
  std::optional<u64> (*offset_in)(const shadow::Shadow& copy, u64 address) = nullptr;
  bool (*carded)(const shadow::Shadow& copy) = nullptr;
  bool (*unwatched)(const shadow::Shadow& copy) = nullptr;
  // shadow::wide_run: the jobs run, several at a time.
  void (*wide_run)(std::vector<std::move_only_function<void()>> jobs) = nullptr;
  // host::copy_mapped.
  void (*copy_mapped)(u8* dst, const u8* src, usize len, bool title_dst) = nullptr;
  // `body(context)` run while a safecopy::step() lives.
  void (*stepped)(void (*body)(void*), void* context) = nullptr;
  // Not ported yet, unset until their modules land (unset: as said):
  // watch.rs's kept (false), ask_ahead and ask_ahead_done, wrote, ask_once_end (nothing);
  bool (*watch_kept)() = nullptr;
  void (*watch_ask_ahead)(std::span<const std::pair<usize, usize>> ranges) = nullptr;
  void (*watch_ask_ahead_done)() = nullptr;
  void (*watch_wrote)(usize at, usize len) = nullptr;
  void (*watch_ask_once_end)() = nullptr;
  // the Deferred's at_close (fillclose.rs, gpu-host-9b2), with the list's deferred_mu held: is_empty (true) and
  // run(at_close) (nothing).
  bool (*at_close_empty)(const list::HostList& list) = nullptr;
  void (*at_close_run)(const list::HostList& list, bool at_close) = nullptr;
};
[[nodiscard]] const BatchCalls& batch_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_batch_calls(const BatchCalls& calls) noexcept;
[[nodiscard]] BatchCalls real_batch_calls() noexcept;

// A flush of this many copies or more runs them on several threads (WIDE_FROM).
inline constexpr usize kWideFrom = 4;

// The statics run_deferred and Batch add to.
struct BatchCounters {
  // WIDE_REFRESH: flushes spread over threads, their wall time (us), their jobs, the jobs' summed time, the longest
  // job of each flush summed, the submitting thread's own share.
  std::array<std::atomic<u64>, 6> wide_refresh{};
  // CARD_ORDER (gpu-host-12a's): title buffer copies done on the card and their bytes, ..., refreshes followed by card
  // copies [3] and their bytes [4], ..., card copies over a copy's destination [8], such refreshes of copies not in
  // the card's memory [9].
  std::array<std::atomic<u64>, 10> card_order{};
  // FILL_LATE (gpu-host-12a's): fills done on the card [0] and their bytes [4], ...
  std::array<std::atomic<u64>, 6> fill_late{};
};
[[nodiscard]] BatchCounters& batch_counters() noexcept;

// host.rs's CardCopy: from `src`'s buffer at `from` into `dst`'s at `to`, `len` bytes, ahead of the lists.
struct CardCopy {
  std::shared_ptr<shadow::Shadow> src;
  u64 from = 0;
  std::shared_ptr<shadow::Shadow> dst;
  u64 to = 0;
  u64 len = 0;
};

// host.rs's Planned: what the submission does on the card for a step, by the step's address.
struct Planned {
  enum class Kind : u8 {
    Copy,     // copy: from `source` into `dest`; the source's (a = address, b = bytes); `pieces`: other copies over
              // the destination with the destination bytes each holds (address, end)
    Refresh,  // `pieces`: these ranges (address, end) from these copies after it
    Fill,     // from `source` at `from` into scratch `chunk` (borrowed) at `at`; a = its list, b/c = from, to
    Wait,     // a fill done on the CPU once the flights writing [b, c) landed; a = its list
  };
  Kind kind = Kind::Wait;
  std::shared_ptr<shadow::Shadow> source;
  std::shared_ptr<shadow::Shadow> dest;
  usize a = 0;
  usize b = 0;
  usize c = 0;
  std::vector<std::tuple<std::shared_ptr<shadow::Shadow>, usize, usize>> pieces;
  ID3D12Resource* chunk = nullptr;
  u64 at = 0;
  u64 from = 0;
};

// The submitting thread's plan for the submission it prepares (PLANNED) and its card copies (CARD_COPIES).
struct LatePlan {
  std::unordered_map<usize, Planned> planned;
  std::vector<CardCopy> card_copies;
};
[[nodiscard]] LatePlan& late_plan() noexcept;

// What a batch has gathered for one copy: the span covering its plain refreshes (from > to: none) and the ranges to
// bring up to date exactly.
struct Gathered {
  std::shared_ptr<shadow::Shadow> shadow;
  usize from = 0;
  usize to = 0;
  std::vector<std::pair<usize, usize>> exact;
};

// A submission's refreshes not done yet, merged per host copy: done before a step that writes title memory or gives a
// range to shaders, and before the lists run.
class Batch {
 public:
  // A plain refresh of [address, address + len) of `shadow`'s copy (`ask`: who asked, unused).
  void add(const std::shared_ptr<shadow::Shadow>& shadow, usize address, usize len, u32 ask);
  // A range of `shadow`'s copy to bring up to date exactly.
  void add_exact(const std::shared_ptr<shadow::Shadow>& shadow, usize address, usize len, u32 ask);
  // Whether a refresh of `shadow`'s copy is gathered.
  [[nodiscard]] bool has(const std::shared_ptr<shadow::Shadow>& shadow) const;
  // Its pending refresh done, the others left pending (the last entry takes its place).
  void flush_one(const std::shared_ptr<shadow::Shadow>& shadow);
  // Before a step that writes title memory: all pending refreshes done.
  void title_written();
  void flush();
  // Brings what was gathered for a copy up to date, timed.
  static void update(Gathered gathered);
  // What is gathered, in order (tests, refdiff).
  [[nodiscard]] const std::vector<Gathered>& gathered() const noexcept { return refreshes_; }

 private:
  Gathered& entry(const std::shared_ptr<shadow::Shadow>& shadow);
  std::vector<Gathered> refreshes_;
  std::unordered_map<usize, usize> index_;
};

}  // namespace larp::gpu::host
