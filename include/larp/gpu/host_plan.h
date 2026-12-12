// host.rs's plan of a submission's work the card does in queue order instead of settling (gpu-host-12a; host.rs
// 6101-6616: FILL_LATE, CONSTANTS_IN_PLACE, CARD_CONSTANTS, copy_late, refresh_late, CardCopy/Planned/CARD_COPIES/
// PLANNED (host_batch.h's), planned, CARD_ORDER, RECHECK, clone_step_shadow, plan_card_order, recheck_plan; 6694-6707
// touches_other; 12737-12745 HostList::fill_chunk; 4708-4741 CardRange and CardPlan, what a submission does for
// copies in the card's memory, which the line of flights holds). fill_plan_hooks() hands draw the counters it adds
// to (CARD_CONSTANTS, CONSTANTS_IN_PLACE).
//
// Not here (diagnostics only): say_blocked_copy, say_blocked_refresh (the reasons a copy or a refresh is left to the
// settle are comments here, not texts); the profiler zone.
//
// Differences from the Rust: every call outside this file (shadow::find, the host copy's span/offset_in/left/
// writes_stay/stale_why, CARD_WORK's being there (gpu-host-13's), IUnknown::Release) is a `PlanCalls` entry;
// HostList::fill_chunk (gpu-host-9b2's in the Rust's order) is a free function here and gives the chunk borrowed (the
// list's scratch holds it) where the Rust clones it; FILL_LATE and CARD_ORDER are host_batch.h's BatchCounters
// (gpu-host-10 declared them), RECHECK/CARD_CONSTANTS/CONSTANTS_IN_PLACE `PlanCounters`; a CardPlan's D3D12 objects are
// references it holds (`Held`), let go with it; its `_synced` is `synced`.
#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/shadow.h"

struct ID3D12CommandAllocator;
struct ID3D12CommandList;
struct ID3D12GraphicsCommandList;
struct ID3D12Resource;

namespace larp::gpu::host {

// What the plan calls outside host_plan.cpp. Unset: the real ones.
struct PlanCalls {
  // shadow::find (null: none).
  std::shared_ptr<shadow::Shadow> (*find)(u64 address, u64 len) = nullptr;
  // The host copy's span (start, length), offset_in, left, writes_stay and stale_why.
  std::pair<u64, u64> (*span)(const shadow::Shadow& copy) = nullptr;
  std::optional<u64> (*offset_in)(const shadow::Shadow& copy, u64 address) = nullptr;
  u64 (*left)(const shadow::Shadow& copy, u64 address) = nullptr;
  bool (*writes_stay)(const shadow::Shadow& copy) = nullptr;
  std::optional<usize> (*stale_why)(shadow::Shadow& copy, usize address, usize len) = nullptr;
  // CARD_WORK.is_some(): the card's own work is there (host_cardwork.h's card_work_there).
  bool (*card_work)() = nullptr;
  // IUnknown::Release on a D3D12 object a card plan holds.
  void (*release)(void* object) = nullptr;
};
[[nodiscard]] const PlanCalls& plan_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_plan_calls(const PlanCalls& calls) noexcept;
[[nodiscard]] PlanCalls real_plan_calls() noexcept;

// The statics the plan and draw add to (FILL_LATE and CARD_ORDER: batch_counters()).
struct PlanCounters {
  // CONSTANTS_IN_PLACE: tables' constant views in the fed graphics heap read where they are.
  std::atomic<u64> constants_in_place{0};
  // CARD_CONSTANTS: constant views whose bytes are in a buffer on the card (draw's table_constants, root_view).
  std::array<std::atomic<u64>, 12> card_constants{};
  // RECHECK: steps taken off the plan by kind (a title buffer copy, a refresh, a fill) and why their source counted
  // as written (Shadow::stale_why), at kind * 3 + why.
  std::array<std::atomic<u64>, 9> recheck{};
};
[[nodiscard]] PlanCounters& plan_counters() noexcept;

// A reference to a D3D12 object a card plan holds, let go (PlanCalls::release) with it.
template <class T>
class Held {
 public:
  Held() = default;
  explicit Held(T* object) noexcept : object_(object) {}
  Held(Held&& other) noexcept : object_(std::exchange(other.object_, nullptr)) {}
  Held& operator=(Held&& other) noexcept {
    if (this != &other) {
      reset();
      object_ = std::exchange(other.object_, nullptr);
    }
    return *this;
  }
  Held(const Held&) = delete;
  Held& operator=(const Held&) = delete;
  ~Held() { reset(); }
  [[nodiscard]] T* get() const noexcept { return object_; }
  void reset() noexcept {
    if (object_ != nullptr) plan_calls().release(std::exchange(object_, nullptr));
  }

 private:
  T* object_ = nullptr;
};

// host.rs's Prelude: an allocator and the list recorded on it.
using Prelude = std::pair<Held<ID3D12CommandAllocator>, Held<ID3D12GraphicsCommandList>>;

// One declared range of a copy in the card's memory, in a submission.
struct CardRange {
  std::shared_ptr<shadow::Shadow> shadow;
  // As declared (title addresses), for the statistics.
  std::pair<usize, usize> declared{};
  shadow::CardSpan span{};
  // Its first piece's dword in the compare's results.
  u32 at = 0;
  // Whether the card compares it; else every piece is fetched.
  bool compared = false;
};

// What a submission does for copies in the card's memory.
struct CardPlan {
  std::vector<CardRange> ranges;
  // The compare, run after the submission's lists (none: null).
  Held<ID3D12CommandList> check;
  // The copies whose card side was brought up to date, alive until the submission has run.
  std::vector<std::shared_ptr<shadow::Shadow>> synced;
  // The lists of ours the plan recorded (whether the compare, the list), given back by Host::card_done.
  std::vector<std::pair<bool, Prelude>> lists;
  // With late, the number of this plan's send of changed ranges (QUEUE_ORDER); else 0.
  u64 sent_as = 0;
  // Whether the compare's list fetches the flagged pieces itself (inflight_fetch).
  bool inflight = false;
  // The CardInflight::landed its CARD_FETCH was told.
  u32 inflight_landed = 0;
};

// Whether a title buffer copy whose source bytes a flight's shaders write is done on the card in queue order
// instead of settling the submission (late).
[[nodiscard]] bool copy_late();
// Whether a refresh of a host copy over bytes another copy's shaders write in a flight is done without settling.
[[nodiscard]] bool refresh_late();

// Whether the submission's plan takes `step` to the card.
[[nodiscard]] bool planned(const Step& step);

// The host copy named by step `step_idx` of `runs[list]` (a refresh, an exact refresh or a shader write; else none).
[[nodiscard]] std::shared_ptr<shadow::Shadow> clone_step_shadow(std::span<const list::HostList* const> runs, usize list,
                                                                usize step_idx);

// Before a submission sent ahead is checked against the flights: which of its steps the card can do in queue order
// instead (copy_late, refresh_late), into late_plan(); and, with fill_late, counts its fills that meet a flight's
// writes now.
void plan_card_order(std::span<const list::HostList* const> runs);

// After the submission's write-watch asking: takes off the plan each step whose source copy the title wrote under
// the flights' declared writes since the copy took it (a fill so taken off waits for its flights instead); whether
// a copy or a refresh was taken off.
bool recheck_plan();

// Whether [from, to) of `copy` overlaps an in-flight write of another host copy or of a read-back (owner 0).
[[nodiscard]] bool touches_other(std::span<const std::pair<usize, usize>> written,
                                 std::span<const std::tuple<usize, usize, usize>> by_copy, usize copy, usize from,
                                 usize to);

// The scratch chunk of `list` in a GPU upload heap that holds [dst, dst + len) (borrowed), and the offset there.
[[nodiscard]] std::optional<std::pair<ID3D12Resource*, u64>> fill_chunk(const list::HostList& list, usize dst,
                                                                      usize len);

// Fills draw's host_card_constants and host_constants_in_place.
void fill_plan_hooks() noexcept;

}  // namespace larp::gpu::host
