// host.rs's touch algebra, what a submission's lists touch and whether a submission must go behind a flight of the
// other host queue (gpu-host-11a; host.rs 5516-5820 and touches 6685-6692): FlightTouch (a flight's touch, ready or
// built once on first ask), TexUse, Touch (of, names), Shared, meet, untold, bracketed, across, ranges_meet,
// touches. PreludeNotes is list::PreludeNotes (host_list.h). The line of flights that asks these (Flight, Line,
// release) is gpu-host-11b's.
//
// Differences from the Rust: Touch::of takes the card plan's copies (by pointer; empty with no plan) where the Rust
// takes Option<&CardPlan> and reads its ranges' copies (CardPlan is gpu-host-12's); the calls outside this file
// (shadow::joined, queues::unordered) are `TouchCalls` entries; FastMap/FastSet are std::unordered_map/set (every
// answer here is independent of their order).
#pragma once

#include <array>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/host_list.h"

namespace larp::gpu::host {

// What the touch algebra calls outside host_touch.cpp. Unset: the real ones.
struct TouchCalls {
  // shadow::joined: ranges in order, those that overlap or touch as one.
  std::vector<std::pair<usize, usize>> (*joined)(std::vector<std::pair<usize, usize>> ranges) = nullptr;
  // queues::unordered: the pairs (textures, ranges, held) the title's waits leave unordered, counted for `queue`.
  void (*unordered)(usize queue, std::array<u64, 3> pairs) = nullptr;
};
[[nodiscard]] const TouchCalls& touch_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_touch_calls(const TouchCalls& calls) noexcept;
[[nodiscard]] TouchCalls real_touch_calls() noexcept;

// A texture as a submission uses it (Touch).
struct TexUse {
  // A list writes it (Named's); else the lists only read it or state its layout.
  bool write = false;
  // The layer takes it to a copy layout and back behind the lists, for the copy of a texture read back: the one
  // layout change that is not the title's.
  bool bracket = false;
};

using RangesOf = std::unordered_map<usize, std::vector<std::pair<usize, usize>>>;

// What a submission's lists and the layer's work in them touch, as far as the layer tracks it: the textures they
// name and those the layer takes to a copy layout, the ranges of host copies they bring up to date and those their
// shaders and card copies write, what the layer's copies on the card read, the copies of memory the GPU owns they
// name, the copies their compare in the card's memory reads, the copies their fills on the card read.
struct Touch {
  std::unordered_map<usize, TexUse> textures;
  // By host copy (its pointer): title address ranges, sorted and joined.
  RangesOf reads;
  RangesOf writes;
  // What the layer's copies on the card read (card constants, the card copies of refresh_late).
  RangesOf steps;
  // Copies of memory the GPU owns and buffer objects the lists name (read or written: not told apart).
  std::unordered_set<usize> held;
  // The host copies the compare in the card's memory reads.
  std::unordered_set<usize> card;
  // The host copies the fills of fill_late read in the preludes.
  std::unordered_set<usize> fills;
  // The value of its host queue's fence signalled last before its lists.
  u64 from = 0;

  // Of the lists `runs` of a submission, with the copies its compare reads `card` (its plan's ranges' copies, by
  // pointer; none without a plan) and what its own work did, `noted`; `from`, its host queue's fence value
  // signalled last before its lists. Takes each list's locks in turn as the Rust does.
  [[nodiscard]] static Touch of(std::span<const list::HostList* const> runs, std::span<const usize> card,
                                const list::PreludeNotes& noted, u64 from);
  // Whether the submission names host copy `shadow` at all.
  [[nodiscard]] bool names(usize shadow) const;
};

// What a flight's lists touch: ready, or built once on the first ask from what its own work did and its `from`.
class FlightTouch {
 public:
  [[nodiscard]] static FlightTouch ready(std::unique_ptr<Touch> touch);
  [[nodiscard]] static FlightTouch pending(list::PreludeNotes noted, u64 from);

  // The touch; `build(noted, from)` makes it on the first ask of a pending one (once, whatever the threads).
  template <class Build>
  const Touch& get_or_build(Build&& build) const {
    if (ready_) return *ready_;
    std::call_once(pending_->once, [&] { pending_->built = std::make_unique<Touch>(build(pending_->noted, pending_->from)); });
    return *pending_->built;
  }

 private:
  struct Pending {
    list::PreludeNotes noted;
    u64 from = 0;
    std::once_flag once;
    std::unique_ptr<Touch> built;
  };
  std::unique_ptr<Touch> ready_;
  std::unique_ptr<Pending> pending_;
};

// What a submission and a flight of the other host queue the card may still run share (meet).
struct Shared {
  // The submission's work goes behind the flight.
  bool order = false;
  // Of that, a texture one of the two writes by a title command, and a range of a host copy one writes and the
  // other touches: the pairs the title's own fences are to order between its queues.
  bool textures = false;
  bool ranges = false;
  // Both name a copy of memory the GPU owns or a buffer object.
  bool held = false;
};

// Whether submission `a` must go behind flight `b` of the other host queue (the same either way round): a texture
// both name that one writes or takes to a copy layout and back; a range of a host copy one writes and the other
// reads or writes; a copy one writes that the other's card copies, compare or fills read; a fill of one over a copy
// the other's compare reads; two compares. Copies of memory the GPU owns both name are counted only.
[[nodiscard]] Shared meet(const Touch& a, const Touch& b);
// The textures of `t` the layer brackets for a copy back and its lists do not write that `newest`, the newest
// flight of the other queue `t` is not behind yet, does not name.
[[nodiscard]] u32 untold(const Touch& t, const Touch& newest);
// The textures flight `f` brackets for a copy back that `t` does not name: those `f` does not write, and those it
// does where the title's waits put `t` behind a mark of `f` (`floor` above `f.from`).
[[nodiscard]] u32 bracketed(const Touch& t, const Touch& f, u64 floor);

// A flight of the other queue as across sees it: its fence value and its touch (none: shares all).
struct FlightAt {
  u64 fence = 0;
  const Touch* touch = nullptr;
};
// What across found where untold or bracketed counted textures: the newest such flight's fence, untold's count,
// bracketed's sum.
struct Untold {
  u64 latest = 0;
  std::array<u32, 2> found{};
};
// Submission `t` to host queue `queue` against `flights` of the other queue above the title's order (oldest first;
// `waited`: the other queue's fence value `queue` waits for so far; `floor`: the one the title's waits put `t`
// behind). The newest flight it shares something with (0: none), and where untold or bracketed found textures the
// newest such flight with what each found. The pairs the title's waits leave unordered are counted.
[[nodiscard]] std::pair<u64, std::optional<Untold>> across(usize queue, const Touch& t, std::span<const FlightAt> flights,
                                                           u64 waited, u64 floor);

// Whether `ranges` (sorted and joined, of one host copy) meet any of `other`'s.
[[nodiscard]] bool ranges_meet(std::span<const std::pair<usize, usize>> ranges,
                               std::span<const std::pair<usize, usize>> other);
// Whether [from, to) touches one of `ranges` (in order, joined).
[[nodiscard]] bool touches(std::span<const std::pair<usize, usize>> ranges, usize from, usize to);

}  // namespace larp::gpu::host
