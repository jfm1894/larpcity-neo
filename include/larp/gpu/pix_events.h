// pix/events.rs (larp-gpu at 06c7b857, gpu-host-17c): the stack of open PIX BeginEvent scopes of one host queue,
// tagged with the title queue (owner) that opened each. Title queues of one kind share a host queue, so closing an
// outer owner's scope, or an owner's end, unwinds the scopes above it on the host queue and opens the others' again
// in order. Depth is capped (kMaxQueueEventDepth): past it a BeginEvent is counted for its owner (overflow) and its
// EndEvent taken in, for at most kMaxQueueOverflowOwners owners at once.
//
// Differences from the Rust: the emits are std::function; entries()/overflow() let tests and the refdiff look at the
// stack (the Rust's cfg(test) depth/top/overflow_count/overflow_owners).
#pragma once

#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/pix.h"

namespace larp::gpu::pix {

// MAX_QUEUE_EVENT_DEPTH, MAX_QUEUE_OVERFLOW_OWNERS.
inline constexpr usize kMaxQueueEventDepth = 1024;
inline constexpr usize kMaxQueueOverflowOwners = kMaxQueueEventDepth;

class QueueEventStack {
 public:
  using EmitBegin = std::function<void(std::string_view)>;
  using EmitEnd = std::function<void()>;

  // Opens a scope for `owner` (emit_begin(name)) below kMaxQueueEventDepth when the owner has no overflow open;
  // else counts an overflow for it (none emitted), or drops it when too many owners overflow.
  BeginOutcome begin(u64 owner, std::string_view name, const EmitBegin& emit_begin);
  // Closes the newest scope of `owner`: an overflow count first (nothing emitted), else its newest tracked scope,
  // ending the scopes above it and opening them again. Whether `owner` had anything to close.
  bool end(u64 owner, const EmitBegin& emit_begin, const EmitEnd& emit_end);
  // Forgets `owner`'s overflow and closes all its scopes, opening the others' above them again: how many of its
  // scopes were closed (every scope ended, when all from its first on are its own).
  usize drop_owner(u64 owner, const EmitBegin& emit_begin, const EmitEnd& emit_end);

  [[nodiscard]] const std::vector<std::pair<u64, std::string>>& entries() const noexcept { return entries_; }
  [[nodiscard]] const std::vector<std::pair<u64, u32>>& overflow() const noexcept { return overflow_; }

 private:
  std::vector<std::pair<u64, std::string>> entries_;
  // Per owner, BeginEvents not put on the host queue (Vec<(u64, u32)>; swap_remove order kept).
  std::vector<std::pair<u64, u32>> overflow_;
};

}  // namespace larp::gpu::pix
