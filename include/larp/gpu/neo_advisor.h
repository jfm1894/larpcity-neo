// LarpCity Neo: a line for the player when the system takes back part of the
// card's memory during a run (port of larp-gpu neo/advisor.rs of the patched
// release, common/0003; Neo's performance roadmap, quick win Q4).
//
// The system's budget for this program falls by 350 to 800 MB in every
// measured run on an 8 GB card, as other programs take memory of the card,
// and the frames that stall are the ones in which the use is at or over the
// budget. The release says the change at debug level only. This says it at
// info level, in the player's words, when the budget is 256 MB or more under
// its first figure and again at each further 128 MB, and once when the use
// first passes the budget. A log line only: nothing is decided by it.
// LARP_NEO_BUDGET_ADVISOR=0 turns it off. cardmem's look calls looked().
#pragma once

#include "larp/core/base.h"

namespace larp::gpu::neo::advisor {

// The first fall that is said, and the step of the later ones.
inline constexpr u64 kFirst = u64{256} << 20;
inline constexpr u64 kStep = u64{128} << 20;

// Whether a budget of `budget` is said: it is kFirst under `start` and kStep
// under the last one said (`said_at`; 0: none said yet).
[[nodiscard]] constexpr bool says(u64 start, u64 said_at, u64 budget) noexcept {
  return budget + kFirst <= start && (said_at == 0 || budget + kStep <= said_at);
}

// The frame's look at the card's memory (cardmem's look): the system's
// budget and the use, in bytes.
void looked(u64 system_budget, u64 used);

namespace detail {
// Forgets the switch, the first budget, the last said, the peak and the
// over line (tests, refdiff).
void reset() noexcept;
}  // namespace detail

}  // namespace larp::gpu::neo::advisor
