#include "larp/gpu/neo_advisor.h"

#include <atomic>
#include <format>

#include "larp/core/log.h"
#include "larp/gpu/neo.h"

namespace larp::gpu::neo::advisor {
namespace {

constexpr std::string_view kModule = "larp_gpu::neo::advisor";

Switch g_on{0};
bool on() {
  return opt_out(g_on, "LARP_NEO_BUDGET_ADVISOR",
                 "a line when the system lowers the card's memory budget during the run");
}

// The system's first budget, the lowest one said, the highest use, and
// whether the use passing the budget was said (0 or 1).
std::atomic<u64> g_start{0};
std::atomic<u64> g_said_at{0};
std::atomic<u64> g_peak{0};
std::atomic<u64> g_over_said{0};

}  // namespace

void looked(u64 system_budget, u64 used) {
  if (system_budget == 0 || !on()) return;
  // The first budget: this one if none was kept yet.
  u64 start = 0;
  if (g_start.compare_exchange_strong(start, system_budget, std::memory_order_relaxed)) start = system_budget;
  u64 peak = g_peak.load(std::memory_order_relaxed);
  while (peak < used && !g_peak.compare_exchange_weak(peak, used, std::memory_order_relaxed)) {
  }
  peak = peak > used ? peak : used;
  const u64 said_at = g_said_at.load(std::memory_order_relaxed);
  if (says(start, said_at, system_budget)) {
    g_said_at.store(system_budget, std::memory_order_relaxed);
    say(Level::Info, kModule,
        std::format("card memory advisor: Windows lowered this game's share of the graphics card's memory from {} "
                    "MB at the start to {} MB; it uses {} MB now, {} MB at most so far. Other programs are using the "
                    "card: closing browsers, video players, recorders and overlays gives it back. If it stutters, "
                    "lower the texture detail or the stream budget.",
                    start >> 20, system_budget >> 20, used >> 20, peak >> 20));
  }
  if (used > system_budget && g_over_said.exchange(1, std::memory_order_relaxed) == 0)
    say(Level::Warn, kModule,
        std::format("card memory advisor: the game uses {} MB of the graphics card's memory, more than the {} MB "
                    "Windows gives it ({} MB at the start). Windows moves the rest to the PC's memory, which shows "
                    "as long stutters. Close other programs that use the card, or lower the texture detail or the "
                    "stream budget.",
                    used >> 20, system_budget >> 20, start >> 20));
}

namespace detail {

void reset() noexcept {
  g_on.store(0, std::memory_order_relaxed);
  g_start.store(0, std::memory_order_relaxed);
  g_said_at.store(0, std::memory_order_relaxed);
  g_peak.store(0, std::memory_order_relaxed);
  g_over_said.store(0, std::memory_order_relaxed);
}

}  // namespace detail

}  // namespace larp::gpu::neo::advisor
