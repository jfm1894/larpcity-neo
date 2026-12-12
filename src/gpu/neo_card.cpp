#include "larp/gpu/neo_card.h"

#include <atomic>
#include <bit>
#include <format>
#include <mutex>

#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/neo.h"

namespace larp::gpu::neo::card {
namespace {

constexpr std::string_view kModule = "larp_gpu::neo::card";

CardCalls g_calls;

// LARP_NEO_CARD_RESERVE, read once (the Rust's OnceLock<Reserve>).
std::mutex g_reserve_lock;
std::optional<Reserve> g_reserve;

Reserve reserve() {
  const std::lock_guard lock(g_reserve_lock);
  if (g_reserve) return *g_reserve;
  const std::optional<std::string> v = var("LARP_NEO_CARD_RESERVE");
  const Reserve asked = parse_reserve(v ? std::optional<std::string_view>(*v) : std::nullopt);
  say(Level::Info, kModule,
      std::format("neo: the layer reserves its share of the card's memory with the system (LARP_NEO_CARD_RESERVE, "
                  "off unless 1 or a number of MB) on={}",
                  asked.kind != ReserveKind::Off));
  g_reserve = asked;
  return asked;
}

// The system's budget when the reservation was last set; 0: never.
std::atomic<u64> g_reserved_at{0};

Switch g_trim_on{0};
bool trim_on() {
  return opt_in(g_trim_on, "LARP_NEO_CARD_TRIM",
                "no streamed texture is kept for later while the card's use is over the target");
}

// Submissions at which the kept textures were given up whole.
std::atomic<u64> g_trimmed{0};

}  // namespace

Reserve parse_reserve(std::optional<std::string_view> value) noexcept {
  if (!value) return {};
  const std::string_view v = switches::detail::trimmed(*value);
  if (asked_on(v)) return {ReserveKind::Target, 0};
  if (const std::optional<u64> mb = mib(v); mb && *mb > 1) return {ReserveKind::Bytes, *mb << 20};
  return {};
}

u64 reserve_bytes(Reserve asked, u64 target, u64 available) noexcept {
  switch (asked.kind) {
    case ReserveKind::Off: return 0;
    case ReserveKind::Target: return target < available ? target : available;
    case ReserveKind::Bytes: return asked.bytes < available ? asked.bytes : available;
  }
  return 0;
}

bool sets_again(u64 budget_at_last, u64 budget) noexcept {
  const u64 moved = budget_at_last > budget ? budget_at_last - budget : budget - budget_at_last;
  return budget_at_last == 0 || moved >= (u64{256} << 20);
}

void set_card_calls(const CardCalls& calls) noexcept { g_calls = calls; }
const CardCalls& card_calls() noexcept { return g_calls; }

void looked(u64 system_budget, u64 target) {
  const Reserve asked = reserve();
  if (asked.kind == ReserveKind::Off || !sets_again(g_reserved_at.load(std::memory_order_relaxed), system_budget))
    return;
  g_reserved_at.store(system_budget > 1 ? system_budget : 1, std::memory_order_relaxed);
  if (g_calls.query == nullptr) return;
  VideoMemoryInfo info;
  if (!g_calls.query(&info)) return;
  // What may be reserved in all: what still can be, and what is already.
  const u64 may = info.available_for_reservation > info.current_reservation ? info.available_for_reservation
                                                                             : info.current_reservation;
  const u64 bytes = reserve_bytes(asked, target, may);
  const bool set = g_calls.set_reservation != nullptr && g_calls.set_reservation(bytes);
  VideoMemoryInfo after;
  (void)g_calls.query(&after);
  say(Level::Info, kModule,
      std::format("neo card memory: reservation set with the system (LARP_NEO_CARD_RESERVE) asked_mb={} ok={} "
                  "could_be_reserved_mb={} reserved_before_mb={} reserved_now_mb={} budget_before_mb={} "
                  "budget_now_mb={}",
                  bytes >> 20, set, info.available_for_reservation >> 20, info.current_reservation >> 20,
                  after.current_reservation >> 20, info.budget >> 20, after.budget >> 20));
}

u64 kept_limit(u64 limit, bool explicit_limit, u64 used, u64 target) {
  if (explicit_limit || used <= target || limit == 0 || !trim_on()) return limit;
  const u64 n = g_trimmed.fetch_add(1, std::memory_order_relaxed) + 1;
  if (n == 1 || std::has_single_bit(n))
    say(Level::Info, kModule,
        std::format("neo card memory: the use is over the target, no streamed texture is kept for later "
                    "(LARP_NEO_CARD_TRIM; said at each power of two) used_mb={} target_mb={} nth={}",
                    used >> 20, target >> 20, n));
  return detail::kept_limit_over(limit, used, target);
}

namespace detail {

std::string reserve_name(Reserve r) {
  switch (r.kind) {
    case ReserveKind::Off: return "Off";
    case ReserveKind::Target: return "Target";
    case ReserveKind::Bytes: return std::format("Bytes({})", r.bytes);
  }
  return {};
}

void reset() noexcept {
  {
    const std::lock_guard lock(g_reserve_lock);
    g_reserve.reset();
  }
  g_reserved_at.store(0, std::memory_order_relaxed);
  g_trim_on.store(0, std::memory_order_relaxed);
  g_trimmed.store(0, std::memory_order_relaxed);
}

}  // namespace detail

}  // namespace larp::gpu::neo::card
