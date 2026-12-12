// The sizes of root views, as the engine has them (rootsize.rs 66, 81-86, 134-202, the release parts; gpu-host-g7).
// See rootsize.h.
#include "larp/gpu/rootsize.h"

#include <array>
#include <atomic>

#include "larp/gpu/frame.h"
#include "larp/gpu/list.h"

namespace larp::gpu::rootsize {

namespace {

RootsizeCalls g_calls = real_rootsize_calls();
std::atomic<bool> g_hooked{false};

// What the setters of each kind (graphics, compute) last stored on this thread and no bind has taken yet: address,
// size, frame; address 0 for none.
struct Set {
  u64 address = 0;
  u64 size = 0;
  u64 frame = 0;
};
thread_local std::array<Set, 2> t_set{};

u64 frame_now() { return g_calls.frame != nullptr ? g_calls.frame() : 0; }

}  // namespace

void set_rootsize_calls(const RootsizeCalls& calls) noexcept { g_calls = calls; }
const RootsizeCalls& rootsize_calls() noexcept { return g_calls; }

RootsizeCalls real_rootsize_calls() noexcept {
  RootsizeCalls c;
  c.frame = [] { return frame::current(); };
  return c;
}

void hooked() noexcept { g_hooked.store(true, std::memory_order_relaxed); }

void learned(bool compute, u64 address, u64 size) noexcept {
  if (address == 0) return;
  const u64 frame = frame_now();
  // The one stored over (never taken by a bind) is counted in the diagnostics build.
  t_set[compute ? 1 : 0] = Set{address, size, frame};
}

std::optional<u64> bound(bool compute, bool uav, u32 /*slot: the diagnostics tally's*/, u64 address) noexcept {
  if (!g_hooked.load(std::memory_order_relaxed)) return std::nullopt;
  if (uav || address == 0) return std::nullopt;
  Set& entry = t_set[compute ? 1 : 0];
  if (entry.address != address) return std::nullopt;
  const u64 now = frame_now();
  // saturating_sub(frame) <= 1
  if (now > entry.frame && now - entry.frame > 1) return std::nullopt;
  const u64 size = entry.size;
  entry = Set{};
  if (size == 0) return std::nullopt;
  return size;
}

void fill_rootsize_hooks() noexcept {
  list::ListHooks h = list::list_hooks();
  h.rootsize_bound = [](bool compute, bool uav, u32 slot, u64 address) { return bound(compute, uav, slot, address); };
  list::set_list_hooks(h);
}

namespace detail {
void reset() noexcept {
  g_hooked.store(false, std::memory_order_relaxed);
  t_set = {};
}
}  // namespace detail

}  // namespace larp::gpu::rootsize
