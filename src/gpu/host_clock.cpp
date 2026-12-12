// host.rs's clock and RAM statics (gpu/host_clock.h; gpu-switch, G1).
#include "larp/gpu/host_clock.h"

#include <chrono>
#include <mutex>

#include "larp/gpu/frame.h"
#include "larp/gpu/host_pure.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#if defined(_WIN32)
#include <windows.h>

#include "larp/gpu/pipeline_parts.h"
#endif

namespace larp::gpu::host {

namespace {

ClockCalls g_calls;

u64 real_instant_ns() {
  return static_cast<u64>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

bool real_memory_status(u64* avail) {
#if defined(_WIN32)
  MEMORYSTATUSEX m{};
  m.dwLength = sizeof m;
  if (GlobalMemoryStatusEx(&m) == 0) return false;
  *avail = m.ullAvailPhys;
  return true;
#else
  (void)avail;
  return false;
#endif
}

std::optional<std::string> real_env(const char* name) {
#if defined(_WIN32)
  return pipeline::detail::env(name);
#else
  (void)name;
  return std::nullopt;
#endif
}

u64 instant_ns() { return g_calls.instant_ns != nullptr ? g_calls.instant_ns() : real_instant_ns(); }

// The clock's start (Rust's OnceLock<Instant>), set at the first now_ms.
std::mutex g_epoch_mu;
std::atomic<bool> g_epoch_set{false};
std::atomic<u64> g_epoch{0};

// The coarse clock (host.rs's COARSE_MS); 0: not moved yet.
std::atomic<u64> g_coarse{0};

// The floor read once (host.rs's FLOOR OnceLock).
std::mutex g_floor_mu;
std::atomic<bool> g_floor_set{false};
std::atomic<u64> g_floor{0};

}  // namespace

void set_clock_calls(const ClockCalls& calls) noexcept { g_calls = calls; }
const ClockCalls& clock_calls() noexcept { return g_calls; }

u64 now_ms() {
  if (!g_epoch_set.load(std::memory_order_acquire)) {
    std::lock_guard lock(g_epoch_mu);
    if (!g_epoch_set.load(std::memory_order_relaxed)) {
      g_epoch.store(instant_ns(), std::memory_order_relaxed);
      g_epoch_set.store(true, std::memory_order_release);
    }
  }
  // (Instant::elapsed: the clock again, saturating at the start; as_millis truncates.)
  const u64 now = instant_ns();
  const u64 epoch = g_epoch.load(std::memory_order_relaxed);
  return (now > epoch ? now - epoch : 0) / 1'000'000;
}

void tick() {
  // (AtomicU64::fetch_max, Relaxed.)
  const u64 now = now_ms();
  u64 was = g_coarse.load(std::memory_order_relaxed);
  while (was < now && !g_coarse.compare_exchange_weak(was, now, std::memory_order_relaxed)) {
  }
}

u64 moment() {
  u64 ms = g_coarse.load(std::memory_order_relaxed);
  if (ms == 0) ms = now_ms();
  const u64 frames = g_calls.frame != nullptr ? g_calls.frame() : frame::current();
  return (frames << 32) | ((ms / 100) & 0xffff'ffffull);
}

void note_used(std::atomic<u64>& used) {
  const u64 now = moment();
  if (used.load(std::memory_order_relaxed) != now) used.store(now, std::memory_order_relaxed);
}

bool long_ago(u64 moment_then, u64 ms, u64 frames) { return long_ago_at(moment(), moment_then, ms, frames); }

std::optional<u64> available_physical_ram() {
  u64 avail = 0;
  const bool ok = g_calls.memory_status != nullptr ? g_calls.memory_status(&avail) : real_memory_status(&avail);
  if (!ok) return std::nullopt;
  return avail;
}

u64 host_ram_floor_mb() {
  if (!g_floor_set.load(std::memory_order_acquire)) {
    std::lock_guard lock(g_floor_mu);
    if (!g_floor_set.load(std::memory_order_relaxed)) {
      const std::optional<std::string> value =
          g_calls.env != nullptr ? g_calls.env("LARP_HOST_RAM_FLOOR_MB") : real_env("LARP_HOST_RAM_FLOOR_MB");
      g_floor.store(host_ram_floor_from(value ? std::optional<std::string_view>(*value) : std::nullopt),
                    std::memory_order_relaxed);
      g_floor_set.store(true, std::memory_order_release);
    }
  }
  return g_floor.load(std::memory_order_relaxed);
}

bool host_ram_ok() {
  // (The Rust's argument order: the RAM asked first, then the floor.)
  const std::optional<u64> avail = available_physical_ram();
  return host_ram_ok_for(avail, host_ram_floor_mb());
}

void fill_clock_hooks() {
  shadow::LookupHooks lookup = shadow::lookup_hooks();
  lookup.host_ram_ok = [] { return host_ram_ok(); };
  lookup.note_used = [](std::atomic<u64>& used) { note_used(used); };
  lookup.long_ago = [](u64 used, u64 limit_ms, u64 frames) { return long_ago(used, limit_ms, frames); };
  lookup.ram_idle_ms = [] { return ram_idle_ms(available_physical_ram()); };
  lookup.now_ms = [] { return now_ms(); };
  shadow::set_lookup_hooks(lookup);
  shadow::CopyHooks copy = shadow::copy_hooks();
  copy.moment = [] { return moment(); };
  copy.note_used = [](std::atomic<u64>& used) { note_used(used); };
  shadow::set_copy_hooks(copy);
}

namespace detail {

u64 coarse_ms() noexcept { return g_coarse.load(std::memory_order_relaxed); }

void reset_clock_for_tests() noexcept {
  {
    std::lock_guard lock(g_epoch_mu);
    g_epoch_set.store(false, std::memory_order_relaxed);
    g_epoch.store(0, std::memory_order_relaxed);
  }
  g_coarse.store(0, std::memory_order_relaxed);
  std::lock_guard lock(g_floor_mu);
  g_floor_set.store(false, std::memory_order_relaxed);
  g_floor.store(0, std::memory_order_relaxed);
}

}  // namespace detail

}  // namespace larp::gpu::host
