// The write-combined heap committed as it is used (wcdemand.rs 31-206; gpu-host-g5). See wcdemand.h.
#include "larp/gpu/wcdemand.h"

#include <algorithm>
#include <atomic>
#include <format>
#include <iterator>
#include <map>
#include <mutex>

namespace larp::gpu::wcdemand {

namespace {

WcCalls g_calls = real_wc_calls();
const WcCalls& c() noexcept { return g_calls; }

constexpr auto RX = std::memory_order_relaxed;

void say(Level level, const std::string& text) {
  if (c().say != nullptr) c().say(level, text);
}

usize up(usize n) noexcept { return (n + kPage - 1) / kPage * kPage; }

// The title's allocator object for the heap, 0 until arm.
std::atomic<uptr> g_allocator{0};
// The heap's reservation and the protection its pages are committed with, zeros until reserved.
std::array<std::atomic<uptr>, 2> g_range{};
std::atomic<u32> g_protect{0};
// Live allocations by address: their lengths.
std::mutex g_live_mu;
std::map<uptr, usize> g_live;
// Bytes committed now and at most, pages committed by the handler, commits the host refused; then, since figures
// last took them, the commits of allocated, nanoseconds in them, the decommits of freeing and nanoseconds in them.
std::array<std::atomic<u64>, 8> g_counts{};
constexpr usize kCommits = 4;
constexpr usize kCommitNs = 5;
constexpr usize kDecommits = 6;
constexpr usize kDecommitNs = 7;
// Frames presented when figures last took the per-frame counts.
std::atomic<u64> g_figures_frame{0};
std::once_flag g_install_once;

bool in_range(uptr at) noexcept {
  const uptr base = g_range[0].load(RX);
  return base != 0 && base <= at && at < g_range[1].load(RX);
}

void fetch_max(std::atomic<u64>& a, u64 v) noexcept {
  u64 now = a.load(RX);
  while (now < v && !a.compare_exchange_weak(now, v, RX)) {
  }
}

// Installs the handler for an access of the heap outside a live allocation, once.
void install() {
  std::call_once(g_install_once, [] {
    if (c().add_handler != nullptr) c().add_handler();
  });
}

}  // namespace

void set_wc_calls(const WcCalls& calls) noexcept { g_calls = calls; }
const WcCalls& wc_calls() noexcept { return g_calls; }

void arm(uptr allocator) { g_allocator.store(allocator, RX); }

bool on_demand(u32 kind, u64 flags, u32 protect) {
  return g_allocator.load(RX) != 0 && c().is_wc_heap(kind, flags, protect);
}

void reserved(uptr base, usize len, u32 protect) {
  g_protect.store(protect, RX);
  g_range[1].store(base + len, RX);
  g_range[0].store(base, RX);
  install();
}

void allocated(uptr allocator, uptr at, usize len) {
  if (at == 0 || allocator != g_allocator.load(RX) || !in_range(at)) return;
  len = std::max<usize>(len, 1);
  const uptr from = at & ~(kPage - 1);
  const uptr to = up(at + len);
  const std::lock_guard lock(g_live_mu);
  g_live.insert_or_assign(at, len);
  const u64 started = c().now_ns();
  // Pages of the heap's reservation; committing a committed page leaves it as it is.
  const bool done = c().commit(from, to - from, g_protect.load(RX));
  g_counts[kCommitNs].fetch_add(c().now_ns() - started, RX);
  g_counts[kCommits].fetch_add(1, RX);
  if (!done) {
    const std::string error = c().last_error != nullptr ? c().last_error() : std::string();
    g_counts[3].fetch_add(1, RX);
    say(Level::Error, std::format("write-combined heap: an allocation's pages could not be committed at={:#x} len={} "
                                  "error={}",
                                  at, len, error));
    return;
  }
  const u64 now = g_counts[0].fetch_add(to - from, RX) + (to - from);
  fetch_max(g_counts[1], now);
}

void freeing(uptr allocator, uptr at) {
  if (at == 0 || allocator != g_allocator.load(RX) || !in_range(at)) return;
  const std::lock_guard lock(g_live_mu);
  const auto it = g_live.find(at);
  if (it == g_live.end()) return;
  const usize len = it->second;
  g_live.erase(it);
  // The live allocation's end below `at` (0: none) and the start of the one above (none: the most).
  uptr below = 0;
  if (auto b = g_live.lower_bound(at); b != g_live.begin()) {
    --b;
    below = b->first + b->second;
  }
  uptr above = ~uptr{0};
  if (const auto a = g_live.lower_bound(at); a != g_live.end()) above = a->first;
  const uptr from = std::max(at & ~(kPage - 1), up(below));
  const uptr to = std::min(up(at + len), above & ~(kPage - 1));
  // What the commit counted and this does not give back stays counted with the neighbours that share it.
  g_counts[0].fetch_sub(up(at + len) - (at & ~(kPage - 1)), RX);
  if (from < to) {
    const u64 started = c().now_ns();
    // Whole pages of the heap's reservation that no live allocation reaches.
    c().decommit(from, to - from);
    g_counts[kDecommitNs].fetch_add(c().now_ns() - started, RX);
    g_counts[kDecommits].fetch_add(1, RX);
  }
}

std::optional<Figures> figures() {
  if (g_range[0].load(RX) == 0) return std::nullopt;
  const u64 now = c().presented();
  const u64 was = g_figures_frame.exchange(now, RX);
  const f64 frames = static_cast<f64>(std::max<u64>(now > was ? now - was : 0, 1));
  Figures f;
  const std::array<usize, 4> at{kCommits, kCommitNs, kDecommits, kDecommitNs};
  for (usize i = 0; i < 4; ++i) {
    const f64 n = static_cast<f64>(g_counts[at[i]].exchange(0, RX)) / frames;
    f.a_frame[i] = at[i] == kCommitNs || at[i] == kDecommitNs ? n / 1e6 : n;
  }
  for (usize i = 0; i < 4; ++i) f.counts[i] = g_counts[i].load(RX);
  return f;
}

bool outside_access(i32 code, u32 params, usize what, uptr at, uptr address) {
  constexpr i32 kAccessViolation = static_cast<i32>(0xC000'0005u);
  if (code != kAccessViolation || params < 2) return false;
  if (what > 1 || !in_range(at)) return false;
  const uptr page = at & ~(kPage - 1);
  // A page of the heap's reservation. No lock is taken: a free giving the same page back at this moment leaves it
  // to fault once more.
  if (!c().commit(page, kPage, g_protect.load(RX))) return false;
  if (g_counts[2].fetch_add(1, RX) < 8) {
    say(Level::Warn, std::format("write-combined heap: an access outside a live allocation, its page committed "
                                 "at={:#x} code={:#x} write={}",
                                 at, address, what == 1));
  }
  return true;
}

namespace detail {

void reset() {
  g_allocator.store(0, RX);
  g_range[0].store(0, RX);
  g_range[1].store(0, RX);
  g_protect.store(0, RX);
  {
    const std::lock_guard lock(g_live_mu);
    g_live.clear();
  }
  for (std::atomic<u64>& n : g_counts) n.store(0, RX);
  g_figures_frame.store(0, RX);
}

std::string dump() {
  const std::lock_guard lock(g_live_mu);
  std::string t = std::format("  live {}", g_live.size());
  usize i = 0;
  for (const auto& [a, n] : g_live) {
    if (i++ == 12) break;
    t += std::format(" {:x}+{:x}", a, n);
  }
  t += " counts";
  for (usize k = 0; k < 4; ++k) t += std::format(" {}", g_counts[k].load(RX));
  return t;
}

usize live_count() {
  const std::lock_guard lock(g_live_mu);
  return g_live.size();
}

uptr base() { return g_range[0].load(RX); }

uptr live_at(usize i) {
  const std::lock_guard lock(g_live_mu);
  if (i >= g_live.size()) return 0;
  return std::next(g_live.begin(), static_cast<std::ptrdiff_t>(i))->first;
}

}  // namespace detail

}  // namespace larp::gpu::wcdemand
