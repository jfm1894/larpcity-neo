// formatviews.rs's pair table, casts_for, casting and counts. See gpu/formatviews.h. The real calls and install()
// are formatviews_win.cpp's.
#include "larp/gpu/formatviews.h"

#include <algorithm>
#include <mutex>

#include "larp/gpu/formats.h"

namespace larp::gpu::formatviews {

namespace {

std::array<std::atomic<u64>, kCounts> g_count{};

FormatviewsCalls g_calls = real_formatviews_calls();

}  // namespace

const FormatviewsCalls& formatviews_calls() noexcept { return g_calls; }

void set_formatviews_calls(const FormatviewsCalls& calls) noexcept {
  const FormatviewsCalls real = real_formatviews_calls();
  g_calls = calls;
  if (g_calls.host_casting == nullptr) g_calls.host_casting = real.host_casting;
  if (g_calls.said == nullptr) g_calls.said = real.said;
}

ID3D12Device10* casting() {
  static std::once_flag said;
  const std::optional<HostCasting> host = g_calls.host_casting();
  if (!host) return nullptr;
  std::call_once(said, [&] { g_calls.said(host->relaxed, host->device10); });
  return host->device;
}

bool pair(u32 written, u32 read) noexcept {
  return std::find(kCasts.begin(), kCasts.end(), std::pair{written, read}) != kCasts.end();
}

std::vector<u32> casts_for(u32 format, u32 flags, u32 samples, std::span<const u32> title) {
  constexpr u32 kDepth = 0x2;
  constexpr u32 kUnordered = 0x4;
  std::vector<u32> casts;
  if ((flags & kUnordered) != 0 && (flags & kDepth) == 0 && samples <= 1) {
    for (const auto& c : kCasts) {
      if (c.first == format) casts.push_back(c.second);
    }
  }
  for (const u32 t : title) {
    const u32 f = formats::pc_format(t);
    if (f != 0 && f != format && std::find(casts.begin(), casts.end(), f) == casts.end()) casts.push_back(f);
  }
  return casts;
}

void add(N n, u64 by) noexcept { g_count[static_cast<usize>(n)].fetch_add(by, std::memory_order_relaxed); }

void sub(N n, u64 by) noexcept { g_count[static_cast<usize>(n)].fetch_sub(by, std::memory_order_relaxed); }

u64 count(N n) noexcept { return g_count[static_cast<usize>(n)].load(std::memory_order_relaxed); }

}  // namespace larp::gpu::formatviews
