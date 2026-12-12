// host.rs's copy_line (1047-1080; gpu-host-g10). See meter_wiring.h.
#include "larp/gpu/meter_wiring.h"

#include <cmath>
#include <format>

#include "larp/core/log.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/host_lists.h"

namespace larp::gpu::host {

namespace {

CopyLineCalls g_calls = real_copy_line_calls();

// Rust's {:.N} of an f64: NaN as "NaN", the infinities as "inf"/"-inf".
std::string fixed(f64 x, int digits) {
  if (std::isnan(x)) return "NaN";
  if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
  return std::format("{:.{}f}", x, digits);
}

}  // namespace

void set_copy_line_calls(const CopyLineCalls& calls) noexcept { g_calls = calls; }
const CopyLineCalls& copy_line_calls() noexcept { return g_calls; }

CopyLineCalls real_copy_line_calls() noexcept {
  CopyLineCalls c;
  c.times = [] { return cardzones::times(); };
  c.say = [](bool info, const std::string& text) {
    log_text(info ? Level::Info : Level::Debug, "larp_gpu::host", text);
  };
  return c;
}

void copy_line(f64 frames) {
  ListPools& p = list_pools();
  std::array<u64, 2 * kCopyClasses + 2> c{};
  for (usize i = 0; i < c.size(); ++i) c[i] = p.copy_counts[i].exchange(0, std::memory_order_relaxed);
  const std::array<u64, 2> waits{p.copy_waits[0].exchange(0, std::memory_order_relaxed),
                                 p.copy_waits[1].exchange(0, std::memory_order_relaxed)};
  bool all_zero = waits[0] == 0 && waits[1] == 0;
  for (const u64 v : c) all_zero = all_zero && v == 0;
  if (all_zero) return;
  const auto n = [&](u64 v) { return static_cast<f64>(v) / frames; };
  const auto mb = [&](u64 v) { return static_cast<f64>(v) / 1e6 / frames; };
  const auto cls = [&](CopyClass k) {
    const usize i = 2 * static_cast<usize>(k);
    return std::pair<f64, f64>{n(c[i]), mb(c[i + 1])};
  };
  const auto h = cls(CopyClass::Heap);
  const auto o = cls(CopyClass::Object);
  const auto t = cls(CopyClass::Taken);
  const auto w = cls(CopyClass::Pieces);
  const std::string text = std::format(
      "the copy queue per frame: copies sent (MB) of the fed graphics heap {} ({}), of buffer objects {} ({}), of "
      "taken buffers {} ({}), of pieces {} ({}); {} lists, {} fence signals; host submissions put behind it {}, of "
      "them {} it had not reached",
      fixed(h.first, 1), fixed(h.second, 2), fixed(o.first, 1), fixed(o.second, 2), fixed(t.first, 1),
      fixed(t.second, 2), fixed(w.first, 1), fixed(w.second, 2), fixed(n(c[kCopyListCount]), 1),
      fixed(n(c[kCopySignalCount]), 1), fixed(n(waits[0]), 1), fixed(n(waits[1]), 1));
  if (g_calls.say == nullptr) return;
  g_calls.say(g_calls.times != nullptr && g_calls.times(), text);
}

}  // namespace larp::gpu::host
