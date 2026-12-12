// Host objects made, counted by who asked (made.rs 15-61; gpu-host-g4). See made.h.
#include "larp/gpu/made.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

namespace larp::gpu::made {

namespace {

MadeCalls g_calls = real_made_calls();

// (what, file, line, column): the Rust's (what, Location), in key order.
using Site = std::tuple<std::string, std::string, u32, u32>;
std::mutex g_mu;
std::map<Site, std::pair<u64, u64>> g_made;

// Rust's {:.N} of an f64: NaN as "NaN", the infinities as "inf"/"-inf".
std::string fixed(f64 x, int digits) {
  if (std::isnan(x)) return "NaN";
  if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
  return std::format("{:.{}f}", x, digits);
}

}  // namespace

void set_made_calls(const MadeCalls& calls) noexcept { g_calls = calls; }
const MadeCalls& made_calls() noexcept { return g_calls; }

void at(std::string_view what, u64 bytes, std::string_view file, u32 line, u32 column) {
  const std::lock_guard lock(g_mu);
  auto& entry = g_made[Site{std::string(what), std::string(file), line, column}];
  entry.first += 1;
  entry.second += bytes;
}

void log(f64 frames) {
  std::map<Site, std::pair<u64, u64>> made;
  {
    const std::lock_guard lock(g_mu);
    made.swap(g_made);
  }
  std::vector<std::pair<Site, std::pair<u64, u64>>> sites(made.begin(), made.end());
  std::stable_sort(sites.begin(), sites.end(), [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
  u64 all = 0;
  u64 bytes = 0;
  for (const auto& s : sites) {
    all += s.second.first;
    bytes += s.second.second;
  }
  const auto short_of = [](const std::string& file, u32 line) {
    const usize cut = file.find_last_of("/\\");
    return std::format("{}:{}", cut == std::string::npos ? file : file.substr(cut + 1), line);
  };
  std::string said;
  for (usize i = 0; i < std::min<usize>(sites.size(), 16); ++i) {
    const auto& [site, nb] = sites[i];
    if (i != 0) said += ", ";
    said += std::format("{} at {} {} ({} KiB each)", std::get<0>(site), short_of(std::get<1>(site), std::get<2>(site)),
                        fixed(static_cast<f64>(nb.first) / frames, 2),
                        fixed(static_cast<f64>(nb.second) / static_cast<f64>(std::max<u64>(nb.first, 1)) / 1024.0, 0));
  }
  const std::array<u64, 5> c = g_calls.heaps_counts != nullptr ? g_calls.heaps_counts() : std::array<u64, 5>{};
  if (g_calls.debug == nullptr) return;
  g_calls.debug(std::format(
      "host objects made a frame: {} ({} MB) at {} places: {}; buffers placed in heaps of ours since the start: {} ({} "
      "given back, {} whose piece is lost), in {} heaps ({} released since the start)",
      fixed(static_cast<f64>(all) / frames, 1), fixed(static_cast<f64>(bytes) / frames / 1e6, 2), sites.size(), said,
      c[0], c[1], c[2], c[3], c[4]));
}

namespace detail {
void reset() {
  const std::lock_guard lock(g_mu);
  g_made.clear();
}
}  // namespace detail

}  // namespace larp::gpu::made
