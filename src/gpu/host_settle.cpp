// host.rs's checks of a submission against the line of flights (gpu-host-12b1; host.rs 5914-5925, 6709-6901) and what
// the queues and fences ask of the line (gpu-host-12b2; host.rs 6903-6918, 6995-7091).
#include "larp/gpu/shadow_copy.h"

#include "larp/gpu/host_settle.h"

#include <algorithm>
#include <memory>
#include <mutex>
#include <variant>

#include "larp/gpu/fence.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_plan.h"
#include "larp/gpu/host_touch.h"

namespace larp::gpu::host {

namespace {

SettleCalls g_calls = real_settle_calls();

const SettleCalls& c() noexcept { return g_calls; }

using Written = std::span<const std::pair<usize, usize>>;
using ByCopy = std::span<const std::tuple<usize, usize, usize>>;

}  // namespace

const SettleCalls& settle_calls() noexcept { return g_calls; }

void set_settle_calls(const SettleCalls& calls) noexcept {
  const SettleCalls real = real_settle_calls();
  g_calls = calls;
  auto fill = [](auto& entry, auto real_entry) {
    if (entry == nullptr) entry = real_entry;
  };
  fill(g_calls.writes_pending, real.writes_pending);
  fill(g_calls.merge_under_writes, real.merge_under_writes);
  fill(g_calls.holds_for, real.holds_for);
  fill(g_calls.wait_met, real.wait_met);
  fill(g_calls.settle, real.settle);
}

SettleCalls real_settle_calls() noexcept {
  SettleCalls r;
  r.writes_pending = [](shadow::Shadow& copy) { return copy.writes_pending(); };
  r.merge_under_writes = [](shadow::Shadow& copy, usize address, usize len, usize& runs_left) {
    return copy.merge_under_writes(address, len, runs_left);
  };
  r.holds_for = [](const queue::ValueWait& wait, u64 value) { return wait.holds_for(value); };
  r.wait_met = [](const queue::ValueWait& wait) { return wait.met(); };
  // Host::settle is host.rs's submission's (not ported yet): nothing to do.
  r.settle = [](usize) {};
  return r;
}

std::array<std::atomic<u64>, 18>& late_stats() noexcept {
  static std::array<std::atomic<u64>, 18> stats{};
  return stats;
}

std::array<std::atomic<u64>, 11>& late_waited() noexcept {
  static std::array<std::atomic<u64>, 11> waited{};
  return waited;
}

void join_ranges(std::vector<std::pair<usize, usize>>& ranges, std::span<const std::pair<usize, usize>> more) {
  for (const auto& r : more) {
    if (r.first < r.second) ranges.push_back(r);
  }
  std::ranges::sort(ranges);
  std::vector<std::pair<usize, usize>> out;
  out.reserve(ranges.size());
  for (const auto& [from, to] : ranges) {
    if (!out.empty() && from <= out.back().second) {
      out.back().second = std::max(out.back().second, to);
    } else {
      out.emplace_back(from, to);
    }
  }
  ranges = std::move(out);
}

void join_copy_ranges(std::vector<std::tuple<usize, usize, usize>>& ranges,
                      std::span<const std::tuple<usize, usize, usize>> more) {
  for (const auto& r : more) {
    if (std::get<1>(r) < std::get<2>(r)) ranges.push_back(r);
  }
  std::ranges::sort(ranges);
  std::vector<std::tuple<usize, usize, usize>> out;
  out.reserve(ranges.size());
  for (const auto& [owner, from, to] : ranges) {
    if (!out.empty() && std::get<0>(out.back()) == owner && from <= std::get<2>(out.back())) {
      std::get<2>(out.back()) = std::max(std::get<2>(out.back()), to);
    } else {
      out.emplace_back(owner, from, to);
    }
  }
  ranges = std::move(out);
}

bool flying() {
  if (!late()) return false;
  std::lock_guard lock(line_mutex());
  const Line& line = line_locked();
  // (With the relay: also while flights are being landed.)
  return line.settling ||
         std::ranges::any_of(line.line, [](const Late& l) { return std::holds_alternative<Flight>(l); });
}

std::optional<usize> late_blocked(std::span<const list::HostList* const> runs) {
  std::vector<std::pair<usize, usize>> written;
  std::vector<std::tuple<usize, usize, usize>> by_copy;
  {
    std::lock_guard lock(line_mutex());
    const Line& line = line_locked();
    if (line.written.empty()) return std::nullopt;
    written = line.written;
    by_copy = line.by_copy;
  }
  return blocked_by(written, by_copy, runs, true);
}

std::optional<std::pair<usize, std::optional<usize>>> blocked_by_steps(Written written, ByCopy by_copy,
                                                                       std::span<const Step> steps) {
  if (written.empty()) return std::nullopt;
  auto any_written = [&](usize from, usize to) { return touches(written, from, to); };
  std::optional<std::optional<usize>> read_stat;
  for (const Step& step : steps) {
    switch (step.kind) {
      case Step::Kind::Copy:
        // Done on the card in queue order (copy_late).
        if (planned(step)) continue;
        if (!read_stat && (any_written(step.src, step.src + step.len) || any_written(step.dst, step.dst + step.len))) {
          read_stat = std::optional<usize>{15};
        }
        break;
      case Step::Kind::Fill:
        // Done on the card in the list's prelude (fill_late).
        if (!read_stat && !planned(step) && any_written(step.src, step.src + step.len)) {
          read_stat = std::optional<usize>{16};
        }
        break;
      case Step::Kind::HostRead:
        if (!read_stat && any_written(step.src, step.src + step.len)) read_stat = std::optional<usize>{16};
        break;
      case Step::Kind::Refresh:
        if (!read_stat && !planned(step)) {
          const usize copy = reinterpret_cast<usize>(step.copy.get());
          if (touches_other(written, by_copy, copy, step.src, step.src + step.len)) {
            read_stat = std::optional<usize>{17};
          }
        }
        break;
      // A refresh of exactly a range reads title memory as a refresh does.
      case Step::Kind::Exact:
        if (!read_stat) {
          const usize copy = reinterpret_cast<usize>(step.copy.get());
          if (touches_other(written, by_copy, copy, step.src, step.src + step.len)) {
            read_stat = std::optional<usize>{17};
          }
        }
        break;
      case Step::Kind::Run: return std::pair{WHY_RUN, std::optional<usize>{}};
      case Step::Kind::GpuWrite:
      case Step::Kind::Host: break;
    }
  }
  if (!read_stat) return std::nullopt;
  return std::pair{WHY_READ, *read_stat};
}

std::optional<usize> blocked_by(Written written, ByCopy by_copy, std::span<const list::HostList* const> runs,
                                bool count) {
  if (written.empty()) return std::nullopt;
  std::optional<std::optional<usize>> read_stat;
  for (const list::HostList* list : runs) {
    std::optional<std::pair<usize, std::optional<usize>>> got;
    {
      std::lock_guard lock(list->deferred_mu);
      got = blocked_by_steps(written, by_copy, list->deferred.copies);
    }
    if (got) {
      if (got->first == WHY_RUN) return WHY_RUN;
      if (!read_stat) read_stat = got->second;
    }
  }
  if (read_stat) {
    if (count && *read_stat) late_stats()[**read_stat].fetch_add(1, std::memory_order_relaxed);
    return WHY_READ;
  }
  return std::nullopt;
}

bool stale_under_flights(std::span<const list::HostList* const> runs) {
  // Per copy, the span of what is refreshed (a flush brings that much up to date at most).
  std::vector<std::tuple<std::shared_ptr<shadow::Shadow>, usize, usize>> spans;
  for (const list::HostList* list : runs) {
    std::lock_guard lock(list->deferred_mu);
    for (const Step& step : list->deferred.copies) {
      // A range brought up to date exactly by the engine's size (Exact) leaves what shaders may be writing alone
      // just as a plain refresh does.
      if (step.kind != Step::Kind::Refresh && step.kind != Step::Kind::Exact) continue;
      if (!c().writes_pending(*step.copy)) continue;
      const auto s = std::ranges::find_if(spans, [&](const auto& t) { return std::get<0>(t) == step.copy; });
      if (s != spans.end()) {
        std::get<1>(*s) = std::min(std::get<1>(*s), step.src);
        std::get<2>(*s) = std::max(std::get<2>(*s), step.src + step.len);
      } else {
        spans.emplace_back(step.copy, step.src, step.src + step.len);
      }
    }
  }
  // The title's bytes are put in beside the flights' writes; a settle is still due where that could not be done. At
  // most this many changed runs go up to copies in the card's memory, each a copy of its own there.
  usize runs_left = 512;
  return std::ranges::any_of(spans, [&](const auto& t) {
    const auto& [copy, from, to] = t;
    return c().merge_under_writes(*copy, from, to - from, runs_left);
  });
}

bool late_signal(object::This fence, u64 value) {
  if (!late()) return false;
  {
    std::lock_guard lock(line_mutex());
    if (!line_locked().push_signal(fence, value)) return false;
    late_stats()[14].fetch_add(1, std::memory_order_relaxed);
  }
  // A signal alone (behind a settle under way) has no flight to wake the helper thread for it.
  line_moved().notify_one();
  relay_moved().notify_one();
  return true;
}

std::optional<std::array<u64, 2>> late_met(const queue::ValueWait& wait) {
  const auto [place, bytes] = wait.place();
  const usize address = static_cast<usize>(place);
  {
    std::lock_guard lock(line_mutex());
    const Line& line = line_locked();
    if (line.line.empty() && line.in_hand.empty()) return std::nullopt;
    bool unsure = touches(line.written, address, address + bytes);
    // (With the relay: first the writes of flights being landed, which the card has run.) A write of a flight in the
    // air counts from its own mark: the value of the flight's host queue fence signalled behind the list that holds
    // it, which is the flight's own fence unless that list ends at the write.
    struct Write {
      std::optional<std::tuple<usize, u64, u64>> by;  // (queue, fence, mark)
      usize at = 0;
      const queue::Written* what = nullptr;
      usize n = 0;
    };
    std::vector<Write> writes;
    for (const auto& [at, what, n] : line.in_hand) writes.push_back(Write{std::nullopt, at, &what, n});
    std::optional<std::pair<usize, u64>> flight;
    for (const Late& item : line.line) {
      if (const auto* f = std::get_if<Flight>(&item)) {
        flight = std::pair{f->queue, f->fence};
      } else if (const auto* w = std::get_if<LateWrite>(&item)) {
        std::optional<std::tuple<usize, u64, u64>> by;
        if (flight) by = std::tuple{flight->first, flight->second, w->fence};
        writes.push_back(Write{by, w->address, &w->what, w->bytes});
      }
    }
    for (const Write& w : writes) {
      if (w.at >= address + bytes || address >= w.at + w.n) continue;
      if (w.what->kind == queue::Written::Kind::Value && w.at == address && w.n >= bytes) {
        // Apply the same predicate as for the word in guest memory.
        if (c().holds_for(wait, w.what->value)) {
          late_stats()[13].fetch_add(1, std::memory_order_relaxed);
          std::array<u64, 2> after{};
          if (w.by) {
            const auto [queue, fence, mark] = *w.by;
            after[queue] = mark == 0 ? fence : std::min(mark, fence);
          }
          return after;
        }
      } else {
        unsure = true;
      }
    }
    if (!unsure) return std::nullopt;
  }
  settle_now(WHY_VALUE);
  if (c().wait_met(wait)) return std::array<u64, 2>{};
  return std::nullopt;
}

void settle_now(usize why) {
  if (!late()) return;
  c().settle(why);
}

void settle_for_fence() { settle_now(WHY_FENCE); }

void settle_for_suspend() { settle_now(WHY_SYNC); }

void set_line_landing(bool landing) {
  {
    std::lock_guard lock(line_mutex());
    line_locked().settling = landing;
  }
  if (!landing) line_landed().notify_all();
}

void fill_settle_hooks() noexcept {
  queue::QueueHooks q = queue::queue_hooks();
  q.host_late_signal = [](object::This fence, u64 value) { return late_signal(fence, value); };
  q.host_late_met = [](const queue::ValueWait& wait) { return late_met(wait); };
  q.host_settle_for_suspend = [] { settle_for_suspend(); };
  queue::set_queue_hooks(q);

  fence::FenceHooks f = fence::fence_hooks();
  f.host_settle_for_fence = [] { settle_for_fence(); };
  fence::set_fence_hooks(f);
}

}  // namespace larp::gpu::host
