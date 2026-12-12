// host.rs's report lines and failure reporting (gpu/host_report.h).
#include "larp/gpu/host_report.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <format>
#include <thread>

#include "larp/gpu/host_retire.h"

namespace larp::gpu::host {

namespace {

constexpr auto RX = std::memory_order_relaxed;

u64 since_us(u64 now, u64 at) noexcept { return now > at ? now - at : 0; }

struct PresentsAhead {
  // Presents in the air by the submission they flew as, and when their Present returned.
  std::deque<std::pair<u64, u64>> flying;
  u64 presents = 0;
  // Earlier presents in the air at a present: summed, the most.
  std::pair<u64, u64> air{};
  // Present calls, us: summed, the longest.
  std::pair<u64, u64> call{};
  // From Present returning to the flight landing, us: landings, summed, the longest.
  std::array<u64, 3> land{};
};

struct Presents {
  std::mutex lock;
  std::optional<PresentsAhead> p;
};
Presents& presents() {
  static Presents* const p = new Presents();
  return *p;
}

std::atomic<void (*)(std::string_view)> g_on_failure{nullptr};
std::atomic<void (*)()> g_on_every_report{nullptr};
std::atomic<void (*)()> g_on_frame_thread{nullptr};
struct Reports {
  std::mutex lock;
  std::vector<void (*)()> list;
};
Reports& report_list() {
  static Reports* const r = new Reports();
  return *r;
}

template <class F>
void set_once(std::atomic<F>& slot, F f) {
  F none = nullptr;
  slot.compare_exchange_strong(none, f, std::memory_order_acq_rel);
}

void say(Level level, std::string_view text) {
  if (auto log = report_hooks().log) {
    log(level, text);
  } else {
    log_text(level, "larp_gpu::host", text);
  }
}

u64 now() { return report_hooks().now ? report_hooks().now() : now_us(); }

std::string_view phase_text(u64 phase) {
  switch (phase) {
    case 0: return "between submissions";
    case 1: return "preparing a submission";
    case 2: return "waiting for the card to run a submission";
    default: return "copying back what a submission wrote";
  }
}

}  // namespace

#if defined(_WIN32)
namespace detail {
std::string pipeline_removal_note();               // host_report_win.cpp
std::optional<std::string> vkd3d_config_env();     // host_report_win.cpp
}  // namespace detail
#endif

ReportCounters& report_counters() noexcept {
  static ReportCounters* const c = new ReportCounters();
  return *c;
}

ReportHooks& report_hooks() noexcept {
  static ReportHooks hooks;
  return hooks;
}

// ---- removal ----

std::string removal_context_at(u64 now) {
  Retirement& r = retirement();
  const Submitting s = submitting_state();
  const u64 started = r.started.load(RX);
  const u64 finished = r.finished.load(RX);
  // Submissions sent ahead run on the card whatever the submitting thread is doing.
  const u64 open = started > finished ? started - finished : 0;
  std::string card;
  if (s.phase == 2) {
  } else if (open == 0) {
    card = " (nothing of ours was running on the card)";
  } else {
    card = std::format(" ({} submissions started and not finished)", open);
  }
  std::string note;
  if (report_hooks().removal_note) {
    note = report_hooks().removal_note();
  } else {
#if defined(_WIN32)
    note = detail::pipeline_removal_note();
#endif
  }
  std::string text = std::format(
      "the submitting thread was {}{}, of {} lists, for {:.1f} ms; {}; objects let go at once {} and after a running "
      "submission {}; submissions started {} finished {}",
      phase_text(s.phase), card, s.lists, static_cast<f64>(since_us(now, s.since)) / 1000.0, note,
      r.retirements[0].load(RX), r.retirements[1].load(RX), started, finished);
  const std::vector<TrailEntry> trail = trail_entries();
  text += std::format("; the last {} things done, newest last:", trail.size());
  for (const TrailEntry& e : trail) {
    text += std::format("\n  {:.1f} ms before, thread {}: {}", static_cast<f64>(since_us(now, e.at)) / 1000.0,
                        e.thread, e.what);
  }
  return text;
}

std::string removal_context() { return removal_context_at(now()); }

void log_removal_context() {
  if (report_counters().removal_said.exchange(true, RX)) return;
  say(Level::Error, std::format("device removal: {}", removal_context()));
  if (auto flights = report_hooks().line_flights; flights != nullptr && !flights()) {
    say(Level::Error,
        "device removal: the line of flights sent ahead was held by another thread; its flights are not said");
  }
}

// ---- the submission lock's holder and the card's clock ----

bool working_at(bool on, u64 now) {
  ReportCounters& c = report_counters();
  const u64 at = now + 1;
  const u64 since = c.working[1].exchange(on ? at : 0, RX);
  if (since != 0) c.working[0].fetch_add(since_us(at, since), RX);
  return since != 0;
}
bool working(bool on) { return working_at(on, now()); }

u64 worked_at(u64 now) {
  ReportCounters& c = report_counters();
  const u64 since = c.working[1].load(RX);
  const u64 more = since != 0 ? since_us(now + 1, since) : 0;
  return c.working[0].load(RX) + more;
}
u64 worked() { return worked_at(now()); }

void stood_at(u64 since, u64 now) { report_counters().card_clock_us[2].fetch_add(since_us(now, since), RX); }
void stood(u64 since) { stood_at(since, now()); }

ClockState clock_state_at(u64 now) {
  ClockState s;
  s.idle = {now, now};
  s.gaps.since = s.gaps.last = now;
  s.gaps.worked = worked_at(now);
  return s;
}

namespace {

// Called with the clock lock held before a graphics state transition.
// Split open intervals at frame boundaries too. The working counter is
// sampled across threads, so cap its delta at the interval length.
void accrue(ClockState& state, u64 now) {
  GraphicsGaps& g = state.gaps;
  const u64 elapsed = since_us(now, g.last);
  const u64 worked_now = worked_at(now);
  if (state.idle[0]) {
    if (g.presenting) {
      g.present += elapsed;
    } else {
      const u64 preparing = std::min(elapsed, since_us(worked_now, g.worked));
      g.preparing += preparing;
      g.title += elapsed - preparing;
    }
  } else if (g.copying) {
    g.copy += elapsed;
  } else if (state.held[0]) {
    g.compute += elapsed;
  }
  g.last = now;
  g.worked = worked_now;
}

}  // namespace

void graphics_present_at(ClockState& state, bool on, u64 now) {
  accrue(state, now);
  state.gaps.presenting = on;
}

void graphics_copy_at(ClockState& state, bool on, u64 now) {
  accrue(state, now);
  state.gaps.copying = on;
}

std::optional<GraphicsGaps> graphics_frame_at(ClockState& state, u64 now) {
  accrue(state, now);
  GraphicsGaps& g = state.gaps;
  ++g.frames;
  if (since_us(now, g.since) < 60'000'000) return std::nullopt;
  const GraphicsGaps window = g;
  g.since = now;
  g.frames = g.title = g.preparing = g.present = g.copy = g.compute = g.sends = g.copy_waits = 0;
  return window;
}

std::string graphics_gap_text(const GraphicsGaps& g, bool watched) {
  if (!watched) return "graphics queue idle estimate unavailable (no graphics fence watcher)";
  const f64 frames = static_cast<f64>(std::max<u64>(1, g.frames));
  const auto ms = [frames](u64 us) { return static_cast<f64>(us) / 1000.0 / frames; };
  return std::format("graphics queue idle estimate over {} frames, ms/frame: total {:.3f}, awaiting next title "
                     "submission (residual) {:.3f}, layer preparing {:.3f}, copy queue {:.3f}, Present {:.3f}, "
                     "compute queue {:.3f}. Per frame {:.1f} sends, {:.1f} copy waits{}",
                     g.frames, ms(g.title + g.preparing + g.copy + g.present + g.compute), ms(g.title),
                     ms(g.preparing), ms(g.copy), ms(g.present), ms(g.compute), static_cast<f64>(g.sends) / frames,
                     static_cast<f64>(g.copy_waits) / frames, g.watching ? "" : " (queue wait watcher unavailable)");
}

void clock_both(ClockState& state, u64 now) {
  bool on = true;
  for (usize q = 0; q < 2; ++q) on = on && !state.idle[q] && !state.held[q];
  if (on) {
    if (!state.both) state.both = now;
  } else if (state.both) {
    const u64 since = *state.both;
    state.both.reset();
    report_counters().card_clock_us[3].fetch_add(since_us(now, since), RX);
  }
}

u64 card_clock_sent(ClockState& state, usize queue, u64 now) {
  if (queue == 0) {
    accrue(state, now);
    ++state.gaps.sends;
  }
  state.sent[queue] += 1;
  const u64 value = state.sent[queue];
  if (state.idle[queue]) {
    state.idle[queue].reset();
    if (state.none) {
      const auto [since, worked_then] = *state.none;
      state.none.reset();
      ReportCounters& c = report_counters();
      c.card_clock_us[0].fetch_add(since_us(now, since), RX);
      c.card_clock_us[1].fetch_add(since_us(worked_at(now), worked_then), RX);
    }
    clock_both(state, now);
  }
  return value;
}

void card_clock_wait(ClockState& state, usize queue, u64 value, bool copy) {
  auto& waits = state.waits[queue];
  if (copy) {
    ++state.gaps.copy_waits;
    // Only the latest consecutive feeder fence before a send matters to
    // the observer. Never combine across work or another kind of wait.
    if (!waits.empty() && waits.back().copy && waits.back().before == state.sent[queue]) {
      waits.back().value = value;
      return;
    }
  }
  waits.push_back({state.sent[queue], value, copy});
}

void card_clock_reached(ClockState& state, usize queue, u64 target, u64 now) {
  if (state.sent[queue] == target && !state.idle[queue]) {
    if (queue == 0) graphics_copy_at(state, false, now);
    state.idle[queue] = now;
    clock_both(state, now);
    if (state.idle[1 - queue]) state.none = std::pair{now, worked_at(now)};
  }
}

void card_clock_held_from(ClockState& state, usize queue, u64 now) {
  if (queue == 0) accrue(state, now);
  state.held[queue] = now;
  clock_both(state, now);
}

void card_clock_held_until(ClockState& state, usize queue, u64 now) {
  if (state.held[queue]) {
    if (queue == 0) accrue(state, now);
    const u64 since = *state.held[queue];
    state.held[queue].reset();
    report_counters().card_clock_us[4 + queue].fetch_add(since_us(now, since), RX);
  }
  clock_both(state, now);
}

// ---- the presents sent ahead ----

void present_ahead_at(u64 flown, u64 air, u64 call_us, u64 now) {
  Presents& ps = presents();
  const std::scoped_lock lock(ps.lock);
  if (!ps.p) ps.p.emplace();
  PresentsAhead& p = *ps.p;
  p.presents += 1;
  p.air = {p.air.first + air, std::max(p.air.second, air)};
  p.call = {p.call.first + call_us, std::max(p.call.second, call_us)};
  p.flying.emplace_back(flown, now);
}

void presents_landed_at(u64 last, u64 now) {
  Presents& ps = presents();
  const std::scoped_lock lock(ps.lock);
  if (!ps.p) return;
  PresentsAhead& p = *ps.p;
  while (!p.flying.empty()) {
    const auto [flown, since] = p.flying.front();
    if (flown > last) break;
    p.flying.pop_front();
    const u64 us = since_us(now, since);
    p.land = {p.land[0] + 1, p.land[1] + us, std::max(p.land[2], us)};
  }
}

std::optional<std::string> presents_ahead_text() {
  Presents& ps = presents();
  const std::scoped_lock lock(ps.lock);
  if (!ps.p) return std::nullopt;
  PresentsAhead& p = *ps.p;
  if (p.presents == 0) return std::nullopt;
  const f64 n = static_cast<f64>(p.presents);
  const f64 land_average =
      p.land[0] == 0 ? 0.0 : static_cast<f64>(p.land[1]) / static_cast<f64>(p.land[0]) / 1000.0;
  std::string text = std::format(
      "presents sent ahead: {} since the last line; earlier presents the card had not finished at each: {:.2f} on "
      "average, {} at most; the swap chain's Present call {:.2f} ms on average, {:.1f} ms the longest; from that call "
      "to the present's flight landing {:.1f} ms on average, {:.1f} ms the longest ({} landed)",
      p.presents, static_cast<f64>(p.air.first) / n, p.air.second, static_cast<f64>(p.call.first) / n / 1000.0,
      static_cast<f64>(p.call.second) / 1000.0, land_average, static_cast<f64>(p.land[2]) / 1000.0, p.land[0]);
  p.presents = 0;
  p.air = {};
  p.call = {};
  p.land = {};
  return text;
}

void presents_ahead_line() {
  if (std::optional<std::string> text = presents_ahead_text()) say(Level::Debug, *text);
}

void presents_reset() {
  Presents& ps = presents();
  const std::scoped_lock lock(ps.lock);
  ps.p.reset();
}

// ---- the frame lines' parts ----

std::optional<f64> card_clock_line(f64 frames, f64 ms) {
  ReportCounters& c = report_counters();
  std::array<f64, 6> v{};
  for (usize i = 0; i < 6; ++i) v[i] = static_cast<f64>(c.card_clock_us[i].exchange(0, RX)) / 1000.0 / frames;
  if (!(c.card_clock_watched[0].load(RX) && c.card_clock_watched[1].load(RX))) return std::nullopt;
  const auto [idle, behind, stood_ms, both, graphics, compute] = v;
  const f64 busy = ms > 0.0 ? std::clamp(100.0 * (1.0 - idle / ms), 0.0, 100.0) : 0.0;
  say(Level::Debug,
      std::format("the card's clock per frame: nothing of ours queued {:.1f} ms (the card about {:.0f}% busy by this "
                  "count), {:.1f} ms of that while the submitting thread was working (the card idle behind us), the "
                  "rest while the title had not submitted; the submitting thread stood waiting for the card {:.1f} "
                  "ms; both host queues had something of ours to run, neither standing at a wait for the other, "
                  "{:.1f} ms; standing at a wait for the other queue: the graphics queue {:.1f} ms, the compute "
                  "queue {:.1f} ms",
                  idle, busy, behind, stood_ms, both, graphics, compute));
  return busy;
}

std::string card_memory_line(const std::array<std::array<u64, 4>, 2>& groups) {
  const auto& [own, shared] = groups;
  return std::format(
      "  card memory, the system's count: the card's own in use {} MB of a budget of {} MB, the PC's shared with the "
      "card in use {} MB of {} MB",
      own[1] >> 20, own[0] >> 20, shared[1] >> 20, shared[0] >> 20);
}

std::string busy_text(std::optional<f64> busy) {
  if (busy) return std::format("the card about {:.0f}% busy", *busy);
  return "the card's busy share unknown (no card clock)";
}

// ---- what the runtime asked to be told ----

void on_failure(void (*report)(std::string_view text)) { set_once(g_on_failure, report); }

void on_report(void (*report)()) {
  Reports& r = report_list();
  const std::scoped_lock lock(r.lock);
  r.list.push_back(report);
}

void on_every_report(void (*report)()) { set_once(g_on_every_report, report); }

void on_frame_thread(void (*start)()) { set_once(g_on_frame_thread, start); }

std::vector<void (*)()> reports() {
  Reports& r = report_list();
  const std::scoped_lock lock(r.lock);
  return r.list;
}

void (*every_report())() { return g_on_every_report.load(std::memory_order_acquire); }

void frame_thread() {
  if (auto start = g_on_frame_thread.load(std::memory_order_acquire)) start();
}

// ---- failure ----

bool has_dred_report(std::string_view text) noexcept {
  for (const std::string_view marker : {"; page fault", "; breadcrumbs", "; no device-removed data", "; no breadcrumbs"}) {
    if (text.find(marker) != std::string_view::npos) return true;
  }
  return false;
}

std::optional<std::string> vkd3d_reports_faults_from(std::optional<std::string_view> config) {
  if (!config) return std::nullopt;
  std::string_view rest = *config;
  for (;;) {
    const usize cut = rest.find_first_of(",;");
    const std::string_view o = rest.substr(0, cut);
    if (o == "fault" || o == "breadcrumbs" || o == "breadcrumbs_sync" || o == "breadcrumbs_trace") {
      return std::string(*config);
    }
    if (cut == std::string_view::npos) return std::nullopt;
    rest.remove_prefix(cut + 1);
  }
}

std::optional<std::string> vkd3d_reports_faults() {
  std::optional<std::string> config;
  if (report_hooks().vkd3d_config) {
    config = report_hooks().vkd3d_config();
  } else {
#if defined(_WIN32)
    config = detail::vkd3d_config_env();
#else
    if (const char* v = std::getenv("VKD3D_CONFIG")) config = std::string(v);
#endif
  }
  if (!config) return std::nullopt;
  return vkd3d_reports_faults_from(std::string_view(*config));
}

std::string fail_report(std::string what) {
  const ReportHooks& h = report_hooks();
  std::string text = std::move(what);
  bool removed = false;
  if (h.host_present != nullptr && h.host_present()) {
    if (std::optional<std::string> e = h.removed_reason != nullptr ? h.removed_reason() : std::nullopt) {
      removed = true;
      text += std::format("; device removed: {}", *e);
      // A copy/upload/view thread can discover the removal before a submitting thread does. Collect DRED here
      // too, or that first failure loses the fault address and command-list breadcrumbs.
      if (h.dred_on != nullptr && h.dred_on() && !has_dred_report(text)) {
        if (h.removal_data != nullptr) text += h.removal_data();
      }
      log_removal_context();
    }
    if (std::optional<std::string> first = h.log_messages != nullptr ? h.log_messages() : std::nullopt) {
      text += std::format("; debug layer: {}", *first);
    } else if (!(h.has_messages != nullptr && h.has_messages())) {
      text +=
          "; no debug layer messages (LARP_D3D12_DEBUG=1, where the D3D12 has the layer; vkd3d-proton has none, and "
          "reports a fault in its own log with VKD3D_CONFIG=fault and VKD3D_DEBUG=err)";
    }
  }
  say(Level::Error, text);
  // The card driver's dump of the fault, if Aftermath is on: written by a thread of the driver's, which the end
  // of the process would cut off.
  if (removed && h.aftermath_wait_dump != nullptr) h.aftermath_wait_dump();
  // vkd3d-proton marks the device removed before it writes its fault report (up to 5 s to see the loss, 1 s for
  // the driver's report); ending the process at once would cut the report off.
  if (removed) {
    if (std::optional<std::string> config = vkd3d_reports_faults()) {
      say(Level::Error, std::format("device removal: the process ends in 6 s, after vkd3d-proton's fault report "
                                    "(VKD3D_CONFIG={})",
                                    *config));
      if (h.sleep_s != nullptr) {
        h.sleep_s(6);
      } else {
        std::this_thread::sleep_for(std::chrono::seconds(6));
      }
    }
  }
  return text;
}

void fail(std::string what) {
  const std::string text = fail_report(std::move(what));
  if (auto report = g_on_failure.load(std::memory_order_acquire)) report(text);
  std::abort();
}

}  // namespace larp::gpu::host
