// host.rs's line of flights (gpu-host-11b; see host_flights.h).
#include "larp/gpu/shadow_copy.h"

#include "larp/gpu/host_flights.h"

#include <algorithm>
#include <cstdlib>
#include <format>
#include <shared_mutex>

#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/host_pure.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/list.h"
#include "larp/gpu/queues.h"
#include "larp/gpu/shadow.h"

namespace larp::gpu::host {

namespace {

FlightCalls g_calls = real_flight_calls();

const FlightCalls& c() noexcept { return g_calls; }

// larp_core::switch::on("LARP_GPU_TIMING"): unset or an off word is off; an on word on; anything else on, with a
// warning (as host_buffers_win.cpp's).
bool read_timing_on() {
  const char* name = "LARP_GPU_TIMING";
  const char* raw = std::getenv(name);
  if (raw == nullptr) return false;
  std::string said(switches::detail::trimmed(raw));
  for (char& ch : said) {
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
  }
  if (said == "1" || said == "on" || said == "true" || said == "yes") return true;
  if (said.empty() || said == "0" || said == "off" || said == "false" || said == "no") return false;
  log_text(Level::Warn, "larp_core::switch",
           std::format("{}: \"{}\" is not a switch word, read as on; use 1 or 0", name, raw));
  return true;
}

// Rust's `{:x?}` of a (usize, usize).
std::string hex_pair(const shadow::Range& r) { return std::format("({:x}, {:x})", r.first, r.second); }

// Rust's `{:?}` of a str: quoted, with escape_debug for ASCII.
void debug_str(std::string& out, std::string_view s) {
  out.push_back('"');
  for (const char ch : s) {
    const auto u = static_cast<unsigned char>(ch);
    switch (ch) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\0': out += "\\0"; break;
      default:
        if (u < 0x20 || u == 0x7f) {
          out += std::format("\\u{{{:x}}}", u);
        } else {
          out.push_back(ch);
        }
    }
  }
  out.push_back('"');
}

struct InAir {
  std::shared_mutex mu;
  std::vector<shadow::Range> written;
  std::vector<std::tuple<usize, usize, usize>> by_copy;
};
InAir& in_air() {
  static InAir a;
  return a;
}

bool line_flights() {
  std::unique_lock lock(line_mutex(), std::try_to_lock);
  if (!lock.owns_lock()) return false;
  const std::vector<const Flight*> flights = flights_of(line_locked());
  if (!flights.empty()) say_flights(flights, "in the line at the removal", 0, true);
  return true;
}

}  // namespace

const FlightCalls& flight_calls() noexcept { return g_calls; }

void set_flight_calls(const FlightCalls& calls) noexcept {
  const FlightCalls real = real_flight_calls();
  g_calls = calls;
  auto fill = [](auto& entry, auto real_entry) {
    if (entry == nullptr) entry = real_entry;
  };
  fill(g_calls.copy_back_done, real.copy_back_done);
  fill(g_calls.race, real.race);
  fill(g_calls.hosts_of, real.hosts_of);
  fill(g_calls.fence_retain, real.fence_retain);
  fill(g_calls.fence_set, real.fence_set);
  fill(g_calls.timing_on, real.timing_on);
  fill(g_calls.queue_name, real.queue_name);
  fill(g_calls.say, real.say);
}

FlightCalls real_flight_calls() noexcept {
  FlightCalls r;
  r.copy_back_done = [](const shadow::ShadowRef& copy, std::span<const shadow::Range> ranges) {
    copy->copy_back_done(ranges);
  };
  r.race = [](usize kind, const std::string& what) { shadow::race(kind, what); };
  r.hosts_of = [](const queue::Taken& taken) { return list::hosts_of(taken); };
  r.fence_retain = [](object::This fence) { return fence::FenceRef::retain(fence); };
  r.fence_set = [](object::This fence, u64 value) { fence::set(fence, value); };
  r.timing_on = [] {
    static const bool on = read_timing_on();
    return on;
  };
  r.queue_name = [](usize queue) { return queues::name(queue); };
  r.say = [](bool error, std::string_view text) {
    log_text(error ? Level::Error : Level::Warn, "larp_gpu::host", text);
  };
  return r;
}

bool late() { return !c().timing_on(); }

bool fill_late() { return late(); }

// ---- release, Flight ----

const Touch* Flight::touch_ref() const {
  if (!touch) return nullptr;
  return &touch->get_or_build([this](const list::PreludeNotes& noted, u64 from) {
    const std::vector<const list::HostList*> hosts = c().hosts_of(lists);
    std::vector<const list::HostList*> runs;
    runs.reserve(order().size());
    for (const usize i : order()) runs.push_back(hosts.at(i));
    std::vector<usize> card_copies;
    if (card) {
      for (const CardRange& r : card->ranges) card_copies.push_back(reinterpret_cast<usize>(r.shadow.get()));
    }
    return Touch::of(runs, card_copies, noted, from);
  });
}

void release(const Flight& flight) {
  // Borrowed in the common case; copied only when ranges of back and closed are merged for the same copy.
  std::vector<std::pair<const shadow::ShadowRef*, ReleaseRanges>> all;
  all.reserve(flight.back.size() + flight.closed.size());
  for (const auto& [copy, ranges] : flight.back) all.emplace_back(&copy, ReleaseRanges(ranges));
  for (const Closed& closed : flight.closed) {
    const auto it = std::find_if(all.begin(), all.end(),
                                 [&](const auto& e) { return e.first->get() == closed.copy.get(); });
    if (it != all.end()) {
      const u64 number = flight.number;
      merge_release_ranges(it->second, closed.ranges, [&](const shadow::Range& range) {
        c().race(1, std::format("flight {}: {} both written and closed, or closed twice", number, hex_pair(range)));
      });
    } else {
      all.emplace_back(&closed.copy, ReleaseRanges(closed.ranges));
    }
  }
  for (const auto& [copy, ranges] : all) c().copy_back_done(*copy, ranges.view());
}

// ---- the line ----

bool Line::push_signal(object::This fence, u64 value) {
  if (line.empty() && !settling) return false;
  line.emplace_back(LateSignal{c().fence_retain(fence), value});
  return true;
}

void settle_late_signal(fence::FenceRef fence, u64 value) { c().fence_set(fence.as_this(), value); }

std::mutex& line_mutex() noexcept {
  static std::mutex mu;
  return mu;
}

Line& line_locked() noexcept {
  static Line line;
  return line;
}

std::condition_variable& line_moved() noexcept {
  static std::condition_variable cv;
  return cv;
}

std::condition_variable& relay_moved() noexcept {
  static std::condition_variable cv;
  return cv;
}

std::condition_variable& line_landed() noexcept {
  static std::condition_variable cv;
  return cv;
}

// ---- IN_AIR ----

void in_air_changed(std::span<const shadow::Range> written, std::span<const std::tuple<usize, usize, usize>> by_copy) {
  InAir& a = in_air();
  const std::unique_lock lock(a.mu);
  a.written.assign(written.begin(), written.end());
  a.by_copy.assign(by_copy.begin(), by_copy.end());
}

bool flights_write(usize from, usize to) {
  InAir& a = in_air();
  const std::shared_lock lock(a.mu);
  return touches(a.written, from, to);
}

bool flights_write_only(const shadow::Shadow* copy, usize from, usize to) {
  const auto owner = reinterpret_cast<usize>(copy);
  InAir& a = in_air();
  const std::shared_lock lock(a.mu);
  return std::all_of(a.by_copy.begin(), a.by_copy.end(), [&](const auto& w) {
    const auto& [o, start, end] = w;
    return !(start < to && from < end) || o == owner;
  });
}

// ---- saying the flights ----

std::vector<const Flight*> flights_of(const Line& line) {
  std::vector<const Flight*> out;
  for (const Late& l : line.line) {
    if (const Flight* f = std::get_if<Flight>(&l)) out.push_back(f);
  }
  return out;
}

void say_flights(std::span<const Flight* const> flights, std::string_view what, usize noted, bool error) {
  (void)noted;
  std::string numbers = "[";
  for (usize i = 0; i < flights.size(); ++i) {
    if (i > 0) numbers += ", ";
    numbers += std::to_string(flights[i]->number);
  }
  numbers += "]";
  c().say(error, std::format("{}: {} flights, oldest first (the order they land in): submissions {}", what,
                             flights.size(), numbers));
  for (const Flight* f : flights) {
    const std::vector<const list::HostList*> hosts = c().hosts_of(f->lists);
    const std::vector<usize>& order = f->order();
    for (usize k = 0; k < order.size(); ++k) {
      const usize n = order[k];
      if (n >= hosts.size()) continue;
      const list::HostList* list = hosts[n];
      std::string pipelines = "{";
      {
        const std::lock_guard lock(list->pipelines_mu);
        bool first = true;
        for (const std::string& p : list->pipelines) {
          if (!first) pipelines += ", ";
          first = false;
          debug_str(pipelines, p);
        }
      }
      pipelines += "}";
      c().say(error, std::format("{}, submission {} ({} queue, fence {}), list {} ({} of {} as they run): pipelines {}",
                                 what, f->number, c().queue_name(f->queue), f->fence, n, k + 1, order.size(),
                                 pipelines));
    }
  }
}

// ---- the tables ----

void fill_flight_hooks() noexcept {
  draw::DrawHooks d = draw::draw_hooks();
  d.host_late = [] { return late(); };
  d.host_flights_write = [](usize start, usize end) { return flights_write(start, end); };
  d.host_flights_write_only = [](const shadow::ShadowRef& copy, usize start, usize end) {
    return flights_write_only(copy.get(), start, end);
  };
  draw::set_draw_hooks(d);

  fence::FenceHooks f = fence::fence_hooks();
  f.host_late = [] { return late(); };
  fence::set_fence_hooks(f);

  list::ListHooks l = list::list_hooks();
  l.host_late = [] { return late(); };
  list::set_list_hooks(l);

  queue::QueueHooks q = queue::queue_hooks();
  q.host_late = [] { return late(); };
  queue::set_queue_hooks(q);

  report_hooks().line_flights = line_flights;
}

}  // namespace larp::gpu::host
