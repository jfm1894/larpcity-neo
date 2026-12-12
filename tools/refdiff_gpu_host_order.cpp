// refdiff gpu-host-order (gpu-host-17a): host.rs's order, queue_clock, queue_pix_set_marker, signal, send_lists,
// send_groups, has_flights, flights, graphics_send, sends_signal, tiles_send, geometry_tiles_sent and
// copies_behind_tiles (host_order.cpp) against the Rust's lines verbatim on stand-ins (seed 0x4057_017a). Per case: the
// error code; the queues' signalled and waited values, sends made, the tile fence's sent and waited values; what each
// fence reports finished; the card's clock (on in half) with its sent counts; the calibration; 0-4 items in the line
// (flights of either queue with a touch known in two of three, or signals); then 1-4 calls drawn, one or two of their
// fallible calls failing. Every stand-in says what it is asked; the state is said after each call. Never two draws in
// one expression.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_order.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_relay.h"
#include "larp/gpu/host_report.h"

using namespace larp;
namespace ho = larp::gpu::host;

namespace {

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

std::string g_said;
usize g_next = 16;
u32 g_ask = 0;
u64 g_mask = 0;
u32 g_code = 0x8007'0057;
// What the stand-in of host::fail throws.
struct Failed {};
bool g_clock_on = false;
std::map<usize, u64> g_completed;
std::array<u64, 3> g_calibration{};
std::map<const ho::Touch*, usize> g_touch_ids;

void say(const std::string& line) {
  g_said += line;
  g_said += '\n';
}
std::string take_out() { return std::exchange(g_said, {}); }
usize new_id() { return g_next++; }
bool bad() {
  const u32 k = g_ask++;
  return k < 64 && ((g_mask >> k) & 1) == 1;
}
ho::WinError err() { return ho::error_from_hresult(static_cast<i32>(g_code)); }
const char* ok_or(bool failed) { return failed ? "fails" : "ok"; }
usize id(const void* p) { return reinterpret_cast<usize>(p); }
template <class T>
T* obj(usize v) {
  return reinterpret_cast<T*>(v);
}
ho::CardClock& card_clock() {
  static ho::CardClock* const clock = new ho::CardClock;
  return *clock;
}

ho::OrderCalls stand_order_calls() {
  ho::OrderCalls c;
  c.completed = [](void* fence) -> u64 {
    const auto at = g_completed.find(id(fence));
    const u64 v = at == g_completed.end() ? 0 : at->second;
    say(std::format("f{} completed {}", id(fence), v));
    return v;
  };
  c.wait = [](void* queue, void* fence, u64 value) -> std::expected<void, ho::WinError> {
    const bool failed = bad();
    say(std::format("q{} wait f{} {} {}", id(queue), id(fence), value, ok_or(failed)));
    if (failed) return std::unexpected(err());
    return {};
  };
  c.signal = [](void* queue, void* fence, u64 value) -> std::expected<void, ho::WinError> {
    const bool failed = bad();
    say(std::format("q{} signal f{} {} {}", id(queue), id(fence), value, ok_or(failed)));
    if (failed) return std::unexpected(err());
    return {};
  };
  c.execute = [](void* queue, std::span<ID3D12CommandList* const> lists) {
    std::string line = std::format("q{} execute", id(queue));
    for (ID3D12CommandList* l : lists) line += std::format(" c{}", id(l));
    say(line);
  };
  c.clock_calibration = [](void* queue) -> std::expected<std::pair<u64, u64>, ho::WinError> {
    const bool failed = bad();
    say(std::format("q{} calibration {}", id(queue), ok_or(failed)));
    if (failed) return std::unexpected(err());
    return std::pair{g_calibration[0], g_calibration[1]};
  };
  c.timestamp_frequency = [](void* queue) -> std::expected<u64, ho::WinError> {
    const bool failed = bad();
    say(std::format("q{} frequency {}", id(queue), ok_or(failed)));
    if (failed) return std::unexpected(err());
    return g_calibration[2];
  };
  c.set_marker = [](void* queue, std::span<const char16_t> wide) {
    std::string units;
    for (usize i = 0; i < wide.size(); ++i) units += std::format("{}{:x}", i > 0 ? " " : "", static_cast<u32>(wide[i]));
    say(std::format("q{} marker 0 {} [{}]", id(queue), wide.size() * 2, units));
  };
  c.sending = [](usize queue) { say(std::format("sending {}", queue)); };
  c.behind = [](usize queue, u8 what) { say(std::format("behind {} {}", queue, what)); };
  c.card_clock = [](ho::Host&) -> ho::CardClock* { return g_clock_on ? &card_clock() : nullptr; };
  c.submit_zone = [](const std::function<void()>& f) { f(); };
  // host::fail does not return: here it unwinds to the driver (as the Rust's panic).
  c.fail = [](std::string what) {
    say(std::format("fail {}", what));
    throw Failed{};
  };
  return c;
}

u64 mask(Mix& m, u32 asks) {
  switch (m.below(4)) {
    case 0: {
      const u32 a = m.below(asks);
      return u64{1} << a;
    }
    case 1: {
      const u32 a = m.below(asks);
      const u32 b = m.below(asks);
      return (u64{1} << a) | (u64{1} << b);
    }
    default: return 0;
  }
}

u32 code(Mix& m) {
  switch (m.below(3)) {
    case 0: return 0x8007'0057;
    case 1: return 0x887a'0005;
    default: return 0x8000'4005;
  }
}

constexpr std::array<std::string_view, 5> kNames = {"frame", "", std::string_view("a\0b", 3),
                                                    "w\xc3\xa4rme \xf0\x9f\x98\x80", "x\xdf\xbf\xe0\xa0\x80\xef\xbf\xbf"};

// Rust's `{:?}` of a Vec<usize> / Vec<u64>.
template <class T>
std::string debug_list(const std::vector<T>& v) {
  std::string out = "[";
  for (usize i = 0; i < v.size(); ++i) out += std::format("{}{}", i > 0 ? ", " : "", v[i]);
  return out + "]";
}

std::string say_state(ho::Host& host, const std::array<u64, 2>& submitted) {
  std::array<u64, 2> waited{};
  {
    const std::lock_guard lock(host.waited.lock);
    waited = host.waited.value;
  }
  std::string out = std::format(
      "state signalled {} {} waited {} {} made {} at {} tiles {} {} submitted {} {} clock", host.signalled[0].load(),
      host.signalled[1].load(), waited[0], waited[1], host.sends_made.load() ? 1 : 0, host.sends_at.load(),
      host.tiles_sent.load(), host.tiles_waited.load(), submitted[0], submitted[1]);
  ho::CardClock& clock = card_clock();
  const std::lock_guard lock(clock.lock);
  for (usize q = 0; q < 2; ++q) {
    out += std::format(" [{}", clock.state.sent[q]);
    for (const auto& w : clock.state.waits[q]) out += std::format(" {}:{}", w.before, w.value);
    out += "]";
  }
  return out;
}

std::string err_text(const ho::WinError& e) { return std::format("err {:#x}", static_cast<u32>(e.code())); }

std::string one_call(Mix& m, ho::Host& host, std::array<u64, 2>& submitted, u32 what, u64 tmask) {
  switch (what) {
    case 0: {
      const usize q = m.below(2);
      const u64 value = m.below(25);
      const usize why = m.below(8);
      say(std::format(" order {} {} {}", q, value, why));
      const bool ordered = ho::order(host, q, value, why);
      return std::format("ordered {}", ordered ? 1 : 0);
    }
    case 1: {
      const usize q = m.below(2);
      say(std::format(" queue_clock {}", q));
      const auto clock = ho::queue_clock(host, q);
      return clock ? std::format("clock {} {}", clock->first, clock->second) : std::string("clock none");
    }
    case 2: {
      const u32 kind = m.below(3);
      const usize n = m.below(static_cast<u32>(kNames.size()));
      say(std::format(" marker {} {}", kind, n));
      ho::queue_pix_set_marker(host, kind, kNames[n]);
      return "marked";
    }
    case 3: {
      const usize q = m.below(2);
      say(std::format(" signal {}", q));
      const auto v = ho::signal(host, submitted, q);
      return v ? std::format("signalled {}", *v) : err_text(v.error());
    }
    case 4: {
      const usize q = m.below(2);
      const u32 n = m.below(3);
      std::vector<ID3D12CommandList*> lists;
      for (u32 i = 0; i < n; ++i) lists.push_back(obj<ID3D12CommandList>(new_id()));
      say(std::format(" send_lists {} n{}", q, n));
      const auto v = ho::send_lists(host, submitted, q, lists);
      return v ? std::format("sent {}", *v) : err_text(v.error());
    }
    case 5: {
      const usize q = m.below(2);
      const usize n = m.below(5);
      std::vector<ID3D12CommandList*> lists;
      for (usize i = 0; i < n; ++i) lists.push_back(obj<ID3D12CommandList>(new_id()));
      std::vector<usize> ends;
      usize at = 0;
      const u32 groups = m.below(3);
      for (u32 i = 0; i < groups; ++i) {
        at += m.below(static_cast<u32>(n - at) + 1);
        ends.push_back(at);
      }
      say(std::format(" send_groups {} n{} ends {}", q, n, debug_list(ends)));
      const auto v = ho::send_groups(host, submitted, q, lists, ends);
      return v ? std::format("groups {} {}", debug_list(v->first), v->second) : err_text(v.error());
    }
    case 6: {
      const usize of = m.below(2);
      const u64 floor = m.below(25);
      say(std::format(" has_flights {} {}", of, floor));
      return std::format("has {}", ho::has_flights(host, of, floor) ? 1 : 0);
    }
    case 7: {
      const usize of = m.below(2);
      const u64 floor = m.below(25);
      say(std::format(" flights {} {}", of, floor));
      std::string got = "none";
      (void)ho::flights(host, of, floor, [&](std::span<const ho::FlightAt> at, u64 waited) {
        got = std::format("w{}", waited);
        for (const ho::FlightAt& f : at) got += std::format(" {}:t{}", f.fence, f.touch ? g_touch_ids[f.touch] : 0);
      });
      return "flights " + got;
    }
    case 8: {
      const usize kind = m.below(6);
      say(std::format(" graphics_send {}", kind));
      ho::graphics_send(host, kind, [tmask](const ho::Touch& t) { return ((tmask >> (g_touch_ids[&t] % 64)) & 1) == 1; });
      return "graphics_send";
    }
    case 9: {
      const bool late = m.below(2) == 0;
      say(std::format(" sends_signal {}", late ? 1 : 0));
      ho::sends_signal(host, submitted, late);
      return "sends_signal";
    }
    case 10: {
      const bool unmaps = m.below(2) == 0;
      say(std::format(" tiles_send {}", unmaps ? 1 : 0));
      ho::tiles_send(host, unmaps, [](void* queue) { say(std::format("send q{}", id(queue))); });
      return "tiles_send";
    }
    case 11: {
      say(" geometry_tiles_sent");
      ho::geometry_tiles_sent(host);
      return "geometry_tiles_sent";
    }
    default: {
      say(" copies_behind_tiles");
      ho::copies_behind_tiles(host);
      return "copies_behind_tiles";
    }
  }
}

void clear_line() {
  const std::lock_guard lock(ho::line_mutex());
  ho::line_locked().line.clear();
}

std::string one_case(Mix& m, ho::Host& host, u64 c) {
  g_next = 16;
  g_code = code(m);
  const u64 s0 = m.below(20);
  const u64 s1 = m.below(20);
  const u64 w0 = m.below(20);
  const u64 w1 = m.below(20);
  const bool made = m.below(2) == 0;
  const u64 ts = m.below(6);
  const u64 tw = m.below(6);
  host.signalled[0].store(s0);
  host.signalled[1].store(s1);
  {
    const std::lock_guard lock(host.waited.lock);
    host.waited.value = {w0, w1};
  }
  host.sends_made.store(made);
  host.sends_at.store(0);
  host.tiles_sent.store(ts);
  host.tiles_waited.store(tw);
  const u64 d4 = m.below(20);
  const u64 d5 = m.below(20);
  const u64 d8 = m.below(6);
  g_completed = {{4, d4}, {5, d5}, {8, d8}};
  g_clock_on = m.below(2) == 0;
  const u64 c0 = m.below(5);
  const u64 c1 = m.below(5);
  {
    ho::CardClock& clock = card_clock();
    const std::lock_guard lock(clock.lock);
    clock.state.sent = {c0, c1};
    clock.state.waits[0].clear();
    clock.state.waits[1].clear();
  }
  g_calibration[0] = m.next();
  g_calibration[1] = m.next();
  g_calibration[2] = m.below(100'000'000);
  const u64 tmask = m.next();
  std::string out = std::format("c{}: code {:#x} completed {} {} {} clock {} touches {:#x}\n", c, g_code, d4, d5, d8,
                                g_clock_on ? 1 : 0, tmask);
  g_touch_ids.clear();
  {
    const std::lock_guard lock(ho::line_mutex());
    ho::Line& line = ho::line_locked();
    line.line.clear();
    const u32 n = m.below(5);
    for (u32 i = 0; i < n; ++i) {
      if (m.below(5) == 0) {
        line.line.emplace_back(ho::LateSignal{});
        continue;
      }
      ho::Flight f;
      f.queue = m.below(2);
      f.fence = m.below(25);
      usize tid = 0;
      if (m.below(3) != 0) {
        tid = new_id();
        auto t = std::make_unique<ho::Touch>();
        g_touch_ids[t.get()] = tid;
        f.touch = ho::FlightTouch::ready(std::move(t));
      }
      out += std::format("flight q{} f{} t{}\n", f.queue, f.fence, tid);
      line.line.emplace_back(std::move(f));
    }
  }
  std::array<u64, 2> submitted{s0, s1};
  out += say_state(host, submitted) + "\n";
  const u32 calls = m.below(4) + 1;
  for (u32 i = 0; i < calls; ++i) {
    const u32 what = m.below(13);
    const u64 k = mask(m, 6);
    g_mask = k;
    g_ask = 0;
    out += std::format("#{} k{} mask {:#x}", i, what, k);
    std::string r;
    bool failed = false;
    try {
      r = one_call(m, host, submitted, what, tmask);
    } catch (const Failed&) {
      failed = true;
    }
    out += take_out();
    out += failed ? std::string("failed\n") : r + "\n";
    out += say_state(host, submitted) + "\n";
  }
  clear_line();
  return out;
}

int cases(u64 n) {
  const ho::OrderCalls saved = ho::order_calls();
  const ho::RelayCalls saved_relay = ho::relay_calls();
  ho::set_order_calls(stand_order_calls());
  ho::RelayCalls r = ho::relay_calls();
  r.behind_copies = [](ho::Host&, usize queue) { say(std::format("behind_copies {}", queue)); };
  ho::set_relay_calls(r);
  ho::Host host;
  host.device = obj<ID3D12Device>(1);
  host.queues = {reinterpret_cast<void*>(usize{2}), reinterpret_cast<void*>(usize{3})};
  host.fences = {reinterpret_cast<void*>(usize{4}), reinterpret_cast<void*>(usize{5})};
  host.copy_queue = reinterpret_cast<void*>(usize{7});
  host.tiles_fence = reinterpret_cast<void*>(usize{8});
  Mix m{0x4057'017aull};
  std::string out;
  for (u64 c = 0; c < n; ++c) out += one_case(m, host, c);
  // Not ours to let go: the stand-in objects are numbers.
  host.device = nullptr;
  host.queues = {};
  host.fences = {};
  host.copy_queue = nullptr;
  host.tiles_fence = nullptr;
  ho::set_order_calls(saved);
  ho::set_relay_calls(saved_relay);
  std::fwrite(out.data(), 1, out.size(), stdout);
  return 0;
}

}  // namespace

int gpu_host_order_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-host-order") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
