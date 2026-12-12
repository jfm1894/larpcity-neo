// refdiff gpu-host-execute (gpu-host-17b): host.rs's Host::execute, title_ordered, graphics_lists, compute_lists(_no_
// flights), behind_fetch, execute_late, run_own, execute_own, sweep (patch 0104) and settle (host_execute.cpp) against
// the Rust's lines verbatim (0104-patched host.rs) on stand-ins (seed 0x4057_017b). Per case: the error code and which
// fallible calls fail; what late, Host::order, flying and working answer; the clock's step (the sweep's statics live
// over the run, as the Rust's); FINISHED; the host's submitted, signalled, ordered and sends_at values; what
// Host::flights and across answer; the relay's fetch mark and its fence; the line before (lists, settling, 0-2
// signals, a written range); a pool of host copies; then 1-3 calls drawn. Every stand-in says what it is asked; the
// state and the line are said after each call. Never two draws in one expression.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_execute.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include "larp/gpu/host_cardwork.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_plan.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/host_settle.h"

using namespace larp;
namespace gp = larp::gpu;
namespace ho = larp::gpu::host;
namespace sh = larp::gpu::shadow;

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
bool g_late = true;
bool g_order = false;
bool g_flying = false;
bool g_working = false;
u64 g_now = 0;
u64 g_finished = 0;
// Host::flights' answer: none, or (fence, touch) flights and waited.
std::optional<std::pair<std::vector<std::pair<u64, std::optional<ho::Touch>>>, u64>> g_flights;
std::pair<u64, std::optional<ho::Untold>> g_across;
std::map<usize, u64> g_completed;
// What the next submit answers (taken).
std::optional<ho::Sent> g_sent;
// The marker of a touch built from a pending one.
constexpr usize kPending = ~usize{0};
struct Failed {};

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
sh::HostRef ref(usize v) { return sh::HostRef(reinterpret_cast<void*>(v), [](void*) {}); }
const gp::list::HostList* host_list_at(usize v) { return reinterpret_cast<const gp::list::HostList*>(v); }
// A flight's lists: the ids of its host lists (queue::Taken's opaque lists, let go by the Taken).
gp::queue::Taken taken_of(std::vector<usize> ids, std::vector<usize> order) {
  return gp::queue::Taken(new std::vector<usize>(std::move(ids)), std::move(order),
                          [](void* lists) { delete static_cast<std::vector<usize>*>(lists); });
}
const std::vector<usize>& ids_of(const gp::queue::Taken& t) {
  static const std::vector<usize> none;
  const auto* v = static_cast<const std::vector<usize>*>(t.lists());
  return v != nullptr ? *v : none;
}
std::string host_ids(std::span<const gp::list::HostList* const> runs) {
  std::string out;
  for (const gp::list::HostList* h : runs) out += std::format(" h{}", id(h));
  return out;
}
std::string say_ranges(std::span<const sh::Range> ranges) {
  std::string out;
  for (const auto& [a, b] : ranges) out += std::format(" {:#x}-{:#x}", a, b);
  return out;
}
std::string say_touch(const ho::Touch& t) {
  std::vector<std::pair<usize, ho::TexUse>> tex(t.textures.begin(), t.textures.end());
  std::sort(tex.begin(), tex.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  std::string out = std::format("from {} tex[", t.from);
  for (const auto& [k, u] : tex) out += std::format(" {}:{}{}", k, u.write ? 1 : 0, u.bracket ? 1 : 0);
  return out + " ]";
}

ho::ExecuteCalls stand_calls() {
  ho::ExecuteCalls k;
  k.submit = [](ho::Host& host, std::span<const gp::list::HostList* const> runs, bool late, bool own, usize queue,
                std::array<u64, 2> after) -> ho::Submitted {
    std::optional<ho::Sent> sent = std::exchange(g_sent, std::nullopt);
    say(std::format("submit{} late {} own {} q{} after {} {} -> {}", host_ids(runs), late ? 1 : 0, own ? 1 : 0, queue,
                    after[0], after[1], sent ? std::format("F{}", sent->number) : std::string("none")));
    if (!sent) return std::nullopt;
    return std::pair{std::unique_lock(host.submitted.lock), std::move(*sent)};
  };
  k.order = [](ho::Host&, usize queue, u64 value, usize why) {
    say(std::format("order {} {} {} {}", queue, value, why, g_order ? 1 : 0));
    return g_order;
  };
  k.flights = [](ho::Host&, usize of, u64 floor, const std::function<void(std::span<const ho::FlightAt>, u64)>& f) {
    if (!g_flights) {
      say(std::format("flights {} {} none", of, floor));
      return false;
    }
    say(std::format("flights {} {} n{} w{}", of, floor, g_flights->first.size(), g_flights->second));
    std::vector<ho::FlightAt> at;
    for (const auto& [fence, t] : g_flights->first) at.push_back({fence, t ? &*t : nullptr});
    f(at, g_flights->second);
    return true;
  };
  k.send_lists = [](ho::Host&, std::array<u64, 2>& submitted, usize queue,
                    std::span<ID3D12CommandList* const> lists) -> std::expected<u64, ho::WinError> {
    submitted[queue] += 1;
    const u64 value = submitted[queue];
    const bool failed = bad();
    std::string ids;
    for (ID3D12CommandList* l : lists) ids += std::format(" c{}", id(l));
    say(std::format("send_lists {} [{} ] {} {}", queue, ids, value, ok_or(failed)));
    if (failed) return std::unexpected(err());
    return value;
  };
  k.across = [](usize queue, const ho::Touch& t, std::span<const ho::FlightAt> flights, u64 waited, u64 floor) {
    std::string fl;
    for (const ho::FlightAt& f : flights)
      fl += f.touch != nullptr ? std::format(" {}/{}", f.fence, f.touch->from) : std::format(" {}", f.fence);
    const std::string untold = g_across.second ? std::format("{} {} {}", g_across.second->latest,
                                                             g_across.second->found[0], g_across.second->found[1])
                                               : std::string("none");
    say(std::format("across {} {} flights[{} ] w{} f{} -> {} {}", queue, say_touch(t), fl, waited, floor,
                    g_across.first, untold));
    return g_across;
  };
  k.card_sent = [](ho::Host&, usize queue) { say(std::format("card_sent {}", queue)); };
  k.object_send = [](ho::Host&, u64 number) { say(std::format("object_send {}", number)); };
  k.completed = [](ID3D12Fence* fence) -> u64 {
    const auto at = g_completed.find(id(fence));
    const u64 v = at == g_completed.end() ? 0 : at->second;
    say(std::format("f{} completed {}", id(fence), v));
    return v;
  };
  k.retain = [](ID3D12Fence* fence) { return fence; };
  k.wait = [](void* queue, ID3D12Fence* fence, u64 value) -> std::expected<void, ho::WinError> {
    const bool failed = bad();
    say(std::format("q{} wait f{} {} {}", id(queue), id(fence), value, ok_or(failed)));
    if (failed) return std::unexpected(err());
    return {};
  };
  k.signal = [](void* queue, ID3D12Fence* fence, u64 value) -> std::expected<void, ho::WinError> {
    const bool failed = bad();
    say(std::format("q{} signal f{} {} {}", id(queue), id(fence), value, ok_or(failed)));
    if (failed) return std::unexpected(err());
    return {};
  };
  k.execute = [](void* queue, std::span<ID3D12CommandList* const> lists) {
    std::string line = std::format("q{} execute", id(queue));
    for (ID3D12CommandList* l : lists) line += std::format(" c{}", id(l));
    say(line);
  };
  k.cast = [](ID3D12GraphicsCommandList* list) -> std::expected<ID3D12CommandList*, ho::WinError> {
    const bool failed = bad();
    say(std::format("l{} cast {}", id(list), ok_or(failed)));
    if (failed) return std::unexpected(err());
    return obj<ID3D12CommandList>(id(list));
  };
  k.let_go = [](ID3D12CommandList*) {};
  k.list_of = [](const gp::list::HostList& list) { return obj<ID3D12GraphicsCommandList>(id(&list) + 500); };
  k.hosts = [](const gp::queue::Taken& lists) {
    std::vector<const gp::list::HostList*> out;
    for (const usize h : ids_of(lists)) out.push_back(host_list_at(h));
    return out;
  };
  k.recycle = [](gp::queue::Taken lists) {
    std::string ids;
    for (const usize h : ids_of(lists)) ids += std::format(" h{}", h);
    std::string o;
    for (const usize i : lists.order()) o += std::format(" {}", i);
    say(std::format("recycle [{} ] o[{} ]", ids, o));
  };
  k.late_threads = [] { say("late_threads"); };
  k.relay_wait = [](usize why, const std::function<bool(const ho::Line&)>& done) {
    bool d = false;
    {
      const std::lock_guard lock(ho::line_mutex());
      d = done(ho::line_locked());
    }
    say(std::format("relay_wait {} done {}", why, d ? 1 : 0));
  };
  k.late = [] { return g_late; };
  k.in_air_changed = [](std::span<const sh::Range> written, std::span<const std::tuple<usize, usize, usize>> by_copy) {
    say(std::format("in_air_changed w{} c{}", written.size(), by_copy.size()));
  };
  k.flying = [] {
    say(std::format("flying {}", g_flying ? 1 : 0));
    return g_flying;
  };
  k.working = [](bool on) {
    const bool was = std::exchange(g_working, on);
    say(std::format("working {} was {}", on ? 1 : 0, was ? 1 : 0));
    return was;
  };
  k.submitting = [](u64 phase, usize lists) { say(std::format("submitting {} {}", phase, lists)); };
  k.finished = [] { return g_finished; };
  k.untold_textures = [](usize queue, std::array<u32, 2> found, bool waited) {
    say(std::format("untold_textures {} {} {} {}", queue, found[0], found[1], waited ? 1 : 0));
  };
  k.behind = [](usize queue, u8 what) { say(std::format("behind {} {}", queue, what)); };
  k.layers_sent = [](usize runs, usize queue) {
    std::vector<gp::cardzones::Layer> out;
    std::string ids;
    for (usize i = 0; i < runs; ++i) {
      gp::cardzones::Layer y;
      y.list = new_id();
      ids += std::format(" y{}", y.list);
      out.push_back(std::move(y));
    }
    say(std::format("layers_sent {} {} ->{}", runs, queue, ids));
    return out;
  };
  k.sent_at = [] {
    gp::cardzones::Sending s;
    s.submission = new_id();
    say(std::format("sent_at s{}", s.submission));
    return s;
  };
  k.tick = [] {};
  k.now_ms = [] {
    const u64 v = g_now;
    g_now += 3;
    say(std::format("now_ms {}", v));
    return v;
  };
  k.stage_sweep = [] { say("stage::sweep"); };
  k.save_lists_soon = [] { say("save_lists_soon"); };
  k.let_go_idle = [] { say("let_go_idle"); };
  k.shadow_trim = [](u64 finished, u64 now) { say(std::format("shadow::trim_uploads {} {}", finished, now)); };
  k.heapfeed_trim = [](u64 finished, u64 now) { say(std::format("heapfeed::trim_uploads {} {}", finished, now)); };
  k.submit_zone = [](const std::function<void()>& f) { f(); };
  // host::fail does not return: here it unwinds to the driver (as the Rust's panic).
  k.fail = [](std::string what) {
    say(std::format("fail {}", what));
    throw Failed{};
  };
  return k;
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
std::vector<sh::ShadowRef> shadows(Mix& m) {
  std::vector<sh::ShadowRef> pool;
  const u32 n = m.below(3) + 1;
  for (usize i = 0; i < n; ++i) {
    const u64 start = u64{m.below(64)} * 0x10000;
    const u64 len = u64{m.below(0x30000)} + 1;
    auto s = std::make_shared<sh::Shadow>();
    s->id = i;
    s->buffer = ref(new_id());
    s->start = start;
    s->len = len;
    pool.push_back(std::move(s));
  }
  return pool;
}
sh::ShadowRef pick(Mix& m, const std::vector<sh::ShadowRef>& pool) {
  const usize i = m.below(static_cast<u32>(pool.size()));
  return pool[i];
}
std::vector<sh::Range> draw_ranges(Mix& m, u32 n) {
  std::vector<sh::Range> out;
  for (u32 i = 0; i < n; ++i) {
    const usize a = 0x10000 + usize{m.below(16)} * 0x100;
    const bool empty = m.below(8) == 0;
    const usize len = empty ? 0 : (usize{m.below(4)} + 1) * 0x80;
    out.emplace_back(a, a + len);
  }
  return out;
}
// A host list: its id (the list's is id + 500).
usize host_list() { return new_id(); }
gp::queue::Taken taken(Mix& m) {
  const usize nl = m.below(4);
  std::vector<usize> lists;
  for (usize i = 0; i < nl; ++i) lists.push_back(host_list());
  std::vector<usize> order;
  for (usize i = 0; i < nl; ++i)
    if (m.below(4) != 0) order.push_back(i);
  if (m.below(2) == 0) std::reverse(order.begin(), order.end());
  return taken_of(std::move(lists), std::move(order));
}
ho::Touch rand_touch(Mix& m) {
  ho::Touch t;
  t.from = m.below(50);
  const u32 n = m.below(3);
  for (u32 i = 0; i < n; ++i) {
    const usize k = usize{m.below(8)} + 100;
    const bool write = m.below(2) == 0;
    const bool bracket = m.below(2) == 0;
    t.textures.insert_or_assign(k, ho::TexUse{.write = write, .bracket = bracket});
  }
  return t;
}
ho::Sent sent(Mix& m, const std::vector<sh::ShadowRef>& pool, u64 number) {
  ho::Sent s;
  s.number = number;
  s.queue = m.below(2);
  s.fence = m.below(100);
  if (m.below(3) == 0) {
    ho::CardPlan plan;
    plan.sent_as = m.below(9);
    s.card = std::move(plan);
  }
  const u32 nback = m.below(3);
  for (u32 i = 0; i < nback; ++i) {
    sh::ShadowRef c = pick(m, pool);
    const u32 n = m.below(2) + 1;
    std::vector<sh::Range> r = draw_ranges(m, n);
    s.back.emplace_back(std::move(c), std::move(r));
  }
  const u32 nclosed = m.below(2);
  for (u32 i = 0; i < nclosed; ++i) {
    ho::Closed c;
    c.copy = pick(m, pool);
    const u32 n = m.below(2) + 1;
    c.ranges = draw_ranges(m, n);
    c.from = pick(m, pool);
    s.closed.push_back(std::move(c));
  }
  const u32 nb = m.below(3);
  s.backs = draw_ranges(m, nb);
  const u32 nw = m.below(3);
  for (u32 i = 0; i < nw; ++i) {
    ho::LateWrite w;
    w.address = 0x2000'0000 + usize{m.below(0x1000)} * 8;
    w.what.value = m.next();
    w.bytes = m.below(2) == 0 ? 4 : 8;
    w.fence = m.below(50);
    s.writes.push_back(std::move(w));
  }
  switch (m.below(3)) {
    case 0: break;
    case 1: s.touch = ho::FlightTouch::ready(std::make_unique<ho::Touch>(rand_touch(m))); break;
    default: {
      const u64 from = m.below(50);
      s.touch = ho::FlightTouch::pending(gp::list::PreludeNotes{}, from);
      break;
    }
  }
  const u32 ny = m.below(3);
  for (u32 i = 0; i < ny; ++i) {
    gp::cardzones::Layer y;
    y.list = new_id();
    s.layers.push_back(std::move(y));
  }
  s.sent_at.submission = m.below(1000);
  return s;
}
std::string say_flight_touch(const std::optional<ho::FlightTouch>& t) {
  if (!t) return " touch -";
  const ho::Touch& got = t->get_or_build([](const gp::list::PreludeNotes&, u64 from) {
    ho::Touch p;
    p.from = from;
    p.held.insert(kPending);
    return p;
  });
  if (got.held.contains(kPending)) return std::format(" touch p{}", got.from);
  return " touch " + say_touch(got);
}
std::string joined(const std::vector<usize>& v, const char* prefix) {
  std::string out;
  for (const usize x : v) out += std::format(" {}{}", prefix, x);
  return out;
}
std::string say_flight(const ho::Flight& f) {
  std::string out = std::format(" F{} q{} f{} l[{} ] o[{} ]", f.number, f.queue, f.fence, joined(ids_of(f.lists), "h"),
                                joined(f.order(), ""));
  out += f.card ? std::format(" card {}", f.card->sent_as) : std::string(" card -");
  for (const auto& [s, r] : f.back) out += std::format(" back c{}", s->id) + say_ranges(r);
  for (const ho::Closed& c : f.closed)
    out += std::format(" closed c{} from c{}", c.copy->id, c.from->id) + say_ranges(c.ranges);
  out += " backs" + say_ranges(f.backs);
  out += say_flight_touch(f.touch);
  for (const gp::cardzones::Layer& y : f.layers) out += std::format(" y{}", y.list);
  return out + std::format(" s{}", f.sent_at.submission);
}
usize owner_key(const std::vector<sh::ShadowRef>& pool, usize owner) {
  if (owner == 0) return 0;
  for (const sh::ShadowRef& s : pool)
    if (id(s.get()) == owner) return s->id + 1;
  return 99;
}
template <usize N>
std::string take_counts(std::array<std::atomic<u64>, N>& c) {
  std::string out;
  for (usize i = 0; i < N; ++i) {
    if (i > 0) out += ' ';
    out += std::to_string(c[i].exchange(0, std::memory_order_relaxed));
  }
  return out;
}
std::string say_state(ho::Host& host, const std::vector<sh::ShadowRef>& pool) {
  std::array<u64, 2> submitted{};
  {
    const std::lock_guard lock(host.submitted.lock);
    submitted = host.submitted.value;
  }
  std::string out = std::format("state submitted {} {} signalled {} {} ordered {} {} sends_at {} started {}",
                                submitted[0], submitted[1], host.signalled[0].load(), host.signalled[1].load(),
                                host.ordered[0].load(), host.ordered[1].load(), host.sends_at.load(), ho::started());
  {
    ho::RelayFetch& r = ho::relay_fetch();
    const std::lock_guard lock(r.mu);
    if (r.mark)
      out += std::format(" mark f{} {} {}", id(r.mark->fence.get()), r.mark->value, r.mark->told);
    else
      out += " mark none";
  }
  out += std::format(" stats {}\n", take_counts(ho::late_stats()));
  const std::lock_guard lock(ho::line_mutex());
  const ho::Line& line = ho::line_locked();
  out += std::format("line n{} written{} by_copy", line.line.size(), say_ranges(line.written));
  std::vector<std::tuple<usize, usize, usize>> by;
  for (const auto& [o, a, b] : line.by_copy) by.emplace_back(owner_key(pool, o), a, b);
  std::sort(by.begin(), by.end());
  for (const auto& [k, a, b] : by) out += std::format(" {}:{:#x}-{:#x}", k, a, b);
  out += std::format(" lists {} settling {}\n", line.lists, line.settling ? 1 : 0);
  for (const ho::Late& item : line.line) {
    if (const ho::Flight* f = std::get_if<ho::Flight>(&item)) {
      out += "item" + say_flight(*f) + "\n";
    } else if (const ho::LateWrite* w = std::get_if<ho::LateWrite>(&item)) {
      out += std::format("item W{:#x} v{:#x} {} f{}\n", w->address, w->what.value, w->bytes, w->fence);
    } else if (const ho::LateSignal* s = std::get_if<ho::LateSignal>(&item)) {
      out += std::format("item S{}\n", s->value);
    }
  }
  return out;
}
void clear_line() {
  const std::lock_guard lock(ho::line_mutex());
  ho::Line& line = ho::line_locked();
  line.line.clear();
  line.written.clear();
  line.by_copy.clear();
  line.lists = 0;
  line.settling = false;
  line.poke = false;
  line.landed.clear();
  line.in_hand.clear();
}
void set_mark(std::optional<ho::FetchMark> mark) {
  ho::RelayFetch& r = ho::relay_fetch();
  const std::lock_guard lock(r.mu);
  r.mark = std::move(mark);
}

constexpr std::array<usize, 7> kWhys{2, 4, 5, 6, 7, 8, 10};
constexpr std::array<usize, 5> kLists{0, 3, 255, 256, 300};

std::string one_case(Mix& m, ho::Host& host, u64 c) {
  g_next = 16;
  g_code = code(m);
  g_ask = 0;
  g_mask = mask(m, 8);
  g_late = m.below(4) != 0;
  g_order = m.below(2) == 0;
  g_flying = m.below(2) == 0;
  g_working = m.below(2) == 0;
  const bool far_step = m.below(4) == 0;
  const u64 step = far_step ? m.below(12000) : m.below(2000);
  g_now += step;
  g_finished = m.below(50);
  const u64 s0 = m.below(30);
  const u64 s1 = m.below(30);
  const u64 g0 = m.below(30);
  const u64 g1 = m.below(30);
  const u64 o0 = m.below(30);
  const u64 o1 = m.below(30);
  const u64 at = m.below(30);
  host.submitted.value = {s0, s1};
  host.signalled[0] = g0;
  host.signalled[1] = g1;
  host.ordered[0] = o0;
  host.ordered[1] = o1;
  host.sends_at = at;
  std::string out =
      std::format("c{}: code {:#x} mask {:#x} late {} order {} flying {} working {} step {} finished {}\n", c, g_code,
                  g_mask, g_late ? 1 : 0, g_order ? 1 : 0, g_flying ? 1 : 0, g_working ? 1 : 0, step, g_finished);
  if (m.below(3) == 0) {
    g_flights.reset();
  } else {
    std::vector<std::pair<u64, std::optional<ho::Touch>>> list;
    const u32 n = m.below(4);
    for (u32 i = 0; i < n; ++i) {
      const u64 fence = m.below(30);
      std::optional<ho::Touch> t;
      if (m.below(3) != 0) {
        t.emplace();
        t->from = m.below(30);
      }
      list.emplace_back(fence, std::move(t));
    }
    const u64 waited = m.below(30);
    g_flights.emplace(std::move(list), waited);
  }
  g_across.first = m.below(30);
  if (m.below(2) == 0) {
    g_across.second.reset();
  } else {
    ho::Untold u;
    u.latest = m.below(30);
    u.found[0] = m.below(4);
    u.found[1] = m.below(4);
    g_across.second = u;
  }
  g_completed.clear();
  if (m.below(3) != 0) {
    const usize fence = new_id();
    const u64 value = m.below(6);
    const u64 told = m.below(6);
    const u64 done = m.below(6);
    g_completed[fence] = done;
    out += std::format("mark f{} {} {} done {}\n", fence, value, told, done);
    set_mark(ho::FetchMark{ho::Held<ID3D12Fence>(obj<ID3D12Fence>(fence)), value, told});
  } else {
    set_mark(std::nullopt);
  }
  {
    const usize lists = kLists[m.below(5)];
    const bool settling = m.below(4) == 0;
    const std::lock_guard lock(ho::line_mutex());
    ho::Line& line = ho::line_locked();
    line.lists = lists;
    line.settling = settling;
    const u32 n = m.below(3);
    for (u32 i = 0; i < n; ++i) {
      ho::LateSignal s;
      s.value = m.below(100);
      line.line.emplace_back(std::move(s));
    }
    if (m.below(2) == 0) {
      const usize a = 0x10000 + usize{m.below(16)} * 0x100;
      line.written.emplace_back(a, a + 0x80);
      line.by_copy.emplace_back(0, a, a + 0x80);
    }
  }
  const std::vector<sh::ShadowRef> pool = shadows(m);
  out += "pool";
  for (const sh::ShadowRef& s : pool) out += std::format(" c{} {:#x}+{:#x}", s->id, s->start, s->len);
  out += "\n";
  u64 number = u64{m.below(10)} + 100;
  const u32 calls = m.below(3) + 1;
  for (u32 call = 0; call < calls; ++call) {
    const u32 what = m.below(11);
    std::string r;
    bool failed = false;
    try {
      switch (what) {
        case 0: {
          const usize queue = m.below(2);
          const u64 a0 = m.below(30);
          const u64 a1 = m.below(30);
          say(std::format(" title_ordered {} {} {}", queue, a0, a1));
          r = std::format("title_ordered {}", ho::title_ordered(host, queue, {a0, a1}));
          break;
        }
        case 1: {
          const ho::Touch t = rand_touch(m);
          const u64 floor = m.below(30);
          say(std::format(" graphics_lists {} {}", say_touch(t), floor));
          ho::graphics_lists(host, t, floor);
          r = "graphics_lists";
          break;
        }
        case 2: {
          const ho::Touch t = rand_touch(m);
          const u64 title = m.below(30);
          const u64 floor = m.below(30);
          const bool setup = m.below(2) == 0;
          say(std::format(" compute_lists {} {} {} {}", say_touch(t), title, floor, setup ? 1 : 0));
          ho::compute_lists(host, t, title, floor, setup);
          r = "compute_lists";
          break;
        }
        case 3: {
          const u64 title = m.below(30);
          const bool setup = m.below(2) == 0;
          say(std::format(" compute_lists_no_flights {} {}", title, setup ? 1 : 0));
          ho::compute_lists_no_flights(host, title, setup);
          r = "compute_lists_no_flights";
          break;
        }
        case 4: {
          say(" behind_fetch");
          ho::behind_fetch(host);
          r = "behind_fetch";
          break;
        }
        case 5: {
          gp::queue::Taken t = taken(m);
          const usize queue = m.below(2);
          const u64 a0 = m.below(30);
          const u64 a1 = m.below(30);
          std::optional<ho::Sent> answer;
          if (m.below(6) != 0) {
            number += u64{m.below(3)} + 1;
            answer = sent(m, pool, number);
          }
          say(std::format(" execute_late [{} ] o[{} ] {} {} {}", joined(ids_of(t), "h"), joined(t.order(), ""), queue,
                          a0, a1));
          g_sent = std::move(answer);
          ho::execute_late(host, std::move(t), queue, {a0, a1});
          g_sent.reset();
          r = "execute_late";
          break;
        }
        case 6: {
          const usize list = new_id();
          const usize fence = new_id();
          const u64 value = m.below(100);
          say(std::format(" run_own l{} f{} {}", list, fence, value));
          const auto ran =
              ho::run_own(host, obj<ID3D12GraphicsCommandList>(list), obj<ID3D12Fence>(fence), value);
          r = ran ? std::string("run_own ok")
                  : std::format("run_own err {:#x}", static_cast<u32>(ran.error().code()));
          break;
        }
        case 7: {
          const usize list = host_list();
          std::vector<usize> textures;
          const u32 n = m.below(4);
          for (u32 i = 0; i < n; ++i) textures.push_back(usize{m.below(8)} + 100);
          say(std::format(" execute_own h{} [{} ]", list, joined(textures, "")));
          r = std::format("execute_own {}", ho::execute_own(host, *host_list_at(list), textures));
          break;
        }
        case 8: {
          const bool late = m.below(2) == 0;
          say(std::format(" sweep {}", late ? 1 : 0));
          ho::sweep(host, late);
          r = "sweep";
          break;
        }
        case 9: {
          const usize why = kWhys[m.below(7)];
          say(std::format(" settle {}", why));
          const std::lock_guard lock(host.submitted.lock);
          ho::settle(host, host.submitted.value, why);
          r = "settle";
          break;
        }
        default: {
          std::vector<const gp::list::HostList*> runs;
          const u32 n = m.below(3);
          for (u32 i = 0; i < n; ++i) runs.push_back(host_list_at(host_list()));
          std::optional<ho::Sent> answer;
          if (m.below(2) != 0) {
            number += 1;
            answer = sent(m, pool, number);
          }
          say(std::format(" execute{}", host_ids(runs)));
          g_sent = std::move(answer);
          ho::execute(host, runs);
          g_sent.reset();
          r = "execute";
          break;
        }
      }
    } catch (const Failed&) {
      failed = true;
    }
    g_sent.reset();
    out += take_out();
    out += failed ? std::string("failed\n") : r + "\n";
    out += say_state(host, pool);
  }
  clear_line();
  set_mark(std::nullopt);
  return out;
}

int cases(u64 n) {
  const ho::ExecuteCalls saved = ho::execute_calls();
  const ho::PlanCalls saved_plan = ho::plan_calls();
  ho::set_execute_calls(stand_calls());
  ho::PlanCalls p;
  p.release = [](void*) {};
  ho::set_plan_calls(p);
  ho::detail::reset_sweep_for_tests();
  ho::Host host;
  host.device = obj<ID3D12Device>(1);
  host.queues = {reinterpret_cast<void*>(usize{2}), reinterpret_cast<void*>(usize{3})};
  Mix m{0x4057'017bull};
  std::string out;
  for (u64 c = 0; c < n; ++c) out += one_case(m, host, c);
  // Not ours to let go: the stand-in objects are numbers.
  host.device = nullptr;
  host.queues = {};
  ho::set_execute_calls(saved);
  ho::set_plan_calls(saved_plan);
  std::fwrite(out.data(), 1, out.size(), stdout);
  return 0;
}

}  // namespace

int gpu_host_execute_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-host-execute") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
