// `refdiff gpu-host-flights <n>` (the Rust side: rd/mk_flights.py's, host.rs's late, release, Flight::touch_ref, Line,
// push_signal, settle_late_signal, IN_AIR, flights_write(_only), flights_of and say_flights verbatim on stand-ins, with
// the same driver): host_flights.cpp. Per case 1-4 host copies; late and fill_late with the timing run on or off; a
// flight of 0-3 declared and 0-3 closed entries (0-3 ranges each of six places, copies drawn, so some meet) released;
// a line of 0-2 writes, settling or not, given a signal, its signals settled; IN_AIR set to 0-3 written ranges and
// 0-4 owned ranges (owner a copy or 0) and asked four times; a line of 0-4 things (flights of 0-3 real HostLists with
// 0-3 pipelines of twelve names, some to escape, run in an order of 0-4 places that may name no list; writes;
// signals) whose flights are said; a flight of 0-2 real HostLists naming 0-2 textures, in an order over them, with or
// without a card plan of 0-2 ranges, its touch none, ready or pending, asked twice. The mix of what was reached ends
// the output. Host copies are shared_ptrs aliasing an owner (never dereferenced); a fence is its number as a pointer
// (never dereferenced: the stand-in retain gives an empty FenceRef). Never two draws of the Mix in one expression.
#include "larp/gpu/shadow_copy.h"

#include "larp/gpu/host_flights.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/host_list.h"

using namespace larp;
using namespace std::string_view_literals;

namespace {

namespace gp = larp::gpu;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;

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

std::string g_out;
void say(std::string s) {
  g_out += s;
  g_out += '\n';
}

constexpr std::array<std::string_view, 12> kNames = {
    "ps_1a2b"sv, "vs_00ff"sv,   "Copy"sv,    "a\"b"sv,       "c\\d"sv,     "e\nf"sv,
    "g\x01h"sv,  "tab\there"sv, "nul\0x"sv,  "del\x7f"sv,    "ray build"sv, "zz"sv};

constexpr usize kShadowBase = 0x5000'0000;
usize id_of(usize key) { return (key - kShadowBase) / 0x40; }
usize key_of(usize id) { return kShadowBase + id * 0x40; }
std::shared_ptr<gp::shadow::Shadow> stand(usize id) {
  const auto owner = std::make_shared<int>(0);
  return std::shared_ptr<gp::shadow::Shadow>(owner, reinterpret_cast<gp::shadow::Shadow*>(key_of(id)));
}

std::vector<gp::shadow::Range> ranges(Mix& m) {
  const u32 n = m.below(4);
  std::vector<gp::shadow::Range> v;
  for (u32 q = 0; q < n; ++q) {
    const usize a = 0x10 * static_cast<usize>(m.below(6));
    const usize l = 0x10 * (1 + static_cast<usize>(m.below(2)));
    v.emplace_back(a, a + l);
  }
  return v;
}

// The lists a flight's Taken holds: the driver's HostLists.
using Lists = std::vector<std::unique_ptr<ls::HostList>>;
gp::queue::Taken taken(Lists lists, std::vector<usize> order) {
  return gp::queue::Taken(new Lists(std::move(lists)), std::move(order),
                          [](void* l) { delete static_cast<Lists*>(l); });
}

std::string touch_text(const ho::Touch& t) {
  std::vector<std::tuple<usize, u8, u8>> tex;
  for (const auto& [k, u] : t.textures) tex.emplace_back(k, u8{u.write}, u8{u.bracket});
  std::ranges::sort(tex);
  std::string tt;
  for (const auto& [k, w, b] : tex) tt += std::format("{}k{}:{}{}", tt.empty() ? "" : " ", k, w, b);
  std::vector<usize> card;
  for (const usize k : t.card) card.push_back(id_of(k));
  std::ranges::sort(card);
  std::string ct;
  for (const usize c : card) ct += std::format("{}c{}", ct.empty() ? "" : " ", c);
  return std::format("from {} tex [{}] card [{}]", t.from, tt, ct);
}

bool g_timing = false;

}  // namespace

int gpu_host_flights_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-flights") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  const ho::FlightCalls saved = ho::flight_calls();
  ho::FlightCalls calls;
  calls.copy_back_done = [](const gp::shadow::ShadowRef& copy, std::span<const gp::shadow::Range> rs) {
    std::string r;
    for (const auto& [a, b] : rs) r += std::format("{}{:#x}-{:#x}", r.empty() ? "" : " ", a, b);
    say(std::format("back c{} [{}]", id_of(reinterpret_cast<usize>(copy.get())), r));
  };
  calls.race = [](usize kind, const std::string& what) { say(std::format("race {} {}", kind, what)); };
  calls.hosts_of = [](const gp::queue::Taken& t) {
    std::vector<const ls::HostList*> out;
    if (t.lists() != nullptr) {
      for (const auto& l : *static_cast<const Lists*>(t.lists())) out.push_back(l.get());
    }
    return out;
  };
  calls.fence_retain = [](gp::object::This fence) {
    say(std::format("retain f{}", reinterpret_cast<usize>(fence)));
    return gp::fence::FenceRef{};
  };
  calls.fence_set = [](gp::object::This, u64 value) { say(std::format("set {}", value)); };
  calls.timing_on = [] { return g_timing; };
  calls.queue_name = [](usize queue) { return queue == 1 ? "compute" : "graphics"; };
  calls.say = [](bool error, std::string_view text) { say(std::format("{} {}", error ? "E" : "W", text)); };
  ho::set_flight_calls(calls);

  Mix m{0x4057'0b11};
  std::string all;
  std::array<u64, 20> mix{};
  for (u64 i = 0; i < n; ++i) {
    say(std::format("case {}", i));
    const usize shadows_n = 1 + static_cast<usize>(m.below(4));
    std::vector<std::shared_ptr<gp::shadow::Shadow>> sh;
    for (usize id = 0; id < shadows_n; ++id) sh.push_back(stand(id));
    const u32 sn = static_cast<u32>(shadows_n);
    // late
    const bool timing = m.below(2) == 1;
    g_timing = timing;
    {
      const bool a = ho::late();
      const bool b = ho::fill_late();
      say(std::format("late {} {}", a, b));
    }
    mix[0] += timing ? 1 : 0;
    // release
    {
      ho::Flight fl;
      fl.number = m.below(100);
      const u32 back_n = m.below(4);
      for (u32 q = 0; q < back_n; ++q) {
        const usize s = m.below(sn);
        auto r = ranges(m);
        fl.back.emplace_back(sh[s], std::move(r));
      }
      const u32 closed_n = m.below(4);
      for (u32 q = 0; q < closed_n; ++q) {
        const usize s = m.below(sn);
        auto r = ranges(m);
        const usize f = m.below(sn);
        fl.closed.push_back(ho::Closed{sh[s], std::move(r), sh[f]});
      }
      ho::release(fl);
    }
    // push_signal, settle_late_signal
    {
      ho::Line line;
      const u32 writes_n = m.below(3);
      for (u32 q = 0; q < writes_n; ++q) {
        const usize a = 0x10 * static_cast<usize>(m.below(8));
        line.line.emplace_back(ho::LateWrite{a, gp::queue::Written{gp::queue::Written::Kind::Value, 1}, 4, 1});
      }
      line.settling = m.below(2) == 0;
      const usize fence = 1 + static_cast<usize>(m.below(4));
      const u64 value = m.below(1000);
      const bool pushed = line.push_signal(reinterpret_cast<gp::object::This>(fence), value);
      say(std::format("push {} len {}", pushed, line.line.size()));
      for (ho::Late& l : line.line) {
        if (auto* s = std::get_if<ho::LateSignal>(&l)) ho::settle_late_signal(std::move(s->fence), s->value);
      }
    }
    // IN_AIR
    {
      const u32 wn = m.below(4);
      std::vector<gp::shadow::Range> written;
      usize at = 0;
      for (u32 q = 0; q < wn; ++q) {
        at += 0x10 * (1 + static_cast<usize>(m.below(3)));
        const usize len = 0x10 * (1 + static_cast<usize>(m.below(2)));
        written.emplace_back(at, at + len);
        at += len;
      }
      const u32 bn = m.below(5);
      std::vector<std::tuple<usize, usize, usize>> by_copy;
      for (u32 q = 0; q < bn; ++q) {
        const usize o = m.below(sn + 1);
        const usize owner = o == shadows_n ? 0 : reinterpret_cast<usize>(sh[o].get());
        const usize a = 0x10 * static_cast<usize>(m.below(10));
        const usize len = 0x10 * (1 + static_cast<usize>(m.below(3)));
        by_copy.emplace_back(owner, a, a + len);
      }
      ho::in_air_changed(written, by_copy);
      for (int q = 0; q < 4; ++q) {
        const usize from = 0x10 * static_cast<usize>(m.below(12));
        const usize len = 0x10 * static_cast<usize>(m.below(3));
        const usize s = m.below(sn);
        const bool w = ho::flights_write(from, from + len);
        const bool only = ho::flights_write_only(sh[s].get(), from, from + len);
        say(std::format("fw {} fwo {}", w, only));
      }
    }
    // flights_of, say_flights
    {
      ho::Line line;
      const u32 items = m.below(5);
      for (u32 q = 0; q < items; ++q) {
        const u32 kind = m.below(3);
        if (kind == 0) {
          ho::Flight f;
          f.number = m.below(100);
          f.queue = m.below(2);
          f.fence = m.below(50);
          const usize lists_n = m.below(4);
          Lists lists;
          for (usize l = 0; l < lists_n; ++l) {
            auto hl = std::make_unique<ls::HostList>();
            const u32 pn = m.below(4);
            for (u32 p = 0; p < pn; ++p) {
              const usize k = m.below(static_cast<u32>(kNames.size()));
              hl->pipelines.insert(std::string(kNames[k]));
            }
            lists.push_back(std::move(hl));
          }
          const u32 order_n = m.below(5);
          std::vector<usize> order;
          for (u32 o = 0; o < order_n; ++o) {
            const usize at = m.below(static_cast<u32>(lists_n) + 1);
            mix[11] += at >= lists_n ? 1 : 0;
            order.push_back(at);
          }
          f.lists = taken(std::move(lists), std::move(order));
          line.line.emplace_back(std::move(f));
        } else if (kind == 1) {
          const usize a = 0x10 * static_cast<usize>(m.below(8));
          line.line.emplace_back(ho::LateWrite{a, gp::queue::Written{gp::queue::Written::Kind::Value, 2}, 8, 2});
        } else {
          const usize fence = 1 + static_cast<usize>(m.below(4));
          const u64 value = m.below(1000);
          line.line.emplace_back(
              ho::LateSignal{ho::flight_calls().fence_retain(reinterpret_cast<gp::object::This>(fence)), value});
        }
      }
      const std::vector<const ho::Flight*> flights = ho::flights_of(line);
      const std::string_view what = m.below(2) == 0 ? "in the line at the removal"sv : "landing at the removal"sv;
      const usize noted = m.below(4);
      const bool error = m.below(2) == 0;
      const bool empty_too = m.below(2) == 0;
      say(std::format("flights {}", flights.size()));
      mix[12] += flights.size();
      if (!flights.empty() || empty_too) ho::say_flights(flights, what, noted, error);
    }
    // touch_ref
    {
      const usize lists_n = m.below(3);
      Lists lists;
      for (usize l = 0; l < lists_n; ++l) {
        auto hl = std::make_unique<ls::HostList>();
        const u32 nn = m.below(3);
        for (u32 q = 0; q < nn; ++q) {
          const usize key = 1 + static_cast<usize>(m.below(6));
          const bool write = m.below(3) == 0;
          ls::Named nm;
          nm.write = write;
          hl->named.insert_or_assign(key, std::move(nm));
        }
        lists.push_back(std::move(hl));
      }
      const u32 order_n = m.below(4);
      std::vector<usize> order;
      if (lists_n > 0) {
        for (u32 q = 0; q < order_n; ++q) {
          const usize o = m.below(static_cast<u32>(lists_n));
          order.push_back(o);
        }
      }
      ho::Flight fl;
      const bool has_card = m.below(2) == 0;
      if (has_card) {
        const u32 rn = m.below(3);
        ho::CardPlan plan;
        for (u32 q = 0; q < rn; ++q) {
          const usize s = m.below(sn);
          plan.ranges.push_back(ho::CardRange{sh[s]});
        }
        fl.card = std::move(plan);
        mix[13] += 1;
      }
      const u32 tk = m.below(3);
      if (tk == 1) {
        auto made = std::make_unique<ho::Touch>();
        made->from = 99;
        fl.touch = ho::FlightTouch::ready(std::move(made));
      } else if (tk == 2) {
        ls::PreludeNotes noted;
        const usize key = 1 + static_cast<usize>(m.below(6));
        noted.moves.push_back(key);
        const u64 from = m.below(8);
        fl.touch = ho::FlightTouch::pending(std::move(noted), from);
      }
      mix[14 + tk] += 1;
      fl.lists = taken(std::move(lists), std::move(order));
      for (int k = 0; k < 2; ++k) {
        const ho::Touch* t = fl.touch_ref();
        if (t == nullptr) {
          say(std::format("touch {} none", k));
        } else {
          say(std::format("touch {} {}", k, touch_text(*t)));
        }
      }
    }
    // The mix, from what was said.
    for (usize at = 0; at < g_out.size();) {
      usize end = g_out.find('\n', at);
      if (end == std::string::npos) end = g_out.size();
      const std::string_view l(g_out.data() + at, end - at);
      at = end + 1;
      if (l.starts_with("race ")) {
        mix[1] += 1;
      } else if (l.starts_with("back ")) {
        mix[2] += 1;
      } else if (l.starts_with("push true")) {
        mix[3] += 1;
      } else if (l.starts_with("push false")) {
        mix[4] += 1;
      } else if (l.starts_with("retain ")) {
        mix[5] += 1;
      } else if (l.starts_with("set ")) {
        mix[6] += 1;
      } else if (l.starts_with("fw ")) {
        mix[7] += l.starts_with("fw true") ? 1 : 0;
        mix[8] += l.ends_with("fwo false") ? 1 : 0;
      } else if (l.starts_with("E ")) {
        mix[9] += 1;
      } else if (l.starts_with("W ")) {
        mix[10] += 1;
      } else if (l.starts_with("late false")) {
        mix[17] += 1;
      } else if (l.starts_with("touch 0 from") && l.find(":1") != std::string_view::npos) {
        mix[18] += 1;
      } else if (l.starts_with("touch 0 from") && !l.ends_with("card []")) {
        mix[19] += 1;
      }
    }
    all += g_out;
    g_out.clear();
    if (all.size() > (usize{1} << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::string mt;
  for (const u64 c : mix) mt += std::format("{}{}", mt.empty() ? "" : " ", c);
  all += std::format("mix {}\n", mt);
  std::fwrite(all.data(), 1, all.size(), stdout);
  ho::set_flight_calls(saved);
  return 0;
}
