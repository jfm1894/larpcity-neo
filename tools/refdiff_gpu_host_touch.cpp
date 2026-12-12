// `refdiff gpu-host-touch <n>` (the Rust side: rd/mk_touch.py's, host.rs's FlightTouch, Touch, meet, untold,
// bracketed, across, ranges_meet and touches verbatim on stand-ins, with the same driver): host_touch.cpp. Per case
// 1-5 host copies and 1-5 touches, each of 0-2 real HostLists with 0-3 named textures of six (a third written), 0-4
// steps of the Deferred (refresh, exact, shader write, run, copy) over 16 addresses of 16 bytes and 0-3 times 16
// bytes, 0-2 copies held, 0-2 card declared, closed and card read ranges; 0-2 textures moved and 0-1 copies read by
// the prelude; no card plan or one of 0-2 ranges; `from` 0-7. Then every ordered pair met (with untold, and
// bracketed at a floor of 0-9), what each touch names, one across of the first against the others as flights
// (fences 1-3 apart, a fifth with no touch, waited and floor drawn), and a flight's touch ready or pending asked
// twice. The mix of what was reached ends the output. Host copies are shared_ptrs aliasing an owner (never
// dereferenced); queues::unordered says its pairs. Never two draws of the Mix in one expression.
#include "larp/gpu/host_touch.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/gpu/host_defer.h"
#include "larp/gpu/host_list.h"

using namespace larp;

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

constexpr usize kShadowBase = 0x5000'0000;
usize id_of(usize key) { return (key - kShadowBase) / 0x40; }
usize key_of(usize id) { return kShadowBase + id * 0x40; }
std::shared_ptr<gp::shadow::Shadow> stand(usize id) {
  const auto owner = std::make_shared<int>(0);
  return std::shared_ptr<gp::shadow::Shadow>(owner, reinterpret_cast<gp::shadow::Shadow*>(key_of(id)));
}

std::string ranges_text(const ho::RangesOf& m) {
  std::vector<std::pair<usize, std::string>> v;
  for (const auto& [k, r] : m) {
    std::string t;
    for (const auto& [a, z] : r) t += std::format("{}{:#x}-{:#x}", t.empty() ? "" : " ", a, z);
    v.emplace_back(id_of(k), std::move(t));
  }
  std::ranges::sort(v);
  std::string out;
  for (const auto& [i, r] : v) out += std::format("{}c{}:[{}]", out.empty() ? "" : " ", i, r);
  return out;
}

std::string set_text(const std::unordered_set<usize>& s) {
  std::vector<usize> v;
  for (const usize k : s) v.push_back(id_of(k));
  std::ranges::sort(v);
  std::string out;
  for (const usize i : v) out += std::format("{}c{}", out.empty() ? "" : " ", i);
  return out;
}

std::string touch_text(const ho::Touch& t) {
  std::vector<std::tuple<usize, int, int>> tex;
  for (const auto& [k, u] : t.textures) tex.emplace_back(k, u.write ? 1 : 0, u.bracket ? 1 : 0);
  std::ranges::sort(tex);
  std::string tx;
  for (const auto& [k, w, b] : tex) tx += std::format("{}k{}:{}{}", tx.empty() ? "" : " ", k, w, b);
  return std::format("from {} tex [{}] reads [{}] writes [{}] steps [{}] held [{}] card [{}] fills [{}]", t.from, tx,
                     ranges_text(t.reads), ranges_text(t.writes), ranges_text(t.steps), set_text(t.held),
                     set_text(t.card), set_text(t.fills));
}

bool ranges_in(const ho::RangesOf& m, usize k, const std::vector<std::pair<usize, usize>>& w) {
  const auto it = m.find(k);
  return it != m.end() && ho::ranges_meet(it->second, w);
}

// For the mix only: which of meet's reasons hold for x against y.
std::array<bool, 6> reasons(const ho::Touch& x, const ho::Touch& y) {
  std::array<bool, 6> r{};
  for (const auto& [k, u] : x.textures) {
    const auto it = y.textures.find(k);
    if (it != y.textures.end() && !u.write && !it->second.write && (u.bracket || it->second.bracket)) r[0] = true;
  }
  for (const auto& [k, w] : x.writes) {
    if (ranges_in(y.steps, k, w)) r[1] = true;
    if (y.card.contains(k)) r[2] = true;
    if (y.fills.contains(k)) r[3] = true;
  }
  r[4] = std::ranges::any_of(x.fills, [&](usize k) { return y.card.contains(k); });
  r[5] = !x.card.empty() && !y.card.empty();
  return r;
}

}  // namespace

int gpu_host_touch_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-touch") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  ho::TouchCalls calls;
  calls.unordered = [](usize queue, std::array<u64, 3> pairs) {
    say(std::format("unordered {} {} {} {}", queue, pairs[0], pairs[1], pairs[2]));
  };
  ho::set_touch_calls(calls);
  Mix m{0x4057'0a11};
  std::string all;
  std::array<u64, 24> mix{};
  using K = ho::Step::Kind;
  for (u64 i = 0; i < n; ++i) {
    say(std::format("case {}", i));
    const usize shadows_n = 1 + static_cast<usize>(m.below(5));
    const auto sn = static_cast<u32>(shadows_n);
    std::vector<std::shared_ptr<gp::shadow::Shadow>> sh;
    for (usize id = 0; id < shadows_n; ++id) sh.push_back(stand(id));
    const usize touches_n = 1 + static_cast<usize>(m.below(5));
    std::vector<ho::Touch> ts;
    for (usize j = 0; j < touches_n; ++j) {
      const usize lists_n = m.below(3);
      std::vector<std::unique_ptr<ls::HostList>> lists;
      for (usize l = 0; l < lists_n; ++l) lists.push_back(std::make_unique<ls::HostList>());
      for (auto& lp : lists) {
        ls::HostList& l = *lp;
        const u32 named_n = m.below(4);
        for (u32 q = 0; q < named_n; ++q) {
          const usize key = 1 + static_cast<usize>(m.below(6));
          const bool write = m.below(3) == 0;
          ls::Named nm;
          nm.write = write;
          l.named.insert_or_assign(key, std::move(nm));
        }
        const u32 steps_n = m.below(5);
        for (u32 q = 0; q < steps_n; ++q) {
          const u32 kind = m.below(5);
          const usize s = m.below(sn);
          const usize address = 0x10 * static_cast<usize>(m.below(16));
          const usize len = 0x10 * static_cast<usize>(m.below(4));
          ho::Step step;
          switch (kind) {
            case 0: step.kind = K::Refresh; break;
            case 1: step.kind = K::Exact; break;
            case 2: step.kind = K::GpuWrite; break;
            case 3: step.kind = K::Run; break;
            default: step.kind = K::Copy; break;
          }
          if (kind <= 2) {
            step.copy = sh[s];
            step.src = address;
            step.len = len;
            step.ask = 7;
          } else if (kind == 3) {
            step.work = [] {};
          } else {
            step.dst = address;
            step.src = address;
            step.len = len;
          }
          l.deferred.copies.push_back(std::move(step));
        }
        const u32 held_n = m.below(3);
        for (u32 q = 0; q < held_n; ++q) {
          const usize s = m.below(sn);
          l.deferred.copies_held.insert_or_assign(key_of(s), sh[s]);
        }
        const u32 declared_n = m.below(3);
        for (u32 q = 0; q < declared_n; ++q) {
          const usize s = m.below(sn);
          const usize address = 0x10 * static_cast<usize>(m.below(16));
          const usize len = 0x10 * static_cast<usize>(m.below(4));
          l.card_declared.emplace_back(sh[s], address, len);
        }
        const u32 closed_n = m.below(3);
        for (u32 q = 0; q < closed_n; ++q) {
          const usize s = m.below(sn);
          const usize address = 0x10 * static_cast<usize>(m.below(16));
          const usize len = 0x10 * static_cast<usize>(m.below(4));
          const usize f = m.below(sn);
          l.card_closed.emplace_back(sh[s], address, len, sh[f]);
        }
        const u32 reads_n = m.below(3);
        for (u32 q = 0; q < reads_n; ++q) {
          const usize s = m.below(sn);
          const usize from = 0x10 * static_cast<usize>(m.below(16));
          const usize len = 0x10 * static_cast<usize>(m.below(4));
          l.card_reads.emplace_back(key_of(s), from, from + len);
        }
      }
      ls::PreludeNotes noted;
      const u32 moves_n = m.below(3);
      for (u32 q = 0; q < moves_n; ++q) {
        const usize key = 1 + static_cast<usize>(m.below(6));
        noted.moves.push_back(key);
      }
      const u32 read_n = m.below(2);
      for (u32 q = 0; q < read_n; ++q) {
        const usize s = m.below(sn);
        noted.read.push_back(key_of(s));
      }
      const u32 card_n = m.below(4);
      std::vector<usize> card;
      for (u32 q = 1; q < card_n; ++q) {
        const usize s = m.below(sn);
        card.push_back(key_of(s));
      }
      const u64 from = m.below(8);
      std::vector<const ls::HostList*> runs;
      for (const auto& lp : lists) runs.push_back(lp.get());
      ho::Touch t = ho::Touch::of(runs, card, noted, from);
      say(std::format("t{} {}", j, touch_text(t)));
      ts.push_back(std::move(t));
    }
    for (usize a = 0; a < ts.size(); ++a) {
      const ho::Touch& x = ts[a];
      for (usize b = 0; b < ts.size(); ++b) {
        const ho::Touch& y = ts[b];
        const u64 floor = m.below(10);
        const ho::Shared s = ho::meet(x, y);
        const u32 u = ho::untold(x, y);
        const u32 br = ho::bracketed(x, y, floor);
        say(std::format("meet t{} t{} {}{}{}{} untold {} bracketed {} {}", a, b, s.order ? 1 : 0, s.textures ? 1 : 0,
                        s.ranges ? 1 : 0, s.held ? 1 : 0, u, floor, br));
        const std::array<bool, 6> on{s.order, s.textures, s.ranges, s.held, u > 0, br > 0};
        for (usize q = 0; q < on.size(); ++q) mix[q] += on[q] ? 1 : 0;
        if (s.order && !s.textures && !s.ranges) mix[6] += 1;
        const std::array<bool, 6> r = reasons(x, y);
        for (usize q = 0; q < r.size(); ++q) mix[7 + q] += r[q] ? 1 : 0;
      }
      std::string names;
      for (usize id = 0; id < shadows_n; ++id) {
        const bool named = x.names(key_of(id));
        names += named ? '1' : '0';
        mix[13] += named ? 1 : 0;
      }
      say(std::format("names t{} {} {}", a, names, x.names(1) ? 1 : 0));
    }
    const usize queue = m.below(2);
    std::vector<ho::FlightAt> flights;
    u64 fence = 0;
    for (usize f = 1; f < ts.size(); ++f) {
      const u64 step = 1 + static_cast<u64>(m.below(3));
      fence += step;
      const bool none = m.below(5) == 0;
      flights.push_back(ho::FlightAt{fence, none ? nullptr : &ts[f]});
      mix[14] += none ? 1 : 0;
    }
    const u64 waited = m.below(static_cast<u32>(fence) + 2);
    const u64 floor = m.below(10);
    const auto [shared, found] = ho::across(queue, ts[0], flights, waited, floor);
    const std::string found_text =
        found ? std::format("{} {} {}", found->latest, found->found[0], found->found[1]) : std::string("-");
    say(std::format("across q{} waited {} floor {} shared {} found {}", queue, waited, floor, shared, found_text));
    mix[15] += shared > 0 ? 1 : 0;
    if (found) {
      mix[16] += 1;
      mix[17] += found->found[0] > 0 ? 1 : 0;
      mix[18] += found->found[1] > 0 ? 1 : 0;
    }
    ls::PreludeNotes noted;
    const usize key = 1 + static_cast<usize>(m.below(6));
    noted.moves.push_back(key);
    const u64 from = m.below(8);
    const bool ready = m.below(2) == 0;
    mix[19] += ready ? 1 : 0;
    auto made = std::make_unique<ho::Touch>();
    made->from = 99;
    const ho::FlightTouch ft =
        ready ? ho::FlightTouch::ready(std::move(made)) : ho::FlightTouch::pending(std::move(noted), from);
    for (int k = 0; k < 2; ++k) {
      const ho::Touch& t = ft.get_or_build([](const ls::PreludeNotes& nd, u64 fr) {
        say(std::format("built {} {}", nd.moves[0], fr));
        return ho::Touch::of({}, {}, nd, fr);
      });
      say(std::format("flight touch {} {}", k, touch_text(t)));
    }
    mix[20] += touches_n;
    all += g_out;
    g_out.clear();
    if (all.size() > (usize{1} << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::string line = "mix";
  for (const u64 v : mix) line += std::format(" {}", v);
  all += line + "\n";
  std::fwrite(all.data(), 1, all.size(), stdout);
  ho::set_touch_calls(ho::TouchCalls{});
  return 0;
}
