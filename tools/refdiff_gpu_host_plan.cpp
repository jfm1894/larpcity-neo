// refdiff gpu-host-plan (gpu-host-12a): host.rs's plan_card_order, planned, recheck_plan and fill_chunk
// (host_plan.cpp) against the Rust's lines verbatim on stand-ins (seed 0x4057_0c12). Per case 1-4 host copies (copy
// k's span 2-6 sixteen-byte places from 0x30 * k or 0x10 past it, one in six the fed heap's, behind PlanCalls); the
// timing run on in one case of eight; the card's work there in three of four; 1-3 real HostLists with 0-2 scratch
// chunks (one in four not on the card) and 0-5 steps (after a copy one in three a refresh; else copies and fills
// half of them from inside a copy, refreshes, half of those after a copy over its destination by a copy holding its
// start other than the first holding all of it, exact refreshes, CPU reads, shader writes, host work, one in forty a
// run); a line of 0-3 flights (1-3 declared copies, 0-1 closed with the copy they came from) and 0-3 writes in the
// air (half over what a copy, fill or refresh reads by the first or second copy holding it, else by a copy or a
// read-back, mostly inside the copy); the plan made over a stale plan and card copies, said in step order with which
// steps are planned and its counts; then rechecked, said again with the counts. The mix of what was reached ends the
// output. Never two draws in one expression.
#include "larp/gpu/shadow_copy.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/gpu/host_batch.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_plan.h"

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

// The case's host copies: their spans and whether each is the fed heap's, by id.
struct Copy {
  u64 start = 0;
  u64 len = 0;
  bool fed = false;
};
std::vector<Copy> g_copies;
bool g_timing = false;
bool g_card = false;

constexpr usize kShadowBase = 0x5000'0000;
usize id_of(usize key) { return (key - kShadowBase) / 0x40; }
usize key_of(usize id) { return kShadowBase + id * 0x40; }
usize id_of(const gp::shadow::Shadow& s) { return id_of(reinterpret_cast<usize>(&s)); }
std::shared_ptr<gp::shadow::Shadow> stand(usize id) {
  const auto owner = std::make_shared<int>(0);
  return std::shared_ptr<gp::shadow::Shadow>(owner, reinterpret_cast<gp::shadow::Shadow*>(key_of(id)));
}
std::vector<std::shared_ptr<gp::shadow::Shadow>> g_sh;

// A title address in the copy's span.
usize inside(Mix& m, const Copy& c) {
  const u32 places = static_cast<u32>(c.len / 0x10);
  const usize place = m.below(places);
  return static_cast<usize>(c.start) + 0x10 * place;
}

using Pieces = std::vector<std::tuple<std::shared_ptr<gp::shadow::Shadow>, usize, usize>>;
std::string pieces_text(const Pieces& v) {
  std::string t;
  for (const auto& [c, a, b] : v) t += std::format("{}c{}:{:#x}-{:#x}", t.empty() ? "" : " ", id_of(*c), a, b);
  return t;
}

std::vector<std::string> planned_text(std::span<const ls::HostList* const> runs) {
  std::vector<std::pair<usize, std::pair<usize, usize>>> at;
  for (usize l = 0; l < runs.size(); ++l) {
    const auto& steps = runs[l]->deferred.copies;
    for (usize i = 0; i < steps.size(); ++i) at.emplace_back(reinterpret_cast<usize>(&steps[i]), std::pair{l, i});
  }
  std::vector<std::pair<std::pair<usize, usize>, std::string>> out;
  for (const auto& [k, v] : ho::late_plan().planned) {
    std::pair<usize, usize> place{99, 99};
    for (const auto& [a, p] : at) {
      if (a == k) place = p;
    }
    std::string text;
    switch (v.kind) {
      case ho::Planned::Kind::Copy:
        text = std::format("copy c{} c{} {:#x} {:#x} [{}]", id_of(*v.source), id_of(*v.dest), v.a, v.b,
                           pieces_text(v.pieces));
        break;
      case ho::Planned::Kind::Refresh: text = std::format("refresh [{}]", pieces_text(v.pieces)); break;
      case ho::Planned::Kind::Fill:
        text = std::format("fill c{} k{} {:#x} {:#x} l{} {:#x}-{:#x}", id_of(*v.source),
                           reinterpret_cast<usize>(v.chunk), v.at, v.from, v.a, v.b, v.c);
        break;
      case ho::Planned::Kind::Wait: text = std::format("wait l{} {:#x}-{:#x}", v.a, v.b, v.c); break;
    }
    out.emplace_back(place, std::move(text));
  }
  std::ranges::sort(out);
  std::vector<std::string> lines;
  for (const auto& [p, t] : out) lines.push_back(std::format("  {}.{} {}", p.first, p.second, t));
  return lines;
}

usize count_of(std::string_view s, char ch) { return static_cast<usize>(std::ranges::count(s, ch)); }

}  // namespace

int gpu_host_plan_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-plan") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  const ho::FlightCalls saved_flights = ho::flight_calls();
  const ho::PlanCalls saved_plan = ho::plan_calls();
  ho::FlightCalls fc;
  fc.timing_on = [] { return g_timing; };
  ho::set_flight_calls(fc);
  ho::PlanCalls pc;
  pc.find = [](u64 address, u64 len) -> std::shared_ptr<gp::shadow::Shadow> {
    for (usize id = 0; id < g_copies.size(); ++id) {
      const Copy& c = g_copies[id];
      if (c.start <= address && address + len <= c.start + c.len) return g_sh[id];
    }
    return nullptr;
  };
  pc.span = [](const gp::shadow::Shadow& s) {
    const Copy& c = g_copies[id_of(s)];
    return std::pair{c.start, c.len};
  };
  pc.offset_in = [](const gp::shadow::Shadow& s, u64 address) -> std::optional<u64> {
    const Copy& c = g_copies[id_of(s)];
    if (address < c.start || address - c.start >= c.len) return std::nullopt;
    return address - c.start;
  };
  pc.left = [](const gp::shadow::Shadow& s, u64 address) -> u64 {
    const Copy& c = g_copies[id_of(s)];
    return c.start + c.len > address ? c.start + c.len - address : 0;
  };
  pc.writes_stay = [](const gp::shadow::Shadow& s) { return g_copies[id_of(s)].fed; };
  pc.stale_why = [](gp::shadow::Shadow& s, usize address, usize len) -> std::optional<usize> {
    const usize h = (id_of(s) * 7 + address / 16 * 3 + len / 16) % 5;
    if (h < 3) return h;
    return std::nullopt;
  };
  pc.card_work = [] { return g_card; };
  pc.release = [](void*) {};
  ho::set_plan_calls(pc);

  ho::BatchCounters& bc = ho::batch_counters();
  ho::PlanCounters& pcn = ho::plan_counters();
  // Counters left by others zeroed first.
  bc.fill_late[3].store(0);
  bc.card_order[2].store(0);
  bc.card_order[5].store(0);
  bc.card_order[6].store(0);
  for (auto& r : pcn.recheck) r.store(0);

  using K = ho::Step::Kind;
  Mix m{0x4057'0c12};
  std::string all;
  std::array<u64, 20> mix{};
  for (u64 i = 0; i < n; ++i) {
    say(std::format("case {}", i));
    const usize shadows_n = 1 + static_cast<usize>(m.below(4));
    g_copies.clear();
    g_sh.clear();
    for (usize id = 0; id < shadows_n; ++id) {
      const u64 start = 0x30 * static_cast<u64>(id) + 0x10 * static_cast<u64>(m.below(2));
      const u64 len = 0x10 * (2 + static_cast<u64>(m.below(5)));
      const bool fed = m.below(6) == 0;
      g_copies.push_back(Copy{start, len, fed});
      g_sh.push_back(stand(id));
    }
    const auto& sh = g_sh;
    const u32 sn = static_cast<u32>(shadows_n);
    const bool timing = m.below(8) == 0;
    g_timing = timing;
    mix[0] += timing ? 1 : 0;
    const bool card = m.below(4) != 0;
    g_card = card;
    mix[1] += card ? 1 : 0;
    // The lists.
    const usize lists_n = 1 + static_cast<usize>(m.below(3));
    std::vector<std::unique_ptr<ls::HostList>> lists;
    bool has_run = false;
    std::vector<std::pair<usize, usize>> hot;
    for (usize li = 0; li < lists_n; ++li) {
      auto list = std::make_unique<ls::HostList>();
      const usize chunks_n = m.below(3);
      for (usize c = 0; c < chunks_n; ++c) {
        const bool not_card = m.below(4) == 0;
        list->scratch_.chunks.emplace_back(
            ho::Chunk(reinterpret_cast<ID3D12Resource*>(li * 4 + c), 0x1000 + 0x100 * (li * 4 + c), 0, !not_card),
            0x100);
      }
      const u32 steps_n = m.below(6);
      std::vector<std::string> texts;
      std::optional<std::pair<usize, usize>> last_dst;
      for (u32 q = 0; q < steps_n; ++q) {
        // After a copy, one step in three a refresh.
        bool after_copy = false;
        if (last_dst) after_copy = m.below(3) == 0;
        const u32 kind = after_copy ? 16 : m.below(40);
        ho::Step step;
        if (kind <= 9 || (kind >= 36 && kind <= 38)) {
          const bool near = m.below(2) == 0;
          usize dst = 0;
          usize src = 0;
          if (near) {
            const usize d = m.below(sn);
            const usize s = m.below(sn);
            dst = inside(m, g_copies[d]);
            src = inside(m, g_copies[s]);
          } else {
            dst = 0x10 * static_cast<usize>(m.below(16));
            src = 0x10 * static_cast<usize>(m.below(16));
          }
          const usize len = 0x10 * (1 + static_cast<usize>(m.below(2)));
          last_dst = std::pair{dst, len};
          hot.emplace_back(src, len);
          texts.push_back(std::format("copy {:#x} {:#x} {:#x}", dst, src, len));
          step.kind = K::Copy;
          step.dst = dst;
          step.src = src;
          step.len = len;
        } else if (kind <= 15) {
          const usize c = m.below(3);
          const usize off = 0x10 * static_cast<usize>(m.below(16));
          const usize dst = 0x1000 + 0x100 * (li * 4 + c) + off;
          const bool near = m.below(2) == 0;
          usize src = 0;
          if (near) {
            const usize s = m.below(sn);
            src = inside(m, g_copies[s]);
          } else {
            src = 0x10 * static_cast<usize>(m.below(16));
          }
          const usize len = 0x10 * (1 + static_cast<usize>(m.below(2)));
          hot.emplace_back(src, len);
          texts.push_back(std::format("fill {:#x} {:#x} {:#x}", dst, src, len));
          step.kind = K::Fill;
          step.dst = dst;
          step.src = src;
          step.len = len;
        } else if (kind <= 33) {
          usize s = m.below(sn);
          const u32 places = static_cast<u32>(g_copies[s].len / 0x10);
          const usize off = m.below(places);
          usize address = static_cast<usize>(g_copies[s].start) + 0x10 * off;
          usize len = 0x10 * (1 + static_cast<usize>(m.below(3)));
          if (kind <= 23) {
            bool follow = false;
            if (last_dst) {
              follow = m.below(2) == 0;
              if (follow) {
                // Over the last copy's destination, by a copy holding its start other than the first holding all
                // of it, if any.
                const auto [d, l] = *last_dst;
                address = d;
                len = l;
                std::optional<usize> full;
                for (usize c = 0; c < shadows_n; ++c) {
                  if (g_copies[c].start <= d && d + l <= g_copies[c].start + g_copies[c].len) {
                    full = c;
                    break;
                  }
                }
                for (usize c = 0; c < shadows_n; ++c) {
                  if (full != c && g_copies[c].start <= d && d < g_copies[c].start + g_copies[c].len) {
                    s = c;
                    break;
                  }
                }
              }
            }
            if (!follow) hot.emplace_back(address, len);
            texts.push_back(std::format("refresh c{} {:#x} {:#x}", s, address, len));
            step.kind = K::Refresh;
          } else if (kind <= 25) {
            texts.push_back(std::format("exact c{} {:#x} {:#x}", s, address, len));
            step.kind = K::Exact;
          } else if (kind <= 27) {
            texts.push_back(std::format("read {:#x} {:#x}", address, len));
            step.kind = K::HostRead;
            step.work = [] {};
          } else {
            texts.push_back(std::format("gpuwrite c{} {:#x} {:#x}", s, address, len));
            step.kind = K::GpuWrite;
          }
          step.src = address;
          step.len = len;
          if (step.kind != K::HostRead) step.copy = sh[s];
        } else if (kind <= 35) {
          texts.push_back("host");
          step.kind = K::Host;
          step.work = [] {};
        } else {
          has_run = true;
          texts.push_back("run");
          step.kind = K::Run;
          step.work = [] {};
        }
        list->deferred.copies.push_back(std::move(step));
      }
      std::string joined;
      for (const std::string& t : texts) joined += std::format("{}{}", joined.empty() ? "" : ", ", t);
      say(std::format(" list {} chunks {} [{}]", li, chunks_n, joined));
      lists.push_back(std::move(list));
    }
    mix[2] += has_run ? 1 : 0;
    // The line.
    {
      std::vector<ho::Late> flights;
      const u32 flights_n = m.below(4);
      for (u32 f = 0; f < flights_n; ++f) {
        ho::Flight fl;
        fl.number = f;
        const u32 back_n = 1 + m.below(3);
        for (u32 q = 0; q < back_n; ++q) {
          const usize s = m.below(sn);
          fl.back.emplace_back(sh[s], std::vector<gp::shadow::Range>{});
        }
        const u32 closed_n = m.below(2);
        for (u32 q = 0; q < closed_n; ++q) {
          const usize s = m.below(sn);
          const usize from = m.below(sn);
          fl.closed.push_back(ho::Closed{sh[s], {}, sh[from]});
        }
        flights.emplace_back(std::move(fl));
      }
      std::vector<std::tuple<usize, usize, usize>> by_copy;
      const u32 by_n = m.below(4);
      for (u32 q = 0; q < by_n; ++q) {
        const u32 mode = m.below(4);
        if (mode < 2 && !hot.empty()) {
          // Over what a step reads, by the first (or second) copy holding its start.
          const auto h = hot[m.below(static_cast<u32>(hot.size()))];
          std::vector<usize> holders;
          for (usize c = 0; c < shadows_n; ++c) {
            if (g_copies[c].start <= h.first && h.first < g_copies[c].start + g_copies[c].len) holders.push_back(c);
          }
          usize owner = 0;
          if (mode < holders.size()) {
            owner = key_of(holders[mode]);
          } else if (!holders.empty()) {
            owner = key_of(holders[0]);
          }
          by_copy.emplace_back(owner, h.first, h.first + h.second);
          continue;
        }
        const usize pick = m.below(sn + 1);
        const usize owner = pick == shadows_n ? 0 : key_of(pick);
        bool in_copy = false;
        if (pick < shadows_n) in_copy = m.below(3) != 0;
        usize a = 0;
        if (in_copy) {
          a = inside(m, g_copies[pick]);
        } else {
          a = 0x10 * static_cast<usize>(m.below(16));
        }
        const usize l = 0x10 * (1 + static_cast<usize>(m.below(3)));
        by_copy.emplace_back(owner, a, a + l);
      }
      std::vector<gp::shadow::Range> ranges;
      for (const auto& [o, a, b] : by_copy) ranges.emplace_back(a, b);
      std::vector<gp::shadow::Range> written = gp::shadow::joined(std::move(ranges));
      if (written.empty()) mix[3] += 1;
      std::lock_guard lock(ho::line_mutex());
      ho::Line& line = ho::line_locked();
      line.line = std::move(flights);
      line.written = std::move(written);
      line.by_copy = std::move(by_copy);
    }
    {
      std::lock_guard lock(ho::line_mutex());
      const ho::Line& line = ho::line_locked();
      std::string t;
      for (const auto& [o, a, b] : line.by_copy) {
        const std::string who = o == 0 ? std::string("rb") : std::format("c{}", id_of(o));
        t += std::format("{}{}:{:#x}-{:#x}", t.empty() ? "" : " ", who, a, b);
      }
      say(std::format("timing {} card {} flights {} by [{}]", timing, card, line.line.size(), t));
    }
    std::vector<const ls::HostList*> runs;
    for (const auto& l : lists) runs.push_back(l.get());
    // A stale plan and card copies of an earlier submission.
    {
      ho::Planned stale;
      stale.kind = ho::Planned::Kind::Wait;
      stale.a = 9;
      stale.b = 9;
      stale.c = 9;
      ho::late_plan().planned.insert_or_assign(1, std::move(stale));
      ho::late_plan().card_copies.push_back(ho::CardCopy{sh[0], 0, sh[0], 0, 1});
    }
    ho::plan_card_order(runs);
    const std::vector<std::string> before = planned_text(runs);
    const usize copies = ho::late_plan().card_copies.size();
    std::string bits;
    for (const ls::HostList* list : runs) {
      for (const ho::Step& step : list->deferred.copies) {
        const bool p = ho::planned(step);
        bits.push_back(p ? '1' : '0');
        mix[16] += p ? 1 : 0;
      }
      bits.push_back('|');
    }
    const u64 f3 = bc.fill_late[3].exchange(0);
    const u64 c2 = bc.card_order[2].exchange(0);
    const u64 c5 = bc.card_order[5].exchange(0);
    say(std::format("plan {} copies {} planned {} met {} settle copies {} refreshes {}", before.size(), copies, bits, f3,
                    c2, c5));
    for (const std::string& t : before) {
      say(t);
      if (t.contains(" copy ")) {
        mix[4] += 1;
        mix[13] += t.contains(':') ? 1 : 0;
      } else if (t.contains(" refresh ")) {
        mix[5] += 1;
        mix[14] += count_of(t, ':');
      } else if (t.contains(" fill ")) {
        mix[6] += 1;
      } else if (t.contains(" wait ")) {
        mix[7] += 1;
      }
    }
    mix[8] += f3;
    mix[9] += c2;
    mix[10] += c5;
    const u64 waits_before = static_cast<u64>(std::ranges::count_if(before, [](const std::string& t) {
      return t.contains(" wait ");
    }));
    const bool again = ho::recheck_plan();
    const std::vector<std::string> after = planned_text(runs);
    const u64 c6 = bc.card_order[6].exchange(0);
    std::string r;
    u64 r_sum = 0;
    for (auto& x : pcn.recheck) {
      const u64 v = x.exchange(0);
      r_sum += v;
      r += std::format("{}{}", r.empty() ? "" : " ", v);
    }
    say(std::format("recheck {} plan {} dropped {} why [{}]", again, after.size(), c6, r));
    for (const std::string& t : after) say(t);
    mix[11] += c6;
    mix[12] += again ? 1 : 0;
    mix[15] += r_sum;
    mix[17] += static_cast<u64>(std::ranges::count_if(after, [](const std::string& t) { return t.contains(" wait "); })) -
               waits_before;
    mix[18] += (before.empty() && !timing && !has_run) ? 1 : 0;
    // The line let go; the lists' fake chunks taken out before they go.
    {
      std::lock_guard lock(ho::line_mutex());
      ho::Line& line = ho::line_locked();
      line.line.clear();
      line.written.clear();
      line.by_copy.clear();
    }
    ho::late_plan().planned.clear();
    for (auto& l : lists) {
      for (auto& [chunk, size] : l->scratch_.chunks) chunk.buffer = nullptr;
      l->scratch_.chunks.clear();
    }
    lists.clear();
    g_sh.clear();
    all += g_out;
    g_out.clear();
  }
  ho::late_plan().card_copies.clear();
  ho::set_plan_calls(saved_plan);
  ho::set_flight_calls(saved_flights);
  std::fwrite(all.data(), 1, all.size(), stdout);
  std::string t;
  for (const u64 x : mix) t += std::format("{}{}", t.empty() ? "" : " ", x);
  std::printf("mix %s\n", t.c_str());
  return 0;
}
