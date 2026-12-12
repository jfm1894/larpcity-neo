// `refdiff gpu-host-batch <n>` (the Rust side: rd/mk_batch.py's, host.rs's CardCopy/Planned, copy_on_card,
// run_deferred and Batch verbatim on stand-ins, with the same driver): host_batch.cpp's Batch and HostList's
// run_deferred. Per case 1-6 host copies (an address range each, some on the card, some not watched), two scratch
// chunks, watch's kept said or not, 1-3 lists of 0-9 steps (0-39 in one list of eight) of every kind over the copies'
// ranges (one address of eight outside them), a third of the copies, fills and refreshes planned for the card (some
// given a plan of another kind), and something else of the Deferred's or at_close held or not; then the submission:
// each list's run_deferred into one Batch (a quarter run again), what it declared, closed and filled on the card, the
// batch gathered, a fifth flushed between lists; the card copies; three quarters flushed at the end; the counters.
// Host copies are shared_ptrs aliasing an owner (never dereferenced) whose answers BatchCalls stand-ins give; the
// clock moves 1-5 us a read as the Rust side's. Never two draws of the Mix in one expression.
#include "larp/gpu/host_batch.h"
#include "larp/gpu/host_defer.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_report.h"

#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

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

u64 g_clock = 0;
u64 clock_read() {
  const u64 v = g_clock;
  g_clock = v + 1 + (v * 7) % 5;
  return g_clock;
}

// ---- host copies: an id by address, with their ranges and answers ----
constexpr usize kShadowBase = 0x5000'0000;
struct Props {
  usize base;
  usize size;
  bool card;
  bool quiet;
};
std::vector<Props> g_props;
usize id_of(const gp::shadow::Shadow& s) { return (reinterpret_cast<usize>(&s) - kShadowBase) / 0x40; }
usize id_of(const std::shared_ptr<gp::shadow::Shadow>& s) { return id_of(*s); }
std::shared_ptr<gp::shadow::Shadow> stand(usize id) {
  const auto owner = std::make_shared<int>(0);
  return std::shared_ptr<gp::shadow::Shadow>(owner, reinterpret_cast<gp::shadow::Shadow*>(kShadowBase + id * 0x40));
}
ID3D12Resource* chunk(usize id) { return reinterpret_cast<ID3D12Resource*>(0x1000 + id * 0x10); }
usize chunk_id(ID3D12Resource* r) { return (reinterpret_cast<usize>(r) - 0x1000) / 0x10; }

bool g_kept = false;
std::unordered_map<const ls::HostList*, usize> g_at_close;

std::string ranges_text(std::span<const std::pair<usize, usize>> ranges) {
  std::string r;
  for (const auto& [a, b] : ranges) {
    if (!r.empty()) r += ' ';
    r += std::format("{:#x}-{:#x}", a, b);
  }
  return r;
}

void install() {
  ho::BatchCalls c;
  c.now_us = [] { return clock_read(); };
  c.update = [](gp::shadow::Shadow& s, usize address, usize len) {
    say(std::format("c{} update {:#x} {:#x}", id_of(s), address, len));
    return len / 2 + id_of(s);
  };
  c.take_exact = [](gp::shadow::Shadow& s, std::span<const std::pair<usize, usize>> ranges) {
    say(std::format("c{} exact [{}]", id_of(s), ranges_text(ranges)));
    usize bytes = 0;
    for (const auto& [a, b] : ranges) bytes += b - a;
    return std::array<usize, 3>{ranges.size(), bytes, id_of(s)};
  };
  c.writing = [](gp::shadow::Shadow& s, usize address, usize len) {
    say(std::format("c{} writing {:#x} {:#x}", id_of(s), address, len));
  };
  c.closing = [](gp::shadow::Shadow& s, usize address, usize len) {
    say(std::format("c{} closing {:#x} {:#x}", id_of(s), address, len));
  };
  c.offset_in = [](const gp::shadow::Shadow& s, u64 address) -> std::optional<u64> {
    const Props& p = g_props[id_of(s)];
    const auto a = static_cast<usize>(address);
    if (a >= p.base && a < p.base + p.size) return static_cast<u64>(a - p.base);
    return std::nullopt;
  };
  c.carded = [](const gp::shadow::Shadow& s) { return g_props[id_of(s)].card; };
  c.unwatched = [](const gp::shadow::Shadow& s) { return g_props[id_of(s)].quiet; };
  c.wide_run = [](std::vector<std::move_only_function<void()>> jobs) {
    say(std::format("wide {}", jobs.size()));
    for (auto& job : jobs) job();
  };
  c.copy_mapped = [](u8* dst, const u8* src, usize len, bool title_dst) {
    say(std::format("copy_mapped {:#x} {:#x} {} {}", reinterpret_cast<usize>(dst), reinterpret_cast<usize>(src), len,
                    title_dst));
  };
  c.stepped = [](void (*body)(void*), void* context) {
    say("read");
    body(context);
    say("read done");
  };
  c.watch_kept = [] { return g_kept; };
  c.watch_ask_ahead = [](std::span<const std::pair<usize, usize>> ranges) {
    say(std::format("ask_ahead [{}]", ranges_text(ranges)));
  };
  c.watch_ask_ahead_done = [] { say("ask_ahead_done"); };
  c.watch_wrote = [](usize at, usize len) { say(std::format("wrote {:#x} {}", at, len)); };
  c.watch_ask_once_end = [] { say("ask_once_end"); };
  c.at_close_empty = [](const ls::HostList& l) { return g_at_close[&l] == 0; };
  c.at_close_run = [](const ls::HostList& l, bool at_close) {
    usize& n = g_at_close[&l];
    say(std::format("at_close run {} {}", at_close, n));
    n = 0;
  };
  ho::set_batch_calls(c);
}

std::string batch_text(const ho::Batch& b) {
  std::string parts;
  for (const ho::Gathered& g : b.gathered()) {
    if (!parts.empty()) parts += ' ';
    parts += std::format("c{}:{:#x}-{:#x}:[{}]", id_of(g.shadow), g.from, g.to, ranges_text(g.exact));
  }
  // The index holds an entry for each gathered copy (the Rust prints the index's size).
  return std::format("batch {} [{}]", b.gathered().size(), parts);
}

std::string list_text(usize j, const ls::HostList& l) {
  std::string d;
  {
    const std::lock_guard lock(l.card_declared_mu);
    for (const auto& [c, a, n] : l.card_declared) {
      if (!d.empty()) d += ' ';
      d += std::format("c{}:{:#x}:{:#x}", id_of(c), a, n);
    }
  }
  std::string c;
  {
    const std::lock_guard lock(l.card_closed_mu);
    for (const auto& [s, a, n, o] : l.card_closed) {
      if (!c.empty()) c += ' ';
      c += std::format("c{}:{:#x}:{:#x}:c{}", id_of(s), a, n, id_of(o));
    }
  }
  std::string f;
  {
    const std::lock_guard lock(l.card_fills_mu);
    for (const ls::CardFill& k : l.card_fills) {
      if (!f.empty()) f += ' ';
      f += std::format("k{}:{:#x}:c{}:{:#x}:{}", chunk_id(k.chunk), k.at, id_of(k.copy), k.from, k.len);
    }
  }
  return std::format("l{} declared [{}] closed [{}] fills [{}]", j, d, c, f);
}

template <class A>
std::string join_counts(const A& a) {
  std::string r;
  for (const auto& v : a) {
    if (!r.empty()) r += ' ';
    r += std::to_string(v.load(std::memory_order_relaxed));
  }
  return r;
}

std::string counters() {
  const auto& b = ho::batch_counters();
  return std::format("counts p [{}] order [{}] fill [{}] wide [{}]", join_counts(ho::report_counters().preparing),
                     join_counts(b.card_order), join_counts(b.fill_late), join_counts(b.wide_refresh));
}

usize address(Mix& m, const Props& s) {
  const auto off = static_cast<usize>(m.below(static_cast<u32>(s.size) + 0x40));
  const bool out = m.below(8) == 0;
  return out ? 0x90'0000 + off : s.base + off;
}

}  // namespace

int gpu_host_batch_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-batch") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  install();
  Mix m{0x4057'0a10};
  std::string all;
  u64 tok = 0;
  using K = ho::Step::Kind;
  for (u64 i = 0; i < n; ++i) {
    say(std::format("case {}", i));
    const usize shadows_n = 1 + static_cast<usize>(m.below(6));
    g_props.clear();
    std::vector<std::shared_ptr<gp::shadow::Shadow>> shadows;
    for (usize id = 0; id < shadows_n; ++id) {
      const usize size = 0x100 * (1 + static_cast<usize>(m.below(64)));
      const bool card = m.below(2) == 0;
      const bool quiet = m.below(4) == 0;
      g_props.push_back(Props{0x10000 * (id + 1), size, card, quiet});
      shadows.push_back(stand(id));
    }
    g_kept = m.below(4) == 0;
    const usize lists_n = 1 + static_cast<usize>(m.below(3));
    std::vector<std::unique_ptr<ls::HostList>> lists;
    for (usize j = 0; j < lists_n; ++j) lists.push_back(std::make_unique<ls::HostList>());
    g_at_close.clear();
    for (usize j = 0; j < lists_n; ++j) {
      ls::HostList& l = *lists[j];
      const bool big = m.below(8) == 0;
      u32 steps_n = 0;
      if (big) {
        steps_n = m.below(40);
      } else {
        steps_n = m.below(10);
      }
      std::vector<std::pair<usize, ho::Planned>> plans;
      for (usize s = 0; s < steps_n; ++s) {
        const u32 kind = m.below(8);
        const auto sh = static_cast<usize>(m.below(static_cast<u32>(shadows_n)));
        const usize at = address(m, g_props[sh]);
        const usize len = 1 + static_cast<usize>(m.below(0x200));
        ho::Step step;
        if (kind == 0) {
          const auto sh2 = static_cast<usize>(m.below(static_cast<u32>(shadows_n)));
          const usize src = address(m, g_props[sh2]);
          const u32 p = m.below(3);
          if (p == 0) {
            const u32 k = m.below(3);
            ho::Planned plan;
            plan.kind = ho::Planned::Kind::Copy;
            plan.source = shadows[sh2];
            plan.dest = shadows[sh];
            plan.a = src;
            plan.b = len;
            for (u32 x = 0; x < k; ++x) {
              const auto other = static_cast<usize>(m.below(static_cast<u32>(shadows_n)));
              const usize a = at + static_cast<usize>(m.below(static_cast<u32>(len)));
              const usize b = a + static_cast<usize>(m.below(static_cast<u32>(len - (a - at) + 1)));
              plan.pieces.emplace_back(shadows[other], a, b);
            }
            plans.emplace_back(s, std::move(plan));
          } else if (p == 1) {
            ho::Planned plan;
            plan.kind = ho::Planned::Kind::Wait;
            plan.a = j;
            plans.emplace_back(s, std::move(plan));
          }
          step.kind = K::Copy;
          step.dst = at;
          step.src = src;
          step.len = len;
        } else if (kind == 1) {
          const usize dst = 0x7700'0000 + static_cast<usize>(m.below(0x1000));
          const u32 p = m.below(3);
          if (p == 0) {
            const auto k = static_cast<usize>(m.below(2));
            const auto place = static_cast<u64>(m.below(0x1000));
            const auto from = static_cast<u64>(m.below(0x800));
            ho::Planned plan;
            plan.kind = ho::Planned::Kind::Fill;
            plan.source = shadows[sh];
            plan.chunk = chunk(k + 1);
            plan.at = place;
            plan.from = from;
            plan.a = j;
            plans.emplace_back(s, std::move(plan));
          } else if (p == 1) {
            ho::Planned plan;
            plan.kind = ho::Planned::Kind::Refresh;
            plans.emplace_back(s, std::move(plan));
          }
          step.kind = K::Fill;
          step.dst = dst;
          step.src = at;
          step.len = len;
        } else if (kind == 2) {
          const u32 ask = m.below(5);
          const u32 p = m.below(3);
          if (p == 0) {
            const u32 k = m.below(4);
            ho::Planned plan;
            plan.kind = ho::Planned::Kind::Refresh;
            for (u32 x = 0; x < k; ++x) {
              const auto source = static_cast<usize>(m.below(static_cast<u32>(shadows_n)));
              const usize a = at + static_cast<usize>(m.below(static_cast<u32>(len)));
              const usize b = a + static_cast<usize>(m.below(0x100));
              plan.pieces.emplace_back(shadows[source], a, b);
            }
            plans.emplace_back(s, std::move(plan));
          } else if (p == 1) {
            ho::Planned plan;
            plan.kind = ho::Planned::Kind::Wait;
            plan.a = j;
            plans.emplace_back(s, std::move(plan));
          }
          step.kind = K::Refresh;
          step.copy = shadows[sh];
          step.src = at;
          step.len = len;
          step.ask = ask;
        } else if (kind == 3) {
          const u32 ask = m.below(5);
          step.kind = K::Exact;
          step.copy = shadows[sh];
          step.src = at;
          step.len = len;
          step.ask = ask;
        } else if (kind == 4 || kind == 5 || kind == 6) {
          tok += 1;
          const u64 t = tok;
          step.work = [t] { say(std::format("work t{}", t)); };
          if (kind == 4) {
            step.kind = K::Run;
          } else if (kind == 5) {
            step.kind = K::Host;
          } else {
            step.kind = K::HostRead;
            step.src = at;
            step.len = len;
          }
        } else {
          step.kind = K::GpuWrite;
          step.copy = shadows[sh];
          step.src = at;
          step.len = len;
        }
        const std::lock_guard lock(l.deferred_mu);
        l.deferred.copies.push_back(std::move(step));
      }
      {
        const std::lock_guard lock(l.deferred_mu);
        auto& planned = ho::late_plan().planned;
        for (auto& [s, plan] : plans) planned.insert_or_assign(reinterpret_cast<usize>(&l.deferred.copies[s]), std::move(plan));
      }
      const u32 e = m.below(6);
      const std::lock_guard lock(l.deferred_mu);
      if (e == 0) {
        l.deferred.textures.insert(1);
      } else if (e == 1) {
        l.deferred.writes.push_back(ho::DeferredWrite{});
      } else if (e == 2) {
        l.deferred.held.push_back(std::make_shared<int>(1));
      } else if (e == 3) {
        const usize k = 1 + static_cast<usize>(m.below(3));
        g_at_close[&l] = k;
      }
    }
    {
      ho::Batch batch;
      for (usize j = 0; j < lists_n; ++j) {
        const bool r = lists[j]->run_deferred(batch);
        say(std::format("l{} run {}", j, r));
        say(list_text(j, *lists[j]));
        if (m.below(4) == 0) {
          const bool again = lists[j]->run_deferred(batch);
          say(std::format("l{} again {}", j, again));
          say(list_text(j, *lists[j]));
        }
        say(batch_text(batch));
        if (m.below(5) == 0) {
          batch.title_written();
          say("flushed");
        }
      }
      std::string copies;
      for (const ho::CardCopy& k : ho::late_plan().card_copies) {
        if (!copies.empty()) copies += ' ';
        copies += std::format("c{}:{:#x}>c{}:{:#x}:{}", id_of(k.src), k.from, id_of(k.dst), k.to, k.len);
      }
      ho::late_plan().card_copies.clear();
      say(std::format("card copies [{}]", copies));
      ho::late_plan().planned.clear();
      if (m.below(4) != 0) {
        batch.flush();
        say(batch_text(batch));
      }
      say(counters());
    }
    lists.clear();
    all += g_out;
    g_out.clear();
    if (all.size() > (usize{1} << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::fwrite(all.data(), 1, all.size(), stdout);
  return 0;
}
