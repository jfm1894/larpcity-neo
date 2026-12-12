// `refdiff gpu-host-scratch <n>` (the Rust side: rd/mk_scratch.py's, host.rs 4019-4032, 4146-4311, 4886-4895,
// 18184-18202 and 12926-13190 verbatim on stand-ins, with the same driver): host_scratch.cpp's scratch chunks and a
// list's scratch, uploads, indirect budget and indirect scratch. Per case the host there or not, the lists
// ID3D12GraphicsCommandList2 or not, a fail mask per buffer maker (card-mapped, upload, shared, uav, heaps), 1-3 lists
// and 1-32 calls (1-200 in one case of eight), each said with its answer; a submission writes the card's words into
// the budget and runs the list's steps; the clear is HostList::release (its clear's Deferred and scratch parts); at the
// end the counts, then the lists dropped in order. Resources are counted boxes numbered across cases that say when
// they are freed; every call outside host_scratch.cpp is a stand-in that says it. Never two draws of the Mix in one
// expression.
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_scratch.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

using namespace larp;

namespace {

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

// ---- resources: counted boxes ----
struct Res {
  usize id;
  u64 gpu;
  usize data;
  usize refs;
  std::vector<u32> mem;
};
usize g_next = 1;
Res* res(ID3D12Resource* r) { return reinterpret_cast<Res*>(r); }
std::pair<ID3D12Resource*, u8*> made(bool real) {
  const usize id = g_next++;
  Res* r = new Res{id, static_cast<u64>(id) << 32, 0, 1, {}};
  if (real) {
    r->mem.assign(64, 0);
    r->data = reinterpret_cast<usize>(r->mem.data());
  } else {
    r->data = (id << 24) | 0x100;
  }
  return {reinterpret_cast<ID3D12Resource*>(r), reinterpret_cast<u8*>(r->data)};
}
void add_ref(ID3D12Resource* r) { res(r)->refs += 1; }
void release(ID3D12Resource* r) {
  Res* x = res(r);
  x->refs -= 1;
  if (x->refs == 0) {
    say(std::format("free b{}", x->id));
    delete x;
  }
}

// ---- the case ----
bool g_host = false;
bool g_list2 = false;
std::array<u32, 5> g_fails{};
std::array<u32, 5> g_calls{};
bool answer(usize k) {
  const u32 n = g_calls[k]++;
  return ((g_fails[k] >> (n % 8)) & 1) == 0;
}
std::optional<std::pair<ID3D12Resource*, u8*>> mapped(usize k, std::string_view what, usize pool, u64 size, bool real) {
  if (!answer(k)) {
    say(std::format("{} {} {:#x} -> none", what, pool, size));
    return std::nullopt;
  }
  const auto b = made(real);
  say(std::format("{} {} {:#x} -> b{}", what, pool, size, res(b.first)->id));
  return b;
}

constexpr usize kListBase = 0x1000;
usize j_of(ID3D12GraphicsCommandList* list) { return reinterpret_cast<usize>(list) - kListBase; }
usize j_of(const ls::HostList& list) { return j_of(list.list); }
std::array<std::vector<std::function<void()>>, 3> g_steps;
std::array<std::vector<ID3D12Resource*>, 3> g_kept;

void install() {
  ho::ScratchCalls c;
  c.host_present = [] { return g_host; };
  c.card_mapped_buffer = [](u64 size) { return mapped(0, "card_mapped", 6, size, false); };
  c.upload_buffer = [](gpu::hostmem::Pool pool, u64 size) {
    return mapped(1, "upload_buffer", static_cast<usize>(pool), size, false);
  };
  c.shared_buffer = [](u64 size) { return mapped(2, "shared", 6, size, true); };
  c.uav_buffer = [](u64 size) -> ID3D12Resource* {
    const auto b = mapped(3, "uav", 6, size, false);
    return b ? b->first : nullptr;
  };
  c.heaps_buffer = [](u64 size) -> ID3D12Resource* {
    const auto b = mapped(4, "heaps 0 0x0 0x4", 6, size, false);
    return b ? b->first : nullptr;
  };
  c.made_at = [](const char* what, u64 bytes, const std::source_location&) {
    say(std::format("made {} {:#x}", what, bytes));
  };
  c.name = [](ID3D12Resource* object, const std::function<std::string()>& text) {
    say(std::format("name b{} {}", res(object)->id, text()));
  };
  c.gpu_address = [](ID3D12Resource* b) { return res(b)->gpu; };
  c.add_ref = add_ref;
  c.release = release;
  c.has_list2 = [](ID3D12GraphicsCommandList*) { return g_list2; };
  c.write_buffer_immediate = [](ID3D12GraphicsCommandList* list, std::span<const std::pair<u64, u32>> writes) {
    std::string s = std::format("l{} wbi {} false", j_of(list), writes.size());
    for (const auto& [dest, value] : writes) s += std::format(" {:#x}={}", dest, value);
    say(std::move(s));
  };
  c.defer_host = [](const ls::HostList& list, std::function<void()> step) {
    g_steps[j_of(list)].push_back(std::move(step));
  };
  c.keep = [](const ls::HostList& list, ID3D12Resource* object) {
    say(std::format("l{} keep b{}", j_of(list), res(object)->id));
    g_kept[j_of(list)].push_back(object);
  };
  ho::set_scratch_calls(c);

  ho::HostListCalls h;
  h.resource_barrier = [](ID3D12GraphicsCommandList* list, std::span<const ho::Transition> barriers) {
    for (const ho::Transition& t : barriers) {
      say(std::format("l{} barrier b{} {:#x}->{:#x}", j_of(list), res(t.resource)->id, t.before, t.after));
    }
  };
  h.copy_buffer_region = [](ID3D12GraphicsCommandList* list, ID3D12Resource* to, u64 to_at, ID3D12Resource* from,
                            u64 from_at, u64 bytes) {
    say(std::format("l{} copy b{}+{:#x} <- b{}+{:#x} {}", j_of(list), res(to)->id, to_at, res(from)->id, from_at,
                    bytes));
  };
  h.deferred_clear = [](const ls::HostList& list) { g_steps[j_of(list)].clear(); };
  ho::set_host_list_calls(h);
}

u64 size(Mix& m) {
  switch (m.below(8)) {
    case 0: return 0;
    case 1: return 1 + u64{m.below(300)};
    case 2: return m.below(4096);
    case 3: return m.below(300'000);
    case 4: return u64{256} << 10;
    case 5: return 1 + u64{m.below(4u << 20)};
    case 6: return u64{4} << 20;
    default: return (u64{4} << 20) + 1 + u64{m.below(2u << 20)};
  }
}
u64 isize(Mix& m) {
  const u32 k = m.below(16);
  if (k == 0) return ~u64{0} - u64{m.below(1000)};
  if (k <= 3) return m.below(100);
  if (k <= 9) return m.below(70'000);
  return m.below(1u << 20);
}
u32 word(Mix& m) {
  switch (m.below(4)) {
    case 0: return 0;
    case 1: return m.below(1000);
    case 2: return (u32{1} << 27) + m.below(100);
    default: return static_cast<u32>(m.next());
  }
}
std::string counts() {
  const auto& a = ho::report_counters().alive;
  std::string s = "alive";
  for (usize k = 1; k < 8; ++k) s += std::format(" {}", a[k].load());
  const ho::ScratchCounters& c = ho::scratch_counters();
  const auto [kept, bytes] = ho::detail::spare_state();
  s += std::format(" on_card {} {:#x} mesh {} {} spent {} {} clamp {} {} spare {} {:#x}", c.scratch_on_card[0].load(),
                   c.scratch_on_card[1].load(), c.mesh_groups[0].load(), c.mesh_groups[1].load(),
                   c.budget_spent[0].load(), c.budget_spent[1].load(), c.clamp_notes[0].load(),
                   c.clamp_notes[1].load(), kept, bytes);
  return s;
}

void one(Mix& m, const ls::HostList& l, usize j, bool big) {
  const u32 k = m.below(16);
  if (k <= 4) {
    u64 len = 0;
    if (big && m.below(2) == 0) {
      len = u64{4} << 20;
    } else {
      len = size(m);
    }
    if (const auto s = l.scratch(len)) {
      say(std::format("l{} scratch {:#x} -> {:#x} {:#x}", j, len, s->first, reinterpret_cast<usize>(s->second)));
    } else {
      say(std::format("l{} scratch {:#x} -> none", j, len));
    }
  } else if (k <= 6) {
    const u64 len = size(m);
    if (const auto v = l.scratch_view(len)) {
      say(std::format("l{} view {:#x} -> b{} +{:#x} {:#x} {:#x}", j, len, res(v->buffer)->id, v->offset, v->gpu,
                      reinterpret_cast<usize>(v->data)));
    } else {
      say(std::format("l{} view {:#x} -> none", j, len));
    }
  } else if (k == 7) {
    const u64 bytes = size(m);
    if (!g_host) {
      say(std::format("l{} upload {:#x}: no host", j, bytes));
    } else if (const auto b = l.upload(bytes)) {
      say(std::format("l{} upload {:#x} -> b{} {:#x}", j, bytes, res(b->first)->id, reinterpret_cast<usize>(b->second)));
      release(b->first);
    } else {
      say(std::format("l{} upload {:#x} -> none", j, bytes));
    }
  } else if (k == 8) {
    say(std::format("l{} kept {:#x}", j, l.scratch_kept()));
  } else if (k <= 10) {
    if (const auto a = l.budget()) {
      say(std::format("l{} budget {:#x}", j, *a));
    } else {
      say(std::format("l{} budget none", j));
    }
  } else if (k == 11) {
    say(std::format("l{} card_budget_out", j));
    l.card_budget_out();
  } else if (k == 12) {
    const u64 bytes = isize(m);
    if (const auto s = l.indirect_slot(bytes)) {
      say(std::format("l{} slot {:#x} -> b{} {:#x}", j, bytes, res(s->first)->id, s->second));
      release(s->first);
    } else {
      say(std::format("l{} slot {:#x} -> none", j, bytes));
    }
  } else if (k == 13) {
    const u64 bytes = isize(m);
    if (ID3D12Resource* b = l.indirect_scratch(bytes)) {
      say(std::format("l{} indirect {:#x} -> b{}", j, bytes, res(b)->id));
      release(b);
    } else {
      say(std::format("l{} indirect {:#x} -> none", j, bytes));
    }
  } else if (k == 14) {
    const std::optional<usize> words = l.budget_ ? std::optional<usize>(l.budget_->second) : std::nullopt;
    if (words) {
      for (usize w = 0; w < 10; ++w) {
        const u32 v = word(m);
        reinterpret_cast<u32*>(*words)[w] = v;
      }
    }
    for (const auto& step : g_steps[j]) step();
    u64 left = 0;
    if (words) {
      for (usize w = 0; w < 10; ++w) left += reinterpret_cast<const u32*>(*words)[w];
    }
    say(std::format("l{} submit steps {} left {}", j, g_steps[j].size(), left));
  } else {
    if (!big || m.below(4) == 0) {
      say(std::format("l{} clear", j));
      l.release();
    } else {
      say(std::format("l{} no clear", j));
    }
  }
}

}  // namespace

int gpu_host_scratch_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-scratch") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  install();
  Mix m{0x4057'9a33};
  std::string all;
  for (u64 i = 0; i < n; ++i) {
    say(std::format("case {}", i));
    g_host = m.below(16) != 0;
    g_list2 = m.below(4) != 0;
    for (usize k = 0; k < 5; ++k) {
      const u32 sel = m.below(4);
      if (sel == 0) {
        g_fails[k] = 0xff;
      } else if (sel == 1) {
        g_fails[k] = m.below(256);
      } else {
        g_fails[k] = 0;
      }
    }
    g_calls = {};
    const u32 lists_n = 1 + m.below(3);
    std::vector<std::unique_ptr<ls::HostList>> lists;
    for (usize j = 0; j < lists_n; ++j) {
      lists.push_back(std::make_unique<ls::HostList>());
      lists.back()->list = reinterpret_cast<ID3D12GraphicsCommandList*>(kListBase + j);
    }
    const bool big = m.below(8) == 0;
    u32 ops = 0;
    if (big) {
      ops = 1 + m.below(200);
    } else {
      ops = 1 + m.below(32);
    }
    for (u32 o = 0; o < ops; ++o) {
      const usize j = m.below(lists_n);
      one(m, *lists[j], j, big);
    }
    for (usize j = 0; j < lists.size(); ++j) {
      const ls::HostList& l = *lists[j];
      say(std::format("l{} end chunks {} current {} used {:#x} uploads {} {:#x} zeroed {} indirect {:#x}", j,
                      l.scratch_.chunks.size(), l.scratch_.current, l.scratch_.used, l.deferred.uploads.size(),
                      l.deferred.upload_bytes, l.deferred.budget_zeroed, l.deferred.indirect_used));
    }
    say(counts());
    for (usize j = 0; j < lists.size(); ++j) {
      say(std::format("drop l{}", j));
      lists[j].reset();
      // The Rust's kept (the Deferred's) goes with the list, last.
      for (ID3D12Resource* r : g_kept[j]) release(r);
      g_kept[j].clear();
      g_steps[j].clear();
    }
    say(counts());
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
