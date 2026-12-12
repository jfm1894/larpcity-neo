// `refdiff gpu-cardzones-list <n>` (the Rust side: rd/mk_c3.py's, cardzones.rs 112-1102 verbatim on stand-ins, with
// the same driver): LARP_CARD_TIMES on or off per case; two host lists (real list::HostList, their OnList) marked by
// kind under the title's phases, by the layer's own names, closed (a measured read-back one close in eight), landed on
// either queue, discarded or reset, now and then flooded past the limit; the layer's own lists begun, closed, placed,
// sent (flights of them kept, landed up to a place, dropped), unread; an OwnerLanded begun, marked, closed, not sent,
// landed; submissions sent and their Sending taken; reports; the profiler's zones of some marks (row_zones). The
// stand-ins say every ask: the host (none one time in eight), a query heap, a read-back buffer and its mapping (each
// failing one time in ten or twelve), what is counted, each timestamp (the card's clock on by 0-49 ticks, back now and
// then) and each read-back into the mapped words, and every reference given back. Never two draws in one expression.
#include <windows.h>
#include <d3d12.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "larp/gpu/cardzones.h"
#include "larp/gpu/host_list.h"

using namespace larp;

namespace {

namespace cz = larp::gpu::cardzones;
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

Mix g_mix{0};
std::string g_out;
std::array<u64, 2> g_now{};
std::optional<std::string> g_times;
u64 g_clock = 0;
u64 g_made = 0;
int g_device = 0;
int g_row = 0;

u32 r(u32 n) { return g_mix.below(n); }
void said(const std::string& s) { g_out += s; }
u64 sat_sub(u64 a, u64 b) { return a > b ? a - b : 0; }

constexpr std::array<const char*, 4> kTimesV{nullptr, "1", "0", "yes"};
constexpr std::array<const char*, 4> kScopes{nullptr, "shadows", "lights", "post"};
constexpr std::array<const char*, 6> kMnames{"draws: vs aa11 + ps bb22", "draws: ps cc33", "dispatches", "cs dd44",
                                             "a + b", "zz"};
constexpr std::array<const char*, 3> kOwn{"list start, before a draw or dispatch",
                                          "the title's work behind its upscaler dispatch", "copies"};
constexpr std::array<const char*, 3> kLnames{"layer: present copy", "layer: relay", "layer: fetch"};
constexpr std::array<const char*, 3> kOnames{"frame generation", "frame generation: optical flow",
                                             "frame generation: blend"};
constexpr std::array<u64, 5> kHz{0, 1000, 50'000, 1'000'000, 3};

// A query heap's timestamps or a read-back buffer's words.
struct Obj {
  u64 id = 0;
  bool heap = false;
  std::vector<u64> vals;
};

std::optional<std::string> env(const char* name) {
  const std::optional<std::string> v = std::string_view(name) == "LARP_CARD_TIMES" ? g_times : std::nullopt;
  said(std::format(" e{}", name[5]));
  return v;
}
std::optional<std::string> read_file(const std::string& path) {
  said(std::format(" rf{}", path));
  return std::nullopt;
}
std::optional<std::pair<u64, u64>> queue_clock(usize queue) {
  if (r(6) == 0) {
    said(std::format(" k{}-", queue));
    return std::nullopt;
  }
  const u64 up = r(40);
  const u64 clock = sat_sub(g_now[queue] + up, 20);
  const u64 hz = kHz[r(5)];
  said(std::format(" k{}:{},{}", queue, clock, hz));
  return std::pair<u64, u64>{clock, hz};
}
void info(std::string_view text) { said(std::format(" info<{}>", text)); }
void framewaits_report(f64 frames) { said(std::format(" fw{}", static_cast<u64>(frames))); }
void tablefill_report(f64 frames) { said(std::format(" tf{}", static_cast<u64>(frames))); }
void ways_report(f64 frames) { said(std::format(" wr{}", static_cast<u64>(frames))); }

bool host_there() {
  if (r(8) == 0) {
    said(" h-");
    return false;
  }
  said(" h");
  return true;
}
void* device() { return host_there() ? &g_device : nullptr; }
bool host_present() { return host_there(); }
void* create_query_heap(void*, u32 count) {
  if (r(10) == 0) {
    said(std::format(" ch{}-", count));
    return nullptr;
  }
  const u64 id = ++g_made;
  said(std::format(" ch{}={}", count, id));
  return new Obj{id, true, std::vector<u64>(count, 0)};
}
void* create_readback(void*, u64 bytes) {
  if (r(10) == 0) {
    said(std::format(" cr{}-", bytes));
    return nullptr;
  }
  const u64 id = ++g_made;
  said(std::format(" cr{}={}", bytes, id));
  return new Obj{id, false, std::vector<u64>(static_cast<usize>(bytes / 8), 0)};
}
void* map(void* resource) {
  Obj* o = static_cast<Obj*>(resource);
  if (r(12) == 0) {
    said(std::format(" m{}-", o->id));
    return nullptr;
  }
  said(std::format(" m{}", o->id));
  return o->vals.data();
}
void committed(void* resource) { said(std::format(" cm{}", static_cast<Obj*>(resource)->id)); }
void release(void* object) {
  Obj* o = static_cast<Obj*>(object);
  said(std::format(" r{}{}", o->heap ? "h" : "r", o->id));
  delete o;
}
usize list_id(ID3D12GraphicsCommandList* list) { return reinterpret_cast<usize>(list) >> 8; }
void end_query(ID3D12GraphicsCommandList* list, void* heap, u32 index) {
  Obj* h = static_cast<Obj*>(heap);
  const u64 up = r(50);
  u64 c = g_clock + up;
  if (r(12) == 0) {
    const u64 back = r(30);
    c = sat_sub(c, back);
  }
  g_clock = c;
  said(std::format(" q{}:{}.{}={}", list_id(list), h->id, index, c));
  if (index < h->vals.size()) {
    h->vals[index] = c;
  } else {
    said("!");
  }
}
void resolve(ID3D12GraphicsCommandList* list, void* heap, u32 start, u32 count, void* back, u64 offset) {
  Obj* h = static_cast<Obj*>(heap);
  Obj* b = static_cast<Obj*>(back);
  said(std::format(" v{}:{}.{}.{}>{}@{}", list_id(list), h->id, start, count, b->id, offset));
  for (usize i = 0; i < count; ++i) {
    const usize from = start + i;
    const usize to = static_cast<usize>(offset / 8) + i;
    if (from < h->vals.size() && to < b->vals.size()) {
      b->vals[to] = h->vals[from];
    } else {
      said("!");
    }
  }
}
bool tracy_connected() {
  said(" tc");
  return false;
}
void* row(usize) {
  said(" rown");
  return nullptr;
}
void row_begin(void*, std::string_view name, i64 at) { said(std::format(" zb<{}>{}", name, at)); }
void row_end(void*, i64 at) { said(std::format(" ze{}", at)); }

ID3D12GraphicsCommandList* fake(usize id) { return reinterpret_cast<ID3D12GraphicsCommandList*>(id << 8); }

cz::Sending some_sent(cz::Sending last) {
  const u32 how = r(3);
  if (how == 0) return last;
  if (how == 1) return cz::Sending{};
  const usize q = r(2);
  return cz::sending_now(q);
}

void show(const cz::OnList& z) {
  const u64 k = z.key.load(std::memory_order_relaxed);
  const std::scoped_lock lock(z.mu);
  const cz::Marks& m = z.m;
  said(std::format(" Z{}.{}.{}.{}.{}.{}", k != 0 ? 1 : 0, m.marks.size(), m.on ? 1 : 0, m.closed, m.probed ? 1 : 0,
                   m.stamps.has_value() ? 1 : 0));
  usize shown = 0;
  for (auto it = m.marks.rbegin(); it != m.marks.rend() && shown < 2; ++it, ++shown) {
    said(std::format("<{}|{}>", it->scope != nullptr ? it->scope : "-", it->name));
  }
}

void show_layers(const std::vector<cz::Layer>& layers) {
  said(" [");
  for (const cz::Layer& l : layers) {
    const i64 at = l.at.has_value() ? static_cast<i64>(*l.at) : -1;
    said(std::format("{}.{}.{}.{} ", l.list >> 8, at, l.ahead ? 1 : 0, l.queue));
  }
  said("]");
}

// The layers go one by one, in order (as a Vec drops them).
void drop_layers(std::vector<cz::Layer>& layers) {
  for (cz::Layer& l : layers) l.zones.reset();
  layers.clear();
}

std::string named(const void* context) {
  said(" nm");
  return std::string(static_cast<const char*>(context));
}
std::string flood(const void*) { return std::string("flood"); }

}  // namespace

int gpu_cardzones_list_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-cardzones-list") return -1;
  const u32 n = argc > 2 ? static_cast<u32>(std::strtoul(argv[2], nullptr, 10)) : 30000;
  cz::CardzonesCalls c;
  c.env = env;
  c.read_file = read_file;
  c.queue_clock = queue_clock;
  c.info = info;
  c.framewaits_report = framewaits_report;
  c.tablefill_report = tablefill_report;
  c.ways_report = ways_report;
  c.device = device;
  c.host_present = host_present;
  c.create_query_heap = create_query_heap;
  c.create_readback = create_readback;
  c.map = map;
  c.committed = committed;
  c.release = release;
  c.end_query = end_query;
  c.resolve = resolve;
  c.tracy_connected = tracy_connected;
  c.row = row;
  c.row_begin = row_begin;
  c.row_end = row_end;
  cz::set_cardzones_calls(c);
  cz::Sending last{};
  std::vector<std::vector<cz::Layer>> flights;
  for (u32 kase = 0; kase < n; ++kase) {
    g_mix = Mix{0x5eed'c3a1ull ^ (static_cast<u64>(kase) << 20)};
    said(std::format("c{}:", kase));
    const usize t = r(4);
    g_times = kTimesV[t] != nullptr ? std::optional<std::string>(kTimesV[t]) : std::nullopt;
    cz::detail::forget_env();
    said(std::format(" E{}", t));
    std::array<std::unique_ptr<ls::HostList>, 2> lists;
    for (usize k = 0; k < 2; ++k) {
      lists[k] = std::make_unique<ls::HostList>();
      lists[k]->list = fake(k + 1);
    }
    auto owner = std::make_unique<cz::OwnerLanded>();
    const u32 ops = 1 + r(30);
    for (u32 o = 0; o < ops; ++o) {
      const u32 op = r(24);
      if (op <= 4) {
        const usize i = r(2);
        const u64 what = 1 + r(6);
        const usize nm = r(6);
        said(std::format(" M{}.{}.{}", i, what, nm));
        cz::mark(*lists[i], what, &named, kMnames[nm]);
      } else if (op <= 6) {
        const usize i = r(2);
        const usize w = r(3);
        said(std::format(" O{}.{}", i, w));
        cz::own(*lists[i], kOwn[w]);
      } else if (op == 7) {
        const usize s = r(4);
        said(std::format(" T{}", s));
        const char* was = cz::title_records(kScopes[s]);
        said(std::format(">{}", was != nullptr ? was : "-"));
      } else if (op <= 9) {
        const usize i = r(2);
        said(std::format(" C{}", i));
        cz::close(*lists[i]);
      } else if (op == 10) {
        const usize i = r(2);
        const usize q = r(2);
        said(std::format(" L{}.{}", i, q));
        const cz::Sending s = some_sent(last);
        cz::landed(q, *lists[i], s);
      } else if (op == 11) {
        const usize i = r(2);
        const u32 how = r(2);
        said(std::format(" D{}.{}", i, how));
        if (how == 0) {
          cz::discard(*lists[i]);
        } else {
          lists[i]->zones.reset();
        }
      } else if (op == 12) {
        const usize l = r(3);
        const bool ahead = r(2) == 1;
        const usize nm = r(3);
        said(std::format(" Y{}.{}.{}", l, ahead ? 1 : 0, nm));
        cz::layer(fake(10 + l), ahead, kLnames[nm]);
      } else if (op == 13) {
        const usize l = r(3);
        said(std::format(" YC{}", l));
        cz::layer_close(fake(10 + l));
      } else if (op == 14) {
        const usize run = r(4);
        const usize q = r(2);
        said(std::format(" YB{}.{}", run, q));
        cz::layers_before(run, q);
      } else if (op == 15) {
        const usize runs = r(4);
        const usize q = r(2);
        said(std::format(" YS{}.{}", runs, q));
        std::vector<cz::Layer> sent = cz::layers_sent(runs, q);
        show_layers(sent);
        if (flights.size() == 3) {
          std::vector<cz::Layer> gone = std::move(flights.front());
          flights.erase(flights.begin());
          said(" YG");
          drop_layers(gone);
        }
        flights.push_back(std::move(sent));
      } else if (op == 16) {
        if (flights.empty()) {
          said(" YL-");
        } else {
          const usize f = r(static_cast<u32>(flights.size()));
          const usize rr = r(5);
          const usize run = rr == 4 ? std::numeric_limits<usize>::max() : rr;
          said(std::format(" YL{}.{}", f, rr));
          const cz::Sending s = some_sent(last);
          cz::layers_landed(flights[f], run, s);
          show_layers(flights[f]);
        }
      } else if (op == 17) {
        said(" YU");
        cz::layers_unread();
      } else if (op <= 19) {
        const u32 what = r(5);
        const usize nm = r(3);
        said(std::format(" W{}.{}", what, nm));
        ID3D12GraphicsCommandList* ol = fake(20);
        switch (what) {
          case 0: owner->begin(ol, kOnames[nm]); break;
          case 1: owner->mark(ol, kOnames[nm]); break;
          case 2: owner->close(ol); break;
          case 3: owner->not_sent(); break;
          default: owner->landed(); break;
        }
        show(owner->zones());
      } else if (op == 20) {
        const usize q = r(2);
        const bool take = r(2) == 0;
        if (take) {
          last = cz::sent_at();
          said(std::format(" A{}.{}.{}", last.submission, last.clock, last.behind));
        } else {
          said(std::format(" S{}", q));
          cz::sending(q);
        }
      } else if (op == 21) {
        if (r(3) == 0) {
          said(" R");
          cz::report();
        } else {
          const usize i = r(2);
          said(std::format(" I{}", i));
          show(lists[i]->zones);
        }
      } else if (op == 22) {
        // A flood of marks now and then: past the limit, counted (FULL).
        if (r(60) == 0) {
          const usize i = r(2);
          said(std::format(" FL{}", i));
          for (u64 k = 0; k < 4100; ++k) cz::mark(*lists[i], 2 + 2 * (k % 2), &flood, nullptr);
          show(lists[i]->zones);
        }
      } else {
        // The profiler's zones of some marks.
        const usize m = 1 + r(6);
        std::vector<cz::Mark> marks;
        std::vector<u64> ts;
        for (usize k = 0; k < m; ++k) {
          const usize s = r(4);
          const usize nm = r(6);
          marks.push_back(cz::Mark{kScopes[s], std::string(kMnames[nm])});
          ts.push_back(r(1000));
        }
        ts.push_back(r(1000));
        said(std::format(" RZ{}", m));
        cz::detail::row_zones(&g_row, marks, ts);
      }
    }
    said(" end");
    owner.reset();
    lists[0].reset();
    lists[1].reset();
    std::fputs(g_out.c_str(), stdout);
    std::fputs("\n", stdout);
    g_out.clear();
  }
  return 0;
}
