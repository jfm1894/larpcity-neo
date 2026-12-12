// refdiff gpu-host-late (gpu-host-14a): host.rs's late_line, declared_writes (push_declared_range), hand_back,
// relay_hand_back and read_backs (host_late.cpp) against the Rust's lines verbatim on stand-ins (seed 0x4057_014a).
// Per case one of: late_line (late in seven of eight) with every counter it reads drawn (zero, small, large, any
// u64) and the frames of the line, the counters said after; declared_writes over 1-3 real HostLists' GpuWrite steps
// (among copies and runs) and card copies' declared ranges, 0-4 runs naming them (a list maybe twice), over four
// copies; hand_back and relay_hand_back over 0-4 copies' declared ranges (one copy in five carded, empty and
// overlapping ranges), the stand-in copies saying what they are asked and find_all giving pieces as a function of
// what it gets, COPY_BACK[1] said after; read_backs of 0-3 copyback and readback backs and 0-3 read-back buffers
// (rows of 0-299 bytes, 0-4 rows, pitch up to 39 more) mapping to bytes, failing or giving null, the destinations'
// FNV-1a 64 said. Never two draws in one expression.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_late.h"

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "larp/gpu/host_defer.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_settle.h"
#include "larp/gpu/host_cardwork.h"

using namespace larp;
namespace gp = larp::gpu;
namespace ho = larp::gpu::host;
namespace sh = larp::gpu::shadow;
namespace ls = larp::gpu::list;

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
bool g_late = true;
std::array<u64, 5> g_waited{};
std::array<u64, 3> g_merged{};
struct Copy {
  usize id = 0;
  bool carded = false;
};
std::unordered_map<const sh::Shadow*, Copy> g_copies;
struct MapEntry {
  usize buffer = 0;
  u32 mode = 0;
  std::vector<u8> bytes;
};
std::vector<MapEntry> g_maps;

void say(const std::string& line) {
  g_said += line;
  g_said += '\n';
}
const Copy& of(const sh::Shadow& s) { return g_copies.at(&s); }
usize buf_id(ID3D12Resource* b) { return reinterpret_cast<usize>(b); }

std::string hex(usize v) { return std::format("{:#x}", v); }

ho::LateCalls stand_calls() {
  ho::LateCalls k;
  k.debug = [](std::string_view text) { say(std::format("D {}", text)); };
  k.release_waited = [] { return g_waited; };
  k.merged_stats = [] { return g_merged; };
  k.carded = [](const sh::Shadow& s) { return of(s).carded; };
  k.relay_compared = [](sh::Shadow& s, usize address, usize len) {
    say(std::format("compared c{} {} {}", of(s).id, hex(address), hex(len)));
  };
  k.relay_merge = [](sh::Shadow& s, usize at, usize n, std::vector<u8>& now, std::vector<u8>& title) -> usize {
    const usize id = of(s).id;
    say(std::format("relay_merge c{} {} {} now {} title {}", id, hex(at), hex(n), now.size(), title.size()));
    now.resize((at / 16 + n) % 23, 1);
    title.resize((at / 16 + n + id) % 19, 2);
    return (at / 16 + n * 3 + id) % 101;
  };
  k.copy_back_with = [](sh::Shadow& s, usize address, usize len, std::vector<sh::Range> found) -> usize {
    const usize id = of(s).id;
    std::string t = std::format("copy_back_with c{} {} {}:", id, hex(address), hex(len));
    for (const auto& [at, n] : found) t += std::format(" {}+{}", hex(at), hex(n));
    say(t);
    return (address / 16 + len + found.size() * 7 + id) % 211;
  };
  k.copy_back_done = [](sh::Shadow& s, std::span<const sh::Range> ranges) {
    std::string t = std::format("copy_back_done c{}:", of(s).id);
    for (const auto& [a, b] : ranges) t += std::format(" {}-{}", hex(a), hex(b));
    say(t);
  };
  k.find_all = [](std::span<const sh::Scan> work) {
    std::string t = std::format("find_all {}:", work.size());
    for (const sh::Scan& w : work) t += std::format(" c{} {}-{}", of(*w.copy).id, hex(w.address), hex(w.end));
    say(t);
    std::vector<std::vector<sh::Range>> out;
    for (const sh::Scan& w : work) {
      const usize kk = (of(*w.copy).id + w.address / 16 + w.end / 16) % 4;
      std::vector<sh::Range> p;
      for (usize i = 0; i < kk; ++i) p.emplace_back(w.address + i * 0x10, (w.end - w.address) / (i + 1));
      out.push_back(std::move(p));
    }
    return out;
  };
  k.copyback_ran = [](std::vector<gp::copyback::Back> backs) {
    std::string t = std::format("copyback ran {}:", backs.size());
    for (const auto& b : backs) t += std::format(" {}", b.frame);
    say(t);
  };
  k.readbacks_land = [](std::vector<gp::copyback::readbacks::Back> backs) {
    std::string t = std::format("readbacks land {}:", backs.size());
    for (const auto& b : backs) t += std::format(" {}", b.frame);
    say(t);
  };
  k.map = [](ID3D12Resource* b) -> void* {
    for (MapEntry& e : g_maps) {
      if (e.buffer != buf_id(b)) continue;
      say(std::format("map b{} 0 {}", e.buffer, e.mode));
      if (e.mode != 0) return nullptr;
      // Rust's empty Vec gives a dangling pointer that is not null: so does this one (no byte is read).
      return e.bytes.empty() ? static_cast<void*>(&e) : e.bytes.data();
    }
    std::abort();
  };
  k.unmap = [](ID3D12Resource* b) { say(std::format("unmap b{} 0", buf_id(b))); };
  return k;
}

u64 count(Mix& m) {
  switch (m.below(6)) {
    case 0: return 0;
    case 1: return m.next();
    case 2: return m.below(100);
    case 3: return m.below(1u << 20);
    default: return m.below(1'000'000'000u);
  }
}

f64 frames(Mix& m) {
  switch (m.below(6)) {
    case 0: return 1.0;
    case 1: return 60.0;
    case 2: return 0.5;
    case 3: return 144.0;
    case 4: {
      const u32 v = m.below(1000);
      return static_cast<f64>(v + 1) / 7.0;
    }
    default: {
      const u32 v = m.below(100'000);
      return static_cast<f64>(v) / 1000.0 + 0.001;
    }
  }
}

// Rust's `{:?}` of an f64 in this range: the shortest digits that read back, in fixed notation, ".0" if whole.
std::string debug_f64(f64 v) {
  char buf[64];
  const auto r = std::to_chars(buf, buf + sizeof buf, v, std::chars_format::fixed);
  std::string s(buf, r.ptr);
  if (s.find('.') == std::string::npos) s += ".0";
  return s;
}

std::vector<sh::ShadowRef> shadows(Mix& m) {
  std::vector<sh::ShadowRef> pool;
  for (usize id = 0; id < 4; ++id) {
    const bool carded = m.below(5) == 0;
    auto s = std::make_shared<sh::Shadow>();
    g_copies[s.get()] = Copy{id, carded};
    pool.push_back(std::move(s));
  }
  return pool;
}

sh::Range range(Mix& m) {
  const usize from = 0x1000 + static_cast<usize>(m.below(64)) * 0x40;
  usize len = 0;
  switch (m.below(4)) {
    case 0: len = 0; break;
    case 1: len = m.below(0x40); break;
    default: len = m.below(0x400); break;
  }
  return {from, from + len};
}

std::vector<ho::Declared> back_of(Mix& m, const std::vector<sh::ShadowRef>& pool) {
  std::vector<ho::Declared> out;
  const u32 n = m.below(5);
  for (u32 i = 0; i < n; ++i) {
    sh::ShadowRef s = pool[m.below(4)];
    std::vector<sh::Range> ranges;
    const u32 k = m.below(6);
    for (u32 j = 0; j < k; ++j) ranges.push_back(range(m));
    out.emplace_back(std::move(s), std::move(ranges));
  }
  return out;
}

std::string said_back(std::span<const ho::Declared> back) {
  std::string s = std::format("back {}:", back.size());
  for (const auto& [copy, rs] : back) {
    const Copy& k = of(*copy);
    s += std::format(" c{}{}", k.id, k.carded ? "*" : "");
    for (const auto& [a, b] : rs) s += std::format(" {}-{}", hex(a), hex(b));
    s += ";";
  }
  return s;
}

u64 fnv(std::span<const u8> bytes) {
  u64 h = 0xcbf2'9ce4'8422'2325ull;
  for (const u8 b : bytes) {
    h ^= b;
    h *= 0x0000'0100'0000'01b3ull;
  }
  return h;
}

template <usize N>
std::string stats(const char* name, std::array<std::atomic<u64>, N>& s) {
  std::string out = std::format(" {}", name);
  for (auto& v : s) out += std::format(" {}", v.load());
  return out;
}

template <usize N>
void draw(Mix& m, std::array<std::atomic<u64>, N>& s) {
  for (auto& v : s) v.store(count(m));
}

std::string one_case(Mix& m, u64 c) {
  const u32 kind = m.below(9);
  std::string out = std::format("{}: k{}", c, kind);
  g_copies.clear();
  switch (kind) {
    case 0:
    case 1: {
      const bool on = m.below(8) != 0;
      g_late = on;
      draw(m, ho::late_stats());
      draw(m, ho::land_stats());
      draw(m, ho::late_waited());
      draw(m, ho::card_counters().relay_stats);
      draw(m, ho::card_counters().inflight_stats);
      for (u64& v : g_waited) v = count(m);
      for (u64& v : g_merged) v = count(m);
      const f64 f = frames(m);
      out += std::format(" late_line {} {}", on ? 1 : 0, debug_f64(f));
      ho::late_line(f);
      out += stats("ls", ho::late_stats());
      out += stats("land", ho::land_stats());
      out += stats("lw", ho::late_waited());
      out += stats("relay", ho::card_counters().relay_stats);
      out += stats("inflight", ho::card_counters().inflight_stats);
      break;
    }
    case 2:
    case 3: {
      const std::vector<sh::ShadowRef> pool = shadows(m);
      std::vector<std::unique_ptr<ls::HostList>> lists;
      const u32 nl = 1 + m.below(3);
      for (u32 i = 0; i < nl; ++i) {
        auto list = std::make_unique<ls::HostList>();
        const u32 ns = m.below(6);
        for (u32 j = 0; j < ns; ++j) {
          ho::Step st;
          switch (m.below(4)) {
            case 0: {
              st.kind = ho::Step::Kind::Copy;
              st.dst = m.below(100);
              st.src = m.below(100);
              st.len = m.below(100);
              break;
            }
            case 1: st.kind = ho::Step::Kind::Run; break;
            default: {
              st.kind = ho::Step::Kind::GpuWrite;
              st.copy = pool[m.below(4)];
              const auto [a, b] = range(m);
              st.src = a;
              st.len = b - a;
              break;
            }
          }
          list->deferred.copies.push_back(std::move(st));
        }
        const u32 nd = m.below(4);
        for (u32 j = 0; j < nd; ++j) {
          sh::ShadowRef s = pool[m.below(4)];
          const auto [a, b] = range(m);
          list->card_declared.emplace_back(std::move(s), a, b - a);
        }
        lists.push_back(std::move(list));
      }
      std::vector<const ls::HostList*> runs;
      const u32 nr = m.below(5);
      for (u32 i = 0; i < nr; ++i) runs.push_back(lists[m.below(static_cast<u32>(lists.size()))].get());
      out += std::format(" declared_writes {} {}", lists.size(), runs.size());
      const std::vector<ho::Declared> back = ho::declared_writes(runs);
      out += " " + said_back(back);
      break;
    }
    case 4:
    case 5:
    case 6:
    case 7: {
      const std::vector<sh::ShadowRef> pool = shadows(m);
      const std::vector<ho::Declared> b = back_of(m, pool);
      const bool relay = kind >= 6;
      out += std::format(" {} {}", relay ? "relay_hand_back" : "hand_back", said_back(b));
      ho::report_counters().copy_back[1].store(0);
      if (relay) {
        ho::relay_hand_back(b);
      } else {
        ho::hand_back(b);
      }
      out += std::format(" copied {}", ho::report_counters().copy_back[1].exchange(0));
      break;
    }
    default: {
      ls::HostList list;
      const u32 nt = m.below(4);
      for (u32 i = 0; i < nt; ++i) {
        gp::copyback::Back b;
        b.frame = m.below(1000);
        list.deferred.texture_backs.push_back(std::move(b));
      }
      const u32 nb = m.below(4);
      for (u32 i = 0; i < nb; ++i) {
        const u64 frame = m.below(1000);
        list.deferred.readback_backs.push_back(
            gp::copyback::readbacks::Back{gp::copyback::readbacks::Copy(nullptr, nullptr, nullptr, {}), frame});
      }
      std::vector<std::vector<u8>> dests;
      struct Shape {
        usize buffer;
        std::array<usize, 3> rows;
        u32 mode;
      };
      std::vector<Shape> shapes;
      g_maps.clear();
      const u32 nbuf = m.below(4);
      for (u32 b = 0; b < nbuf; ++b) {
        const usize row = m.below(300);
        const usize rows = m.below(5);
        const usize pitch = row + m.below(40);
        u32 mode = 0;
        switch (m.below(6)) {
          case 0: mode = 1; break;
          case 1: mode = 2; break;
          default: mode = 0; break;
        }
        const usize seed = m.below(256);
        const usize stride = (row + 255) / 256 * 256;
        std::vector<u8> src(rows * stride);
        for (usize i = 0; i < src.size(); ++i) src[i] = static_cast<u8>(i * 7 + seed);
        g_maps.push_back(MapEntry{b + 1, mode, std::move(src)});
        dests.emplace_back(rows * pitch + 8, u8{0xee});
        shapes.push_back(Shape{b + 1, {row, rows, pitch}, mode});
      }
      for (usize i = 0; i < shapes.size(); ++i) {
        list.deferred.backs.push_back(ho::Back{reinterpret_cast<ID3D12Resource*>(shapes[i].buffer),
                                               reinterpret_cast<usize>(dests[i].data()), shapes[i].rows});
      }
      out += " read_backs";
      for (const Shape& s : shapes) {
        out += std::format(" b{} {}x{}/{} m{}", s.buffer, s.rows[0], s.rows[1], s.rows[2], s.mode);
      }
      ho::read_backs(list);
      out += std::format(" left {} {}", list.deferred.texture_backs.size(), list.deferred.readback_backs.size());
      for (const auto& d : dests) out += std::format(" {:016x}", fnv(d));
      // Not ours to let go: the stand-in buffers are numbers.
      list.deferred.backs.clear();
      break;
    }
  }
  out += '\n';
  out += g_said;
  g_said.clear();
  g_copies.clear();
  return out;
}

int cases(u64 n) {
  const ho::LateCalls saved = ho::late_calls();
  const ho::FlightCalls saved_flights = ho::flight_calls();
  ho::set_late_calls(stand_calls());
  ho::FlightCalls f;
  f.timing_on = [] { return !g_late; };
  ho::set_flight_calls(f);
  Mix m{0x4057'014aull};
  std::string out;
  for (u64 c = 0; c < n; ++c) out += one_case(m, c);
  ho::set_late_calls(saved);
  ho::set_flight_calls(saved_flights);
  std::fwrite(out.data(), 1, out.size(), stdout);
  return 0;
}

}  // namespace

int gpu_host_late_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-host-late") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
