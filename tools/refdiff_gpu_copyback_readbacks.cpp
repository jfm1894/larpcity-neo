// refdiff mode gpu-copyback-readbacks: copyback/readbacks.rs (larp-gpu 06c7b857) against the Rust's own lines on
// stand-ins (gpu-mods-c rs/ crate). Per case: 1-8 calls of the module's (created with a shadow over the object,
// released, at/of, copies of 1-3 lists' writes with record + recorded or not_recorded, land of the oldest flight,
// locked, closing, sent_up) and the title's CPU writes, over eight starts. Title memory is a model (a base byte per
// address plus the bytes written since); read-back buffers hold a byte per (id, version, offset), moved by every
// copy into them. Every call the module makes outside itself says itself; re-entries stand for another thread (a
// close inside a landing's write, an upload inside a close's read). The counts close the line. Never two draws of
// the Mix in one expression.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/copyback.h"
#include "larp/gpu/shadow_copy.h"

using namespace larp;
namespace rbs = larp::gpu::copyback::readbacks;

namespace {

struct Mix {
  u64 s;
  u64 next() {
    s += 0x9e3779b97f4a7c15ULL;
    u64 z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

std::string g_out;
Mix g_mix{0};
u64 g_frame = 0, g_finished = 0, g_number = 1, g_next = 1;
std::optional<usize> g_reenter_close, g_reenter_up;
std::map<usize, u8> g_title;
std::map<u64, u64> g_ver;
std::deque<std::pair<std::vector<rbs::Back>, u64>> g_flights;
constexpr usize kMapped = 0x1'0000'0000ULL;

template <class... A>
void said(std::format_string<A...> f, A&&... a) {
  g_out += std::format(f, std::forward<A>(a)...);
}
u32 r(u32 n) { return g_mix.below(n); }

u8 title_byte(usize a) {
  const auto it = g_title.find(a);
  if (it != g_title.end()) return it->second;
  return static_cast<u8>((static_cast<u64>(a) * 13) ^ (static_cast<u64>(a) >> 6));
}
std::vector<u8> title_bytes(usize start, usize len) {
  std::vector<u8> v(len);
  for (usize i = 0; i < len; ++i) v[i] = title_byte(start + i);
  return v;
}
u8 buffer_byte(u64 id, u64 ver, u64 off) { return static_cast<u8>((id * 131 + ver * 17 + off * 7) ^ (off >> 5)); }

// A read-back buffer of ours: its id (never dereferenced).
ID3D12Resource* res(u64 id) { return reinterpret_cast<ID3D12Resource*>(static_cast<uintptr_t>(id)); }
u64 id_of(ID3D12Resource* p) { return static_cast<u64>(reinterpret_cast<uintptr_t>(p)); }

// A list of the driver's: its id and the writes it declared.
struct Run {
  u32 id = 0;
  std::vector<rbs::Writes> writes;
};
const gpu::list::HostList* as_list(const Run* r) { return reinterpret_cast<const gpu::list::HostList*>(r); }
const Run* as_run(const gpu::list::HostList* l) { return reinterpret_cast<const Run*>(l); }
ID3D12GraphicsCommandList* as_cmd(u32 id) {
  return reinterpret_cast<ID3D12GraphicsCommandList*>(static_cast<uintptr_t>(0x100 + id));
}
u32 cmd_id(ID3D12GraphicsCommandList* l) { return static_cast<u32>(reinterpret_cast<uintptr_t>(l) - 0x100); }

rbs::ReadbacksCalls stand_ins() {
  rbs::ReadbacksCalls c;
  c.finished = [] { return g_finished; };
  c.read_back_buffer = [](u64 len) -> ID3D12Resource* {
    if (r(12) == 0) {
      said(" rbb!{}", len);
      return nullptr;
    }
    const u64 id = g_next++;
    said(" rbb{},{}", id, len);
    return res(id);
  };
  c.name = [](ID3D12Resource* b, std::string_view text) { said(" name{}<{}>", id_of(b), text); };
  c.add_ref = [](ID3D12Resource* b) { said(" addref{}", id_of(b)); };
  c.release = [](ID3D12Resource* b) { said(" release{}", id_of(b)); };
  c.read_title = [](usize start, std::span<u8> into) {
    if (g_reenter_up) {
      const usize s = *g_reenter_up;
      g_reenter_up.reset();
      if (auto rb = rbs::at(s)) {
        said(" up");
        const std::vector<u8> b = title_bytes(rb->start, rb->len);
        rbs::sent_up(*rb, b);
      }
    }
    if (r(12) == 0) {
      said(" rt!{:x}", start);
      return false;
    }
    for (usize i = 0; i < into.size(); ++i) into[i] = title_byte(start + i);
    return true;
  };
  c.frame_current = [] { return g_frame; };
  c.uav_barrier = [](ID3D12GraphicsCommandList* l) { said(" uav{},1", cmd_id(l)); };
  c.copy_buffer = [](ID3D12GraphicsCommandList*, ID3D12Resource* dst, u64 doff, const gpu::shadow::Shadow& src,
                     u64 soff, u64 n) {
    said(" cbr{},{},{},{},{}", id_of(dst), doff, src.id, soff, n);
    g_ver[id_of(dst)] += 1;
  };
  c.map = [](ID3D12Resource* b, usize begin, usize end) -> u8* {
    const u32 v = r(20);
    if (v == 0) {
      said(" map{}!", id_of(b));
      return nullptr;
    }
    if (v == 1) {
      said(" map{}0", id_of(b));
      return nullptr;
    }
    said(" map{},{},{}", id_of(b), begin, end);
    return reinterpret_cast<u8*>(static_cast<uintptr_t>(kMapped + (static_cast<usize>(id_of(b)) << 24)));
  };
  c.unmap = [](ID3D12Resource* b) { said(" unmap{}", id_of(b)); };
  c.our_write = [](usize at, usize len, const u8* from) {
    said(" ow{:x},{}", at, len);
    if (g_reenter_close) {
      const usize s = *g_reenter_close;
      g_reenter_close.reset();
      if (auto rb = rbs::at(s)) {
        said(" zz");
        rbs::closing(*rb);
      }
    }
    // write_mapped
    const usize p = static_cast<usize>(reinterpret_cast<uintptr_t>(from)) - kMapped;
    const u64 id = static_cast<u64>(p >> 24);
    const u64 off = static_cast<u64>(p & 0xFF'FFFF);
    const auto v = g_ver.find(id);
    const u64 ver = v == g_ver.end() ? 0 : v->second;
    said(" wm{:x},{}", at, len);
    for (usize i = 0; i < len; ++i) g_title[at + i] = buffer_byte(id, ver, off + i);
  };
  c.readback_written = [](u64 start) {
    const bool v = r(2) == 0;
    said(" rw{:x}={}", start, v ? 1 : 0);
    return v;
  };
  c.readback_writes = [](const gpu::list::HostList* l) { return as_run(l)->writes; };
  c.defer_backs = [](const gpu::list::HostList* last, std::vector<rbs::Back> backs) {
    said(" defer{},{}", as_run(last)->id, backs.size());
    g_flights.emplace_back(std::move(backs), g_number);
  };
  c.warn = [](std::string_view t) { said(" warn<{}>", t); };
  c.debug = [](std::string_view t) { said(" debug<{}>", t); };
  return c;
}

constexpr std::array<usize, 8> kStarts{0x10000, 0x10040, 0x10100, 0x10180, 0x10200, 0x10400, 0x10800, 0x11000};
constexpr std::array<usize, 8> kLens{0x40, 0x80, 0x100, 0x200, 0x30, 0x400, 0, 0xC0};

using Shadows = std::array<std::shared_ptr<gpu::shadow::Shadow>, 8>;

// The state let go in the Rust's order: flights oldest first (each in order), shadows by slot, objects by start.
void reset(Shadows& shadows) {
  while (!g_flights.empty()) {
    auto f = std::move(g_flights.front());
    g_flights.pop_front();
    for (rbs::Back& b : f.first) {
      rbs::Back gone = std::move(b);
    }
  }
  for (auto& s : shadows) s.reset();
  rbs::detail::reset_readbacks();
  g_title.clear();
}

void run(u32 n) {
  const rbs::ReadbacksCalls saved = rbs::readbacks_calls();
  rbs::set_readbacks_calls(stand_ins());
  Shadows shadows;
  u64 sid = 1;
  for (u32 kase = 0; kase < n; ++kase) {
    g_mix = Mix{0x5eedc6b0ULL ^ (static_cast<u64>(kase) << 20)};
    said("c{}:", kase);
    if (kase % 64 == 0) {
      said(" reset");
      reset(shadows);
    }
    const u32 ops = r(8) + 1;
    for (u32 o = 0; o < ops; ++o) {
      const u32 op = r(14);
      switch (op) {
        case 0:
        case 1: {
          const usize k = r(8);
          const bool odd = r(4) == 0;
          const usize start = kStarts[k] + (odd ? 0x10 : 0);
          const usize len = kLens[r(8)];
          const bool coherent = r(2) == 1;
          said(" N{:x},{},{}", start, len, coherent ? 1 : 0);
          rbs::created(start, len, coherent);
          const usize slot = r(8);
          std::shared_ptr<rbs::Readback> readback = rbs::of(start, len);
          said(" S{}={},{}", slot, sid, readback ? 1 : 0);
          auto s = std::make_shared<gpu::shadow::Shadow>();
          s->id = sid;
          s->readback = readback != nullptr;
          s->readback_object = std::move(readback);
          sid += 1;
          shadows[slot] = std::move(s);
          break;
        }
        case 2: {
          const usize start = kStarts[r(8)];
          const bool was = rbs::released(start);
          said(" D{:x}={}", start, was ? 1 : 0);
          break;
        }
        case 3: {
          const usize start = kStarts[r(8)];
          const usize len = kLens[r(8)];
          {
            auto a = rbs::at(start);
            if (a) {
              said(" Q{:x}={}", start, a->len);
            } else {
              said(" Q{:x}=-", start);
            }
          }
          {
            auto b = rbs::of(start, len);
            said("/{}", b ? 1 : 0);
          }
          break;
        }
        case 4:
        case 5: {
          const u32 nl = r(3) + 1;
          std::vector<Run> lists;
          for (u32 l = 0; l < nl; ++l) {
            const u32 nw = r(4);
            Run one;
            one.id = l;
            for (u32 w = 0; w < nw; ++w) {
              const usize slot = r(8);
              const u32 nr = r(3) + 1;
              std::vector<std::pair<usize, usize>> ranges;
              for (u32 k = 0; k < nr; ++k) {
                const usize base = kStarts[r(8)];
                const usize from = base + r(0x300) - 0x40;
                const usize to = from + r(0x200);
                ranges.emplace_back(from, to);
              }
              if (const auto& s = shadows[slot]) {
                rbs::Writes wr{s, {}};
                for (const auto& [from, to] : ranges) wr.insert(from, to);
                said(" w{}:", s->id);
                for (const auto& [from, to] : wr.ranges) said("{:x}-{:x},", from, to);
                one.writes.push_back(std::move(wr));
              }
            }
            lists.push_back(std::move(one));
          }
          std::vector<const gpu::list::HostList*> runs;
          for (const Run& l : lists) runs.push_back(as_list(&l));
          const u64 number = g_number;
          std::vector<rbs::Copy> made = rbs::copies(runs, number);
          said(" C{}:", made.size());
          for (const rbs::Copy& c : made) {
            said(" {:x}/{}/{}", c.rb->start, id_of(c.buffer), c.shadow->id);
            for (const auto& [from, to] : c.ranges) said(",{}-{}", from, to);
          }
          if (r(4) != 0) {
            const u32 list = r(3);
            rbs::record(as_cmd(list), made);
            rbs::recorded(runs.back(), std::move(made), g_frame);
          } else {
            said(" nr");
            rbs::not_recorded(made);
            for (rbs::Copy& c : made) {
              rbs::Copy gone = std::move(c);
            }
          }
          for (Run& l : lists) {
            Run gone = std::move(l);
          }
          g_number = number + 1;
          g_frame += r(4) == 0 ? 1 : 0;
          break;
        }
        case 6:
        case 7: {
          if (!g_flights.empty()) {
            auto flight = std::move(g_flights.front());
            g_flights.pop_front();
            g_finished = std::max(g_finished, flight.second);
            said(" L{},{}", flight.second, flight.first.size());
            if (r(3) == 0) g_reenter_close = flight.first[0].copy.rb->start;
            rbs::land(std::move(flight.first));
            g_reenter_close.reset();
          }
          break;
        }
        case 8:
        case 9: {
          const usize start = kStarts[r(8)];
          const bool read = r(4) != 0;
          if (auto rb = rbs::at(start)) {
            said(" K{:x},{}", start, read ? 1 : 0);
            rbs::locked(*rb, read);
          } else {
            said(" K-");
          }
          break;
        }
        case 10: {
          const usize start = kStarts[r(8)];
          const bool reenter = r(4) == 0;
          if (auto rb = rbs::at(start)) {
            if (reenter) g_reenter_up = start;
            said(" Z{:x}", start);
            rbs::closing(*rb);
            g_reenter_up.reset();
          }
          break;
        }
        case 11: {
          const usize start = kStarts[r(8)];
          const usize off = r(0x100);
          const usize len = static_cast<usize>(r(16)) + 1;
          const u8 v = static_cast<u8>(r(256));
          said(" P{:x},{}", start + off, len);
          for (usize i = 0; i < len; ++i) g_title[start + off + i] = static_cast<u8>(v + static_cast<u8>(i));
          break;
        }
        case 12: {
          const usize start = kStarts[r(8)];
          if (auto rb = rbs::at(start)) {
            const std::vector<u8> b = title_bytes(rb->start, rb->len);
            said(" U{:x}", start);
            rbs::sent_up(*rb, b);
          }
          break;
        }
        default: {
          const u64 back = r(4);
          const u64 number = g_number;
          const u64 f = number > back ? number - back : 0;
          g_finished = std::max(g_finished, f);
          said(" f{}", g_finished);
          break;
        }
      }
    }
    said(" E");
    for (usize i = 0; i < rbs::kReadbackCounts; ++i) said(",{}", rbs::ever(i));
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    std::fputc('\n', stdout);
    g_out.clear();
  }
  reset(shadows);
  rbs::set_readbacks_calls(saved);
}

}  // namespace

// The mode's entry: -1 where the mode is not its.
int gpu_copyback_readbacks_run(int argc, char** argv) {
  if (argc < 3 || std::string_view(argv[1]) != "gpu-copyback-readbacks") return -1;
  run(static_cast<u32>(std::strtoul(argv[2], nullptr, 10)));
  return 0;
}
