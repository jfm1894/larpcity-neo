// refdiff gpu-pieces <n>: pieces.rs (gpu/pieces.h, pieces-1) against the Rust's lines (refdiff-rs
// src/gpu_pieces.rs: pieces.rs lines 113 to the end of `sent` verbatim).
// Both sides run the same stand-ins, each saying what it is asked and drawing its answer from the case's stream
// at the ask: host::host " h" (none one in twelve), Sparse::new " sn" (none one in three) and its span " sp" (none
// one in ten), sparse::whole " sw", note_buffer " nb", uav_buffer " ub" (none one in ten), upload_buffer " up" (none
// one in twenty), name " nm", Shadow::pieces " sh", descriptor::stage changed " sc" / left " sl", reap_now " rn",
// read_title " rt", submissions " su" (the driver's pair), pager::in_arena " ia" (an arena of 1 GiB), and the
// module's lines " D[…]" / " W[…]". Pieces' addresses are said from the range's base, system addresses from the
// arena's.
// A case: the range opened with 1-5 slots (or not, or not reserved), then 5-44 calls: makes of ten objects over
// memory in the arena (one in twelve outside) of 0 to 16 MiB (and over 128 MiB: buffers of their own, rarely;
// often in one case in 3,000, where a making waits up to a second for room), unmade, ended, filled, released,
// take, answer, system/readable/readable_unwritten/holds, gpu_written, refused, alias_source, and submissions
// started and finished. Never two draws in one expression.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/pieces.h"

namespace {

using namespace larp;
using namespace larp::gpu::pieces;

struct Mix {
  u64 s = 0;
  u64 next() {
    s += 0x9e37'79b9'7f4a'7c15ull;
    u64 z = s;
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

Mix g_mix;
std::string g_said;
u32 g_ids = 0;
std::pair<u64, u64> g_sub{0, 0};
std::vector<u8> g_buf;

constexpr u64 kBase = 0x40'0000'0000ull;
constexpr usize kArena = 0x10'0000'0000ull;
constexpr usize kArenaLen = usize{1} << 30;

u32 r(u32 n) { return g_mix.below(n); }
u32 next_id() { return ++g_ids; }
template <class... A>
void say(std::format_string<A...> f, A&&... a) {
  g_said += std::format(f, std::forward<A>(a)...);
}

HostRef ref(u32 id) { return std::make_shared<u32>(id); }
u32 id_of(const HostRef& h) { return *static_cast<const u32*>(h.get()); }
struct SparseStandIn {
  u32 resource;
};

std::pair<u64, u64> sub() {
  say(" su");
  return g_sub;
}
bool host_present() {
  say(" h");
  if (r(12) == 0) {
    say("=-");
    return false;
  }
  return true;
}
HostRef sparse_new(u64 size) {
  say(" sn{:x}.{:x}", size, kChunk);
  if (r(3) == 0) {
    say("=-");
    return nullptr;
  }
  const u32 id = next_id();
  say("=R{}", id);
  return std::make_shared<SparseStandIn>(SparseStandIn{id});
}
void sparse_whole() { say(" sw"); }
HostRef sparse_span(const HostRef& sparse, u64 offset, u64 len) {
  say(" sp{}.{:x}.{:x}", static_cast<const SparseStandIn*>(sparse.get())->resource, offset, len);
  if (r(10) == 0) {
    say("=-");
    return nullptr;
  }
  const u32 id = next_id();
  say("=P{}", id);
  return ref(id);
}
HostRef sparse_resource(const HostRef& sparse) { return ref(static_cast<const SparseStandIn*>(sparse.get())->resource); }
void note_buffer(const char* what, const HostRef& resource, u64 size) { say(" nb[{}]{}.{:x}", what, id_of(resource), size); }
HostRef uav_buffer(u64 size) {
  say(" ub{:x}", size);
  if (r(10) == 0) {
    say("=-");
    return nullptr;
  }
  const u32 id = next_id();
  say("=R{}", id);
  return ref(id);
}
std::optional<std::pair<HostRef, u8*>> upload_buffer(u64 size) {
  say(" up{:x}", size);
  if (r(20) == 0) {
    say("=-");
    return std::nullopt;
  }
  const u32 id = next_id();
  say("=R{}", id);
  return std::pair{ref(id), g_buf.data()};
}
void name(const HostRef& resource, const std::string& text) { say(" nm{}[{}]", id_of(resource), text); }
ShadowRef make_shadow(const HostRef& resource, u64 start, u64 size) {
  const u32 id = next_id();
  say(" sh{}.{:x}.{:x}=H{}", id_of(resource), start - kBase, size, id);
  const auto holder = std::make_shared<u32>(id);
  return ShadowRef(holder, reinterpret_cast<larp::gpu::shadow::Shadow*>(holder.get()));
}
void stage_changed(u64 start, u64 end) { say(" sc{:x}.{:x}", start - kBase, end - kBase); }
void stage_left(u64 start, u64 end) { say(" sl{:x}.{:x}", start - kBase, end - kBase); }
void reap_now(std::vector<SettledDrop>&& dropped) {
  std::string text;
  for (const SettledDrop& d : dropped) {
    text += d.is_buffer ? std::format("B{},", id_of(d.buffer.resource)) : std::format("P{},", id_of(d.span));
  }
  say(" rn0[{}]", text);
}
bool in_arena(usize at, usize len) {
  const bool yes = at >= kArena && at + len <= kArena + kArenaLen;
  say(" ia{}", yes ? 1 : 0);
  return yes;
}
bool read_title(const u8* src, std::span<u8> dst) {
  say(" rt{:x}.{:x}", reinterpret_cast<usize>(src) - kArena, dst.size());
  return r(6) != 0;
}
void log_line(bool warn, const std::string& text) { say(" {}[{}]", warn ? 'W' : 'D', text); }

std::string ad(u64 a) { return std::format("{:x}", a - kBase); }

u64 pick_address(const std::vector<u64>& made, u64 slots) {
  if (made.empty() || r(4) == 0) {
    const u32 s = r((static_cast<u32>(slots) + 1) * 64);
    const u32 o = r(1u << 20);
    return kBase + u64{s} * (kLarge / 64) + u64{o} * 4;
  }
  const u32 i = r(static_cast<u32>(made.size()));
  const u64 a = made[i];
  if (r(2) == 0) return a;
  const u32 o = r(4096);
  return a + o;
}

usize pick_system() {
  if (r(12) == 0) {
    const u32 o = r(0x1000);
    return 0x2000'0000 + usize{o} * 16;
  }
  const u32 p = r(48);
  const u32 o = r(0x4000);
  return kArena + usize{p} * 0x2000 + o;
}

usize pick_len(bool heavy) {
  if (heavy && r(3) == 0) {
    const u32 e = r(64u << 20);
    return static_cast<usize>(kOwn) + 1 + e;
  }
  const u32 k = r(40);
  if (k == 0) {
    if (r(40) == 0) {
      const u32 e = r(64u << 20);
      return static_cast<usize>(kOwn) + 1 + e;
    }
    return 0;
  }
  if (k == 1) {
    const u32 e = r(8u << 20);
    return static_cast<usize>(kOwnUpload) + 1 + e;
  }
  if (k == 2 || k == 3) return 1 + usize{r(16)};
  if (k <= 12) return r(0x10000);
  if (k == 13) return r(0x40'0000);
  return r(0x3000);
}

void one_case() {
  detail::reset_for_tests();
  g_sub = {0, 0};
  g_ids = 0;
  const u32 k = r(10);
  u64 slots = 0;
  if (k == 0) {
    say(" no");
  } else if (k == 1) {
    const u32 l = r(1u << 20);
    not_reserved(l);
  } else {
    slots = 1 + u64{r(5)};
    u64 extra = 0;
    if (r(3) == 0) extra = u64{r(1u << 20)} * 16;
    say(" op{}.{:x}", slots, extra);
    open(static_cast<usize>(kBase), static_cast<usize>(slots * kLarge + extra));
  }
  const bool heavy = r(3000) == 0;
  std::vector<u64> made;
  const u32 ops = 5 + r(40);
  for (u32 op = 0; op < ops; ++op) {
    const u32 w = r(20);
    if (w <= 6) {
      const u32 o = r(10);
      const usize system = pick_system();
      const usize len = pick_len(heavy);
      const u32 vt = r(3);
      const u16 bind = static_cast<u16>(r(16));
      say(" |M{}.{:x}.{:x}.{}.{}", o, system - kArena, len, vt, bind);
      const auto got = make(0x5000 + usize{o} * 8, 0x7000 + usize{vt}, system, len, bind);
      if (got) {
        made.push_back(*got);
        say(" ={}", ad(*got));
      } else {
        say(" =-");
      }
    } else if (w == 7) {
      const u64 a = pick_address(made, slots);
      say(" |U{}", ad(a));
      unmade(a);
    } else if (w == 8) {
      const u32 o = r(12);
      const usize system = pick_system();
      say(" |E{}.{:x}", o, system - kArena);
      ended(0x5000 + usize{o} * 8, system);
    } else if (w == 9 || w == 10) {
      const usize system = pick_system();
      const usize len = pick_len(heavy);
      say(" |F{:x}.{:x}", system - kArena, len);
      filled(system, len);
    } else if (w == 11) {
      const usize system = pick_system();
      const usize len = pick_len(heavy);
      say(" |L{:x}.{:x}", system - kArena, len);
      released(system, len);
    } else if (w == 12 || w == 13) {
      say(" |T");
      const auto copies = take();
      for (const CopyUp& c : copies) {
        say(" c{}:{}.{}.{:x}.{:x}.{:x}", c.copy_class, id_of(c.to), id_of(c.from), c.offset, c.at, c.len);
      }
      sent(copies);
    } else if (w == 14) {
      const u64 a = pick_address(made, slots);
      say(" |A{}", ad(a));
      const ShadowRef s = answer(a);
      if (s) {
        say(" =H{}", *reinterpret_cast<const u32*>(s.get()));
      } else {
        say(" =-");
      }
    } else if (w == 15) {
      const u64 a = pick_address(made, slots);
      const u64 len = r(300);
      const u32 rk = r(6);
      const Reader reader = rk <= 4 ? static_cast<Reader>(rk) : Reader::Map;
      say(" |R{}.{}", ad(a), len);
      say(" h{}", holds(a, len) ? 1 : 0);
      if (const auto s = system(a)) {
        say(" s{:x}", static_cast<usize>(*s) - kArena);
      } else {
        say(" s-");
      }
      const u64 x = readable(a, len, reader);
      say(" r{:x}", x);
      if (const auto u = readable_unwritten(a, len, reader)) {
        say(" u{:x}", *u);
      } else {
        say(" u-");
      }
    } else if (w == 16) {
      const u64 a = pick_address(made, slots);
      const u64 len = r(4096);
      say(" |W{}.{}", ad(a), len);
      gpu_written(a, len);
    } else if (w == 17) {
      const u64 a = pick_address(made, slots);
      const u32 wk = r(3);
      const u64 len = r(64);
      say(" |X{}.{}.{}", wk, ad(a), len);
      refused(static_cast<Refused>(wk), a, len);
      header(a, a);
      copies_waited();
      rects_gone();
    } else if (w == 18) {
      const u32 o = r(12);
      const u64 size = r(0x2000);
      say(" |S{}.{:x}", o, size);
      if (const auto a = alias_source(0x5000 + usize{o} * 8, size)) {
        say(" ={}", ad(*a));
      } else {
        say(" =-");
      }
    } else {
      const u64 add = r(3);
      g_sub.first += add;
      const u64 gap = g_sub.first - g_sub.second;
      const u64 f = r(static_cast<u32>(gap) + 1);
      g_sub.second += f;
      say(" |Q{}.{}", g_sub.first, g_sub.second);
    }
  }
}

}  // namespace

int gpu_pieces_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-pieces") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  g_mix = Mix{0x9e1c'5a77};
  g_buf.assign(usize{1} << 20, 0);
  PiecesCalls c;
  c.submissions = sub;
  c.host_present = host_present;
  c.sparse_new = sparse_new;
  c.sparse_whole = sparse_whole;
  c.sparse_span = sparse_span;
  c.sparse_resource = sparse_resource;
  c.note_buffer = note_buffer;
  c.uav_buffer = uav_buffer;
  c.upload_buffer = upload_buffer;
  c.name = name;
  c.make_shadow = make_shadow;
  c.stage_changed = stage_changed;
  c.stage_left = stage_left;
  c.reap_now = reap_now;
  c.in_arena = in_arena;
  c.read_title = read_title;
  c.log = log_line;
  const PiecesCalls before = pieces_calls();
  set_pieces_calls(c);
  for (u64 i = 0; i < n; ++i) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(i), g_said.c_str());
  }
  detail::reset_for_tests();
  set_pieces_calls(before);
  return 0;
}
