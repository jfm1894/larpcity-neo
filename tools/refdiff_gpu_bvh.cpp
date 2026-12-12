// refdiff gpu-bvh <n>: bvh.rs (gpu/bvh.h, gpu-mods-a-7) against the Rust's lines (gpu-mods-a's harness,
// src/gpu_bvh.rs: bvh.rs's release items verbatim). Both sides run the same stand-ins, each saying what it is asked
// and drawing its answer from the case's stream at the ask: host::read_into " r<at>.<len>" (unreadable one time in
// eight; up to 8 bytes: 0, a small value, any, or an address-like value; longer: bytes of a stream seeded by one
// draw), pieces::readable " p<at>" (the address, 0, or another), the arena's size " s" and owns " o" entries, the
// DLL's prebuild " c", rt.rs's prebuild " P" (none one time in three, else three draws), built " b", rehydrated
// " h", copied " y", block " k" (the title's function " t" one time in two) and freed " f", the info line " I".
// A case: 1-4 operations of packed_indices_len " |L", packed_indices " |X", structure_view " |V", arena_at " |A",
// handed_out " |O", in_arena " |N", prebuild " |B" (only once hooked: before, the Rust's console call has no
// function), build " |U", rehydrate " |R", copy " |C", structure_block " |K", structure_freed " |F" and, one time
// in forty of those, now_hooked " |H"; at the case's end whether hooked " h". State lives over the whole run, as
// the Rust's statics. Never two draws in one expression.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/bvh.h"

using namespace larp;
namespace bv = larp::gpu::bvh;
namespace ds = larp::gpu::descriptor;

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

Mix g_mix{0};
u32 r(u32 n) { return g_mix.below(n); }
u64 next() { return g_mix.next(); }

std::string g_said;
template <class... T>
void say(std::format_string<T...> f, T&&... args) {
  g_said += std::format(f, std::forward<T>(args)...);
}

bool read_into(u64 at, std::span<u8> dst) {
  say(" r{:x}.{}", at, dst.size());
  if (r(8) == 0) return false;
  if (dst.size() <= 8) {
    const u32 k = r(4);
    u64 v = 0;
    if (k == 1) {
      v = r(300);
    } else if (k == 2) {
      v = next();
    } else if (k == 3) {
      const u32 slot = r(64);
      v = 0x1000 + u64{slot} * 8;
    }
    std::memcpy(dst.data(), &v, dst.size());
    return true;
  }
  const u64 seed = next();
  Mix m{seed};
  for (usize k = 0; k < dst.size(); k += 8) {
    const u64 v = m.next();
    std::memcpy(dst.data() + k, &v, std::min<usize>(8, dst.size() - k));
  }
  return true;
}

bv::BvhCalls stand_ins() {
  bv::BvhCalls c;
  c.read_into = read_into;
  c.pieces_readable = [](u64 at, u64) -> u64 {
    say(" p{:x}", at);
    const u32 k = r(3);
    if (k == 0) return at;
    if (k == 1) return 0;
    const u32 n = r(4096);
    return 0x2000 + u64{n} * 4;
  };
  c.arena_size = [](u64 entry, u64 arena, u64 at) -> u64 {
    say(" s{:x}.{:x}.{:x}", entry, arena, at);
    const u32 n = r(4);
    return u64{n} * 256;
  };
  c.arena_owns = [](u64 entry, u64 arena, u64 at) -> u8 {
    say(" o{:x}.{:x}.{:x}", entry, arena, at);
    return static_cast<u8>(r(3));
  };
  c.console_prebuild = [](usize, usize self, const u8* inputs, const u8* stream, u8* info) {
    say(" c{:x}.{:x}.{:x}.{}", self, reinterpret_cast<usize>(inputs), reinterpret_cast<usize>(stream),
        info != nullptr ? 1 : 0);
  };
  c.rt_prebuild = [](u64 inputs, u64 stream) -> std::optional<std::array<u64, 3>> {
    say(" P{:x}.{:x}", inputs, stream);
    if (r(3) == 0) return std::nullopt;
    std::array<u64, 3> s{};
    s[0] = next();
    s[1] = next();
    s[2] = next();
    return s;
  };
  c.rt_built = [](usize list, u32 count, const u8* descs) {
    say(" b{:x}.{}.{:x}", list, count, reinterpret_cast<usize>(descs));
  };
  c.rt_rehydrated = [](usize list, u32 count, const u8* descs, const u64* cpu) {
    say(" h{:x}.{}.{:x}.{:x}", list, count, reinterpret_cast<usize>(descs), reinterpret_cast<usize>(cpu));
  };
  c.rt_copied = [](usize list, u64 dest, u64 source, u32 mode) {
    say(" y{:x}.{:x}.{:x}.{}", list, dest, source, mode);
  };
  c.rt_block = [](u64 size, void* ctx, u64 (*title)(void*, u64)) -> u64 {
    say(" k{:x}", size);
    if (r(2) == 0) return title(ctx, size);
    const u32 n = r(1000);
    return 0x8000'0000ull + u64{n} * 256;
  };
  c.rt_freed = [](u64 at) {
    say(" f{:x}", at);
    return r(2) == 0;
  };
  c.said_hooked = [] { say(" I"); };
  return c;
}

u64 title_block(void*, u64 size) {
  say(" t{:x}", size);
  return size ^ 0x55;
}

std::string opt(std::optional<u64> v) { return v ? std::format("{:x}", *v) : std::string("-"); }

// The case mix, on stderr: len with records/without, packed read/unreadable header, view some/none, handed out
// non-zero, in arena true, prebuild host/console, block title/host, now_hooked.
std::array<u64, 12> g_count{};

void one_case() {
  const u32 ops = 1 + r(4);
  for (u32 o = 0; o < ops; ++o) {
    const u32 op = r(16);
    if (op <= 1) {
      const u32 small = r(2);
      u32 d0 = 0;
      if (small == 0) {
        d0 = r(64);
      } else {
        d0 = static_cast<u32>(next());
      }
      const u32 d1 = r(100000);
      const u32 none = r(3);
      u32 n = 0;
      if (none != 0) n = r(40);
      const u32 tailed = r(2);
      u32 tail = 0;
      if (tailed != 0) tail = r(16);
      std::vector<u8> records(usize{n} * 16 + tail);
      for (u32 k = 0; k < n; ++k) {
        const u32 x = static_cast<u32>(next());
        const u32 y = static_cast<u32>(next());
        std::memcpy(records.data() + usize{k} * 16, &x, 4);
        std::memcpy(records.data() + usize{k} * 16 + 4, &y, 4);
      }
      const u64 len = bv::packed_indices_len(d0, d1, records);
      ++g_count[records.empty() ? 1 : 0];
      say(" |L{:x}.{:x}.{}.{}={:x}", d0, d1, n, tail, len);
    } else if (op <= 3) {
      const u32 zero = r(4);
      u64 ib = 0;
      if (zero != 0) {
        const u32 k = r(4096);
        ib = 0x10000 + u64{k} * 4;
      }
      say(" |X{:x}", ib);
      const u64 len = bv::packed_indices(ib);
      ++g_count[len != 0 ? 2 : 3];
      say("={:x}", len);
    } else if (op <= 5) {
      const u32 kind = r(4);
      std::array<u32, 10> d{};
      if (kind >= 2 || kind == 0) {
        const u32 other = r(3);
        if (other == 0) {
          d[1] = r(16);
        } else {
          d[1] = 11;
        }
        const u32 z4 = r(4);
        if (z4 != 0) d[4] = static_cast<u32>(next());
        const u32 z5 = r(2);
        if (z5 != 0) d[5] = static_cast<u32>(next());
      }
      ds::View v;
      if (kind == 0) {
        v = ds::Unordered{0x40, 0, d};
      } else if (kind == 1) {
        v = ds::Shader{0x40, std::nullopt};
      } else {
        v = ds::Shader{0x40, d};
      }
      const std::optional<u64> at = bv::structure_view(v);
      ++g_count[at ? 4 : 5];
      say(" |V{}.{}.{:x}.{:x}={}", kind, d[1], d[4], d[5], opt(at));
    } else if (op == 6) {
      const u32 zero = r(4);
      usize global = 0;
      if (zero != 0) {
        const u32 k = r(64);
        global = 0x5000 + usize{k} * 8;
      }
      const u32 f = r(2);
      const std::optional<usize> failures = f == 0 ? std::nullopt : std::optional<usize>(0x6000);
      say(" |A{:x}", global);
      bv::arena_at(global, failures);
    } else if (op <= 8) {
      const u64 at = next();
      say(" |O{:x}", at);
      const u64 n = bv::handed_out(at);
      if (n != 0) ++g_count[6];
      say("={:x}", n);
    } else if (op == 9) {
      const u64 at = next();
      say(" |N{:x}", at);
      const bool in = bv::in_arena(at);
      if (in) ++g_count[7];
      say("={}", in ? 1 : 0);
    } else if (op == 10) {
      if (!bv::hooked()) {
        say(" |B-");
        continue;
      }
      const u32 self = r(100);
      const u32 k = r(100);
      const usize inputs = 0x7000 + usize{k} * 24;
      const u32 s = r(3);
      const usize stream = s == 0 ? 0x9000 : 0;
      const u32 null_info = r(4);
      std::array<u64, 3> info{0xAAAA, 0xBBBB, 0xCCCC};
      say(" |B{:x}.{:x}.{:x}.{}", self, inputs, stream, null_info != 0 ? 1 : 0);
      const usize before = g_said.size();
      bv::prebuild(self, reinterpret_cast<const u8*>(inputs), reinterpret_cast<const u8*>(stream),
                   null_info != 0 ? reinterpret_cast<u8*>(info.data()) : nullptr);
      ++g_count[g_said.find(" c", before) != std::string::npos ? 9 : 8];
      say("={:x}.{:x}.{:x}", info[0], info[1], info[2]);
    } else if (op == 11) {
      const u32 list = r(1000);
      const u32 count = r(10);
      const u32 k = r(10);
      say(" |U");
      bv::build(1, list, count, reinterpret_cast<const u8*>(usize{0x8000} + usize{k} * 8));
    } else if (op == 12) {
      const u32 list = r(1000);
      const u32 count = r(10);
      say(" |R");
      const i32 hr = bv::rehydrate(1, list, count, reinterpret_cast<const u8*>(usize{0x8800}),
                                   reinterpret_cast<const u64*>(usize{0xA000}));
      say("={}", hr);
    } else if (op == 13) {
      const u32 list = r(1000);
      const u64 dest = next();
      const u64 source = next();
      const u32 mode = r(5);
      say(" |C");
      bv::copy(1, list, dest, source, mode);
    } else if (op == 14) {
      const u32 k = r(1 << 20);
      const u64 size = u64{k} * 256;
      say(" |K{:x}", size);
      const usize before = g_said.size();
      const u64 at = bv::structure_block(size, nullptr, title_block);
      ++g_count[g_said.find(" t", before) != std::string::npos ? 10 : 11];
      say("={:x}", at);
    } else {
      const u32 k = r(40);
      if (k == 0) {
        say(" |H");
        bv::now_hooked(0x1234);
      } else {
        const u64 at = next();
        say(" |F{:x}", at);
        const bool title = bv::structure_freed(at);
        say("={}", title ? 1 : 0);
      }
    }
  }
  say(" h{}", bv::hooked() ? 1 : 0);
}

}  // namespace

int gpu_bvh_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-bvh") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  const bv::BvhCalls saved = bv::bvh_calls();
  bv::set_bvh_calls(stand_ins());
  bv::detail::reset_for_tests();
  g_mix = Mix{0xb7e5'1a2d};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  std::fprintf(stderr,
               "case mix (len records/empty, packed some/0, view some/none, handed out, in arena, prebuild "
               "host/console, block title/host): ");
  for (const u64 k : g_count) std::fprintf(stderr, "%llu ", static_cast<unsigned long long>(k));
  std::fprintf(stderr, "\n");
  bv::set_bvh_calls(saved);
  bv::detail::reset_for_tests();
  return 0;
}
