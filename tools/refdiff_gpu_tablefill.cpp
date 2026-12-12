// refdiff gpu-tablefill <n>: tablefill.rs (gpu/tablefill.h) against the Rust's (refdiff-rs gpu_tablefill.rs,
// tablefill.rs lines 29-488 verbatim, the same driver). The title memory is a region at a fixed address on both sides
// (16 layouts, 24 table objects, their array and the byte that says they are made), written again one case in six
// (" M"); the place of the array told again and the persistent tables forgotten one case in ten (" C"). Then 1-12
// steps from one stream: fills " F", notes taken " n", tables bound with no fill " u", a description's entries " e",
// the device's writes " w", a table's count of writes " W", counts added " a" (300 at once one time in eight, to pass
// the 256 a thread keeps), the report " r", cardzones' times turned " T"; then the totals, the persistent tables as
// read and the thread's note. Lines said " D[..]" / " I[..]" / " W[..]".
#include <windows.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/tablefill.h"

namespace {

using namespace larp;
namespace tf = larp::gpu::tablefill;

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
bool g_times = false;

constexpr u64 kBase = 0x3'2100'0000;
constexpr usize kSize = 0x1'0000;
constexpr u64 kObjectsAt = kBase + 0x4000;
constexpr u64 kArray = kBase + 0x8000;
constexpr u64 kMade = kBase + 0x9000;
constexpr u64 kTables = 0x1000'0000;
constexpr f64 kFrames[8] = {1.0, 2.0, 3.0, 4.0, 8.0, 10.0, 0.5, 60.0};

u64 layout_addr(u32 j) { return kBase + u64{j} * 0x200; }

template <class T>
void put(u64 at, T v) {
  std::memcpy(reinterpret_cast<void*>(static_cast<usize>(at)), &v, sizeof v);
}

std::string rel(u64 x) { return x == 0 ? std::string("-") : std::format("{:x}", x - kBase); }

void write_memory() {
  g_said += " M";
  for (u32 j = 0; j < 16; ++j) {
    const u64 l = layout_addr(j);
    const u16 count = static_cast<u16>(g_mix.below(40));
    put<u16>(l + 8, count);
    const u32 odd10 = g_mix.below(8);
    const u32 b10 = odd10 == 0 ? g_mix.below(3) : 0;
    const u32 b11 = g_mix.below(9);
    const u32 odd12 = g_mix.below(8);
    const u32 b12 = odd12 == 0 ? g_mix.below(3) : 0;
    const u32 b13 = g_mix.below(6);
    const u32 b14 = g_mix.below(256);
    const u32 b15 = g_mix.below(6);
    const u32 bytes[6] = {b10, b11, b12, b13, b14, b15};
    for (u64 k = 0; k < 6; ++k) put<u8>(l + 10 + k, static_cast<u8>(bytes[k]));
    for (u64 w = 0; w < 40; ++w) {
      const u32 k = g_mix.below(48);
      const u32 low = g_mix.below(65536);
      const u32 hi = g_mix.below(64);
      put<u32>(l + 24 + 4 * w, hi << 26 | k << 16 | low);
    }
  }
  for (u64 i = 0; i < 24; ++i) {
    const u64 obj = kObjectsAt + i * 0x40;
    const u32 present = g_mix.below(10);
    put<u64>(kArray + 8 * i, present != 0 ? obj : 0);
    const u32 lk = g_mix.below(8);
    u64 layout = 0;
    if (lk != 0) {
      const u32 j = g_mix.below(16);
      const u32 low = g_mix.below(4);
      layout = layout_addr(j) | u64{low};
    }
    put<u64>(obj + 0x10, layout);
    const u32 other = g_mix.below(16);
    put<u64>(obj + 0x08, layout_addr(other));
    const u32 sk = g_mix.below(10);
    u64 start = 0;
    if (sk != 0) {
      const u32 t = g_mix.below(64);
      start = kTables + u64{t} * 0x400;
    }
    put<u64>(obj + 0x20, start);
    const u32 t2 = g_mix.below(64);
    put<u64>(obj + 0x18, kTables + u64{t2} * 0x400);
  }
  const u32 made = g_mix.below(4);
  put<u8>(kMade, made != 0 ? 1 : 0);
}

void configure() {
  tf::detail::forget_persistent();
  const u32 ak = g_mix.below(8);
  const usize array = ak == 0 ? 0 : static_cast<usize>(kArray);
  const usize count = g_mix.below(25);
  const u32 mk = g_mix.below(10);
  const usize made = mk == 0 ? 0 : static_cast<usize>(kMade);
  const u32 lk = g_mix.below(4);
  const usize layout_at = lk == 0 ? 0x08 : 0x10;
  const u32 tk = g_mix.below(4);
  const usize table_at = tk == 0 ? 0x18 : 0x20;
  g_said += std::format(" C{}.{}.{}.{:x}.{:x}", rel(array), count, rel(made), layout_at, table_at);
  tf::persistent_tables(array, count, made, layout_at, table_at);
}

u64 table() {
  const u32 t = g_mix.below(64);
  return kTables + u64{t} * 0x400;
}

void say_described(const tf::Described& d) {
  switch (d.kind) {
    case tf::Described::Kind::None:
      g_said += "N";
      break;
    case tf::Described::Kind::Transient:
      g_said += "T" + rel(d.value);
      break;
    case tf::Described::Kind::Persistent:
      g_said += std::format("P{}", d.value);
      break;
  }
}

void dump() {
  g_said += " | t";
  for (const u64 t : tf::detail::totals()) g_said += std::format("{:x},", t);
  const std::optional<tf::detail::Seen> p = tf::detail::seen();
  if (!p) {
    g_said += " p-";
  } else {
    g_said += std::format(" p{:x}.{:x}[", p->low, p->high);
    for (const auto& t : p->tables) g_said += std::format("{:x}.{:x}.{},", t[0], t[1], t[2]);
    g_said += "][";
    for (const u64 l : p->layouts) g_said += rel(l) + ",";
    g_said += "][";
    for (const u64 w : p->writes) g_said += std::format("{},", w);
    g_said += "]";
  }
  const auto [at, layout] = tf::detail::note();
  g_said += std::format(" n{:x}.{}", at, rel(layout));
}

void one_case(bool first, u64& last) {
  const u32 mem = g_mix.below(6);
  if (first || mem == 0) write_memory();
  const u32 cfg = g_mix.below(10);
  if (first || cfg == 0) configure();
  const u32 ops = 1 + g_mix.below(12);
  for (u32 op = 0; op < ops; ++op) {
    const u32 kind = g_mix.below(16);
    if (kind <= 1) {
      const u64 t = table();
      const u32 lz = g_mix.below(6);
      u64 layout = 0;
      if (lz != 0) {
        const u32 j = g_mix.below(16);
        layout = layout_addr(j);
      }
      last = t;
      g_said += std::format(" F{:x}.{}", t, rel(layout));
      tf::filled(t, layout);
    } else if (kind <= 3) {
      const u32 tk = g_mix.below(3);
      const u64 t = tk == 0 ? last : table();
      g_said += std::format(" n{:x}=", t);
      const std::optional<u64> l = tf::noted(t);
      g_said += l ? rel(*l) : std::string("!");
    } else if (kind <= 5) {
      const u32 k = g_mix.below(4);
      const u64 t = k == 0 ? table() + 32 : table();
      g_said += std::format(" u{:x}=", t);
      say_described(tf::unfilled(t));
    } else if (kind <= 8) {
      const u32 k = g_mix.below(4);
      tf::Described d;
      if (k == 1) {
        const u32 j = g_mix.below(16);
        d = {tf::Described::Kind::Transient, layout_addr(j)};
      } else if (k == 2) {
        d = {tf::Described::Kind::Transient, 0};
      } else if (k == 3) {
        const u32 i = g_mix.below(26);
        d = {tf::Described::Kind::Persistent, i};
      }
      g_said += " e";
      say_described(d);
      std::vector<u32> out;
      const std::optional<u32> count = tf::entries(d, out);
      if (count) {
        g_said += std::format("={}[", *count);
        for (const u32 e : out) g_said += std::format("{:x},", e);
        g_said += "]";
      } else {
        g_said += "=-";
      }
    } else if (kind <= 10) {
      const u64 dst = 0x0FFF'F000 + u64{g_mix.below(0x12000)};
      const u32 lk = g_mix.below(4);
      u64 len = 32;
      if (lk == 0) {
        len = 0;
      } else if (lk == 1) {
        len = 32 * u64{g_mix.below(4)};
      } else if (lk == 2) {
        len = g_mix.below(0x2000);
      }
      g_said += std::format(" w{:x}.{:x}", dst, len);
      tf::written(dst, len);
    } else if (kind == 11) {
      const u32 i = g_mix.below(26);
      g_said += std::format(" W{}={}", i, tf::writes(i));
    } else if (kind <= 13) {
      const u32 bk = g_mix.below(8);
      const u32 count = bk == 0 ? 300 : 1 + g_mix.below(4);
      g_said += std::format(" a{}", count);
      for (u32 c = 0; c < count; ++c) {
        const u32 n = g_mix.below(26);
        const u64 by = g_mix.below(4);
        tf::add(static_cast<tf::N>(n), by);
      }
    } else if (kind == 14) {
      const f64 f = kFrames[g_mix.below(8)];
      g_said += " r";
      tf::report(f);
    } else {
      const bool t = g_mix.below(2) == 1;
      g_times = t;
      g_said += std::format(" T{}", t ? 1 : 0);
    }
  }
  dump();
}

}  // namespace

int gpu_tablefill_run(int argc, char** argv) {
  if (argc < 3 || std::string(argv[1]) != "gpu-tablefill") return -1;
  const u64 n = std::strtoull(argv[2], nullptr, 10);
  static_assert(tf::kCounts == 26);
  void* at = VirtualAlloc(reinterpret_cast<void*>(static_cast<usize>(kBase)), kSize, MEM_COMMIT | MEM_RESERVE,
                          PAGE_READWRITE);
  if (reinterpret_cast<u64>(at) != kBase) {
    std::fprintf(stderr, "gpu-tablefill: the region at its fixed address could not be had\n");
    return 1;
  }
  const tf::TablefillCalls before = tf::tablefill_calls();
  tf::TablefillCalls c;
  c.times = [] { return g_times; };
  c.log = [](int level, const std::string& text) {
    g_said += std::format(" {}[{}]", level == 2 ? 'W' : level == 1 ? 'I' : 'D', text);
  };
  tf::set_tablefill_calls(c);
  g_mix.s = 0x7ab1'ef11;
  u64 last = 0;
  for (u64 k = 0; k < n; ++k) {
    g_said.clear();
    one_case(k == 0, last);
    std::printf("%llu:%s\n", static_cast<unsigned long long>(k), g_said.c_str());
  }
  tf::detail::forget_persistent();
  tf::persistent_tables(0, 0, 0, 0, 0);
  tf::set_tablefill_calls(before);
  VirtualFree(at, 0, MEM_RELEASE);
  return 0;
}
