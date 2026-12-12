// refdiff gpu-indirect <n>: indirect.rs (gpu/indirect.h, gpu-mods-a-1)
// against the Rust's lines (gpu-mods-a's harness, src/gpu_indirect.rs:
// min_stride, validate_layout, bound_split, Bound, OVER, BOUNDED, bounded,
// clamp_into_at, record_clamp_at, record_passes verbatim). Both sides run the
// same stand-ins, each saying what it is asked and drawing its answer from the
// case's stream at the ask: a buffer's GPU address " ga<n>" (misaligned, near
// the top of u64, or plain), the clamp " cl" (none one time in five), the
// list's budget " bu" (none, misaligned or aligned) and indirect slot
// " is<bytes>" (none, misaligned or aligned), barriers::wait " W", and the
// commands: root signature " RS", pipeline " PS", root UAV " U", root SRV
// " S", the six constants " K", Dispatch " D".
// A case: 1-3 operations of bounded (a hash of OVER, of BOUNDED, random,
// or one of BOUNDED cut and maybe grown by a digit), min_stride and
// validate_layout, record_clamp_at (every kind, short and odd strides, 0 to
// 2^32-1 records, offsets small, about u32's end, near u64's end, misaligned
// or past u32; a count or none; in parts or not), and bound_split. Never two
// draws in one expression.
#include <cstdio>
#include <cstdlib>
#include <format>
#include <optional>
#include <string>
#include <utility>

#include "larp/gpu/indirect.h"

using namespace larp;
namespace in = larp::gpu::indirect;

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

std::string g_said;
template <class... T>
void say(std::format_string<T...> f, T&&... args) {
  g_said += std::format(f, std::forward<T>(args)...);
}

u64 address() {
  const u32 k = r(6);
  if (k == 0) {
    const u32 x = r(1 << 20);
    return 4 * u64{x} + 1;
  }
  if (k == 1) {
    const u32 x = r(1 << 16);
    return ~u64{0} - 3 - 4 * u64{x};
  }
  const u32 x = r(1 << 24);
  return 0x10'0000'0000ull + 4 * u64{x};
}

struct ClampSI {
  u32 root = 7;
  u32 pso = 9;
};
const ClampSI kClamp{};

struct ListSI {};

// A buffer, by number.
using Res = u32;

struct Asks {
  u64 gpu(Res id) {
    say(" ga{}", id);
    return address();
  }
  const ListSI* commands(const ListSI* list) { return list; }
  void set_root_signature(const ListSI*, const ClampSI& c) { say(" RS{}", c.root); }
  void set_pipeline(const ListSI*, const ClampSI& c) { say(" PS{}", c.pso); }
  void root_uav(const ListSI*, u32 index, u64 at) { say(" U{}.{:x}", index, at); }
  void root_srv(const ListSI*, u32 index, u64 at) { say(" S{}.{:x}", index, at); }
  void root_constants(const ListSI*, const in::Constants& k) {
    say(" K0.0:{:x}.{:x}.{:x}.{:x}.{:x}.{:x}", k[0], k[1], k[2], k[3], k[4], k[5]);
  }
  void dispatch(const ListSI*, u32 x) { say(" D{}.1.1", x); }
  const ClampSI* clamp() {
    say(" cl");
    if (r(5) == 0) return nullptr;
    return &kClamp;
  }
  std::optional<u64> budget(const ListSI*) {
    say(" bu");
    const u32 k = r(5);
    if (k == 0) return std::nullopt;
    const u32 x = r(1 << 16);
    if (k == 1) return 0x2000'0000ull + 4 * u64{x} + 2;
    return 0x2000'0000ull + 8 * u64{x};
  }
  std::optional<std::pair<Res, u64>> indirect_slot(const ListSI*, u64 bytes) {
    say(" is{}", bytes);
    const u32 k = r(5);
    if (k == 0) return std::nullopt;
    const u32 x = r(256);
    const u64 at = k == 1 ? 4 * u64{x} + 2 : 24 * u64{x};
    return std::pair<Res, u64>{5, at};
  }
  void wait_clamp_after(const ListSI*) { say(" W"); }
};

constexpr char kHex[] = "0123456789abcdef";

std::string hash() {
  const u32 k = r(5);
  if (k == 0) {
    const auto over = in::detail::over();
    const u32 i = r(static_cast<u32>(over.size()));
    return std::string(over[i]);
  }
  const auto table = in::detail::bounded_table();
  if (k == 1 || k == 2) {
    const u32 i = r(static_cast<u32>(table.size()));
    return std::string(table[i].first);
  }
  if (k == 3) {
    std::string h;
    for (int j = 0; j < 16; ++j) {
      const u32 d = r(16);
      h.push_back(kHex[d]);
    }
    return h;
  }
  const u32 i = r(static_cast<u32>(table.size()));
  std::string h(table[i].first);
  const u32 cut = r(17);
  if (cut < h.size()) h.resize(cut);
  const u32 d = r(16);
  if (r(2) == 0) h.push_back(kHex[d]);
  return h;
}

u32 kind() {
  switch (r(8)) {
    case 0: return 0;
    case 1: return 1;
    case 2:
    case 3: return 2;
    case 4: return 10;
    default: return r(16);
  }
}

u32 stride() {
  const u32 k = r(4);
  if (k == 0) return r(64);
  const u32 x = r(8);
  return 8 + 4 * x;
}

u32 records() {
  const u32 k = r(6);
  if (k == 0) return 0;
  if (k == 1) {
    const u32 a = r(1 << 16);
    const u32 b = r(1 << 16);
    return (a << 16) | b;
  }
  if (k == 2) return r(1 << 26);
  return 1 + r(300);
}

u64 offset() {
  const u32 k = r(6);
  const u32 x = r(1 << 20);
  switch (k) {
    case 0: return 4 * u64{x & 1023};
    case 1: return 0xFFFF'F000ull + 4 * u64{x & 1023};
    case 2: return ~u64{0} - 3 - 4 * u64{x};
    case 3: return 4 * u64{x & 1023} + 1 + u64{x % 3};
    case 4: return 0x1'0000'0000ull + 4 * u64{x};
    default: return 4 * u64{x};
  }
}

// Rust's {:?} of an Option<u64>.
std::string debug(std::optional<u64> v) { return v ? std::format("Some({})", *v) : std::string("None"); }

void one_case() {
  Asks a;
  const ListSI list;
  const u32 ops = 1 + r(3);
  for (u32 o = 0; o < ops; ++o) {
    switch (r(4)) {
      case 0: {
        const std::string h = hash();
        const auto b = in::bounded(h);
        if (b) say(" |B{}={}", h, static_cast<unsigned>(*b));
        else say(" |B{}=-", h);
        break;
      }
      case 1: {
        const u32 k = kind();
        const u32 s = stride();
        const u32 n = records();
        const u64 so = offset();
        std::optional<u64> co;
        if (r(3) == 0) co = offset();
        say(" |V{}.{}.{}.{:x}.{}", k, s, n, so, debug(co));
        if (const auto m = in::min_stride(k)) say(" m{}", *m);
        else say(" m-");
        if (const auto b = in::validate_layout({k, s, n}, so, co)) say(" ={:x}", *b);
        else say(" =-");
        break;
      }
      case 2: {
        const u32 k = kind();
        const u32 s = stride();
        const u32 n = records();
        const u64 so = offset();
        const u32 x = r(256);
        const u64 dst_at = r(4) == 0 ? 4 * u64{x} + 2 : 4 * u64{x};
        const u32 y = r(1 << 16);
        const u64 budget = r(4) == 0 ? 0x2000'0000ull + 4 * u64{y} + 1 : 0x2000'0000ull + 8 * u64{y};
        const bool has = r(3) == 0;
        const u64 co = has ? offset() : 0;
        const u32 how = r(2) == 0 ? 0 : in::kInParts;
        say(" |R{}.{}.{}.{:x}.{:x}.{:x}.{}.{:x}.{}", k, s, n, so, dst_at, budget, has ? 1 : 0, co, how);
        std::optional<std::pair<Res, u64>> count;
        if (has) count = std::pair<Res, u64>{3, co};
        const bool done =
            in::record_clamp_at_by(a, kClamp, &list, Res{1}, dst_at, budget, Res{2}, so, count, {k, s, n}, how);
        say(" ={}", done ? 1 : 0);
        break;
      }
      default: {
        const u64 so = offset();
        say(" |X{:x}", so);
        const auto split = in::bound_split_by(a, &list, Res{2}, so);
        if (split) say(" =b{}.{:x}", split->first, split->second);
        else say(" =-");
        break;
      }
    }
  }
}

}  // namespace

int gpu_indirect_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-indirect") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  g_mix = Mix{0x1d1e'c7a1};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  return 0;
}
