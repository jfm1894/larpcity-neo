// refdiff gpu-texture <n>: texture.rs without alias (gpu/texture.h,
// gpu-mods-a-3) against the Rust's lines (gpu-mods-a's harness,
// src/gpu_texture.rs: THROUGH, host_written, HOST_WRITTEN_AT,
// placed_in_host_written, forget, committed, readable verbatim). Both sides
// run the same stand-ins, each saying what it is asked and drawing its answer
// from the case's stream at the ask: resource::note_host_written " nh<r>"
// (new two times in three), resource::texture_memory " tm" (none one time in
// four; null memory one time in eight, else one of 64 places 64 KiB apart;
// words 4, 6, 7, 8 drawn), resource::placed_bytes " pb" (none one time in
// four, else 0-3 times 64 KiB), the debug line " L" with its fields,
// QueryWorkingSetEx " q<n>@<first address>" (no answer one time in eight,
// else flags 0-3 a page) and the one-byte read " rb<page>" (done three times
// in four).
// A case: 1-4 operations of host_written, placed_in_host_written, forget, an
// alias buffer put in THROUGH (its key only), committed or readable (with or
// without `all`) on ranges by the low pages, at the top of the address space,
// of 0-15 bytes, up to 64 KiB or up to 3 MiB; at the case's end
// HOST_WRITTEN_AT's size and a sum of its entries in order " M", and the keys
// of THROUGH as a mask " T". The tables live over the whole run, as the
// Rust's statics. Never two draws in one expression.
#include <cstdio>
#include <cstdlib>
#include <format>
#include <optional>
#include <string>
#include <utility>

#include "larp/gpu/texture.h"

using namespace larp;
namespace tx = larp::gpu::texture;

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

struct Asks {
  bool note_host_written(tx::This resource) {
    ::say(" nh{}", reinterpret_cast<usize>(resource));
    return r(3) != 0;
  }
  std::optional<std::pair<const u8*, tx::Words>> texture_memory(tx::This) {
    ::say(" tm");
    if (r(4) == 0) return std::nullopt;
    usize at = 0;
    if (r(8) != 0) {
      const u32 k = r(64);
      at = 0x10000 * (1 + usize{k});
    }
    tx::Words w{};
    w[4] = r(4096);
    w[6] = r(4096);
    w[7] = r(16);
    w[8] = r(256);
    return std::pair(reinterpret_cast<const u8*>(at), w);
  }
  std::optional<u64> placed_bytes(const tx::Words&) {
    ::say(" pb");
    if (r(4) == 0) return std::nullopt;
    const u32 k = r(4);
    return u64{k} * 0x10000;
  }
  void say(u64 address, const tx::Words& desc, u64 at, const tx::WrittenAt& d) {
    ::say(" L view_address={:#x} view_offset={} view_width={} view_height={} view_layers_levels={:#x} view_format={} "
          "copied_address={:#x} copied_bytes={} copied_width={} copied_height={} copied_layers_levels={:#x} "
          "copied_format={}",
          address, address - at, desc[4], desc[6], desc[7], desc[8], at, d.bytes, d.width, d.height, d.layers_levels,
          d.format);
  }
  bool query(const usize* addresses, u64* flags, usize n) {
    ::say(" q{}@{:x}", n, addresses[0]);
    if (r(8) == 0) return false;
    for (usize i = 0; i < n; ++i) flags[i] = r(4);
    return true;
  }
  bool read_byte(usize address) {
    ::say(" rb{:x}", address >> 12);
    return r(4) != 0;
  }
};

tx::Held g_held;

std::pair<usize, usize> span() {
  const u32 k = r(16);
  if (k == 0) {
    const u32 hi = r(1 << 20);
    const usize at = ~usize{0} - usize{hi};
    const usize len = 1 + usize{r(1 << 22)};
    return {at, len};
  }
  const u32 page = r(1 << 20);
  const u32 off = r(4096);
  const usize at = usize{page} * 4096 + usize{off};
  usize len = 0;
  if (k == 1) {
    len = 1 + usize{r(3 << 20)};
  } else if (k == 2) {
    len = 0;
  } else if (k < 8) {
    len = 1 + usize{r(16)};
  } else {
    len = 1 + usize{r(1 << 16)};
  }
  return {at, len};
}

void one_case() {
  Asks a;
  const u32 ops = 1 + r(4);
  for (u32 o = 0; o < ops; ++o) {
    switch (r(8)) {
      case 0:
      case 1: {
        const usize res = 1 + usize{r(16)};
        say(" |W{}", res);
        tx::host_written_by(a, g_held, reinterpret_cast<tx::This>(res));
        break;
      }
      case 2: {
        const u64 address = r(0x50'0000);
        tx::Words desc{};
        desc[4] = r(4096);
        desc[6] = r(4096);
        desc[7] = r(16);
        desc[8] = r(256);
        say(" |P{:x}", address);
        tx::placed_in_host_written_by(a, g_held, address, desc);
        break;
      }
      case 3: {
        const usize res = 1 + usize{r(16)};
        say(" |F{}", res);
        tx::forget_by(g_held, res);
        break;
      }
      case 4: {
        const usize res = 1 + usize{r(16)};
        say(" |T{}", res);
        g_held.through.insert_or_assign(res, nullptr);
        break;
      }
      case 5: {
        const auto [at, len] = span();
        say(" |C");
        const bool there = tx::committed_by(a, reinterpret_cast<const u8*>(at), len);
        say(" ={}", there ? 1 : 0);
        break;
      }
      default: {
        auto [at, len] = span();
        if (len == 0) len = 1;
        const bool all = r(2) == 0;
        say(" |Q{}", all ? 1 : 0);
        const auto [there, of] = tx::readable_by(a, at, len, all);
        say(" ={}.{}", there, of);
        break;
      }
    }
  }
  u64 sum = 0;
  for (const auto& [key, d] : g_held.written) {
    for (const u64 v : {key, d.bytes, u64{d.width}, u64{d.height}, u64{d.layers_levels}, u64{d.format},
                        static_cast<u64>(d.resource)})
      sum = sum * 31 + v;
  }
  say(" M{}.{:x}", g_held.written.size(), sum);
  u64 mask = 0;
  for (const auto& e : g_held.through) mask |= u64{1} << e.first;
  say(" T{:x}", mask);
}

}  // namespace

int gpu_texture_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-texture") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  g_mix = Mix{0x7e47'0a11};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  return 0;
}
