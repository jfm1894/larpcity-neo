// refdiff gpu-rt-prebuild <n>: rt.rs's rt-2 (gpu/rt.h: Refusal and the prebuild counts, header, describe,
// host_inputs, prebuild, TOP_ASKS) against the Rust's lines (gpu-mods-a's harness, src/gpu_rt_prebuild.rs: rt.rs's
// items verbatim). Both sides run the same stand-ins, each saying what it is asked and drawing its answer from the
// case's stream at the ask: title memory reads " r<at>.<len>" (from the case's image; one time in 64 unreadable
// besides, but in the big cases), ready " R" (none " n" one time in eight, else " e<empty top level>"), the
// device's prebuild " D<type>.<flags>.<count>.<layout>" with the instances " i" or the geometries' bytes " g<fnv>"
// (then three draws), the warn line " W" (once a run). A case: an image (24-byte inputs, possibly cut, at 0 one
// time in 40; up to 8 geometry descriptions drawn, cut one time in 20; or, now and then, 65535-65537 of one good
// one repeated), " |B<inputs>.<stream>", the answer " =", the prebuild counts " c" and the top-level asks " t".
// A case's line over 4,000 bytes is its FNV-1a hash and length. State lives over the whole run, as the Rust's
// statics. Never two draws in one expression.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/rt.h"

using namespace larp;
namespace rt = larp::gpu::rt;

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

void fnv(u64& h, const u8* bytes, usize len) {
  for (usize k = 0; k < len; ++k) {
    h ^= bytes[k];
    h *= 0x100'0000'01b3ull;
  }
}

struct Region {
  u64 base;
  std::vector<u8> bytes;
  u64 repeat;
  u64 upto;
};
std::vector<Region> g_regions;
bool g_flaky = true;
u64 g_big = 0;
u64 g_capped = 0;

bool byte(u64 at, u8& out) {
  for (const Region& reg : g_regions) {
    if (at < reg.base) continue;
    u64 off = at - reg.base;
    if (reg.repeat > 0 && off < reg.upto) off %= reg.repeat;
    if (off < reg.bytes.size()) {
      out = reg.bytes[off];
      return true;
    }
  }
  return false;
}

bool read_into(u64 at, std::span<u8> dst) {
  say(" r{:x}.{}", at, dst.size());
  if (g_flaky && r(64) == 0) return false;
  for (usize k = 0; k < dst.size(); ++k) {
    if (!byte(at + k, dst[k])) return false;
  }
  return true;
}

std::optional<u64> ready_empty_gpu() {
  say(" R");
  if (r(8) == 0) {
    say(" n");
    return std::nullopt;
  }
  const u64 slot = r(16);
  const u64 empty_gpu = 0xE000'0000ull + slot * 0x100;
  say(" e{:x}", empty_gpu);
  return empty_gpu;
}

void device_prebuild(const rt::Inputs& inputs, rt::PrebuildInfo& info) {
  say(" D{}.{:x}.{}.{}", inputs.type, inputs.flags, inputs.num_descs, inputs.descs_layout);
  if (inputs.type == 0) {
    say(" i{:x}", inputs.instance_descs);
  } else {
    u64 h = 0xcbf2'9ce4'8422'2325ull;
    for (u32 k = 0; k < inputs.num_descs; ++k) fnv(h, reinterpret_cast<const u8*>(&inputs.geometry_descs[k]), 56);
    say(" g{:x}", h);
    if (inputs.num_descs == 1u << 16) ++g_capped;
  }
  static constexpr u64 kResults[6] = {0, 256, 512, 4096, 65536, 1u << 20};
  info.result = kResults[r(6)];
  info.scratch = 0;
  if (r(3) != 0) info.scratch = r(5000);
  info.update_scratch = r(1000);
}

rt::RtCalls stand_ins() {
  rt::RtCalls c;
  c.read_into = read_into;
  c.ready_empty_gpu = ready_empty_gpu;
  c.device_prebuild = device_prebuild;
  c.said_stream = [](u64 stream) { say(" W{:#x}", stream); };
  return c;
}

void put32(std::vector<u8>& v, u32 x) {
  for (int k = 0; k < 4; ++k) v.push_back(static_cast<u8>(x >> (8 * k)));
}
void put64(std::vector<u8>& v, u64 x) {
  for (int k = 0; k < 8; ++k) v.push_back(static_cast<u8>(x >> (8 * k)));
}

std::vector<u8> geometry_bytes(bool good) {
  static constexpr u32 kIndex[10] = {0, 0, 57, 42, 53, 53, 53, 9, 57, 42};
  static constexpr u32 kVertex[18] = {6, 16, 24, 10, 34, 13, 37, 11, 35, 28, 31, 49, 51, 16, 6, 2, 0, 99};
  u32 kind = 0;
  if (r(30) == 0) kind = 1 + r(2);
  const u32 flags = static_cast<u32>(next());
  u64 transform = 0;
  if (r(2) != 0) transform = next();
  u32 index_format = kIndex[r(10)];
  u32 vertex_format = kVertex[r(18)];
  u32 indices = 0;
  if (r(4) != 0) indices = r(3000);
  u32 vertices = 0;
  if (r(5) != 0) vertices = r(3000);
  const u64 ib = next();
  const u64 vb = next();
  u64 stride = 0;
  switch (r(4)) {
    case 0: stride = next(); break;
    case 1: stride = r(64); break;
    case 2: {
      const u64 s = u64{r(16)} * 4;
      stride = s | 0x8000;
      break;
    }
    default: {
      const u64 s = u64{r(32)} * 2;
      const u64 swap = u64{r(2)} << 15;
      stride = s | swap;
      break;
    }
  }
  if (good) {
    kind = 0;
    index_format = 0;
    vertex_format = 6;
    stride = 12;
  }
  std::vector<u8> v;
  put32(v, kind);
  put32(v, flags);
  put64(v, transform);
  put32(v, index_format);
  put32(v, vertex_format);
  put32(v, indices);
  put32(v, vertices);
  put64(v, ib);
  put64(v, vb);
  put64(v, stride);
  return v;
}

void one_case() {
  const u64 at = r(64);
  u64 inputs = 0x10'0000 + at * 0x1000;
  if (r(40) == 0) inputs = 0;
  const u32 kind = r(4);
  const u32 flags = static_cast<u32>(next());
  const u32 k = r(16);
  bool big = false;
  u32 count = 0;
  if (k == 0) {
    count = 0;
  } else if (k <= 12) {
    count = 1 + r(4);
  } else if (k == 13) {
    count = 5 + r(4);
  } else if (k == 14) {
    if (r(30) == 0) {
      big = true;
      count = 65535 + r(3);
    } else {
      count = 9 + r(100);
    }
  } else {
    count = static_cast<u32>(next());
  }
  u32 layout = 0;
  if (r(12) == 0) layout = 1 + r(3);
  u64 descs = inputs + 0x100;
  if (r(40) == 0) descs = 0;
  std::vector<u8> head;
  put32(head, kind);
  put32(head, flags);
  put32(head, count);
  put32(head, layout);
  put64(head, descs);
  if (r(25) == 0) head.resize(16);
  std::vector<Region> regions;
  regions.push_back(Region{inputs, head, 0, 0});
  if (big) {
    regions.push_back(Region{descs, geometry_bytes(true), 56, u64{count} * 56});
  } else {
    std::vector<u8> all;
    for (u32 g = 0; g < std::min(count, 8u); ++g) {
      const std::vector<u8> one = geometry_bytes(false);
      all.insert(all.end(), one.begin(), one.end());
    }
    if (!all.empty() && r(20) == 0) {
      const usize keep = r(static_cast<u32>(all.size()));
      all.resize(keep);
    }
    regions.push_back(Region{descs, all, 0, 0});
  }
  u64 stream = 0;
  if (r(10) == 0) stream = next();
  g_regions = std::move(regions);
  g_flaky = !big;
  if (big) ++g_big;
  say(" |B{:x}.{:x}", inputs, stream);
  const auto s = rt::prebuild(inputs, stream);
  if (s) {
    say(" ={:x}.{:x}.{:x}", (*s)[0], (*s)[1], (*s)[2]);
  } else {
    say(" =none");
  }
  const auto c = [](usize i) { return rt::c(i).load(); };
  say(" c{}.{}.{}.{}", c(rt::kCPrebuildBottom), c(rt::kCPrebuildTop), c(rt::kCPrebuildConsole),
      c(rt::kCPrebuildStream));
  for (const rt::Refusal x : rt::kRefusals) say(".{}", c(rt::kCPrebuildZero + rt::index(x)));
  rt::TopAsks& asks = rt::top_asks();
  const std::scoped_lock held(asks.lock);
  say(" t{}", asks.by_size.size());
  for (const auto& [size, most] : asks.by_size) say(".{:x}:{}", size, most);
}

}  // namespace

int gpu_rt_prebuild_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-rt-prebuild") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  const rt::RtCalls saved = rt::rt_calls();
  rt::set_rt_calls(stand_ins());
  g_mix = Mix{0x5274'7072};
  for (u64 k = 0; k < n; ++k) {
    g_said.clear();
    one_case();
    if (g_said.size() <= 4000) {
      std::printf("%llu:%s\n", static_cast<unsigned long long>(k), g_said.c_str());
    } else {
      u64 h = 0xcbf2'9ce4'8422'2325ull;
      fnv(h, reinterpret_cast<const u8*>(g_said.data()), g_said.size());
      std::printf("%llu:%s\n", static_cast<unsigned long long>(k), std::format("#{:x}.{}", h, g_said.size()).c_str());
    }
  }
  const auto c = [](usize i) { return static_cast<unsigned long long>(rt::c(i).load()); };
  std::fprintf(stderr, "case mix (bottom, top, console, stream, zero by refusal, big): %llu %llu %llu %llu",
               c(rt::kCPrebuildBottom), c(rt::kCPrebuildTop), c(rt::kCPrebuildConsole), c(rt::kCPrebuildStream));
  for (const rt::Refusal x : rt::kRefusals) std::fprintf(stderr, " %llu", c(rt::kCPrebuildZero + rt::index(x)));
  std::fprintf(stderr, " %llu capped %llu\n", static_cast<unsigned long long>(g_big),
               static_cast<unsigned long long>(g_capped));
  rt::set_rt_calls(saved);
  return 0;
}
