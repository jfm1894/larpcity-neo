// refdiff gpu-texture-alias <n>: texture.rs's alias (gpu/texture.h, gpu-mods-a-4) against the Rust's lines
// (gpu-mods-a's harness, src/gpu_texture_alias.rs: Through, ALIAS_PARTS, THROUGH, alias, HOST_WRITTEN_AT, forget
// verbatim). Both sides run the same stand-ins, each saying what it is asked and drawing its answer from the case's
// stream at the ask: resource::host_resource " hr<r>" (none one time in sixteen), host() " ho" (none one time in
// 32), GetDesc " gd<r>" (a 2D texture or one time in four a volume, 64 or 128 wide and high, format 10-13, levels
// and layers none, 9 and 7, or 1-2 and 1-2), GetCopyableFootprints " fp<parts>" (part i at i * 64 KiB, 0x100
// further one time in eight; the bytes none one time in sixteen), Host::uav_buffer " ub<bytes>" (none one time in
// eight, else buffer 1000-1999), host::name " nm<text>", the debug line " L" with its fields, HostList::first_use
// " fu<key>", resource::host_side " hs<r>" (none one time in eight) and HostList::uses " us<r>.<state>",
// list::uses " lu<r>.<state>", formatviews::add " fv", ResourceBarrier " br<buffer>.<before>.<after>",
// CopyTextureRegion " ct<dst><<src>" (s<resource>.<index> or f<buffer>.<offset>.<w>.<h>.<d>.<pitch>.<format>),
// HostList::keep " kp<buffer>" and a buffer's release " rl<buffer>".
// A case: 1-4 operations of alias of a view 1-16 on a texture 1-16 or forget of 1-16; at the case's end the keys of
// THROUGH as a mask " T". The tables live over the whole run, as the Rust's statics. Never two draws in one
// expression.
#include <cstdio>
#include <cstdlib>
#include <format>
#include <string>
#include <utility>

#include "larp/gpu/formats.h"
#include "larp/gpu/texture.h"

using namespace larp;
namespace tx = larp::gpu::texture;
using larp::gpu::resource::ResourceDesc;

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

usize id(ID3D12Resource* p) { return reinterpret_cast<usize>(p); }
ID3D12Resource* as_res(usize n) { return reinterpret_cast<ID3D12Resource*>(n); }

std::string loc(const tx::CopyPlace& p) {
  if (!p.placed) return std::format("s{}.{}", id(p.resource), p.index);
  return std::format("f{}.{:x}.{}.{}.{}.{}.{}", id(p.resource), p.at.offset, p.at.width, p.at.height, p.at.depth,
                     p.at.row_pitch, static_cast<i32>(p.at.format));
}

tx::AliasCalls stand_ins() {
  tx::AliasCalls c;
  c.host_resource = [](usize resource) -> ID3D12Resource* {
    say(" hr{}", resource);
    if (r(16) == 0) return nullptr;
    return as_res(resource);
  };
  c.host_present = [] {
    say(" ho");
    return r(32) != 0;
  };
  c.desc = [](ID3D12Resource* resource) {
    say(" gd{}", id(resource));
    ResourceDesc d{};
    d.dimension = r(4) == 0 ? 4 : 3;
    const u32 wk = r(8);
    d.width = wk == 0 ? 128 : 64;
    const u32 hk = r(8);
    d.height = hk == 0 ? 128 : 64;
    d.format = 10 + r(4);
    const u32 m = r(16);
    if (m == 0) {
      d.mip_levels = 0;
      d.depth_or_array_size = 1;
    } else if (m == 1) {
      d.mip_levels = 9;
      d.depth_or_array_size = 7;
    } else {
      const u32 a = 1 + r(2);
      const u32 b = 1 + r(2);
      d.mip_levels = static_cast<u16>(a);
      d.depth_or_array_size = static_cast<u16>(b);
    }
    return d;
  };
  c.footprints = [](const ResourceDesc& desc, u32 parts, tx::Footprint* rows, u64* bytes) {
    say(" fp{}", parts);
    for (u32 i = 0; i < parts; ++i) {
      const u32 k = r(8);
      const u32 w = static_cast<u32>(desc.width);
      rows[i] = tx::Footprint{u64{i} * 0x10000 + (k == 0 ? 0x100 : 0), desc.format, w, desc.height, 1,
                              (w * 4 + 255) & ~u32{255}};
    }
    const u32 z = r(16);
    *bytes = z == 0 ? 0 : u64{parts} * 0x10000;
  };
  c.uav_buffer = [](u64 bytes) -> ID3D12Resource* {
    say(" ub{:x}", bytes);
    if (r(8) == 0) return nullptr;
    const u32 n = 1000 + r(1000);
    return as_res(n);
  };
  c.let_go = [](ID3D12Resource* buffer) { say(" rl{}", id(buffer)); };
  c.name = [](ID3D12Resource*, const std::string& text) { say(" nm{}", text); };
  c.say = [](usize placed, usize source, const ResourceDesc& from, u32 parts, const ResourceDesc& to) {
    say(" L view={} texture={} width={} height={} parts={} written_as={} read_as={}", placed, source, from.width,
        from.height, parts, static_cast<i32>(from.format), static_cast<i32>(to.format));
  };
  c.first_use = [](const gpu::list::HostList*, usize key) {
    say(" fu{}", key);
    return r(2) == 0;
  };
  c.source_used = [](const gpu::list::HostList*, usize source, u32 wanted) {
    say(" hs{}", source);
    if (r(8) == 0) return false;
    say(" us{}.{:x}", source, wanted);
    return r(2) == 0;
  };
  c.list_uses = [](const gpu::list::HostList*, usize resource, u32 state) { say(" lu{}.{:x}", resource, state); };
  c.formatviews_copies = [] { say(" fv"); };
  c.barrier = [](const gpu::list::HostList*, ID3D12Resource* buffer, u32 before, u32 after) {
    say(" br{}.{:x}.{:x}", id(buffer), before, after);
  };
  c.copy = [](const gpu::list::HostList*, const tx::CopyPlace& dst, const tx::CopyPlace& src) {
    say(" ct{}<{}", loc(dst), loc(src));
  };
  c.keep = [](const gpu::list::HostList*, ID3D12Resource* buffer) { say(" kp{}", id(buffer)); };
  return c;
}

tx::Held g_held;

void one_case(const tx::AliasCalls& c) {
  const auto* list = reinterpret_cast<const gpu::list::HostList*>(usize{0x10});
  const u32 ops = 1 + r(4);
  for (u32 o = 0; o < ops; ++o) {
    if (r(3) < 2) {
      const usize placed = 1 + usize{r(16)};
      const usize source = 1 + usize{r(16)};
      say(" |A{}.{}", placed, source);
      const bool done = tx::alias_with(c, g_held, list, placed, source);
      say(" ={}", done ? 1 : 0);
    } else {
      const usize res = 1 + usize{r(16)};
      say(" |F{}", res);
      tx::forget_by(g_held, res);
    }
  }
  u64 mask = 0;
  for (const auto& e : g_held.through) mask |= u64{1} << e.first;
  say(" T{:x}", mask);
}

}  // namespace

int gpu_texture_alias_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-texture-alias") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  g_mix = Mix{0xa11a'5c0b};
  const tx::AliasCalls c = stand_ins();
  for (u64 k = 0; k < n; ++k) {
    g_said.clear();
    one_case(c);
    std::printf("%llu:%s\n", static_cast<unsigned long long>(k), g_said.c_str());
  }
  // The buffers left are let go of without a word.
  g_said.clear();
  for (auto& e : g_held.through)
    if (e.second) e.second->let_go = nullptr;
  g_held.through.clear();
  return 0;
}
