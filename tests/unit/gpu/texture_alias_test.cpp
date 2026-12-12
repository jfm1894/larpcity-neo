// texture.rs's alias (gpu/texture.h, gpu-mods-a-4): the copy buffer made once per view and its commands in order,
// nothing recorded where the list neither first reads the view nor used the source another way since, the refusals
// (no host copy, parts that differ, layouts that differ), and the buffer let go of when the view is forgotten. The
// refdiff mode gpu-texture-alias runs alias against the Rust's lines.
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/texture.h"

using namespace larp;
namespace tx = larp::gpu::texture;
using larp::gpu::resource::ResourceDesc;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_did;
bool g_first = true, g_used = false, g_offset_differs = false;
u16 g_to_mips = 2;

ID3D12Resource* res(usize n) { return reinterpret_cast<ID3D12Resource*>(n); }
usize id(ID3D12Resource* p) { return reinterpret_cast<usize>(p); }

tx::AliasCalls calls() {
  tx::AliasCalls c;
  c.host_resource = [](usize r) { return r == 99 ? nullptr : res(r); };
  c.host_present = [] { return true; };
  c.desc = [](ID3D12Resource* r) {
    ResourceDesc d{};
    d.dimension = 3;
    d.width = 64;
    d.height = 32;
    d.depth_or_array_size = 1;
    d.mip_levels = id(r) == 1 ? g_to_mips : u16{2};
    d.format = static_cast<u32>(id(r));
    return d;
  };
  c.footprints = [](const ResourceDesc& d, u32 parts, tx::Footprint* rows, u64* bytes) {
    for (u32 i = 0; i < parts; ++i)
      rows[i] = tx::Footprint{u64{i} * 0x2000 + (g_offset_differs && d.format == 1 ? 0x100 : 0), d.format, 64, 32, 1, 256};
    *bytes = u64{parts} * 0x2000;
  };
  c.uav_buffer = [](u64) { return res(500); };
  c.let_go = [](ID3D12Resource* b) { g_did.push_back("rl" + std::to_string(id(b))); };
  c.name = [](ID3D12Resource*, const std::string& text) { g_did.push_back(text); };
  c.say = [](usize, usize, const ResourceDesc&, u32, const ResourceDesc&) { g_did.push_back("L"); };
  c.first_use = [](const gpu::list::HostList*, usize) { return g_first; };
  c.source_used = [](const gpu::list::HostList*, usize, u32 wanted) { return g_used && wanted == tx::kStateCopySource; };
  c.list_uses = [](const gpu::list::HostList*, usize r, u32 state) {
    g_did.push_back("lu" + std::to_string(r) + "." + std::to_string(state));
  };
  c.barrier = [](const gpu::list::HostList*, ID3D12Resource* b, u32 before, u32 after) {
    g_did.push_back("br" + std::to_string(id(b)) + "." + std::to_string(before) + "." + std::to_string(after));
  };
  c.copy = [](const gpu::list::HostList*, const tx::CopyPlace& dst, const tx::CopyPlace& src) {
    const auto side = [](const tx::CopyPlace& p) {
      return (p.placed ? "f" + std::to_string(p.at.offset) : "s" + std::to_string(p.index)) + "@" +
             std::to_string(id(p.resource));
    };
    g_did.push_back("ct" + side(dst) + "<" + side(src));
  };
  c.keep = [](const gpu::list::HostList*, ID3D12Resource* b) { g_did.push_back("kp" + std::to_string(id(b))); };
  return c;
}

}  // namespace

TEST(texture_alias_copies) {
  const tx::AliasCalls c = calls();
  tx::Held h;
  const auto* list = reinterpret_cast<const gpu::list::HostList*>(usize{0x10});
  g_did.clear();
  // View 1 placed in texture 2's memory: two levels through buffer 500.
  CK(tx::alias_with(c, h, list, 1, 2));
  CK((g_did == std::vector<std::string>{"alias copy 64x32 f2 to f1", "L", "lu1.1024", "br500.0.1024",
                                        "ctf0@500<s0@2", "ctf8192@500<s1@2", "br500.1024.2048", "cts0@1<f0@500",
                                        "cts1@1<f8192@500", "br500.2048.0", "kp500"}));
  CK(h.through.size() == 1 && h.through.at(1)->parts.size() == 2);
  // Not the first read, the source not used another way since: nothing recorded, the buffer as it was.
  g_did.clear();
  g_first = false;
  CK(tx::alias_with(c, h, list, 1, 2) && g_did.empty());
  // The source written since: copied again with the buffer made before.
  g_used = true;
  CK(tx::alias_with(c, h, list, 1, 2) && g_did.size() == 9 && g_did.front() == "lu1.1024");
  g_first = true;
  g_used = false;
  // Forgotten: the buffer let go of.
  g_did.clear();
  tx::forget_by(h, 1);
  CK((g_did == std::vector<std::string>{"rl500"}) && h.through.empty());
  // Refusals: no host copy; levels that differ; layouts that differ.
  CK(!tx::alias_with(c, h, list, 99, 2) && !tx::alias_with(c, h, list, 1, 99));
  g_to_mips = 3;
  CK(!tx::alias_with(c, h, list, 1, 2));
  g_to_mips = 2;
  g_offset_differs = true;
  CK(!tx::alias_with(c, h, list, 1, 2));
  g_offset_differs = false;
  CK(h.through.empty() && g_did.size() == 1);
}
