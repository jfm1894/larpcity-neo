// halves, rootsize and byteviews (gpu-host-g7) on stand-in calls: the unsigned twins of 16-bit buffer views and what
// looked makes of every view (the warning once), a translation's line; sizes carried from a setter to the next bind
// of its kind on its thread within a frame, used up, never for UAVs, none before the hooks; the view by bytes and the
// switch's trim; each fill_*_hooks setting its own entries and keeping the others. Every table is put back.
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/gpu/byteviews.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/halves.h"
#include "larp/gpu/list.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/rootsize.h"

using namespace larp;
namespace hv = larp::gpu::halves;
namespace rz = larp::gpu::rootsize;
namespace bv = larp::gpu::byteviews;
namespace ds = larp::gpu::descriptor;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_said;

struct HalvesScope {
  hv::HalvesCalls saved = hv::halves_calls();
  HalvesScope() {
    hv::set_halves_calls(hv::HalvesCalls{[](const std::string& t) { g_said.push_back("W " + t); },
                                         [](const std::string& t) { g_said.push_back("D " + t); }});
    hv::detail::reset_once();
    g_said.clear();
  }
  ~HalvesScope() {
    hv::detail::reset_once();
    hv::set_halves_calls(saved);
  }
};

ds::View shader_buffer(u32 format, u32 dim = 1) {
  std::array<u32, 10> d{};
  d[0] = format;
  d[1] = dim;
  return ds::Shader{3, d};
}

u64 g_frame = 0;

struct RootScope {
  rz::RootsizeCalls saved = rz::rootsize_calls();
  RootScope() {
    rz::set_rootsize_calls(rz::RootsizeCalls{[] { return g_frame; }});
    rz::detail::reset();
    g_frame = 0;
  }
  ~RootScope() {
    rz::detail::reset();
    rz::set_rootsize_calls(saved);
  }
};

}  // namespace

TEST(gpu_halves_twin) {
  HalvesScope scope;
  // Float and signed 16-bit buffers: the unsigned format of their layout.
  for (const auto& [from, to] : {std::pair<u32, u32>{10, 12}, {14, 12}, {34, 36}, {38, 36}, {54, 57}, {59, 57}}) {
    const std::optional<ds::View> t = hv::twin(shader_buffer(from));
    REQUIRE(t.has_value());
    CK((*std::get<ds::Shader>(*t).desc)[0] == to && std::get<ds::Shader>(*t).resource == 3);
  }
  // Not a buffer, no description, another format: none.
  CK(!hv::twin(shader_buffer(10, 4)).has_value() && !hv::twin(ds::Shader{3, std::nullopt}).has_value());
  CK(!hv::twin(shader_buffer(2)).has_value() && !hv::twin(ds::Constant{0x1000, 256}).has_value());
  // Placed: the resource must be a buffer too.
  ds::Placed p;
  p.resource[0] = 1;
  p.desc[0] = 54;
  p.desc[1] = 1;
  const std::optional<ds::View> t = hv::twin(p);
  REQUIRE(t.has_value());
  CK(std::get<ds::Placed>(*t).desc[0] == 57);
  p.resource[0] = 3;
  CK(!hv::twin(p).has_value());
  std::array<u32, 10> u{};
  u[0] = 38;
  u[1] = 1;
  const std::optional<ds::View> tu = hv::twin(ds::Unordered{1, 2, u});
  CK(tu.has_value() && (*std::get<ds::Unordered>(*tu).desc)[0] == 36);
}

TEST(gpu_halves_looked) {
  HalvesScope scope;
  // Unsigned: used as it is; none at the place: nothing said.
  const ds::View unsigned_view = shader_buffer(57);
  CK(!hv::looked(&unsigned_view).has_value() && !hv::looked(nullptr).has_value() && g_said.empty());
  const ds::View f16 = shader_buffer(10);
  CK(hv::looked(&f16).has_value() && g_said.empty());
  // A view no integer handle serves: said once, with its format (0: not a typed buffer view).
  const ds::View r32 = shader_buffer(41);
  CK(!hv::looked(&r32).has_value());
  const ds::View sampler = ds::Sampler{};
  CK(!hv::looked(&sampler).has_value());
  REQUIRE(g_said.size() == 1);
  CK(g_said[0].starts_with("W 16-bit halves: a program moves them as unsigned integers through a view that is no "));
  CK(g_said[0].ends_with("where the console converts them by the view's format format=41"));
}

TEST(gpu_halves_translated) {
  HalvesScope scope;
  gpu::HostShader host;
  hv::translated("abc", "ps", host);
  CK(g_said.empty());
  host.half_views = {{2, 5}, {7, 0}};
  host.half_accesses = 9;
  hv::translated("abc", "ps", host);
  REQUIRE(g_said.size() == 1);
  CK(g_said[0] ==
     "D 16-bit halves: the shader moves them through table views as unsigned integers (places: root parameter, "
     "dword) stage=ps hash=abc places=[(2, 5), (7, 0)] accesses=9");
}

TEST(gpu_rootsize_carried) {
  RootScope scope;
  // Before the hooks: nothing, and what was stored stays for after.
  rz::learned(false, 0x1000, 256);
  CK(!rz::bound(false, false, 1, 0x1000).has_value());
  rz::hooked();
  CK(rz::bound(false, false, 1, 0x1000) == std::optional<u64>(256));
  // Used up.
  CK(!rz::bound(false, false, 1, 0x1000).has_value());
  // By kind; another address does not take it (and leaves it).
  rz::learned(true, 0x2000, 64);
  CK(!rz::bound(false, false, 0, 0x2000).has_value() && !rz::bound(true, false, 0, 0x3000).has_value());
  // Never for a UAV, which leaves it for the SRV.
  CK(!rz::bound(true, true, 0, 0x2000).has_value() && rz::bound(true, false, 0, 0x2000) == std::optional<u64>(64));
  // This frame or the next, not later.
  rz::learned(false, 0x1000, 8);
  g_frame = 1;
  CK(rz::bound(false, false, 0, 0x1000) == std::optional<u64>(8));
  rz::learned(false, 0x1000, 8);
  g_frame = 3;
  CK(!rz::bound(false, false, 0, 0x1000).has_value());
  // A size of 0 is used up and gives none; address 0 is never stored.
  rz::learned(false, 0x1000, 0);
  CK(!rz::bound(false, false, 0, 0x1000).has_value());
  rz::learned(false, 0, 12);
  CK(!rz::bound(false, false, 0, 0).has_value());
  // Another thread carries its own.
  rz::learned(false, 0x4000, 32);
  std::optional<u64> there = 1;
  std::thread([&] { there = rz::bound(false, false, 0, 0x4000); }).join();
  CK(!there.has_value() && rz::bound(false, false, 0, 0x4000) == std::optional<u64>(32));
}

TEST(gpu_byteviews_by_bytes) {
  const bv::BufferView v{41, 0x1688, 3, 10, 0, 1};
  const bv::ByteDesc d = bv::by_bytes(v, 4);
  CK(d.format == 41 && d.dimension == bv::kByteOffset && d.mapping == 0x1688 && d.offset == 12 && d.size == 40);
  CK(d.stride == 0 && d.flags == 1);
  const bv::ByteDesc big = bv::by_bytes(bv::BufferView{0, 0, u64{1} << 40, 0xffff'ffff, 16, 0}, 16);
  CK(big.offset == (u64{1} << 44) && big.size == u64{0xffff'ffff} * 16 && big.stride == 16);
}

TEST(gpu_byteviews_switch) {
  CK(!bv::off_by(std::nullopt) && bv::off_by("0") && bv::off_by("off") && bv::off_by(" \t0\r\n"));
  CK(!bv::off_by("OFF") && !bv::off_by("1") && !bv::off_by("") && !bv::off_by("0 0"));
  // Unicode white space is trimmed, a zero-width space is not.
  CK(bv::off_by("\xe3\x80\x80off\xc2\xa0") && !bv::off_by("\xe2\x80\x8b" "0"));
  CK(bv::detail::trim("\xc2\x85 a b \xe2\x80\xa9") == "a b");
}

TEST(gpu_g7_fill_hooks) {
  const auto d = gpu::draw::draw_hooks();
  const auto p = gpu::pipeline::pipeline_hooks();
  const auto l = gpu::list::list_hooks();
  const auto h = gpu::descriptor::host::host_hooks();
  hv::fill_halves_hooks();
  rz::fill_rootsize_hooks();
  bv::fill_byteviews_hooks();
  CK(gpu::draw::draw_hooks().halves_looked != nullptr && gpu::pipeline::pipeline_hooks().halves_translated != nullptr);
  CK(gpu::list::list_hooks().rootsize_bound != nullptr && gpu::descriptor::host::host_hooks().byteviews_srv != nullptr);
  // The others kept.
  CK(gpu::draw::draw_hooks().bind == d.bind && gpu::pipeline::pipeline_hooks().host_device == p.host_device);
  CK(gpu::list::list_hooks().pipeline_bound == l.pipeline_bound && gpu::descriptor::host::host_hooks().retire == h.retire);
  {
    HalvesScope scope;
    const ds::View f16 = shader_buffer(34);
    const std::optional<ds::View> t = gpu::draw::draw_hooks().halves_looked(&f16);
    CK(t.has_value() && (*std::get<ds::Shader>(*t).desc)[0] == 36);
  }
  {
    RootScope scope;
    rz::hooked();
    rz::learned(true, 0x10, 5);
    CK(gpu::list::list_hooks().rootsize_bound(true, false, 0, 0x10) == std::optional<u64>(5));
  }
  gpu::draw::set_draw_hooks(d);
  gpu::pipeline::set_pipeline_hooks(p);
  gpu::list::set_list_hooks(l);
  gpu::descriptor::host::set_host_hooks(h);
}
