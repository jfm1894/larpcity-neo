// formatviews.rs (gpu/formatviews.h, gpu-mods-a-6): the pair table; casts_for gives the pair's cast only for a
// one-sample unordered texture that is no depth texture, then the title's list in the host's formats without 0, the
// texture's own format or repeats; casting answers the host's device and says its line once; the counts move; and
// install() fills the resource, descriptor and alias tables' formatviews entries and keeps the others. On
// stand-ins; every table is put back. The refdiff mode gpu-formatviews runs these against the Rust's lines.
#include "larp/gpu/formatviews.h"

#include <vector>

#include "check.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/texture.h"

using namespace larp;
namespace fv = larp::gpu::formatviews;
namespace rs = larp::gpu::resource;
namespace dh = larp::gpu::descriptor::host;
namespace tx = larp::gpu::texture;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

int g_asked = 0;
int g_said = 0;
bool g_host = false;

}  // namespace

TEST(gpu_formatviews_pair_and_casts_for) {
  CK(fv::pair(42, 67) && !fv::pair(67, 42) && !fv::pair(42, 42));
  const std::vector<u32> none;
  CK(fv::casts_for(42, 0x4, 1, none) == std::vector<u32>{67});
  CK(fv::casts_for(42, 0x4, 0, none) == std::vector<u32>{67});
  CK(fv::casts_for(42, 0x6, 1, none).empty());
  CK(fv::casts_for(42, 0x4, 2, none).empty());
  CK(fv::casts_for(42, 0x1, 1, none).empty());
  CK(fv::casts_for(67, 0x4, 1, none).empty());
  const std::vector<u32> title{0, 42, 67, 118, 45, 119, 46};
  CK(fv::casts_for(42, 0x4, 1, title) == std::vector<u32>{67, 45, 46});
  CK(fv::casts_for(45, 0, 1, title) == std::vector<u32>{42, 67, 46});
}

TEST(gpu_formatviews_casting_and_counts) {
  const fv::FormatviewsCalls saved = fv::formatviews_calls();
  fv::FormatviewsCalls c;
  c.host_casting = []() -> std::optional<fv::HostCasting> {
    ++g_asked;
    if (!g_host) return std::nullopt;
    return fv::HostCasting{reinterpret_cast<ID3D12Device10*>(usize{0x40}), true, true};
  };
  c.said = [](bool relaxed, bool device10) { g_said += relaxed && device10 ? 1 : 100; };
  fv::set_formatviews_calls(c);
  g_host = false;
  CK(fv::casting() == nullptr && g_asked == 1 && g_said == 0);
  g_host = true;
  CK(fv::casting() == reinterpret_cast<ID3D12Device10*>(usize{0x40}) && g_said == 1);
  CK(fv::casting() != nullptr && g_asked == 3 && g_said == 1);
  fv::set_formatviews_calls(saved);
  const u64 made = fv::count(fv::N::Made);
  const u64 alive = fv::count(fv::N::Alive);
  fv::add(fv::N::Made, 3);
  fv::add(fv::N::Alive, 2);
  fv::sub(fv::N::Alive, 1);
  CK(fv::count(fv::N::Made) == made + 3 && fv::count(fv::N::Alive) == alive + 1);
  fv::sub(fv::N::Made, 3);
  fv::sub(fv::N::Alive, 1);
}

TEST(gpu_formatviews_install_fills_the_tables) {
  const rs::ResourceHooks saved_r = rs::resource_hooks();
  const dh::HostHooks saved_d = dh::host_hooks();
  const tx::AliasCalls saved_a = tx::alias_calls();
  rs::ResourceHooks r = saved_r;
  r.formatviews_pair = nullptr;
  r.formatviews_casts_for = nullptr;
  r.formatviews_casting = nullptr;
  r.formatviews_add = nullptr;
  r.formatviews_sub = nullptr;
  rs::set_resource_hooks(r);
  dh::HostHooks d = saved_d;
  d.formatviews_add = nullptr;
  dh::set_host_hooks(d);
  tx::AliasCalls a = saved_a;
  a.formatviews_copies = nullptr;
  tx::set_alias_calls(a);
  const auto host_device = rs::resource_hooks().host_device;
  const auto stage_use_region = dh::host_hooks().stage_use_region;
  const auto keep = tx::alias_calls().keep;
  fv::install();
  const rs::ResourceHooks& ri = rs::resource_hooks();
  CK(ri.formatviews_pair != nullptr && ri.formatviews_casts_for != nullptr && ri.formatviews_casting != nullptr &&
     ri.formatviews_add != nullptr && ri.formatviews_sub != nullptr);
  CK(ri.formatviews_pair(42, 67) && !ri.formatviews_pair(67, 42));
  const std::vector<u32> title{118};
  CK(ri.formatviews_casts_for(42, 0x4, 1, title) == std::vector<u32>{67, 45});
  CK(ri.host_device == host_device && dh::host_hooks().stage_use_region == stage_use_region &&
     tx::alias_calls().keep == keep);
  const u64 made = fv::count(fv::N::Made);
  const u64 views = fv::count(fv::N::Views);
  const u64 copies = fv::count(fv::N::Copies);
  ri.formatviews_add(rs::CastCount::Made, 2);
  ri.formatviews_sub(rs::CastCount::Made, 1);
  dh::host_hooks().formatviews_add(dh::FormatCount::Views, 5);
  tx::alias_calls().formatviews_copies();
  CK(fv::count(fv::N::Made) == made + 1 && fv::count(fv::N::Views) == views + 5 &&
     fv::count(fv::N::Copies) == copies + 1);
  rs::set_resource_hooks(saved_r);
  dh::set_host_hooks(saved_d);
  tx::set_alias_calls(saved_a);
}
