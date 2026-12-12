// rt.rs's memory (gpu/rt_memory.h): runs, the pool's ranges, the slabs' leases, blocks and frees, install's hooks.
#include "larp/gpu/rt_memory.h"

#include <memory>
#include <string>

#include "check.h"
#include "larp/gpu/bvh.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/list.h"
#include "larp/gpu/pager.h"
#include "larp/gpu/rt_jobs.h"

using namespace larp;
namespace rt = larp::gpu::rt;
namespace bv = larp::gpu::bvh;
namespace pg = larp::gpu::pager;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Buf {
  u64 gpu;
  u64 width;
};
u64 g_made = 0;
int g_retired = 0;
rt::HostRef buf(u64 width) {
  const u64 gpu = 0x1'0000'0000ull + (g_made++) * 0x100'0000ull;
  return rt::HostRef(new Buf{gpu, width}, [](void* p) { delete static_cast<Buf*>(p); });
}
rt::PoolCalls plain() {
  rt::PoolCalls c;
  c.ready = [] { return true; };
  c.made = [] { return true; };
  c.buffer = [](u64 size, u32, const char*) { return buf((size + 0xFFFF) & ~u64{0xFFFF}); };
  c.gpu = [](const rt::HostRef& b) { return static_cast<const Buf*>(b.get())->gpu; };
  c.width = [](const rt::HostRef& b) { return static_cast<const Buf*>(b.get())->width; };
  c.retire = [](rt::HostRef) { ++g_retired; };
  c.retire_block = [](rt::HostRef, rt::Reserved) { ++g_retired; };
  return c;
}

}  // namespace

TEST(gpu_rt_memory_runs_and_pool) {
  rt::Runs runs(100);
  CK(runs.take(40) == 0u && runs.take(40) == 40u && !runs.take(40).has_value());
  runs.give(0, 40);
  runs.give(40, 40);
  CK(runs.free().size() == 1 && runs.free().at(0) == 100);
  CK(rt::pool_bytes_of(std::nullopt) == (u64{512} << 20) && rt::pool_bytes_of(" +8\t") == (u64{8} << 20));
  CK(rt::pool_bytes_of("4096") == (u64{512} << 20) && rt::pool_bytes_of("+") == (u64{512} << 20));

  const rt::PoolCalls saved = rt::pool_calls();
  rt::set_pool_calls(plain());
  rt::set_pool(std::nullopt);
  const u64 refused = rt::pos(rt::kXRefused).load();
  CK(rt::allocate(16, 1, false) == nullptr && rt::pos(rt::kXRefused).load() == refused);
  rt::set_pool(rt::Pool(64, nullptr));
  {
    std::shared_ptr<rt::Range> a = rt::allocate(1, 2, false);
    std::shared_ptr<rt::Range> b = rt::allocate(40, 0, true);
    CK(a && a->at() == 0 && a->len() == 16 && b && b->at() == 16 && b->len() == 48);
    CK(rt::allocate(16, 0, false) == nullptr && rt::pos(rt::kXRefused).load() == refused + 1);
    CK(rt::with_pool([](const rt::Pool* p) { return p->used == 64 && p->triangles == 2 && p->arrays == 1; }));
  }
  CK(rt::with_pool([](const rt::Pool* p) { return p->used == 0 && p->most == 64 && p->free.free().size() == 1; }));
  rt::set_pool(std::nullopt);
  rt::GeometryDesc g;
  g.vertex_count = 9;
  g.vertex_start = 0x1000;
  g.index_format = 57;
  g.index_count = 12;
  const rt::GeometryDesc two[2] = {g, rt::GeometryDesc{}};
  CK(rt::triangles_of(g) == 4 && rt::copy_len(two) == std::pair<u64, u64>{4 * 4 + 36 * 4, 4});
  rt::set_pool_calls(saved);
}

TEST(gpu_rt_memory_leases_and_blocks) {
  const rt::PoolCalls saved = rt::pool_calls();
  rt::set_pool_calls(plain());
  g_retired = 0;
  {
    std::optional<rt::Lease> a = rt::Lease::take(100);
    std::optional<rt::Lease> b = rt::Lease::take(300);
    CK(a && b && a->slab() == b->slab() && a->len() == 256 && b->at() == 256 && b->gpu() == a->gpu() + 256);
    std::optional<rt::Lease> own = rt::Lease::take(rt::kSlabOwn + 1);
    CK(own && own->slab() != a->slab());
  }
  CK(g_retired == 2 && rt::with_slabs([](const rt::Slabs& s) { return s.by_id.empty() && s.leases == 0; }));

  const u64 at = rt::block(1000, nullptr, [](void*, u64) -> u64 { return 0xDEAD; });
  CK(at != 0xDEAD);
  CK(rt::range_at(at)->range == 1000 && rt::range_at(at + 16)->range == 0 && !rt::range_at(at + 1000));
  CK(rt::placed(at, 1000, "build").has_value() && !rt::placed(at, 1001, "build").has_value());
  CK(!rt::freed(at) && g_retired == 3 && !rt::range_at(at));
  CK(rt::freed(0x1234));
  rt::set_pool_calls(saved);
}

TEST(gpu_rt_install_fills_memory_hooks) {
  const bv::BvhCalls saved_bvh = bv::bvh_calls();
  const pg::PagerHooks saved_pager = pg::pager_hooks();
  const rt::PoolCalls saved_pool = rt::pool_calls();
  const rt::JobCalls saved_jobs = rt::job_calls();
  const larp::gpu::list::ListHooks saved_list = larp::gpu::list::list_hooks();
  const larp::gpu::draw::DrawHooks saved_draw = larp::gpu::draw::draw_hooks();
  const larp::gpu::descriptor::host::HostHooks saved_host = larp::gpu::descriptor::host::host_hooks();
  bv::BvhCalls b;
  b.read_into = [](u64, std::span<u8>) { return false; };
  bv::set_bvh_calls(b);
  pg::PagerHooks p;
  p.pieces_released = [](usize, usize) {};
  pg::set_pager_hooks(p);
  rt::install();
  CK(bv::bvh_calls().rt_block != nullptr && bv::bvh_calls().rt_freed != nullptr);
  CK(bv::bvh_calls().read_into == b.read_into && bv::bvh_calls().rt_built != nullptr);
  CK(pg::pager_hooks().rt_window_opened != nullptr && pg::pager_hooks().pieces_released == p.pieces_released);
  bv::set_bvh_calls(saved_bvh);
  pg::set_pager_hooks(saved_pager);
  rt::set_pool_calls(saved_pool);
  rt::set_job_calls(saved_jobs);
  larp::gpu::list::set_list_hooks(saved_list);
  larp::gpu::draw::set_draw_hooks(saved_draw);
  larp::gpu::descriptor::host::set_host_hooks(saved_host);
}
