// rt.rs's Ready (gpu/rt_ready.h): constants, the HLSL texts, barriers, buffers, passes, the pool's passes and the
// empty top level over stand-in calls (the tables and the pool are put back after).
#include "larp/gpu/rt_ready.h"

#include <string>
#include <vector>

#include "check.h"

using namespace larp;
namespace rt = larp::gpu::rt;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

u64 g_next = 1;
std::vector<std::string> g_seen;
rt::HostRef obj() { return rt::HostRef(reinterpret_cast<void*>(static_cast<usize>(g_next++ << 4)), [](void*) {}); }
u64 id(const rt::HostRef& r) { return reinterpret_cast<usize>(r.get()) >> 4; }

rt::ReadyCalls stand_ins() {
  rt::ReadyCalls c;
  c.host_device = [] { return obj(); };
  c.heaps_buffer = [](const rt::HostRef&, u64 size, u32) { return size > (u64{1} << 30) ? nullptr : obj(); };
  c.committed = [](const rt::HostRef&, u64 width, u32) -> std::expected<rt::HostRef, std::string> {
    if (width > (u64{1} << 40)) return std::unexpected(std::string("no memory"));
    return obj();
  };
  c.compile = [](std::string_view source) {
    rt::Compiled k;
    k.failed = source.empty();
    if (!k.failed) k.code = obj();
    return k;
  };
  c.root_signature = [](const rt::HostRef&, std::span<const rt::RootParam> ps) -> rt::HostRef {
    g_seen.push_back(std::to_string(ps.size()));
    return obj();
  };
  c.pipeline = [](const rt::HostRef&, const rt::HostRef&, const rt::HostRef&) -> std::expected<rt::HostRef, std::string> {
    return obj();
  };
  c.prebuild = [](const rt::HostRef&, const rt::Inputs& in, rt::PrebuildInfo& info) {
    info.result = in.type == 0 ? 1000 : 0;
    info.scratch = 10;
  };
  c.new_list = [] { return obj(); };
  c.list4 = [](const rt::HostRef&) { return obj(); };
  c.build = [](const rt::HostRef&, const rt::BuildDesc& d) {
    g_seen.push_back("build " + std::to_string(d.dest) + " " + std::to_string(d.scratch));
  };
  c.execute = [](const rt::HostRef&) { g_seen.push_back("execute"); };
  return c;
}

}  // namespace

TEST(gpu_rt_ready_constants_and_texts) {
  static_assert(rt::kCountDwords == 4372 && rt::kCountsDwords == 8516 && rt::kPositionCountsAt == 8500);
  CK(rt::decoded_indices(0) == 0 && rt::decoded_indices(1) == 256 && rt::decoded_indices(42) == 256 &&
     rt::decoded_indices(43) == 512);
  const std::string_view texts[] = {rt::kDecode, rt::kPositions, rt::kInstances, rt::kTriangles, rt::kCopy};
  const usize sizes[] = {1287, 694, 1719, 3653, 521};
  for (usize k = 0; k < 5; ++k) {
    CK(texts[k].size() == sizes[k]);
    CK(texts[k].starts_with("\ncbuffer C : register(b0)") && texts[k].ends_with("}\n"));
    CK(texts[k].find("[numthreads(64, 1, 1)]") != std::string_view::npos);
  }
  const rt::Barrier all = rt::uav_barrier();
  CK(all.type == rt::kBarrierUav && all.flags == 0 && all.resource == nullptr);
  const rt::HostRef r = obj();
  CK(rt::uav_barrier_for(r).resource == r.get());
}

TEST(gpu_rt_ready_buffers_passes_empty) {
  const rt::ReadyCalls saved = rt::ready_calls();
  const rt::PoolCalls saved_pool = rt::pool_calls();
  rt::set_ready_calls(stand_ins());
  rt::PoolCalls p;
  p.gpu = [](const rt::HostRef& b) { return id(b) << 26; };
  rt::set_pool_calls(p);
  g_seen.clear();
  CK(rt::buffer(100, rt::kStateUnordered, "a") != nullptr);
  CK(rt::buffer(u64{1} << 41, rt::kStateUnordered, "b") == nullptr);
  const u64 before = rt::c(rt::kCNoMemory).load();
  CK(rt::buffer(u64{1} << 41, rt::kStateUnordered, "c") == nullptr && rt::c(rt::kCNoMemory).load() == before + 1);
  const std::optional<rt::Pass> ps = rt::pass(obj(), "t", rt::kTriangles, rt::kTrianglesRoot);
  CK(ps.has_value() && g_seen.back() == "5");
  CK(!rt::pass(obj(), "t", std::string_view(), rt::kCopyRoot).has_value());
  const rt::HostRef empty = rt::make_empty(obj());
  CK(empty != nullptr && g_seen.back() == "execute");
  CK(g_seen[g_seen.size() - 2].starts_with("build " + std::to_string(id(empty) << 26) + " "));
  // No sparse: the pool is made whole (a buffer) and set.
  const std::optional<rt::Copies> copies = rt::make_copies(obj(), u64{1} << 20);
  CK(copies.has_value() && copies->gpu == id(copies->pool) << 26);
  CK(rt::with_pool([](const rt::Pool* pool) { return pool != nullptr && pool->size == (u64{1} << 20); }));
  rt::set_pool(std::nullopt);
  CK(rt::ready() == nullptr && rt::made() == nullptr);  // hooked null: not made
  rt::set_ready_calls(saved);
  rt::set_pool_calls(saved_pool);
}
