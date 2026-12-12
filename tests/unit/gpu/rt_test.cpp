// rt.rs's rt-2 (gpu/rt.h, gpu-mods-a-8): the vertex formats the host builds from, describe's host form of a
// geometry (format 16 to R32G32B32_FLOAT stride 12, packed indices 53 to R16_UINT three a triangle, the stand-in
// addresses) and its refusals, the prebuild's answers (none without Ready, 0 for a refused description, the
// 256-byte scratch, the top-level asks) and install() filling only bvh's rt_prebuild. On stand-ins; the tables
// are put back. The refdiff mode gpu-rt-prebuild runs these against the Rust's lines.
#include "larp/gpu/rt.h"

#include <cstring>
#include <map>

#include "check.h"
#include "larp/gpu/bvh.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/list.h"
#include "larp/gpu/pager.h"
#include "larp/gpu/rt_jobs.h"
#include "larp/gpu/rt_memory.h"

using namespace larp;
namespace rt = larp::gpu::rt;
namespace bv = larp::gpu::bvh;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::map<u64, u8> g_mem;
void put(u64 at, u64 v, int bytes) {
  for (int k = 0; k < bytes; ++k) g_mem[at + static_cast<u64>(k)] = static_cast<u8>(v >> (8 * k));
}
bool mem_read(u64 at, std::span<u8> dst) {
  for (usize k = 0; k < dst.size(); ++k) {
    const auto it = g_mem.find(at + k);
    if (it == g_mem.end()) return false;
    dst[k] = it->second;
  }
  return true;
}
void geometry(u64 g, u32 kind, u32 index_format, u32 vertex_format, u32 indices, u32 vertices, u64 stride_word) {
  put(g, kind, 4);
  put(g + 4, 0xFF, 4);
  put(g + 8, 0, 8);
  put(g + 16, index_format, 4);
  put(g + 20, vertex_format, 4);
  put(g + 24, indices, 4);
  put(g + 28, vertices, 4);
  put(g + 32, 0x1000, 8);
  put(g + 40, 0x2000, 8);
  put(g + 48, stride_word, 8);
}
rt::PrebuildInfo g_answer;
rt::Inputs g_asked;

}  // namespace

TEST(gpu_rt_formats_and_describe) {
  CK(rt::component(16) == 4u && rt::component(10) == 2u && rt::component(51) == 1u && !rt::component(2));
  CK(rt::vertex_bytes(6) == 12 && rt::vertex_bytes(16) == 8 && rt::vertex_bytes(28) == 4 && rt::vertex_bytes(49) == 2);
  const rt::RtCalls saved = rt::rt_calls();
  rt::RtCalls c;
  c.read_into = mem_read;
  rt::set_rt_calls(c);
  g_mem.clear();
  geometry(0x100, 0, 53, 16, 100, 30, 0x8000 | 16);
  const auto d = rt::describe(0x100, 0xABC);
  CK(d.has_value());
  CK(d->desc.vertex_format == 6 && d->desc.vertex_stride == 12 && d->desc.index_format == 57);
  CK(d->desc.index_count == 99 && d->desc.flags == 3 && d->swap && d->stride == 16);
  CK(d->desc.transform3x4 == 0 && d->desc.index_buffer == 0xABC && d->desc.vertex_start == 0xABC);
  geometry(0x200, 1, 0, 6, 0, 3, 12);
  CK(rt::describe(0x200, 1).error() == rt::Refusal::Procedural);
  geometry(0x200, 0, 0, 10, 0, 3, 5);
  CK(rt::describe(0x200, 1).error() == rt::Refusal::Alignment);
  geometry(0x200, 0, 9, 10, 0, 3, 4);
  CK(rt::describe(0x200, 1).error() == rt::Refusal::IndexFormat);
  geometry(0x200, 0, 0, 2, 0, 0, 4);
  CK(rt::describe(0x200, 1).error() == rt::Refusal::VertexFormat);
  CK(rt::describe(0x900, 1).error() == rt::Refusal::Unreadable);
  rt::set_rt_calls(saved);
}

TEST(gpu_rt_prebuild_answers) {
  const rt::RtCalls saved = rt::rt_calls();
  rt::RtCalls c;
  c.read_into = mem_read;
  rt::set_rt_calls(c);
  // No Ready: none, counted, the DLL answers.
  const u64 console = rt::c(rt::kCPrebuildConsole).load();
  CK(!rt::prebuild(0x10, 0));
  CK(rt::c(rt::kCPrebuildConsole).load() == console + 1);
  c.ready_empty_gpu = []() -> std::optional<u64> { return 0xE00; };
  c.device_prebuild = [](const rt::Inputs& in, rt::PrebuildInfo& info) {
    g_asked = in;
    info = g_answer;
  };
  rt::set_rt_calls(c);
  g_mem.clear();
  // A bottom level of an array of pointers: 0, counted by why.
  put(0x10, 1, 4);
  put(0x14, 0xFFC1, 4);
  put(0x18, 2, 4);
  put(0x1C, 1, 4);
  put(0x20, 0x100, 8);
  const u64 layout = rt::c(rt::kCPrebuildZero + rt::index(rt::Refusal::Layout)).load();
  CK(rt::prebuild(0x10, 0) == std::array<u64, 3>{0, 0, 0});
  CK(rt::c(rt::kCPrebuildZero + rt::index(rt::Refusal::Layout)).load() == layout + 1);
  // As an array: two geometries sized; a scratch of 0 told as 256; flags past D3D12's dropped.
  put(0x1C, 0, 4);
  geometry(0x100, 0, 0, 6, 0, 3, 12);
  geometry(0x138, 0, 57, 6, 6, 3, 12);
  g_answer = rt::PrebuildInfo{512, 0, 64};
  CK(rt::prebuild(0x10, 0) == std::array<u64, 3>{512, 256, 64});
  CK(g_asked.type == 1 && g_asked.num_descs == 2 && g_asked.flags == 1);
  // A top level of 7 instances: the asks keep the largest count by size.
  put(0x10, 0, 4);
  put(0x18, 7, 4);
  g_answer = rt::PrebuildInfo{0x7000, 10, 0};
  CK(rt::prebuild(0x10, 0) == std::array<u64, 3>{0x7000, 256, 0});
  CK(g_asked.type == 0 && g_asked.num_descs == 7 && g_asked.instance_descs == 0xE00);
  put(0x18, 3, 4);
  CK(rt::prebuild(0x10, 0).has_value());
  {
    rt::TopAsks& asks = rt::top_asks();
    const std::scoped_lock held(asks.lock);
    CK(asks.by_size.at(0x7000) == 7);
  }
  rt::set_rt_calls(saved);
}

TEST(gpu_rt_install_fills_rt_prebuild) {
  const bv::BvhCalls saved = bv::bvh_calls();
  const larp::gpu::pager::PagerHooks saved_pager = larp::gpu::pager::pager_hooks();
  const rt::PoolCalls saved_pool = rt::pool_calls();
  const rt::JobCalls saved_jobs = rt::job_calls();
  const larp::gpu::list::ListHooks saved_list = larp::gpu::list::list_hooks();
  const larp::gpu::draw::DrawHooks saved_draw = larp::gpu::draw::draw_hooks();
  const larp::gpu::descriptor::host::HostHooks saved_host = larp::gpu::descriptor::host::host_hooks();
  bv::BvhCalls before;
  before.pieces_readable = [](u64 at, u64) { return at; };
  bv::set_bvh_calls(before);
  rt::install();
  CK(bv::bvh_calls().rt_prebuild != nullptr && bv::bvh_calls().pieces_readable == before.pieces_readable);
  CK(bv::bvh_calls().rt_built != nullptr && bv::bvh_calls().read_into == nullptr);
  bv::set_bvh_calls(saved);
  larp::gpu::pager::set_pager_hooks(saved_pager);
  rt::set_pool_calls(saved_pool);
  rt::set_job_calls(saved_jobs);
  larp::gpu::list::set_list_hooks(saved_list);
  larp::gpu::draw::set_draw_hooks(saved_draw);
  larp::gpu::descriptor::host::set_host_hooks(saved_host);
}
