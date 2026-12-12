// rt.rs's calls (gpu/rt_jobs.h, rt-6): next_indexed as the Rust's test has it, nothing done without Ready, a copy
// with no source ending the destination's record, a build's scratch refused without one, the transforms placed in
// the list's upload memory (or their jobs taken out without it), a top level's job reading its instances from a host
// copy, and install_jobs() filling only its entries. On stand-ins; every table and the map are put back. The refdiff
// mode gpu-rt-jobs runs these against the Rust's lines.
#include "larp/gpu/rt_jobs.h"

#include <cstring>
#include <map>
#include <vector>

#include "check.h"
#include "larp/gpu/bvh.h"

using namespace larp;
namespace rt = larp::gpu::rt;
namespace bv = larp::gpu::bvh;
namespace ls = larp::gpu::list;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

rt::HostRef res(u64 id) { return rt::HostRef(std::shared_ptr<void>(), reinterpret_cast<void*>(id)); }

std::map<u64, u8> g_mem;
void put_bytes(u64 at, u64 v, int bytes) {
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

rt::Ready g_ready;
bool g_made = true;
std::vector<u8> g_scratch;
bool g_scratch_given = true;

struct Fresh {
  rt::RtCalls saved_rt = rt::rt_calls();
  rt::JobCalls saved_jobs = rt::job_calls();
  rt::MapCalls saved_map = rt::map_calls();
  Fresh() {
    rt::RtCalls r = saved_rt;
    r.read_into = [](u64 at, std::span<u8> dst) { return mem_read(at, dst); };
    rt::set_rt_calls(r);
    rt::set_map_calls(rt::MapCalls{});
    rt::JobCalls j;
    j.ready = []() -> const rt::Ready* { return g_made ? &g_ready : nullptr; };
    j.made = []() -> const rt::Ready* { return g_made ? &g_ready : nullptr; };
    j.find = [](u64 at, u64) -> std::optional<rt::Copy> {
      if (at < 0x1000 || at >= 0x2000) return std::nullopt;
      rt::Copy c;
      c.owned = true;
      c.start = 0x1000;
      c.len = 0x1000;
      c.gpu_base = 0x8000;
      return c;
    };
    j.scratch = [](const ls::HostList*, u64 len) -> std::optional<std::pair<u64, u8*>> {
      if (!g_scratch_given) return std::nullopt;
      g_scratch.assign(len, 0);
      return std::pair<u64, u8*>(0x9000, g_scratch.data());
    };
    rt::set_job_calls(j);
    g_mem.clear();
    g_made = true;
    g_scratch_given = true;
    rt::copies_now().clear();
    rt::with_map([](std::optional<rt::Map>& m) { m.reset(); });
  }
  ~Fresh() {
    rt::with_map([](std::optional<rt::Map>& m) { m.reset(); });
    rt::copies_now().clear();
    rt::set_rt_calls(saved_rt);
    rt::set_job_calls(saved_jobs);
    rt::set_map_calls(saved_map);
  }
};

rt::Job transformed(u64 dest, u32 value) {
  rt::Job j;
  j.dest = dest;
  j.geometries.resize(2);
  rt::Transform t;
  t.geometry = 1;
  t.at = 0x500;
  t.bytes.fill(value);
  j.transforms.push_back(t);
  return j;
}

}  // namespace

TEST(gpu_rt_jobs_next_indexed_as_a_linear_lookup) {
  const std::vector<std::pair<usize, usize>> tables{{1, 10}, {4, 40}, {7, 70}};
  usize cursor = 0;
  for (usize index = 0; index < 9; ++index) {
    const usize* expected = nullptr;
    for (const auto& t : tables) {
      if (t.first == index) expected = &t.second;
    }
    CK(rt::next_indexed(tables, cursor, index) == expected);
  }
  CK(cursor == tables.size());
}

TEST(gpu_rt_jobs_nothing_without_ready) {
  const Fresh f;
  g_made = false;
  const u64 builds = rt::c(rt::kCCallBuilds).load();
  const u64 copies = rt::c(rt::kCCallCopies).load();
  rt::built(0x7000, 1, reinterpret_cast<const u8*>(u64{0x100}));
  rt::copied(0x7000, 0x200, 0x300, 0);
  CK(rt::c(rt::kCCallBuilds).load() == builds && rt::c(rt::kCCallCopies).load() == copies);
}

TEST(gpu_rt_jobs_copy_without_source_ends_the_record) {
  const Fresh f;
  rt::with_map([](std::optional<rt::Map>& m) {
    m.emplace();
    rt::Structure s;
    s.resource = res(5);
    s.top = true;
    rt::put(*m, 0x200, std::move(s));
  });
  const u64 without = rt::c(rt::kCCopyWithout).load();
  rt::copied(0x7000, 0x200, 0x300, rt::kCopyClone);
  CK(rt::c(rt::kCCopyWithout).load() == without + 1);
  CK(rt::with_map_read([](const std::optional<rt::Map>& m) { return m && m->empty(); }));
}

TEST(gpu_rt_jobs_title_scratch) {
  const Fresh f;
  const u64 none = rt::c(rt::kCScratchNone).load();
  CK(!rt::title_scratch(0x200, 0, {}).has_value() && rt::c(rt::kCScratchNone).load() == none + 1);
  const std::vector<u64> all{0x1100, 0x1300, 0x1200};
  const auto s = rt::title_scratch(0x200, 0x1100, all);
  CK(s == std::optional<std::pair<u64, u64>>({0x8100, 0x100}));
  CK(rt::copies_now().size() == 1 && std::get<2>(rt::copies_now()[0]) == 0x100);
  const auto last = rt::title_scratch(0x200, 0x1300, all);
  CK(last == std::optional<std::pair<u64, u64>>({0x8300, 0xD00}));
  const u64 unaligned = rt::c(rt::kCScratchUnaligned).load();
  CK(!rt::title_scratch(0x200, 0x1010, all).has_value() && rt::c(rt::kCScratchUnaligned).load() == unaligned + 1);
}

TEST(gpu_rt_jobs_place_transforms) {
  const Fresh f;
  std::vector<rt::Job> jobs;
  jobs.push_back(rt::Job{});
  jobs.push_back(transformed(0x300, 7));
  rt::place_transforms(nullptr, jobs);
  CK(jobs.size() == 2 && jobs[1].geometries[1].transform3x4 == 0x9000 && jobs[1].geometries[0].transform3x4 == 0);
  u32 first = 0;
  std::memcpy(&first, g_scratch.data(), 4);
  CK(g_scratch.size() == 48 && first == 7);
  g_scratch_given = false;
  const u64 no_memory = rt::c(rt::kCNoMemory).load();
  rt::place_transforms(nullptr, jobs);
  CK(jobs.size() == 1 && jobs[0].transforms.empty() && rt::c(rt::kCNoMemory).load() == no_memory + 1);
}

TEST(gpu_rt_jobs_top_level_reads_its_instances) {
  const Fresh f;
  // Inputs at 0x100: a top level (type 0) of 2 instances at 0x1040.
  put_bytes(0x100, 0, 4);
  put_bytes(0x104, 0x41, 4);
  put_bytes(0x108, 2, 4);
  put_bytes(0x10C, 0, 4);
  put_bytes(0x110, 0x1040, 8);
  const std::optional<rt::Job> j = rt::job(0x200, 0x100);
  CK(j.has_value() && j->top && j->flags == 0x1 && j->count == 2);
  CK(j->instances == std::optional<std::pair<u64, u32>>({0x8040, 0}));
  CK(rt::copies_now().size() == 1 && std::get<2>(rt::copies_now()[0]) == 128);
  // Unreadable inputs: refused, counted.
  const u64 unreadable = rt::c(rt::kCRefused + rt::index(rt::Refusal::Unreadable)).load();
  CK(!rt::job(0x200, 0x900).has_value());
  CK(rt::c(rt::kCRefused + rt::index(rt::Refusal::Unreadable)).load() == unreadable + 1);
}

TEST(gpu_rt_jobs_install_fills_its_entries) {
  const bv::BvhCalls saved = bv::bvh_calls();
  bv::BvhCalls before;
  before.pieces_readable = [](u64 at, u64) { return at; };
  bv::set_bvh_calls(before);
  rt::install_jobs();
  const bv::BvhCalls& now = bv::bvh_calls();
  CK(now.rt_built != nullptr && now.rt_rehydrated != nullptr && now.rt_copied != nullptr);
  CK(now.pieces_readable == before.pieces_readable && now.rt_prebuild == nullptr && now.rt_block == nullptr);
  bv::set_bvh_calls(saved);
}
