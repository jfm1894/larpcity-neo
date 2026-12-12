// bvh.rs (gpu/bvh.h, gpu-mods-a-7): packed_indices_len's arithmetic (bvh.rs's own two tests: the furthest record
// past the old 4096-record window is found), structure_view only while hooked and not 0, and the hooks' fallbacks
// without rt.rs (the DLL's prebuild, the title's block function, its free). On stand-ins; the table is put back.
// The refdiff mode gpu-bvh runs these against the Rust's lines.
#include "larp/gpu/bvh.h"

#include <cstring>
#include <vector>

#include "check.h"

using namespace larp;
namespace bv = larp::gpu::bvh;
namespace ds = larp::gpu::descriptor;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<u8> records(u32 blocks, u32 at, u32 y) {
  std::vector<u8> r(usize{blocks} * 16);
  std::memcpy(r.data() + usize{at} * 16 + 4, &y, 4);
  return r;
}

int g_console = 0;
u64 title_block(void*, u64 size) { return size + 1; }

}  // namespace

TEST(gpu_bvh_packed_indices_len) {
  const std::vector<u8> within = records(100, 30, 0x1234);
  CK(bv::packed_indices_len(100, 50, within) == 12 + 16 * 100 + 4 * 50 + 2 * 0x1234 + 256 + 4);
  const std::vector<u8> past = records(5000, 4500, 0xFFFF);
  CK(bv::packed_indices_len(5000, 10000, past) == 251342);
  // No records read: the format's maximum placement.
  CK(bv::packed_indices_len(3, 1, {}) == 12 + 16 * 3 + 4 + 2 * 0x1FFFF + 256 + 4);
}

TEST(gpu_bvh_structure_view_and_fallbacks) {
  const bv::BvhCalls saved = bv::bvh_calls();
  bv::detail::reset_for_tests();
  bv::BvhCalls c;
  c.console_prebuild = [](usize function, usize, const u8*, const u8*, u8*) { g_console = static_cast<int>(function); };
  bv::set_bvh_calls(c);
  std::array<u32, 10> d{};
  d[1] = 11;
  d[4] = 0x1000;
  const ds::View v = ds::Shader{1, d};
  CK(!bv::structure_view(v).has_value());
  bv::now_hooked(7);
  CK(bv::hooked());
  CK(bv::structure_view(v) == std::optional<u64>(0x1000));
  d[4] = 0;
  CK(!bv::structure_view(ds::View(ds::Shader{1, d})).has_value());
  d[4] = 0x1000;
  d[1] = 10;
  CK(!bv::structure_view(ds::View(ds::Shader{1, d})).has_value());
  CK(!bv::structure_view(ds::View(ds::Unordered{1, 0, d})).has_value());
  // Without rt.rs: the DLL's prebuild, the title's block, its free; no arena: nothing handed out.
  bv::prebuild(0, nullptr, nullptr, nullptr);
  CK(g_console == 7);
  CK(bv::structure_block(16, nullptr, title_block) == 17);
  CK(bv::structure_freed(0x40));
  CK(bv::handed_out(0x40) == 0);
  CK(!bv::in_arena(0x40));
  CK(bv::rehydrate(0, 0, 0, nullptr, nullptr) == 0);
  bv::set_bvh_calls(saved);
  bv::detail::reset_for_tests();
}
