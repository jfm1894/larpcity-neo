// made (gpu-host-g4) on stand-in calls: sites counted by kind and place, the line most made first (ties in key
// order), the 16 most, a site's short place, no frames; the line taking what it said; fill_made_hooks setting its
// entries and keeping the others. Every table is put back.
#include "larp/gpu/made.h"

#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/allocators.h"
#include "larp/gpu/heaps.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_lists.h"
#include "larp/gpu/host_scratch.h"
#include "larp/gpu/rt_ready.h"
#include "larp/gpu/texheap.h"

using namespace larp;
namespace md = larp::gpu::made;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_said;

struct Scope {
  md::MadeCalls saved = md::made_calls();
  Scope() {
    md::set_made_calls(md::MadeCalls{[] { return std::array<u64, 5>{1, 2, 3, 4, 5}; },
                                     [](const std::string& t) { g_said.push_back(t); }});
    md::detail::reset();
    g_said.clear();
  }
  ~Scope() {
    md::detail::reset();
    md::set_made_calls(saved);
  }
};

}  // namespace

TEST(gpu_made_line) {
  Scope scope;
  md::at("list", 0, "src\\host.rs", 10, 1);
  md::at("list", 0, "src\\host.rs", 10, 1);
  md::at("upload buffer", 2048, "a/b/host.rs", 20, 1);
  md::at("upload buffer", 1024, "a/b/host.rs", 20, 1);
  md::at("heap", 1 << 20, "heaps.rs", 5, 1);
  md::log(2.0);
  REQUIRE(g_said.size() == 1);
  CK(g_said[0] ==
     "host objects made a frame: 2.5 (0.53 MB) at 3 places: list at host.rs:10 1.00 (0 KiB each), upload buffer at "
     "host.rs:20 1.00 (2 KiB each), heap at heaps.rs:5 0.50 (1024 KiB each); buffers placed in heaps of ours since "
     "the start: 1 (2 given back, 3 whose piece is lost), in 4 heaps (5 released since the start)");
  // Taken: the next line has none.
  md::log(1.0);
  CK(g_said[1].starts_with("host objects made a frame: 0.0 (0.00 MB) at 0 places: ;"));
  // No frames: as the Rust's division says it.
  md::at("list", 0, "", 1, 1);
  md::log(0.0);
  CK(g_said[2].starts_with("host objects made a frame: inf (NaN MB) at 1 places: list at :1 inf (0 KiB each);"));
}

TEST(gpu_made_sixteen_most) {
  Scope scope;
  for (u32 i = 0; i < 20; ++i) {
    for (u32 k = 0; k <= i; ++k) md::at("x", 0, "f.rs", i, 0);
  }
  md::log(1.0);
  REQUIRE(g_said.size() == 1);
  CK(g_said[0].find("at 20 places: x at f.rs:19 20.00") != std::string::npos);
  CK(g_said[0].find("f.rs:4 5.00") != std::string::npos && g_said[0].find("f.rs:3 ") == std::string::npos);
}

TEST(gpu_made_fill_hooks) {
  const auto a = gpu::allocators::allocators_hooks();
  const auto h = gpu::heaps::heaps_hooks();
  const auto t = gpu::texheap::texheap_hooks();
  const auto b = gpu::host::buffer_calls();
  const auto s = gpu::host::scratch_calls();
  const auto l = gpu::host::lists_calls();
  const auto r = gpu::rt::ready_calls();
  md::fill_made_hooks();
  CK(gpu::allocators::allocators_hooks().made_at != nullptr && gpu::heaps::heaps_hooks().made_at != nullptr);
  CK(gpu::texheap::texheap_hooks().made_at != nullptr && gpu::host::buffer_calls().made_at != nullptr);
  CK(gpu::host::scratch_calls().made_at != nullptr && gpu::host::lists_calls().made_at != nullptr);
  CK(gpu::rt::ready_calls().made_at != nullptr);
  CK(gpu::host::lists_calls().create == l.create);
  {
    Scope scope;
    gpu::host::lists_calls().made_at("list", 0);
    gpu::rt::ready_calls().made_at("rt", 4096);
    gpu::heaps::heaps_hooks().made_at("heap", 0, std::source_location::current());
    md::log(1.0);
    CK(g_said[0].find("list at host_lists:0 1.00") != std::string::npos);
    CK(g_said[0].find("rt at rt_ready:0 1.00 (4 KiB each)") != std::string::npos);
    CK(g_said[0].find("heap at made_test.cpp:") != std::string::npos);
  }
  gpu::allocators::set_allocators_hooks(a);
  gpu::heaps::set_heaps_hooks(h);
  gpu::texheap::set_texheap_hooks(t);
  gpu::host::set_buffer_calls(b);
  gpu::host::set_scratch_calls(s);
  gpu::host::set_lists_calls(l);
  gpu::rt::set_ready_calls(r);
}
