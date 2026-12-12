// copyback/readbacks.rs (copyback.h readbacks): Writes' joining, the objects' naming, a lock's close against title
// memory, and the calls table put back. Copies and landings are refdiffed (gpu-copyback-readbacks).
#include "larp/gpu/copyback.h"

#include <span>
#include <utility>
#include <vector>

#include "check.h"

using namespace larp;
namespace rbs = larp::gpu::copyback::readbacks;

#define CK(...) CHECK((__VA_ARGS__))

namespace {
u8 g_byte = 7;
bool g_written = false;
}  // namespace

TEST(gpu_copyback_readbacks_writes_join) {
  rbs::Writes w;
  w.insert(10, 20);
  w.insert(30, 40);
  w.insert(0, 5);
  CK(w.ranges == std::vector<std::pair<usize, usize>>{{0, 5}, {10, 20}, {30, 40}});
  w.insert(20, 30);  // touching both: one
  CK(w.ranges == std::vector<std::pair<usize, usize>>{{0, 5}, {10, 40}});
  w.insert(2, 12);
  CK(w.ranges == std::vector<std::pair<usize, usize>>{{0, 40}});
  w.insert(50, 50);
  CK(w.ranges == std::vector<std::pair<usize, usize>>{{0, 40}, {50, 50}});
}

TEST(gpu_copyback_readbacks_objects_and_close) {
  const rbs::ReadbacksCalls saved = rbs::readbacks_calls();
  rbs::ReadbacksCalls c;
  c.read_title = [](usize, std::span<u8> into) {
    for (u8& b : into) b = g_byte;
    return true;
  };
  c.readback_written = [](u64) { return g_written; };
  c.frame_current = [] { return u64{5}; };
  c.debug = [](std::string_view) {};
  c.warn = [](std::string_view) {};
  rbs::set_readbacks_calls(c);
  rbs::detail::reset_readbacks();
  const u64 over = rbs::ever(5), closes = rbs::ever(26), unchanged = rbs::ever(27), cpu = rbs::ever(28);
  const u64 no_copy = rbs::ever(31), never = rbs::ever(24), released = rbs::ever(4);
  rbs::created(0x1000, 0x100, false);
  rbs::created(0x1080, 0x100, true);  // over the first: it goes
  CK(rbs::ever(5) == over + 1);
  CK(rbs::at(0x1000) == nullptr && rbs::at(0x1080) != nullptr);
  CK(rbs::of(0x1080, 0x100) != nullptr && rbs::of(0x1080, 0x80) == nullptr);
  auto rb = rbs::at(0x1080);
  rbs::closing(*rb);  // title memory as the creation left it
  CK(rbs::ever(26) == closes + 1 && rbs::ever(27) == unchanged + 1);
  g_byte = 9;  // a CPU write
  rbs::closing(*rb);
  CK(rbs::ever(28) == cpu + 1 && rbs::ever(31) == no_copy + 1);
  const std::vector<u8> up(0x100, 9);
  rbs::sent_up(*rb, up);  // what went up is what is there
  rbs::closing(*rb);
  CK(rbs::ever(27) == unchanged + 2);
  rbs::locked(*rb, true);
  CK(rbs::ever(24) == never + 1);
  CK(rbs::released(0x1080) && !rbs::released(0x1080) && rbs::ever(4) == released + 1);
  rb.reset();
  rbs::detail::reset_readbacks();
  g_byte = 7;
  rbs::set_readbacks_calls(saved);
  CK(rbs::readbacks_calls().read_title == saved.read_title && rbs::readbacks_calls().map == saved.map);
}
