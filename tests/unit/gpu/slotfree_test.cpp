// queues.rs and slotfree.rs (gpu-mods-c-1): the one-queue flag, the host queues' names, and the wait of a freed view
// slot (stamped kFrames frames after its free, pushed once the submissions started by then have finished; the oldest
// pushed early past kLimit). The module's calls are refdiffed as gpu-queues-slotfree.
#include "larp/gpu/slotfree.h"

#include <string_view>

#include "check.h"
#include "larp/gpu/queues.h"

using namespace larp;
namespace qs = larp::gpu::queues;
namespace sf = larp::gpu::slotfree;

#define CK(...) CHECK((__VA_ARGS__))

TEST(gpu_queues_one_queue_flag_trims_unicode_white_space) {
  CK(qs::parse_one_queue("1"));
  CK(qs::parse_one_queue(" \t1\r\n"));
  CK(qs::parse_one_queue("\xE3\x80\x80" "1\xC2\xA0"));
  CK(!qs::parse_one_queue(std::nullopt));
  CK(!qs::parse_one_queue("\xE2\x80\x8B" "1"));  // a zero-width space is no white space
  CK(!qs::parse_one_queue("11"));
  CK(!qs::parse_one_queue(""));
  CK(qs::other(qs::kGraphics) == qs::kCompute && qs::other(qs::kCompute) == qs::kGraphics);
  CK(std::string_view(qs::name(qs::kCompute)) == "compute" && std::string_view(qs::name(qs::kGraphics)) == "graphics");
  CK(qs::for_kind(0) == qs::kGraphics);
}

TEST(gpu_slotfree_a_slot_waits_three_frames_and_its_submissions) {
  sf::detail::Queue q;
  q.push(0x10, 5);
  q.push(0x20, 6);
  auto r = q.take_ready(7, 40, 40);  // not three frames since either
  CK(r.slots.empty() && q.stamped == 0);
  r = q.take_ready(8, 41, 40);  // the first stamped with 41, not finished
  CK(r.slots.empty() && q.stamped == 1 && q.entries[0].stamp == 41);
  r = q.take_ready(9, 45, 41);  // the first goes; the second stamped with 45
  CK(r.slots.size() == 1 && r.slots[0] == 0x10 && r.waited_frames == 4 && r.early == 0);
  CK(q.stamped == 1 && q.entries[0].stamp == 45);
  r = q.take_ready(9, 50, 45);
  CK(r.slots.size() == 1 && r.slots[0] == 0x20 && q.entries.empty() && q.stamped == 0);
}

TEST(gpu_slotfree_past_the_limit_the_oldest_go_early) {
  sf::detail::Queue q;
  for (u64 i = 0; i < sf::kLimit + 3; ++i) q.push(i, 0);
  const auto r = q.take_ready(1, 0, 0);
  CK(r.slots.size() == 3 && r.early == 3 && r.slots[2] == 2 && q.entries.size() == sf::kLimit);
  // A started count of 0 stamps 1.
  const auto s = q.take_ready(3, 0, 0);
  CK(s.slots.empty() && q.stamped == sf::kLimit && q.entries[0].stamp == 1);
}
