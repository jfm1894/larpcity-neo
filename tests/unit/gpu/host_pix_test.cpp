// pix/events.rs's QueueEventStack (pix_events.h; the Rust's own tests: interleaved owners, one owner's overflow taken
// in without popping its scopes, the overflow-owner cap) and host.rs's queue PIX events (host_pix.h) on stand-in host
// queues; fill_pix_hooks sets only its four entries. Tables and stacks are put back.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_pix.h"

#include <format>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/queue.h"

using namespace larp;
namespace gp = larp::gpu;
namespace ho = larp::gpu::host;
using gp::pix::BeginOutcome;

namespace {
std::vector<std::pair<char, std::string>> g_ops;
const gp::pix::QueueEventStack::EmitBegin kBegin = [](std::string_view n) { g_ops.emplace_back('B', std::string(n)); };
const gp::pix::QueueEventStack::EmitEnd kEnd = [] { g_ops.emplace_back('E', std::string()); };
using Ops = std::vector<std::pair<char, std::string>>;
}  // namespace

TEST(gpu_pix_events_interleaved_owners) {
  gp::pix::QueueEventStack s;
  g_ops.clear();
  CHECK(s.begin(1, "A", kBegin) == BeginOutcome::Pushed);
  CHECK(s.begin(2, "B", kBegin) == BeginOutcome::Pushed);
  CHECK(s.end(1, kBegin, kEnd));
  CHECK(g_ops == (Ops{{'B', "A"}, {'B', "B"}, {'E', ""}, {'E', ""}, {'B', "B"}}));
  CHECK(s.entries().size() == 1);
  g_ops.clear();
  CHECK(s.begin(2, "C", kBegin) == BeginOutcome::Pushed);
  CHECK(s.begin(1, "D", kBegin) == BeginOutcome::Pushed);
  CHECK(s.drop_owner(2, kBegin, kEnd) == 2);
  CHECK(g_ops == (Ops{{'B', "C"}, {'B', "D"}, {'E', ""}, {'E', ""}, {'E', ""}, {'B', "D"}}));
  CHECK(s.entries().size() == 1);
  g_ops.clear();
  CHECK(!s.end(99, kBegin, kEnd) && g_ops.empty());
  CHECK(s.drop_owner(1, kBegin, kEnd) == 1 && s.entries().empty());
  CHECK(g_ops == (Ops{{'E', ""}}));
}

TEST(gpu_pix_events_overflow) {
  gp::pix::QueueEventStack s;
  g_ops.clear();
  for (usize i = 0; i < gp::pix::kMaxQueueEventDepth; ++i)
    CHECK(s.begin(1, std::format("scope-{}", i), kBegin) == BeginOutcome::Pushed);
  CHECK(s.begin(1, "over-1", kBegin) == BeginOutcome::Overflowed);
  CHECK(s.begin(1, "over-2", kBegin) == BeginOutcome::Overflowed);
  CHECK(g_ops.size() == gp::pix::kMaxQueueEventDepth && s.overflow() == (std::vector<std::pair<u64, u32>>{{1, 2}}));
  CHECK(s.end(1, kBegin, kEnd) && s.end(1, kBegin, kEnd) && s.overflow().empty());
  CHECK(s.entries().size() == gp::pix::kMaxQueueEventDepth && s.entries().back().second == "scope-1023");
  CHECK(s.end(1, kBegin, kEnd) && s.entries().back().second == "scope-1022");
  // The overflow-owner cap.
  CHECK(s.begin(2, "x", kBegin) == BeginOutcome::Pushed);
  for (u64 owner = 10'000; owner < 10'000 + gp::pix::kMaxQueueOverflowOwners; ++owner)
    CHECK(s.begin(owner, "over", kBegin) == BeginOutcome::Overflowed);
  const BeginOutcome o = s.begin(99'999, "cap", kBegin);
  CHECK(o == BeginOutcome::Dropped && !gp::pix::is_tracked(o) && !s.end(99'999, kBegin, kEnd));
  CHECK(s.drop_owner(10'000, kBegin, kEnd) == 0);
  CHECK(s.overflow().size() == gp::pix::kMaxQueueOverflowOwners - 1);
  CHECK(s.overflow().front().first == 10'000 + gp::pix::kMaxQueueOverflowOwners - 1);  // swap_remove
}

TEST(gpu_host_pix_queue_events) {
  const ho::PixQueueCalls saved = ho::pix_queue_calls();
  ho::PixQueueCalls k;
  k.begin_event = [](void* queue, std::span<const char16_t> wide) {
    g_ops.emplace_back('B', std::format("{} {}", reinterpret_cast<usize>(queue), wide.size()));
  };
  k.end_event = [](void* queue) { g_ops.emplace_back('E', std::format("{}", reinterpret_cast<usize>(queue))); };
  ho::set_pix_queue_calls(k);
  ho::detail::reset_queue_pix_for_tests();
  ho::Host host;
  host.queues = {reinterpret_cast<void*>(usize{2}), reinterpret_cast<void*>(usize{3})};
  g_ops.clear();
  CHECK(ho::queue_pix_begin_event(host, 2, 7, "ab") == BeginOutcome::Pushed);  // compute: queue 3, "ab" + NUL
  CHECK(ho::queue_pix_begin_event(host, 0, 7, std::string_view("a\0b", 3)) == BeginOutcome::Pushed);
  ho::queue_pix_end_event(host, 2, 7);
  ho::queue_pix_drop_owner(host, 0, 7);
  CHECK(g_ops == (Ops{{'B', "3 3"}, {'B', "2 3"}, {'E', "3"}, {'E', "2"}}));
  CHECK(ho::queue_pix_events(0).entries().empty() && ho::queue_pix_events(1).entries().empty());
  host.queues = {};
  ho::set_pix_queue_calls(saved);
}

TEST(gpu_host_pix_fill_hooks) {
  const gp::queue::QueueHooks q = gp::queue::queue_hooks();
  ho::fill_pix_hooks();
  const gp::queue::QueueHooks now = gp::queue::queue_hooks();
  CHECK(now.host_queue_pix_begin_event != nullptr && now.host_queue_pix_end_event != nullptr);
  CHECK(now.host_queue_pix_drop_owner != nullptr && now.host_queue_pix_set_marker != nullptr);
  CHECK(now.host_execute == q.host_execute && now.host_late == q.host_late);
  gp::queue::set_queue_hooks(q);
}
