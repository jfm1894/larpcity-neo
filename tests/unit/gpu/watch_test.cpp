// watch.rs (gpu/watch.h, watch-1): the range algebra (watch.rs's own tests' cases), read_only_why with the
// guards' lock held elsewhere, and the waits the refdiff cannot take on one thread: a read in place waits for a
// change of mapping over its bytes, a change for the reads over its bytes, and the gap handler for the change.
#include <atomic>
#include <set>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/gpu/watch.h"

using namespace larp;
namespace gw = larp::gpu::watch;

#define CK(...) CHECK((__VA_ARGS__))

TEST(watch_ahead_runs_normalized_inserted_and_covered) {
  std::vector<gw::Run> a{{10, 12}, {1, 3}, {3, 5}, {20, 25}, {11, 15}};
  gw::normalize_ahead(a);
  CK(a == std::vector<gw::Run>{{1, 5}, {10, 15}, {20, 25}});
  CK(gw::ahead_covers(a, 1, 5) && gw::ahead_covers(a, 11, 14) && !gw::ahead_covers(a, 4, 6));
  CK(!gw::ahead_covers(a, 0, 1) && gw::ahead_covers(a, 20, 20) && !gw::ahead_covers(a, 25, 26));
  gw::insert_ahead_run(a, 5, 10);
  CK(a == std::vector<gw::Run>{{1, 15}, {20, 25}});
  gw::insert_ahead_run(a, 30, 31);
  gw::insert_ahead_run(a, 16, 17);
  gw::insert_ahead_run(a, 7, 7);
  CK(a == std::vector<gw::Run>{{1, 15}, {16, 17}, {20, 25}, {30, 31}});
  gw::insert_ahead_run(a, 0, 40);
  CK(a == std::vector<gw::Run>{{0, 40}});
}

TEST(watch_ask_once_uncovered_asks_each_page_run_once) {
  std::vector<gw::Run> ahead{{0, 2}};
  const usize P = gw::kPage;
  const std::vector<gw::Run> ranges{{P, 2 * P}, {4 * P, 6 * P}, {4 * P + 1, 5 * P}, {9 * P, 10 * P}, {7 * P, 7 * P},
                                    {12 * P, 13 * P}};
  u32 asks = 0;
  const auto added = gw::ask_once_uncovered(
      ahead, ranges, [](usize first) { return first == 9; },
      [&](usize first, usize) {
        ++asks;
        return first != 12;
      });
  CK(asks == 2u);
  CK(added == std::vector<gw::Run>{{4, 6}});
  CK(ahead == std::vector<gw::Run>{{0, 2}, {4, 6}});
}

TEST(watch_first_missing_and_missing_runs) {
  const std::set<usize> s{2, 3, 4, 7, 9};
  CK(gw::first_missing(s, 2, 10) == 5u && gw::first_missing(s, 2, 5) == 5u && gw::first_missing(s, 0, 4) == 0u);
  CK(gw::first_missing(s, 6, 6) == 6u);
  CK(gw::missing_runs(s, 0, 11) == std::vector<gw::Run>{{0, 2}, {5, 7}, {8, 9}, {10, 11}});
  CK(gw::missing_runs(s, 2, 5).empty() && gw::missing_runs(s, 5, 5).empty());
}

TEST(watch_read_only_why_with_the_guards_lock_held) {
  gw::detail::reset_for_tests();
  std::atomic<int> got{-1};
  {
    gw::detail::GuardsHeld held;
    std::thread t([&] { got = gw::read_only_why(0x10000, 16); });
    t.join();
  }
  CK(got.load() == 1);
  CK(gw::read_only_why(0x10000, 16) == 3 && gw::read_only_why(0x10000, 0) == 3);
}

TEST(watch_reads_and_changes_wait_for_each_other) {
  gw::detail::reset_for_tests();
  const gw::WatchCalls before = gw::watch_calls();
  gw::set_watch_calls({});
  // A change waits for the read over its bytes; a read waits for the change.
  const u64 read = gw::title_memory_reading(0x1000, 0x2000);
  std::atomic<int> step{0};
  std::thread changer([&] {
    const u64 change = gw::title_memory_remapping(0x2000, 0x100);
    step = 1;
    // Until the read over it and the gap handler both wait.
    while (gw::detail::spans_waiting() < 2) std::this_thread::yield();
    step = 2;
    gw::title_memory_remapping_done(change);
  });
  while (gw::detail::spans_waiting() < 1) std::this_thread::yield();
  CK(step.load() == 0);
  CK(!gw::title_memory_reading_now(0x2050, 1).has_value());  // the change waits: no read begins over it
  CK(gw::title_memory_reading_now(0x4000, 1).has_value());
  gw::title_memory_read_done(read);
  while (step.load() == 0) std::this_thread::yield();
  // The change is under way: a read over it waits until it ends; the gap handler on another thread too.
  std::atomic<i32> gap{0};
  std::thread faulting([&] { gap = gw::on_gap(gw::kAccessViolation, 2, 0, 0x2010); });
  const u64 again = gw::title_memory_reading(0x2000, 1);
  CK(step.load() == 2);
  faulting.join();
  CK(gap.load() == gw::kContinueExecution && gw::g_view_calls[6].load() == 1u);
  gw::title_memory_read_done(again);
  changer.join();
  CK(gw::g_remaps[0].load() == 1u);
  // The hooks' forms: ended by their range.
  gw::reading_by_range(0x8000, 16);
  gw::read_done_by_range(0x8000, 16);
  gw::read_done_by_range(0x8000, 16);
  gw::remapping_by_range(0x8000, 16);
  CK(!gw::reading_now_by_range(0x8008, 1));
  gw::remapping_done_by_range(0x8000, 16);
  CK(gw::reading_now_by_range(0x8008, 1));
  gw::read_done_by_range(0x8008, 1);
  gw::set_watch_calls(before);
  gw::detail::reset_for_tests();
}
