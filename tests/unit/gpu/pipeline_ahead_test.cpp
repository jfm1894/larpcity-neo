// Neo patch common/0001 (pipelines ahead), gpu/pipeline_ahead.h: the Rust's own tests of pipeline/make/ahead.rs
// (pipeline::make::ahead::tests, 11 tests). The refdiff mode gpu-pipeline-ahead runs the deciding parts against
// the Rust's lines.
#include <optional>
#include <string_view>

#include "check.h"
#include "larp/gpu/pipeline_ahead.h"

namespace ahead = larp::gpu::pipeline::make::ahead;
namespace ad = larp::gpu::pipeline::make::ahead::detail;
using larp::u64;
using larp::gpu::pipeline::make::kDrawnLowCommitHeadroomBytes;

TEST(gpu_pipeline_ahead_the_budget_follows_the_pcs_memory_and_a_named_one_wins) {
  // Sold with 16, 32 and 64 GiB (each reports one less).
  CHECK(ad::budget_mib_for(15, std::nullopt) == 0);
  CHECK(ad::budget_mib_for(16, std::nullopt) == 0);
  CHECK(ad::budget_mib_for(31, std::nullopt) == 960);
  CHECK(ad::budget_mib_for(63, std::nullopt) == 3008);
  CHECK(ad::budget_mib_for(255, std::nullopt) == ad::kMostDefaultMib);
  CHECK(ad::budget_mib_for(std::nullopt, std::nullopt) == 0);
  CHECK(ad::budget_mib_for(15, 600) == 600);
  CHECK(ad::budget_mib_for(63, 0) == 0);
}

TEST(gpu_pipeline_ahead_five_thousand_kept_are_about_six_hundred_megabytes) {
  CHECK(ad::cap_for(0) == 0);
  CHECK(ad::cap_for(625) == 5000);
  CHECK(ad::cap_for(960) == 7680);
}

TEST(gpu_pipeline_ahead_only_this_modules_threads_keep_and_only_graphics_under_the_commit_guard) {
  CHECK(ad::keeps_for(true, false, false));
  CHECK(!ad::keeps_for(false, false, false));
  CHECK(!ad::keeps_for(true, true, false));
  CHECK(!ad::keeps_for(true, false, true));
  // Any other thread (a worker, a title thread): the release's choice stands.
  CHECK(!ahead::keeps(false, false));
}

TEST(gpu_pipeline_ahead_a_candidate_is_a_released_graphics_pipeline_nothing_asked_for) {
  CHECK(ad::candidate(false, false, false, true, false, true));
  CHECK(!ad::candidate(true, false, false, true, false, true));   // compute pipelines are kept by the release
  CHECK(!ad::candidate(false, true, false, true, false, true));   // quad mask variants are the release's
  CHECK(!ad::candidate(false, false, true, true, false, true));   // made already
  CHECK(!ad::candidate(false, false, false, false, false, true));  // no blob known: it would be a compile
  CHECK(!ad::candidate(false, false, false, true, true, true));   // a draw asked: the waiting path has it
  CHECK(!ad::candidate(false, false, false, true, false, false));  // queued or being made
}

TEST(gpu_pipeline_ahead_candidates_that_share_a_pixel_program_come_first) {
  CHECK(ad::tier(true, true) < ad::tier(false, true));
  CHECK(ad::tier(false, true) < ad::tier(false, false));
  CHECK(ad::tier(true, false) == 0);
}

TEST(gpu_pipeline_ahead_the_threads_stand_back_for_the_title) {
  CHECK(!ad::stands_back(false, 0, 0));
  CHECK(ad::stands_back(true, 0, 0));
  CHECK(ad::stands_back(false, 1, 0));
  CHECK(ad::stands_back(false, 0, 3));
}

TEST(gpu_pipeline_ahead_a_miss_goes_to_a_worker_only_in_play_with_one_idle) {
  CHECK(ad::miss_to_worker_for(true, false, false, 0, 9));
  CHECK(!ad::miss_to_worker_for(false, false, false, 0, 9));  // off by default
  CHECK(!ad::miss_to_worker_for(true, true, false, 0, 9));    // compute stays with the thread that asks
  CHECK(!ad::miss_to_worker_for(true, false, true, 0, 9));    // at the menu every draw waits anyway
  CHECK(!ad::miss_to_worker_for(true, false, false, 9, 9));   // no idle worker: made here, as the release
}

TEST(gpu_pipeline_ahead_the_commit_guard_lifts_two_gib_past_its_floor) {
  CHECK(!ad::resumes(kDrawnLowCommitHeadroomBytes));
  CHECK(!ad::resumes(kDrawnLowCommitHeadroomBytes + ad::kResumeMargin - 1));
  CHECK(ad::resumes(kDrawnLowCommitHeadroomBytes + ad::kResumeMargin));
}

TEST(gpu_pipeline_ahead_the_measured_growth_ends_the_making_too) {
  const auto mib = [](u64 n) { return n << 20; };
  CHECK(!ad::grown_past(mib(8083), mib(8083 + 959), 960));
  CHECK(ad::grown_past(mib(8083), mib(8083 + 960), 960));
  CHECK(ad::grown_past(mib(8083), mib(9736), 960));
  // Less than at the start, not known now, or not known at the start: the count alone decides.
  CHECK(!ad::grown_past(mib(8083), mib(7000), 960));
  CHECK(!ad::grown_past(mib(8083), std::nullopt, 960));
  CHECK(!ad::grown_past(0, mib(9736), 960));
}

TEST(gpu_pipeline_ahead_the_growth_stop_caps_the_memory_at_the_budget) {
  // The first measured start: 7,680 pipelines took 1,653 MB under a budget of 960 MB.
  u64 each = (u64{1653} << 20) / 7680;
  u64 budget_mib = 960;  // (not constants: C4127)
  u64 threads = 4;
  u64 budget = budget_mib << 20;
  u64 at_start = u64{8083} << 20;
  u64 cap = ad::cap_for(budget_mib);
  // The loop of `run`: one made, and every kCheckEvery the growth is looked at.
  u64 made = 0;
  bool stopped = false;
  while (made < cap && !stopped) {
    made += 1;
    if (made % ad::kCheckEvery == 0) stopped = ad::grown_past(at_start, at_start + made * each, budget_mib);
  }
  CHECK(stopped && made < cap);  // the growth ends it, before the count does
  const u64 grown = made * each;
  CHECK(grown >= budget);
  // Past the budget by less than what every thread makes between two looks.
  CHECK(grown - budget < ad::kCheckEvery * each * threads);
  // By the count alone it was 1.7 times the budget.
  CHECK(cap * each > budget * 17 / 10);
}

TEST(gpu_pipeline_ahead_two_threads_unless_named) {
  std::optional<std::string_view> unset;  // (not a constant: C4127)
  CHECK(ad::threads_for(unset) == 2);
  CHECK(ad::threads_for("1") == 1);
  CHECK(ad::threads_for(" 9 ") == 4);
  CHECK(ad::threads_for("0") == 1);
  CHECK(ad::threads_for("x") == 2);
}

// Off by default: with the switch unset nothing is started and no miss leaves the title's thread.
TEST(gpu_pipeline_ahead_off_by_default) {
  CHECK(!ahead::on());
}
