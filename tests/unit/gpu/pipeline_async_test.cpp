// Patch upstream-open/0208 (async pipelines) in pipeline_make_win.cpp: the Rust's own tests of pipeline/make.rs's
// world_load_tests, LARP_ASYNC_PIPELINES' words, and `ready`'s default path (detail::ready_with) with fake waits.
// The refdiff mode gpu-pipeline-async runs the same against the Rust's lines.
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/host_meter.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/pipeline_parts.h"

namespace make = larp::gpu::pipeline::make;
using larp::u64;
using larp::gpu::pipeline::Shader;
using larp::gpu::pipeline::Shaders;

namespace {

struct Fresh {
  Fresh() {
    make::detail::set_phases_done(false);
    make::detail::forget_world_frames();
  }
  ~Fresh() {
    make::detail::set_phases_done(false);
    make::detail::forget_world_frames();
  }
};

struct Calls {
  bool opt_in = false;
  int* waited = nullptr;
  u64 frame() const { return 7; }
  void note_quad(const std::string&) const {}
  void note_drawn(const std::string&) const {}
  void start(const std::shared_ptr<make::Pending>&) const {}
  std::optional<std::chrono::milliseconds> wait_budget() const { return std::nullopt; }
  bool quad_variant_waits() const { return false; }
  bool async_pipelines_opt_in() const { return opt_in; }
  bool waits_for_all() const { return true; }
  void wait_budgeted(const std::shared_ptr<make::Pending>&, u64, std::chrono::milliseconds) const {}
  void wait_for(const std::shared_ptr<make::Pending>&, u64) const { ++*waited; }
  void wait(const std::shared_ptr<make::Pending>&, u64) const {}
  void wait_lasting(const std::shared_ptr<make::Pending>&, u64) const {}
};

std::shared_ptr<make::Pending> graphics(const char* pixel) {
  return std::make_shared<make::Pending>(
      Shaders{std::make_shared<Shader>("vertex", "1111111111111111", std::vector<larp::u8>{}),
              std::make_shared<Shader>("pixel", pixel, std::vector<larp::u8>{})},
      nullptr);
}

void load_world() {
  make::detail::set_phases_done(true);
  make::note_gameplay_frames(120);
}

}  // namespace

TEST(gpu_pipeline_async_world_loaded_resets_across_menu_and_world_reload) {
  const Fresh fresh;
  // Even >=120 high-draw frames before the phases are built must not unlock async skips.
  make::note_gameplay_frames(150);
  CHECK(!make::world_loaded());
  make::detail::set_phases_done(true);
  CHECK(make::world_loaded());
  make::note_non_gameplay_window();
  make::note_non_gameplay_window();
  CHECK(make::world_loaded());
  make::note_non_gameplay_window();
  CHECK(!make::world_loaded());
  make::note_gameplay_frames(60);
  CHECK(!make::world_loaded());
  make::note_gameplay_frames(60);
  CHECK(make::world_loaded());
}

TEST(gpu_pipeline_async_pending_non_lasting_pipeline_bounds_drops_unless_opted_in) {
  using make::detail::should_skip_wait_in_play;
  CHECK(!should_skip_wait_in_play(false, false, false, false));
  CHECK(!should_skip_wait_in_play(true, true, false, true));
  // Default: bounded to first miss (dropped_once == false), waits on second use.
  CHECK(should_skip_wait_in_play(false, true, false, false));
  CHECK(!should_skip_wait_in_play(false, true, true, false));
  // Opt-in (LARP_ASYNC_PIPELINES=1): allows repeated async misses while pending.
  CHECK(should_skip_wait_in_play(false, true, true, true));
}

TEST(gpu_pipeline_async_switch_words) {
  using make::detail::async_pipelines_asked;
  for (const char* v : {"1", " 1 ", "true", "TRUE", "Yes", "on", " On\t", "1\r\n"}) CHECK(async_pipelines_asked(v));
  CHECK(!async_pipelines_asked(std::nullopt));
  for (const char* v : {"", "0", "off", "no", "2", "yes!", "y"}) CHECK(!async_pipelines_asked(v));
}

TEST(gpu_pipeline_async_ready_drops_the_first_miss_in_play_by_default) {
  const Fresh fresh;
  int waited = 0;
  const auto p = graphics("2222222222222222");
  // Not loaded: waited for, as the release.
  CHECK(make::detail::ready_with(p, Calls{false, &waited}) == nullptr);
  CHECK(waited == 1 && !p->dropped_once.load());
  load_world();
  // Loaded, LARP_ASYNC_PIPELINES unset: the first miss is dropped (the patched Rust's default), the next waits.
  CHECK(make::detail::ready_with(p, Calls{false, &waited}) == nullptr);
  CHECK(waited == 1 && p->dropped_once.load());
  CHECK(make::detail::ready_with(p, Calls{false, &waited}) == nullptr);
  CHECK(waited == 2);
  // Opted in: every miss is dropped.
  CHECK(make::detail::ready_with(p, Calls{true, &waited}) == nullptr);
  CHECK(waited == 2);
  // A lasting one (the decoration bake) is always waited for.
  const auto bake = graphics("c0a7fe77b1862e10");
  CHECK(make::detail::ready_with(bake, Calls{true, &waited}) == nullptr);
  CHECK(waited == 3 && !bake->dropped_once.load());
}

// host::Side PipelineGameplayFrames / PipelineNonGameplayWindow: the real meter's side() feeds the counters, as
// host.rs's Meter calls pipeline::note_gameplay_frames / note_non_gameplay_window each second.
TEST(gpu_pipeline_async_meter_side_feeds_the_world_frames) {
  namespace ho = larp::gpu::host;
  const Fresh fresh;
  ho::set_meter_calls(ho::MeterCalls{});  // all real
  const auto side = ho::meter_calls().side;
  CHECK(side != nullptr);
  make::detail::set_phases_done(true);
  side(ho::Side::PipelineGameplayFrames, 119.0);
  CHECK(!make::world_loaded());
  side(ho::Side::PipelineGameplayFrames, 1.0);
  CHECK(make::world_loaded());
  for (int i = 0; i < 3; ++i) side(ho::Side::PipelineNonGameplayWindow, 0.0);
  CHECK(!make::world_loaded());
}
