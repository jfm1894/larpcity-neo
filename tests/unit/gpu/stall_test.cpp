// stall (gpu-host-g2) on stand-in calls: LARP_STALL_S's values (stall.rs's own test); a note and its end putting the
// slot back, nested; the tables' begin/end; the watching thread's step (said at the time and at three times it, the
// stacks at the second, a new frame starting over); the stall said with the file and the queues; the stacks once;
// fill_stall_hooks setting its entries and keeping the others. Every table is put back.
#include "larp/gpu/stall.h"

#include <format>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/host_land.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/shadow_copy.h"

using namespace larp;
namespace st = larp::gpu::stall;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_said;
u64 g_clock = 0;
u64 g_frame = 0;
bool g_dir = false;

st::StallCalls calls() {
  st::StallCalls c;
  c.now_ms = [] { return g_clock; };
  c.thread_id = [] { return u32{4242}; };
  c.name_of = [](u32 t) { return std::format("n{}", t); };
  c.frame_current = [] { return g_frame; };
  c.host_tick = [] { g_said.push_back("tick"); };
  c.submitting_now = []() -> std::string { return "sub"; };
  c.held_report = []() -> std::vector<std::string> { return {"q1"}; };
  c.data_dir = []() -> std::optional<std::string> {
    if (!g_dir) return std::nullopt;
    return std::string("X");
  };
  c.append_file = [](const std::string& dir, const std::vector<std::string>& lines) {
    g_said.push_back(std::format("file {} {}", dir, lines.size()));
    return true;
  };
  c.stall_s = []() -> std::optional<std::string> { return std::string(" 20 "); };
  c.warn = [](const std::string& text) { g_said.push_back(text); };
  c.spawn = [](void (*)()) { g_said.push_back("spawn"); };
  c.sleep_ms = [](u32) {};
  return c;
}

struct Scope {
  st::StallCalls saved = st::stall_calls();
  Scope() {
    st::set_stall_calls(calls());
    g_said.clear();
    g_dir = false;
    st::detail::set_coarse(0);
  }
  ~Scope() {
    st::detail::set_coarse(0);
    st::set_stall_calls(saved);
  }
};

// This thread's slot, as dump has it ("thread:what:arg:since").
std::string mine() {
  const std::string d = st::detail::dump(1);
  const usize a = d.find(' ', 8) + 1;
  return d.substr(a, d.find(' ', a) - a);
}

}  // namespace

TEST(gpu_stall_parse_stall_s) {
  CK(st::parse_stall_s(std::nullopt) == 20);
  CK(st::parse_stall_s("30") == 30);
  CK(st::parse_stall_s(" 30 ") == 30);
  CK(st::parse_stall_s("0 ") == 0);
  CK(st::parse_stall_s("soon") == 20);
  CK(st::parse_stall_s("-1") == 20);
  CK(st::parse_stall_s("+5") == 5 && st::parse_stall_s("+") == 20 && st::parse_stall_s("") == 20);
  CK(st::parse_stall_s("18446744073709551615") == 18446744073709551615ull);
  CK(st::parse_stall_s("18446744073709551616") == 20);
}

TEST(gpu_stall_notes_put_back) {
  Scope scope;
  g_clock = 500;
  {
    st::Noted a = st::doing(st::Doing::CardWait, 0x10);
    CK(mine() == "4242:7:10:500");
    st::detail::set_coarse(900);
    {
      st::Noted b = st::doing(st::Doing::LineWait, 3);
      CK(mine() == "4242:8:3:900");
    }
    CK(mine() == "4242:7:10:500");
  }
  CK(mine() == "4242:0:0:0");
  // The tables' begin and end: a stack of the thread's; an end with none kept does nothing.
  st::doing_begin(st::Doing::Idle, 0);
  st::doing_begin(st::Doing::PipelineMake, 9);
  CK(mine() == "4242:11:9:900");
  st::doing_end();
  CK(mine() == "4242:1:0:900");
  st::doing_end();
  st::doing_end();
  CK(mine() == "4242:0:0:0");
  // A note kept for good.
  st::Noted kept = st::doing(st::Doing::Handler, 1);
  kept.forget();
  CK(mine() == "4242:6:1:900");
  {
    st::Noted none = st::doing(st::Doing::Nothing, 0);
  }
  CK(mine() == "4242:6:1:900");
  st::took(1);
  CK(st::detail::dump(0).ends_with(" 4242 900"));
}

TEST(gpu_stall_said) {
  Scope scope;
  g_clock = 10'000;
  st::detail::set_coarse(0);
  st::Noted a = st::doing(st::Doing::GuardsLock, 0x2a);
  g_clock = 10'250;
  g_dir = true;
  st::say("asked");
  REQUIRE(g_said.size() >= 4);
  CK(g_said[0] == "file X 3");
  CK(g_said[1].starts_with("stall: asked; sub; 1 threads of ours noted a wait (0 more idle); guards' lock free ("));
  CK(g_said[2] == "  stall: thread 4242 \"n4242\": GuardsLock at 0x2a for 250 ms");
  CK(g_said[3] == "  stall: q1");
  CK(st::name(st::Doing::PipelineWait) == "PipelineWait");
}

TEST(gpu_stall_watch_step) {
  Scope scope;
  g_clock = 0;
  g_frame = 5;
  st::Watch w{5, 0, 0};
  g_clock = 19'999;
  st::watch_step(w);
  CK(w.said == 0 && g_said == std::vector<std::string>{"tick"});
  g_clock = 20'000;
  g_said.clear();
  st::watch_step(w);
  CK(w.said == 1 && g_said.size() >= 2 && g_said[1].starts_with("stall: no frame begun for 20 s (frame 5); sub;"));
  g_said.clear();
  g_clock = 59'999;
  st::watch_step(w);
  CK(w.said == 1 && g_said.size() == 1);
  g_clock = 60'000;
  g_said.clear();
  st::watch_step(w);
  CK(w.said == 2 && g_said[1].starts_with("stall: no frame begun for 60 s (frame 5)"));
  // No stacks kept in this test binary: nothing more said for them.
  g_said.clear();
  g_clock = 600'000;
  st::watch_step(w);
  CK(w.said == 2 && g_said.size() == 1);
  // A new frame: over again.
  g_frame = 6;
  st::watch_step(w);
  CK(w.frame == 6 && w.since_ms == 600'000 && w.said == 0);
}

namespace {
int g_dumps = 0;
void dump_once() { ++g_dumps; }
void dump_other() { g_dumps += 100; }
}  // namespace

TEST(gpu_stall_stacks_once) {
  Scope scope;
  st::stacks("before any");
  CK(g_said.empty());
  st::stacks_with(&dump_once);
  st::stacks_with(&dump_other);
  st::stacks("still no frame");
  st::stacks("again");
  CK(g_dumps == 1 && g_said == std::vector<std::string>{"stall: still no frame; every thread's stack follows (said once)"});
}

TEST(gpu_stall_fill_hooks) {
  const gpu::frame::FrameHooks frame = gpu::frame::frame_hooks();
  const gpu::host::MemoryCalls memory = gpu::host::memory_calls();
  const gpu::host::LandCalls land = gpu::host::land_calls();
  const gpu::pipeline::PipelineHooks pipeline = gpu::pipeline::pipeline_hooks();
  const gpu::queue::QueueHooks queue = gpu::queue::queue_hooks();
  const gpu::host::ReportHooks report = gpu::host::report_hooks();
  const gpu::shadow::WideHooks wide = gpu::shadow::wide_hooks();
  st::fill_stall_hooks();
  CK(gpu::frame::frame_hooks().stall_start == &st::start && gpu::frame::frame_hooks().host_tick == frame.host_tick);
  CK(gpu::host::memory_calls().stall_doing != memory.stall_doing && gpu::host::memory_calls().read_process == memory.read_process);
  CK(gpu::host::land_calls().stall_done != land.stall_done && gpu::host::land_calls().frame_thread == land.frame_thread);
  CK(gpu::pipeline::pipeline_hooks().stall_doing != nullptr && gpu::pipeline::pipeline_hooks().host_device == pipeline.host_device);
  CK(gpu::queue::queue_hooks().stall_idle != nullptr && gpu::queue::queue_hooks().draw_drawn == queue.draw_drawn);
  CK(gpu::host::report_hooks().stall_idle != nullptr && gpu::host::report_hooks().log == report.log);
  CK(gpu::shadow::wide_hooks().stall_doing != nullptr && gpu::shadow::wide_hooks().frame_thread == wide.frame_thread);
  {
    Scope scope;
    const std::string before = mine();
    gpu::pipeline::pipeline_hooks().stall_doing(gpu::pipeline::Doing::PipelineWait, 77, true);
    CK(mine().starts_with("4242:10:4d:"));
    gpu::shadow::wide_hooks().stall_doing(gpu::shadow::WideDoing::WideWait, 3, true);
    CK(mine().starts_with("4242:9:3:"));
    gpu::shadow::wide_hooks().stall_doing(gpu::shadow::WideDoing::WideWait, 3, false);
    gpu::pipeline::pipeline_hooks().stall_doing(gpu::pipeline::Doing::PipelineWait, 77, false);
    CK(mine() == before);
  }
  gpu::frame::set_frame_hooks(frame);
  gpu::host::set_memory_calls(memory);
  gpu::host::set_land_calls(land);
  gpu::pipeline::set_pipeline_hooks(pipeline);
  gpu::queue::set_queue_hooks(queue);
  gpu::host::report_hooks() = report;
  gpu::shadow::set_wide_hooks(wide);
}
