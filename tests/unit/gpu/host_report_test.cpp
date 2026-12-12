// host.rs's report lines (gpu/host_report.h): host.rs's tests of the DRED markers, the busy share's words and the
// card memory line; its frame line test of the card's clock (the Rust drives a Meter, gpu-host-20a) adapted to
// card_clock_line alone; and tests of the removal context, the card's clock's state, the presents and fail_report.
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"

using namespace larp;
namespace ho = larp::gpu::host;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

bool has(std::string_view s, std::string_view part) { return s.find(part) != std::string_view::npos; }

std::vector<std::pair<Level, std::string>> g_lines;
u64 g_now = 0;
bool g_line_free = true;
std::optional<std::string> g_reason;
bool g_dred = false;
u32 g_slept = 0;
std::optional<std::string> g_vk;

// The report hooks as a test sets them, put back when it ends.
struct Hooks {
  ho::ReportHooks saved = ho::report_hooks();
  Hooks() {
    g_lines.clear();
    g_now = 0;
    g_line_free = true;
    g_reason.reset();
    g_dred = false;
    g_slept = 0;
    g_vk.reset();
    ho::ReportHooks& h = ho::report_hooks();
    h = {};
    h.log = [](Level level, std::string_view text) { g_lines.emplace_back(level, std::string(text)); };
    h.now = [] { return g_now; };
    h.removal_note = [] { return std::string("2 pipelines being made"); };
    h.line_flights = [] { return g_line_free; };
    h.vkd3d_config = [] { return g_vk; };
    h.sleep_s = [](u32 s) { g_slept += s; };
  }
  ~Hooks() { ho::report_hooks() = saved; }
  Hooks(const Hooks&) = delete;
  Hooks& operator=(const Hooks&) = delete;
};

void reset_counters() {
  ho::ReportCounters& c = ho::report_counters();
  for (auto& v : c.card_clock_us) v.store(0);
  for (auto& v : c.working) v.store(0);
  for (auto& v : c.card_clock_watched) v.store(false);
  c.removal_said.store(false);
}

}  // namespace

TEST(gpu_host_report_failure_text_detects_existing_dred_report) {
  for (const std::string_view report : {"; page fault at 0x1234", "; breadcrumbs (done/count, list) []",
                                        "; no device-removed data from this D3D12", "; no breadcrumbs (0x887A0004)"}) {
    CK(ho::has_dred_report(report));
  }
  CK(!ho::has_dred_report("host GPU device removed after a submission"));
}

TEST(gpu_host_report_the_busy_share_is_said_unknown_without_the_cards_clock) {
  CK(ho::busy_text(96.6) == "the card about 97% busy");
  CK(ho::busy_text(std::nullopt) == "the card's busy share unknown (no card clock)");
}

TEST(gpu_host_report_the_card_memory_line_says_use_and_budget_in_megabytes) {
  const auto mb = [](u64 n) { return n << 20; };
  CK(ho::card_memory_line({{{mb(10'300), mb(9'012), 1, 2}, {mb(15'000), mb(312), 3, 4}}}) ==
     "  card memory, the system's count: the card's own in use 9012 MB of a budget of 10300 MB, the PC's shared "
     "with the card in use 312 MB of 15000 MB");
}

// Adapted from the_frame_line_says_how_busy_the_card_was: nothing of ours queued for 250 ms of a second's 10
// frames of 100 ms, as far as the clock's threads counted: none watches, then one of the two, then both.
TEST(gpu_host_report_the_card_clock_line_says_how_busy_the_card_was) {
  const Hooks hooks;
  reset_counters();
  ho::ReportCounters& c = ho::report_counters();
  std::vector<std::optional<f64>> busy;
  const std::pair<bool, bool> watched[] = {{false, false}, {true, false}, {false, true}, {true, true}};
  for (const auto& [g, k] : watched) {
    c.card_clock_watched[0].store(g);
    c.card_clock_watched[1].store(k);
    c.card_clock_us[0].fetch_add(250'000);
    busy.push_back(ho::card_clock_line(10.0, 100.0));
    CK(c.card_clock_us[0].load() == 0);
  }
  CK(!busy[0] && !busy[1] && !busy[2]);
  CK(busy[3] && *busy[3] == 75.0);
  CK(ho::busy_text(busy[3]) == "the card about 75% busy");
  CK(g_lines.size() == 1 && has(g_lines[0].second, "nothing of ours queued 25.0 ms (the card about 75% busy"));
  reset_counters();
}

TEST(gpu_host_report_the_removal_context_is_said_once_with_the_trail) {
  const Hooks hooks;
  reset_counters();
  ho::Retirement& r = ho::retirement();
  const u64 started = r.started.load(), finished = r.finished.load();
  r.started.store(5);
  r.finished.store(3);
  ho::trail_clear();
  ho::trail_at(1'000, 7, "made a list");
  ho::trail_at(2'500, 9, "retired a buffer");
  ho::submitting_at(1, 4, 1'500);
  g_now = 3'000;
  const std::string text = ho::removal_context();
  CK(text.starts_with("the submitting thread was preparing a submission (2 submissions started and not finished), "
                      "of 4 lists, for 1.5 ms; 2 pipelines being made; objects let go at once "));
  CK(has(text, "; submissions started 5 finished 3; the last 2 things done, newest last:\n  2.0 ms before, thread 7: "
               "made a list\n  0.5 ms before, thread 9: retired a buffer"));
  ho::submitting_at(2, 4, 1'500);
  CK(has(ho::removal_context(), "waiting for the card to run a submission, of 4 lists"));
  g_line_free = false;
  ho::log_removal_context();
  ho::log_removal_context();
  CK(g_lines.size() == 2);
  CK(g_lines[0].first == Level::Error && g_lines[0].second.starts_with("device removal: the submitting thread was"));
  CK(has(g_lines[1].second, "held by another thread; its flights are not said"));
  r.started.store(started);
  r.finished.store(finished);
  ho::trail_clear();
  ho::submitting_reset();
  reset_counters();
}

TEST(gpu_host_report_the_card_clock_counts_idle_both_and_held) {
  const Hooks hooks;
  reset_counters();
  ho::ReportCounters& c = ho::report_counters();
  ho::ClockState s = ho::clock_state_at(100);
  // Both idle since 100; the graphics queue is sent work at 400: idle ends, nothing to run on compute.
  s.none = std::pair<u64, u64>{100, 0};
  CK(ho::card_clock_sent(s, 0, 400) == 1);
  CK(c.card_clock_us[0].load() == 300 && !s.idle[0] && !s.both);
  CK(ho::card_clock_sent(s, 1, 500) == 1);
  CK(s.both == 500u);
  // Compute waits for graphics; it stands at the wait from 600 to 900.
  ho::card_clock_wait(s, 1, 42);
  CK(s.waits[1].size() == 1 && s.waits[1].front().before == 1 && s.waits[1].front().value == 42 &&
     !s.waits[1].front().copy);
  ho::card_clock_held_from(s, 1, 600);
  CK(!s.both && c.card_clock_us[3].load() == 100);
  ho::card_clock_held_until(s, 1, 900);
  CK(c.card_clock_us[5].load() == 300 && s.both == 900u);
  // An older signal reached does not make the queue idle; the newest does, then both are idle.
  ho::card_clock_sent(s, 0, 950);
  ho::card_clock_reached(s, 0, 1, 1'000);
  CK(!s.idle[0]);
  ho::card_clock_reached(s, 0, 2, 1'000);
  CK(s.idle[0] == 1'000u && !s.none && c.card_clock_us[3].load() == 200);
  ho::card_clock_reached(s, 1, 1, 1'200);
  CK(s.none && s.none->first == 1'200);
  reset_counters();
}

TEST(gpu_host_graphics_gaps_are_disjoint_and_cross_windows) {
  reset_counters();
  auto s = ho::clock_state_at(0);
  s.gaps.watching = true;
  ho::card_clock_sent(s, 1, 100);  // Compute busy throughout the graphics gap.
  ho::working_at(true, 1'000);
  ho::working_at(false, 3'000);
  ho::graphics_present_at(s, true, 3'000);
  ho::card_clock_sent(s, 0, 6'000);
  ho::graphics_present_at(s, false, 7'000);  // Last ms overlapped work.
  ho::graphics_copy_at(s, true, 8'000);
  ho::graphics_copy_at(s, false, 9'000);
  ho::card_clock_held_from(s, 0, 10'000);
  ho::card_clock_held_until(s, 0, 12'000);
  CK(!ho::graphics_frame_at(s, 59'999'000));
  ho::graphics_present_at(s, true, 59'999'100);
  ho::card_clock_reached(s, 0, 1, 59'999'500);
  const auto window = ho::graphics_frame_at(s, 60'000'000);
  REQUIRE(window);
  CK(window->frames == 2 && window->sends == 1);
  CK(window->title == 1'000 && window->preparing == 2'000 && window->present == 3'500);
  CK(window->copy == 1'000 && window->compute == 2'000);
  const auto text = ho::graphics_gap_text(*window, true);
  CK(has(text, "total 4.750") && has(text, "copy queue 0.500") && has(text, "Present 1.750"));
  CK(has(ho::graphics_gap_text(*window, false), "unavailable"));
  ho::graphics_present_at(s, false, 60'000'700);
  CK(s.gaps.present == 700 && s.gaps.frames == 0 && s.gaps.copy == 0 && s.gaps.watching);
  reset_counters();
}

TEST(gpu_host_graphics_clock_keeps_copy_dependencies_in_order) {
  reset_counters();
  auto s = ho::clock_state_at(0);
  ho::card_clock_wait(s, 0, 1, true);
  ho::card_clock_wait(s, 0, 2, true);
  ho::card_clock_wait(s, 0, 7);
  ho::card_clock_wait(s, 0, 3, true);
  ho::card_clock_sent(s, 0, 100);
  ho::card_clock_wait(s, 0, 4, true);
  const auto& w = s.waits[0];
  REQUIRE(w.size() == 4);
  CK(w[0].copy && w[0].value == 2 && !w[1].copy && w[1].value == 7);
  CK(w[2].copy && w[2].before == 0 && w[3].copy && w[3].before == 1);
  CK(s.gaps.copy_waits == 4 && s.gaps.title == 100 && s.gaps.copy == 0);
  // A delayed wake of the dependency watcher cannot count past the
  // graphics completion or into the next window twice.
  ho::graphics_copy_at(s, true, 59'999'900);
  const auto first = ho::graphics_frame_at(s, 60'000'000);
  CK(first && first->copy == 100);
  ho::card_clock_reached(s, 0, 1, 60'000'120);
  ho::graphics_copy_at(s, false, 60'000'500);
  CK(s.gaps.copy == 120 && s.gaps.title == 380);
  reset_counters();
}

TEST(gpu_host_report_working_worked_and_stood) {
  reset_counters();
  ho::ReportCounters& c = ho::report_counters();
  CK(!ho::working_at(true, 100));
  CK(ho::worked_at(150) == 50);
  CK(ho::working_at(false, 300));
  CK(ho::worked_at(1'000) == 200);
  CK(!ho::working_at(false, 1'100));
  ho::stood_at(500, 800);
  ho::stood_at(900, 800);
  CK(c.card_clock_us[2].load() == 300);
  reset_counters();
}

TEST(gpu_host_report_the_presents_sent_ahead) {
  ho::presents_reset();
  CK(!ho::presents_ahead_text());
  ho::present_ahead_at(3, 1, 2'000, 10'000);
  ho::present_ahead_at(4, 3, 500, 11'000);
  ho::presents_landed_at(3, 14'000);
  CK(ho::presents_ahead_text() ==
     "presents sent ahead: 2 since the last line; earlier presents the card had not finished at each: 2.00 on "
     "average, 3 at most; the swap chain's Present call 1.25 ms on average, 2.0 ms the longest; from that call to "
     "the present's flight landing 4.0 ms on average, 4.0 ms the longest (1 landed)");
  CK(!ho::presents_ahead_text());
  ho::presents_reset();
}

TEST(gpu_host_report_fail_report_says_the_removal_dred_and_the_debug_layer) {
  const Hooks hooks;
  reset_counters();
  ho::ReportHooks& h = ho::report_hooks();
  // No host: the text alone.
  CK(ho::fail_report("a list could not be closed") == "a list could not be closed");
  h.host_present = [] { return true; };
  h.removed_reason = [] { return g_reason; };
  h.dred_on = [] { return g_dred; };
  h.removal_data = [] { return std::string("; page fault at 0x10"); };
  h.log_messages = [] { return std::optional<std::string>(); };
  h.has_messages = [] { return false; };
  CK(has(ho::fail_report("x"), "x; no debug layer messages (LARP_D3D12_DEBUG=1"));
  g_reason = "the device hung (0x887A0006)";
  g_dred = true;
  g_vk = "dxr;breadcrumbs";
  g_lines.clear();
  const std::string text = ho::fail_report("x");
  CK(text.starts_with("x; device removed: the device hung (0x887A0006); page fault at 0x10; no debug layer"));
  CK(g_slept == 6);
  CK(g_lines.size() == 3 && has(g_lines[0].second, "device removal: the submitting thread") &&
     g_lines[1].second == text && has(g_lines[2].second, "(VKD3D_CONFIG=dxr;breadcrumbs)"));
  // A DRED report already in the text is not asked for again; the debug layer's first error is said.
  h.log_messages = [] { return std::optional<std::string>("CLOSE: bad"); };
  CK(ho::fail_report("x; breadcrumbs []") == "x; breadcrumbs []; device removed: the device hung (0x887A0006); "
                                             "debug layer: CLOSE: bad");
  reset_counters();
}

TEST(gpu_host_report_vkd3d_options_are_whole_names) {
  CK(!ho::vkd3d_reports_faults_from(std::nullopt));
  CK(ho::vkd3d_reports_faults_from("fault") == "fault");
  CK(ho::vkd3d_reports_faults_from("dxr,breadcrumbs_sync") == "dxr,breadcrumbs_sync");
  CK(!ho::vkd3d_reports_faults_from("faults, fault"));
  CK(!ho::vkd3d_reports_faults_from(""));
  CK(ho::private_resident_from(true, 5) == 5u);
  CK(!ho::private_resident_from(true, 0));
  CK(!ho::private_resident_from(false, 5));
}
