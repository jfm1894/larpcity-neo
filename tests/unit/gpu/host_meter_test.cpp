// host.rs's frame meter (host_meter.cpp, gpu-host-20a): the headline of every second since the last line (host.rs's
// headline_tests), the build name, the frame line's busy share known and unknown (the_frame_line_says_how_busy_the_card_was
// on stand-ins), the counters taken each second and each report, the caption read once. The MeterCalls table is
// saved first and put back.
#include "larp/gpu/host_meter.h"

#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"

using namespace larp;
namespace ho = larp::gpu::host;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

constexpr usize kGauges = static_cast<usize>(ho::Gauge::Count);
std::array<u64, kGauges> g_gauges{};
i64 g_now = 0;
std::vector<std::string> g_lines;
std::vector<std::optional<f64>> g_clock;  // answered from the front
int g_reads = 0;
std::vector<std::vector<char16_t>> g_captions;
std::vector<std::pair<ho::Side, f64>> g_sides;

ho::MeterCalls stand_ins() {
  ho::MeterCalls c;
  c.now_ns = [] { return g_now; };
  c.tracy_on = [] { return false; };
  c.plot = [](std::string_view, f64) {};
  c.load = [](ho::Gauge w) { return g_gauges[static_cast<usize>(w)]; };
  c.take = [](ho::Gauge w) { return std::exchange(g_gauges[static_cast<usize>(w)], u64{0}); };
  c.side = [](ho::Side w, f64 frames) { g_sides.emplace_back(w, frames); };
  c.card_clock_line = [](f64, f64) -> std::optional<f64> {
    if (g_clock.empty()) return std::nullopt;
    const std::optional<f64> v = g_clock.front();
    g_clock.erase(g_clock.begin());
    return v;
  };
  c.overlay_second = [](std::optional<f64>, f64) {};
  c.video_memory_groups = []() -> std::optional<std::array<std::array<u64, 4>, 2>> { return std::nullopt; };
  c.log = [](Level, std::string_view text) { g_lines.emplace_back(text); };
  c.window_text = [](void*, char16_t* buffer, int) {
    g_reads += 1;
    buffer[0] = u'w';
    buffer[1] = u'i';
    buffer[2] = u'n';
    return 3;
  };
  c.set_caption = [](void*, std::vector<char16_t> text) { g_captions.push_back(std::move(text)); };
  c.build_name = []() -> std::string_view { return "dev"; };
  return c;
}

void reset() {
  g_gauges.fill(0);
  g_now = 1'000'000'000'000;
  g_lines.clear();
  g_clock.clear();
  g_reads = 0;
  g_captions.clear();
  g_sides.clear();
}

bool ends_with(std::string_view s, std::string_view tail) {
  return s.size() >= tail.size() && s.substr(s.size() - tail.size()) == tail;
}

// Ten frames 100 ms apart: one second of 10.0 fps, said in the report when `report`.
void second(ho::Meter& meter, bool report) {
  for (int f = 0; f < 10; ++f) {
    g_now += 100'000'000;
    if (report && f == 9) meter.logged = g_now - 5'000'000'000;
    meter.frame_at(nullptr, g_now);
  }
}

}  // namespace

TEST(gpu_host_meter_headline_is_of_every_second_since_the_last) {
  // Four seconds in the world at ~31.5 ms and 8,000 draws, then one second of 59 frames and 2 draws (a load screen).
  ho::Headline h;
  for (int i = 0; i < 4; ++i) h.add(1.0, 32.0, {5.0, 0.0, 0.0, 0.2, 0.0, 0.0, 8000.0, 0.0, 0.0}, 98.0);
  h.add(1.0, 59.0, {3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0}, 10.0);
  const ho::HeadlineFigures f = h.figures();
  CK(std::abs(f.fps - 187.0 / 5.0) < 1e-9);
  CK(std::abs(f.ms - 5000.0 / 187.0) < 1e-9);
  CK(std::abs(f.per_frame[6] - (4.0 * 32.0 * 8000.0 + 59.0 * 2.0) / 187.0) < 1e-9);
  CK(std::abs(f.per_frame[0] - (4.0 * 32.0 * 5.0 + 59.0 * 3.0) / 187.0) < 1e-9);
  CK(f.busy.has_value() && std::abs(*f.busy - (4.0 * 98.0 + 10.0) / 5.0) < 1e-9);
}

TEST(gpu_host_meter_seconds_without_the_cards_count_leave_busy_unsaid) {
  ho::Headline h;
  CK(h.figures().fps == 0.0);
  h.add(1.0, 60.0, {}, std::nullopt);
  CK(!h.figures().busy.has_value());
  CK(std::abs(h.figures().fps - 60.0) < 1e-9);
}

TEST(gpu_host_meter_build_name_is_never_empty) {
  const std::string_view name = ho::meter_calls().build_name();
  CK(!name.empty());
  CK(name.front() != ' ' && name.back() != ' ');
}

TEST(gpu_host_meter_frame_line_says_how_busy_the_card_was) {
  const ho::MeterCalls saved = ho::meter_calls();
  ho::set_meter_calls(stand_ins());
  reset();
  // No card clock for three reports, then 75% busy.
  g_clock = {std::nullopt, std::nullopt, std::nullopt, 75.0};
  ho::Meter meter = ho::Meter::make();
  for (int i = 0; i < 4; ++i) second(meter, true);
  std::vector<std::string> frames;
  for (const std::string& l : g_lines)
    if (l.starts_with("10.0 fps, ")) frames.push_back(l);
  CK(frames.size() == 4);
  for (const std::string& f : frames) CK(f.find(" draws/frame; dropped per frame: ") != std::string::npos);
  for (usize i = 0; i + 1 < frames.size(); ++i)
    CK(ends_with(frames[i], " indirect executions; the card's busy share unknown (no card clock)"));
  if (frames.size() == 4) CK(ends_with(frames[3], " indirect executions; the card about 75% busy"));
  ho::set_meter_calls(saved);
}

TEST(gpu_host_meter_counters_taken_each_second_and_each_report) {
  const ho::MeterCalls saved = ho::meter_calls();
  ho::set_meter_calls(stand_ins());
  reset();
  ho::Meter meter = ho::Meter::make();
  g_gauges.fill(7);
  second(meter, false);
  const auto at = [](ho::Gauge g) { return g_gauges[static_cast<usize>(g)]; };
  // Taken by every second's figures.
  CK(at(ho::Gauge::SubmissionUs0) == 0 && at(ho::Gauge::CopyBack1) == 0 && at(ho::Gauge::CardStats9) == 0);
  CK(at(ho::Gauge::TakeDropped) == 0 && at(ho::Gauge::Planes0) == 0 && at(ho::Gauge::Race7) == 0);
  // Loaded only, or taken only by the report.
  CK(at(ho::Gauge::Drawn) == 7 && at(ho::Gauge::Mapped0) == 7 && at(ho::Gauge::Planes1) == 7);
  CK(at(ho::Gauge::Small1) == 7 && at(ho::Gauge::HeapPassWhy0) == 7 && at(ho::Gauge::FreedSlots1) == 7);
  CK(meter.line_frames == 10 && meter.frames == 0);
  second(meter, true);
  CK(at(ho::Gauge::Small1) == 0 && at(ho::Gauge::HeapPassWhy0) == 0 && at(ho::Gauge::FreedSlots1) == 0);
  CK(at(ho::Gauge::Small0) == 7 && at(ho::Gauge::DepthUnordered0) == 7);
  CK(meter.line_frames == 0 && meter.intervals.empty());
  ho::set_meter_calls(saved);
}

TEST(gpu_host_meter_caption_read_once) {
  const ho::MeterCalls saved = ho::meter_calls();
  ho::set_meter_calls(stand_ins());
  reset();
  ho::Meter meter = ho::Meter::make();
  second(meter, false);
  second(meter, false);
  CK(g_reads == 1);
  CK(g_captions.size() == 2);
  const std::u16string want = u"win | LarpCity dev 10 fps 100.0 ms/frame 0 draws/frame";
  for (const auto& c : g_captions) {
    CK(c.size() == want.size() + 1 && c.back() == 0);
    CK(std::u16string(c.begin(), c.end() - (c.empty() ? 0 : 1)) == want);
  }
  ho::set_meter_calls(saved);
}

TEST(gpu_host_meter_release_patches_0207_0208) {
  const ho::MeterCalls saved = ho::meter_calls();
  ho::set_meter_calls(stand_ins());
  reset();
  ho::Meter meter = ho::Meter::make();
  const auto count = [](ho::Side w) {
    usize n = 0;
    for (const auto& [s, f] : g_sides) n += s == w ? 1 : 0;
    return n;
  };
  // A second of 10 frames and 4,990 draws (499 a frame): not play; then 5,000 (500 a frame): play, of 10 frames.
  g_gauges[static_cast<usize>(ho::Gauge::Drawn)] = 4990;
  second(meter, false);
  CK(count(ho::Side::PipelineNonGameplayWindow) == 1 && count(ho::Side::PipelineGameplayFrames) == 0);
  g_gauges[static_cast<usize>(ho::Gauge::Drawn)] = 4990 + 5000;
  second(meter, false);
  CK(count(ho::Side::PipelineGameplayFrames) == 1);
  for (const auto& [s, f] : g_sides)
    if (s == ho::Side::PipelineGameplayFrames) CK(f == 10.0);
  // The report's lines: the record priority line after reflex's, before cardzones'.
  CK(count(ho::Side::RecordPriorityLine) == 0);
  second(meter, true);
  CK(count(ho::Side::RecordPriorityLine) == 1);
  usize reflex = 0, priority = 0, zones = 0;
  for (usize i = 0; i < g_sides.size(); ++i) {
    if (g_sides[i].first == ho::Side::ReflexLine) reflex = i;
    if (g_sides[i].first == ho::Side::RecordPriorityLine) priority = i;
    if (g_sides[i].first == ho::Side::CardzonesReport) zones = i;
  }
  CK(reflex < priority && priority < zones);
  ho::set_meter_calls(saved);
}
