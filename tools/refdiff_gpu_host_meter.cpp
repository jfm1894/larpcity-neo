// `refdiff gpu-host-meter <n>` (the Rust side: rd/mk_meter.py's, host.rs's Plots, Headline and Meter verbatim on
// stand-ins, with the same driver): host_meter.cpp. Per case the profiler on in one of eight, one of four build
// names (two non-ASCII), the card's memory groups known in two of three, the window's caption failing in one of
// eight (else 1-39 units or 520-599, past the 511 read; a CJK unit in one of 40), 64 answers of the card's clock (none
// in one of four), every counter drawn; then 1-10 frames, each moving the clock by 0, up to 7,000 s, up to 0.6 s or up
// to 60 ms and adding to the draws (all counters drawn again in one of 16). At the case's end every counter, the
// Meter's fields, the headline's sums and the plots' last values. The stand-in calls say what they are asked. Never
// two draws of the Mix in one expression.
#include "larp/gpu/host_meter.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace larp;

namespace {

namespace ho = larp::gpu::host;

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

std::string g_out;
void say(std::string s) {
  g_out += s;
  g_out += '\n';
}

constexpr usize kGauges = static_cast<usize>(ho::Gauge::Count);
std::array<u64, kGauges> g_gauges{};
u64 g_now = 0;
bool g_tracy = false;
std::vector<std::optional<u32>> g_clock;
std::optional<std::array<std::array<u64, 4>, 2>> g_groups;
int g_answer = 0;
std::vector<char16_t> g_caption;
std::string_view g_build = "dev";

constexpr std::array<std::string_view, 4> kNames{"dev", "v1.2.4-amd", "neo-t3 \xc3\xa9", "x\xf0\x9f\x98\x80"};

constexpr std::array<std::string_view, 20> kSides{
    "OverlayFrame", "CardzonesFrame", "LateLine",  "HostmemSecond", "HeapfeedLine",  "CopyLine",
    "PresentsAheadLine", "BackLine",  "PagerLine", "MipsLine",      "SlotfreeLine",  "MadeLog",
    "AllocatorsLog", "ReflexLine",    "CardzonesReport", "MemoryLine", "EveryReport", "RecordPriorityLine",
    "PipelineGameplayFrames", "PipelineNonGameplayWindow"};

std::string f6(f64 v) { return std::format("{:.6f}", v); }

std::string units(const std::vector<char16_t>& text) {
  std::string s;
  for (const char16_t u : text) {
    if (u >= 0x20 && u < 0x7f) s += static_cast<char>(u);
    else s += std::format("\\u{{{:x}}}", static_cast<u32>(u));
  }
  return s;
}

ho::MeterCalls stand_ins() {
  ho::MeterCalls c;
  c.now_ns = [] { return static_cast<i64>(g_now); };
  c.tracy_on = [] { return g_tracy; };
  c.plot = [](std::string_view name, f64 v) { say(std::format("plot {} {}", name, f6(v))); };
  c.load = [](ho::Gauge w) { return g_gauges[static_cast<usize>(w)]; };
  c.take = [](ho::Gauge w) { return std::exchange(g_gauges[static_cast<usize>(w)], u64{0}); };
  c.side = [](ho::Side w, f64 frames) { say(std::format("side {} {}", kSides[static_cast<usize>(w)], f6(frames))); };
  c.card_clock_line = [](f64 frames, f64 ms) -> std::optional<f64> {
    say(std::format("clock {} {}", f6(frames), f6(ms)));
    if (g_clock.empty()) return std::nullopt;
    const std::optional<u32> v = g_clock.back();
    g_clock.pop_back();
    if (!v) return std::nullopt;
    return static_cast<f64>(*v) / 100.0;
  };
  c.overlay_second = [](std::optional<f64> busy, f64 copy_mb) {
    say(std::format("second {} {}", busy ? f6(*busy) : std::string("-"), f6(copy_mb)));
  };
  c.video_memory_groups = [] { return g_groups; };
  c.log = [](Level level, std::string_view text) { say(std::format("{} {}", level == Level::Info ? "I" : "D", text)); };
  c.window_text = [](void*, char16_t* buffer, int len) {
    if (g_answer < 0) return g_answer;
    const usize n = std::min(g_caption.size(), static_cast<usize>(len) - 1);
    for (usize i = 0; i < n; ++i) buffer[i] = g_caption[i];
    return static_cast<int>(n);
  };
  c.set_caption = [](void*, std::vector<char16_t> text) { say("caption " + units(text)); };
  c.build_name = [] { return g_build; };
  return c;
}

u64 gauge(Mix& m) {
  const u32 a = m.below(6);
  if (a == 0) return 0;
  if (a < 4) return u64{m.below(1000)};
  const u64 hi = m.below(1u << 20);
  const u64 lo = m.below(1u << 30);
  return (hi << 30) | lo;
}

void set_gauges(Mix& m) {
  for (usize i = 1; i < kGauges; ++i) {
    const u64 v = gauge(m);
    g_gauges[i] = v;
  }
}

}  // namespace

int gpu_host_meter_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-meter") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  const ho::MeterCalls saved = ho::meter_calls();
  ho::set_meter_calls(stand_ins());
  Mix m{0x4057'3e7a};
  std::string all;
  for (u64 kase = 0; kase < n; ++kase) {
    say(std::format("case {}", kase));
    const u32 t = m.below(8);
    g_tracy = t == 0;
    const u32 b = m.below(4);
    g_build = kNames[b];
    const u32 g = m.below(3);
    if (g == 0) {
      g_groups.reset();
    } else {
      std::array<std::array<u64, 4>, 2> v{};
      for (usize k = 0; k < 8; ++k) {
        const u64 x = m.below(1u << 30);
        v[k / 4][k % 4] = x << 4;
      }
      g_groups = v;
    }
    const u32 r = m.below(8);
    g_caption.clear();
    g_answer = 0;
    if (r == 0) {
      g_answer = -1;
    } else {
      u32 len = m.below(40);
      if (len == 0) {
        const u32 more = m.below(80);
        len = 520 + more;
      }
      for (u32 k = 0; k < len; ++k) {
        const u32 c = m.below(40);
        const u32 u = c == 0 ? 0x4e00 + k : 0x61 + k % 26;
        g_caption.push_back(static_cast<char16_t>(u));
      }
    }
    g_clock.clear();
    for (usize k = 0; k < 64; ++k) {
      const u32 c = m.below(4);
      if (c == 0) {
        g_clock.push_back(std::nullopt);
      } else {
        const u32 v = m.below(10001);
        g_clock.push_back(v);
      }
    }
    g_now = 1'000'000'000'000ull + kase * 10'000'000'000ull;
    const u64 d0 = m.below(1000);
    g_gauges[0] = d0;
    set_gauges(m);
    ho::Meter meter = ho::Meter::make();
    const u32 frames = 1 + m.below(10);
    for (u32 f = 0; f < frames; ++f) {
      const u32 rr = m.below(10);
      u64 step = 0;
      if (rr == 1) {
        const u64 s = m.below(7'000'000);
        step = s * 1000;
      } else if (rr > 1 && rr < 5) {
        step = m.below(600'000'000);
      } else if (rr >= 5) {
        step = m.below(60'000'000);
      }
      g_now += step;
      const u64 d = m.below(5000);
      g_gauges[0] += d;
      const u32 again = m.below(16);
      if (again == 0) set_gauges(m);
      meter.frame_at(nullptr, static_cast<i64>(g_now));
    }
    std::string line = "g";
    for (const u64 v : g_gauges) line += std::format(" {}", v);
    say(std::move(line));
    const ho::Headline& h = meter.headline;
    say(std::format("m {} {} {} {} {} {} {} {} {} {} {}", meter.since, meter.frames, meter.line_frames, meter.drawn,
                    meter.logged, meter.presented.value_or(0), meter.intervals.size(),
                    meter.caption ? meter.caption->size() : usize{0}, f6(h.secs), f6(h.frames), f6(h.busy)));
    line = std::format("h {}", f6(h.busy_secs));
    for (const f64 s : h.sums) line += std::format(" {}", f6(s));
    say(std::move(line));
    line = "p";
    for (const u64 v : meter.plots.last) line += std::format(" {}", v);
    say(std::move(line));
    all += g_out;
    g_out.clear();
    if (all.size() > (usize{1} << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::fwrite(all.data(), 1, all.size(), stdout);
  ho::set_meter_calls(saved);
  return 0;
}
