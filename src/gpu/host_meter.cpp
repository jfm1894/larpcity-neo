// host.rs's frame meter (larp-gpu at 06c7b857, host.rs 14549-15150): Plots, Headline, Meter. See host_meter.h.
#include "larp/gpu/host_meter.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <string_view>
#include <format>
#include <limits>
#include <utility>

#include "larp/gpu/host_report.h"

namespace larp::gpu::host {

namespace detail {
MeterCalls real_meter_calls();  // host_meter_win.cpp
}

namespace {

MeterCalls& table() {
  static MeterCalls calls = detail::real_meter_calls();
  return calls;
}

template <class F>
void keep(F& to, F from) {
  if (from) to = from;
}

i64 now_ns() { return table().now_ns ? table().now_ns() : 0; }
u64 load(Gauge g) { return table().load ? table().load(g) : 0; }
u64 take(Gauge g) { return table().take ? table().take(g) : 0; }
void side(Side s, f64 frames) {
  if (table().side) table().side(s, frames);
}
void say(Level level, std::string_view text) {
  if (table().log) table().log(level, text);
}
void plot(std::string_view name, f64 value) {
  if (table().plot) table().plot(name, value);
}
bool tracy_on() { return table().tracy_on && table().tracy_on(); }

// Instant - Instant (saturating, as Rust's).
i64 elapsed_ns(i64 now, i64 before) { return now > before ? now - before : 0; }

void append_utf16(std::vector<char16_t>& out, std::string_view s) {
  for (usize i = 0; i < s.size();) {
    const u8 c = static_cast<u8>(s[i]);
    u32 cp = c;
    usize n = 1;
    if (c >= 0xf0) { cp = c & 0x07u; n = 4; }
    else if (c >= 0xe0) { cp = c & 0x0fu; n = 3; }
    else if (c >= 0xc0) { cp = c & 0x1fu; n = 2; }
    for (usize k = 1; k < n && i + k < s.size(); ++k) cp = (cp << 6) | (static_cast<u8>(s[i + k]) & 0x3fu);
    i += n;
    if (cp >= 0x10000) {
      cp -= 0x10000;
      out.push_back(static_cast<char16_t>(0xd800 + (cp >> 10)));
      out.push_back(static_cast<char16_t>(0xdc00 + (cp & 0x3ff)));
    } else {
      out.push_back(static_cast<char16_t>(cp));
    }
  }
}

}  // namespace

void set_meter_calls(const MeterCalls& c) {
  MeterCalls& t = table();
  t = detail::real_meter_calls();
  keep(t.now_ns, c.now_ns); keep(t.tracy_on, c.tracy_on); keep(t.plot, c.plot); keep(t.load, c.load);
  keep(t.take, c.take); keep(t.side, c.side); keep(t.card_clock_line, c.card_clock_line);
  keep(t.overlay_second, c.overlay_second); keep(t.video_memory_groups, c.video_memory_groups); keep(t.log, c.log);
  keep(t.window_text, c.window_text); keep(t.set_caption, c.set_caption); keep(t.build_name, c.build_name);
}
const MeterCalls& meter_calls() { return table(); }

f64 secs_f64(i64 ns) {
  const u64 n = static_cast<u64>(ns < 0 ? 0 : ns);
  return static_cast<f64>(n / 1'000'000'000u) + static_cast<f64>(static_cast<u32>(n % 1'000'000'000u)) / 1e9;
}

// ---- Plots ----

Plots Plots::make() {
  Plots p;
  p.last = read();
  return p;
}

std::array<u64, kPlotted> Plots::read() {
  std::array<u64, kPlotted> v{};
  if (!tracy_on()) return v;
  v[0] = load(Gauge::Drawn);
  v[1] = load(Gauge::Dispatched);
  v[2] = load(Gauge::DroppedNow);
  v[3] = load(Gauge::Started);
  v[4] = load(Gauge::SubmissionUs0);
  v[5] = load(Gauge::SubmissionUs1);
  for (usize i = 0; i < 2; ++i) v[6 + i] = load(gauge_at(Gauge::Preparing0, i));
  v[8] = load(Gauge::CopyBack0);
  v[9] = load(Gauge::CopyBack1);
  return v;
}

void Plots::frame() {
  if (!tracy_on()) return;
  const std::array<u64, kPlotted> now = read();
  std::array<f64, kPlotted> d{};
  for (usize i = 0; i < kPlotted; ++i) d[i] = static_cast<f64>(now[i] > last[i] ? now[i] - last[i] : 0);
  last = now;
  const i64 t = now_ns();
  const std::optional<i64> before = std::exchange(at, t);
  if (before) plot("frame ms", secs_f64(elapsed_ns(t, *before)) * 1e3);
  plot("draws", d[0]);
  plot("dispatches", d[1]);
  plot("draws dropped", d[2]);
  plot("pipelines being made", static_cast<f64>(load(Gauge::Making)));
  plot("submissions", d[3]);
  plot("submissions: preparing ms", d[4] / 1e3);
  plot("submissions: waiting for the card ms", d[5] / 1e3);
  plot("copies ms", d[6] / 1e3);
  plot("copies MB", d[7] / 1e6);
  plot("copying back ms", d[8] / 1e3);
  plot("copying back MB", d[9] / 1e6);
}

void Plots::taken(const usize* which, usize n) {
  for (usize k = 0; k < n; ++k) last[which[k]] = 0;
}

// ---- Headline ----

void Headline::add(f64 s, f64 f, const std::array<f64, kHeadlineFigures>& per_frame, std::optional<f64> b) {
  secs += s;
  frames += f;
  for (usize i = 0; i < kHeadlineFigures; ++i) sums[i] += per_frame[i] * f;
  if (b) {
    busy += *b * s;
    busy_secs += s;
  }
}

HeadlineFigures Headline::figures() const {
  HeadlineFigures out;
  const f64 f = std::max(frames, 1.0);
  out.fps = secs > 0.0 ? frames / secs : 0.0;
  out.ms = secs * 1000.0 / f;
  for (usize i = 0; i < kHeadlineFigures; ++i) out.per_frame[i] = sums[i] / f;
  if (busy_secs > 0.0) out.busy = busy / busy_secs;
  return out;
}

// ---- Meter ----

Meter Meter::make() {
  Meter m;
  const i64 now = now_ns();
  m.since = now;
  m.drawn = load(Gauge::Drawn);
  m.logged = now;
  m.plots = Plots::make();
  return m;
}

void Meter::intervals_line() {
  std::vector<u32> times = std::exchange(intervals, {});
  if (times.size() >= 2) {
    std::vector<u32> steps;
    steps.reserve(times.size() - 1);
    for (usize i = 0; i + 1 < times.size(); ++i)
      steps.push_back(times[i] > times[i + 1] ? times[i] - times[i + 1] : times[i + 1] - times[i]);
    // Batch the original intervals once per report, outside the per-frame path.
    static const bool trace_intervals = [] {
      const char* value = std::getenv("LARP_FRAME_INTERVALS");
      return value && std::string_view(value) == "1";
    }();
    if (trace_intervals) {
      std::string line = "present intervals us:";
      line.reserve(line.size() + times.size() * 8);
      for (const u32 us : times) std::format_to(std::back_inserter(line), " {}", us);
      say(Level::Info, line);
    }
    std::sort(times.begin(), times.end());
    std::sort(steps.begin(), steps.end());
    const auto at = [](const std::vector<u32>& sorted, f64 share) {
      return static_cast<f64>(sorted[static_cast<usize>(std::round(static_cast<f64>(sorted.size() - 1) * share))]) / 1e3;
    };
    say(Level::Info,
        std::format("times between presents over {} frames: shortest {:.1f} ms, median {:.1f}, 95th percentile {:.1f}, "
                    "99th {:.1f}, longest {:.1f}; change from one to the next: median {:.1f} ms, 95th percentile "
                    "{:.1f}, largest {:.1f}",
                    times.size(), at(times, 0.0), at(times, 0.5), at(times, 0.95), at(times, 0.99), at(times, 1.0),
                    at(steps, 0.5), at(steps, 0.95), at(steps, 1.0)));
  }
  times.clear();
  intervals = std::move(times);
}

void Meter::frame(void* hwnd) { frame_at(hwnd, now_ns()); }

void Meter::frame_at(void* hwnd, i64 now) {
  if (const std::optional<i64> before = std::exchange(presented, now)) {
    const u64 us = static_cast<u64>(elapsed_ns(now, *before)) / 1000u;
    intervals.push_back(static_cast<u32>(std::min<u64>(us, std::numeric_limits<u32>::max())));
  }
  frames += 1;
  line_frames += 1;
  plots.frame();
  side(Side::OverlayFrame, 0);
  side(Side::CardzonesFrame, 0);
  const i64 elapsed = elapsed_ns(now, since);
  if (elapsed < 1'000'000'000) return;
  const u64 drawn_now = load(Gauge::Drawn);
  const f64 fr = static_cast<f64>(frames);
  const f64 fps = fr / secs_f64(elapsed);
  const f64 ms = secs_f64(elapsed) * 1000.0 / fr;
  const f64 draws = static_cast<f64>(drawn_now - drawn) / fr;
  // (upstream-open/0208) The pipeline maker learns whether these frames were of play.
  if (draws >= 500.0) {
    side(Side::PipelineGameplayFrames, fr);
  } else {
    side(Side::PipelineNonGameplayWindow, 0);
  }
  since = now;
  frames = 0;
  drawn = drawn_now;
  const f64 cpu = static_cast<f64>(take(Gauge::SubmissionUs0)) / 1000.0 / fr;
  const f64 gpu = static_cast<f64>(take(Gauge::SubmissionUs1)) / 1000.0 / fr;
  const f64 copy_ms = static_cast<f64>(take(Gauge::Preparing0)) / 1e3 / fr;
  const f64 copy_mb = static_cast<f64>(take(Gauge::Preparing1)) / 1e6 / fr;
  const f64 back_ms = static_cast<f64>(take(Gauge::CopyBack0)) / 1e3 / fr;
  const f64 back_mb = static_cast<f64>(take(Gauge::CopyBack1)) / 1e6 / fr;
  const f64 dropped = static_cast<f64>(take(Gauge::TakeDropped)) / fr;
  plots.taken(kTakenEachSecond.data(), kTakenEachSecond.size());
  const f64 indirect = static_cast<f64>(take(Gauge::TakeIndirect)) / fr;
  const u64 mesh_largest = take(Gauge::MeshGroups0);
  const f64 mesh_groups = static_cast<f64>(take(Gauge::MeshGroups1)) / fr;
  const u64 spent = take(Gauge::BudgetSpent0);
  const u64 full = take(Gauge::BudgetSpent1);
  say(Level::Debug,
      std::format("indirect mesh dispatches: the largest group count asked for {} (run: at most 65535), {:.0f} groups "
                  "asked per frame by records clamped for their own draw (alone or replayed); the most of a list's "
                  "indirect budget one run spent {:.2f}%, {} runs spent all of it (their later records ran empty)",
                  mesh_largest, mesh_groups, static_cast<f64>(spent) * 100.0 / static_cast<f64>(1u << 27), full));
  {
    const f64 n0 = static_cast<f64>(take(Gauge::ClampNotes0)) / fr;
    const f64 n1 = static_cast<f64>(take(Gauge::ClampNotes1)) / fr;
    say(Level::Debug, std::format("indirect records the clamp bounded per frame: for their own execution {:.1f}, the "
                                  "counts of {:.2f} of them changed (bounds or budget)",
                                  n1, n0));
  }
  {
    say(Level::Debug,
        std::format("buffers in the card's memory that the CPU maps (GPU upload heaps), since the start: windows "
                    "outside buffers {} MB alive ({} made, {} left in the PC's memory for room), {} declarations of "
                    "shader writes to them (the CPU reads those over the bus); list scratch {} chunks {} MB",
                    load(Gauge::Mapped0) >> 20, load(Gauge::Mapped1), load(Gauge::Mapped2), load(Gauge::Mapped3),
                    load(Gauge::ScratchOnCard0), load(Gauge::ScratchOnCard1) >> 20));
    std::array<f64, 5> r{};
    for (usize i = 0; i < 5; ++i) r[i] = static_cast<f64>(take(gauge_at(Gauge::MappedRead0, i))) / 1e6 / fr;
    say(Level::Debug,
        std::format("  read by the CPU from copies mapped in the card's memory (write-combined, over the bus; each "
                    "megabyte costs some tens of milliseconds), MB per frame: snapshots of declared ranges {:.3f}, the "
                    "compare after the card {:.3f}, the landing's merges {:.3f}, diagnostics {:.3f}",
                    r[0], r[1], r[3], r[4]));
  }
  {
    std::array<u64, 8> r{};
    for (usize i = 0; i < 8; ++i) r[i] = take(gauge_at(Gauge::Race0, i));
    say(Level::Debug,
        std::format("  shader-written bytes at risk since the last line (each kind warned the first 8 times): declared "
                    "ranges released while a flight in the air still declared them {} (diagnostics builds), released "
                    "twice by one landing {}, snapshots given back with parts not yet taken {}, compares or merges "
                    "that found no snapshot {}, merges left with title memory not there {}; snapshot parts taken {}; "
                    "4 KiB pieces of our writes into title memory that failed {}",
                    r[0], r[1], r[2], r[4], r[5], r[6], r[7]));
  }
  side(Side::LateLine, fr);
  const std::optional<f64> busy = table().card_clock_line ? table().card_clock_line(fr, ms) : std::nullopt;
  headline.add(secs_f64(elapsed), fr, {cpu, gpu, copy_ms, copy_mb, back_ms, back_mb, draws, dropped, indirect}, busy);
  if (table().overlay_second) table().overlay_second(busy, copy_mb);
  side(Side::HostmemSecond, 0);
  side(Side::HeapfeedLine, fr);
  side(Side::CopyLine, fr);
  side(Side::PresentsAheadLine, 0);
  side(Side::BackLine, fr);
  {
    const f64 passes = static_cast<f64>(take(Gauge::CardPasses0)) / fr;
    const f64 pieces = static_cast<f64>(take(Gauge::CardPasses1)) / fr;
    const f64 compares = static_cast<f64>(take(Gauge::CardPasses2)) / fr;
    if (passes + compares > 0.0)
      say(Level::Debug, std::format("our passes over copies in the card's memory per frame: {:.0f} hash passes over "
                                    "{:.0f} pieces after ranges were sent up, {:.0f} compare passes",
                                    passes, pieces, compares));
  }
  {
    const f64 changes = static_cast<f64>(take(Gauge::Remaps0)) / 1.0 / fr;
    const f64 waiting = static_cast<f64>(take(Gauge::Remaps1)) / 1e3 / fr;
    const f64 under_way = static_cast<f64>(take(Gauge::Remaps2)) / 1e3 / fr;
    if (changes > 0.0) {
      std::array<f64, 12> v{};
      for (usize i = 0; i < 12; ++i) v[i] = static_cast<f64>(take(gauge_at(Gauge::ViewCalls0, i))) / fr;
      // maps, mapped, unmaps, unmapped, cuts, again, faults, late, section, place, singly, joined
      say(Level::Debug,
          std::format("changes of title memory's mapping per frame: {:.0f}, {:.1f} ms of them waiting for reads in "
                      "place, {:.1f} ms under way (each holds the bytes it changes); views mapped {:.1f} showing "
                      "{:.1f} pages, taken away {:.1f} showing {:.1f} pages, of them {:.1f} for a part only ({:.1f} "
                      "pages mapped again) and {:.1f} to be mapped again as part of a longer view; views that ended "
                      "short of the pages asked for: {:.1f} at a page of another section, {:.1f} at a page not at the "
                      "next place of the section, {:.1f} pages mapped one by one over placeholders that would not "
                      "join; title threads' faults in such a gap: {:.2f} waited out, {:.2f} that found the address "
                      "mapped again; views alive now {}",
                      changes, waiting, under_way, v[0], v[1], v[2], v[3], v[4], v[5], v[11], v[8], v[9], v[10], v[6],
                      v[7], load(Gauge::ViewsAlive)));
    }
    side(Side::PagerLine, fr);
    side(Side::MipsLine, fr);
    side(Side::SlotfreeLine, fr);
  }
  const f64 picked = static_cast<f64>(take(Gauge::HeapBufferPasses)) / fr;
  const f64 picked_ms = static_cast<f64>(take(Gauge::HeapBufferMicros)) / 1e3 / fr;
  const f64 picked_views = static_cast<f64>(take(Gauge::HeapPassViews0)) / fr;
  const f64 picked_copies = static_cast<f64>(take(Gauge::HeapPassViews1)) / fr;
  const f64 twin_to_depth = static_cast<f64>(take(Gauge::Twins2)) / fr;
  const f64 twin_to_colour = static_cast<f64>(take(Gauge::Twins3)) / fr;
  const f64 planes = static_cast<f64>(take(Gauge::Planes0)) / fr;
  std::array<u64, 10> card{};
  for (usize i = 0; i < 10; ++i) card[i] = take(gauge_at(Gauge::CardStats0, i));
  if (elapsed_ns(now, logged) >= 5'000'000'000) {
    logged = now;
    const f64 lf = static_cast<f64>(std::exchange(line_frames, 0));
    intervals_line();
    {
      const f64 t0 = static_cast<f64>(take(Gauge::Small1)) / lf;
      const f64 t1 = static_cast<f64>(take(Gauge::Small2)) / lf;
      std::array<f64, 4> merge{};
      for (usize i = 0; i < 4; ++i) merge[i] = static_cast<f64>(take(gauge_at(Gauge::MergeSettles0, i))) / lf;
      say(Level::Debug,
          std::format("small title buffers' copies (under the least size of a copy in the card's memory) alive: {} in "
                      "the PC's memory; per frame: {:.0f} asked for in the card's memory, {:.0f} in the PC's memory "
                      "only; settles asked by the merge of title bytes under flights' writes, per frame, by why: not "
                      "write-watched {:.2f}, the journal could not say {:.2f}, no snapshot {:.2f}, too many changed "
                      "runs for copies in the card's memory {:.2f}",
                      load(Gauge::Small0), t0, t1, merge[0], merge[1], merge[2], merge[3]));
    }
    {
      const auto per_frame = [&](usize i) { return static_cast<f64>(card[i]) / fr; };
      say(Level::Debug,
          std::format("host copies in the card's memory: {} copies {} MB, their bytes from before {} MB; per frame: "
                      "{:.1f} MB sent up in {:.0f} ranges, {:.0f} pieces compared on the card, {:.0f} of them fetched "
                      "({:.1f} MB) with {:.1f} more waits for the card ({:.1f} ms)",
                      card[7], card[8] >> 20, card[9] >> 20, per_frame(0) / 1e6, per_frame(1), per_frame(2),
                      per_frame(3), per_frame(4) / 1e6, per_frame(5), per_frame(6) / 1e3));
    }
    side(Side::MadeLog, lf);
    side(Side::AllocatorsLog, lf);
    {
      std::array<f64, 5> why{};
      for (usize i = 0; i < 5; ++i) why[i] = static_cast<f64>(take(gauge_at(Gauge::HeapPassWhy0, i))) / lf;
      const f64 freed0 = static_cast<f64>(take(Gauge::FreedSlots0)) / lf;
      const f64 freed1 = static_cast<f64>(take(Gauge::FreedSlots1)) / lf;
      say(Level::Debug,
          std::format("buffer views picked by index, looked at per frame by what named them: {:.0f} written, {:.0f} "
                      "whose view a release ended, {:.0f} whose memory's host copies changed, {:.0f} in a pass over "
                      "all of them, no sweep in this build; view slots the title freed per frame: {:.0f}, {:.0f} of "
                      "them holding a buffer view (named as written)",
                      why[0], why[1], why[2], why[3], freed0, freed1));
    }
    say(Level::Debug,
        std::format("heap buffer views picked by index per frame: {:.1f} passes, {:.1f} ms, {:.0f} buffer views looked "
                    "at, {:.0f} host copies refreshed; texture slots written so far: {} placed, {} of objects; buffer "
                    "views left null as the host would refuse them, so far: {}",
                    picked, picked_ms, picked_views, picked_copies, load(Gauge::PlacedTextureSlots),
                    load(Gauge::ObjectTextureSlots), load(Gauge::RefusedViews)));
    say(Level::Debug,
        std::format("depth textures with unordered access, so far: {} made, bound as depth {} times, cleared as depth "
                    "{} times, unordered views refused {} times; depth twins: {} alive, {} depth textures left without "
                    "one; per frame: twin copies {:.1f} into depth textures and {:.1f} into twins, depth planes drawn "
                    "from their twins {:.1f}; depth planes not given back to a twin, so far: {}",
                    load(Gauge::DepthUnordered0), load(Gauge::DepthUnordered1), load(Gauge::DepthUnordered2),
                    load(Gauge::DepthUnordered3), load(Gauge::Twins0), load(Gauge::Twins1), twin_to_depth,
                    twin_to_colour, planes, load(Gauge::Planes1)));
    {
      const HeadlineFigures h = std::exchange(headline, Headline{}).figures();
      const auto& f = h.per_frame;
      say(Level::Info,
          std::format("{:.1f} fps, {:.1f} ms/frame ({:.1f} ms preparing: copies {:.1f} ms {:.1f} MB; {:.1f} ms on the "
                      "GPU; {:.1f} ms copying back {:.1f} MB), {:.0f} draws/frame; dropped per frame: {:.0f} without a "
                      "host pipeline ({} being made), {:.0f} indirect executions; {}",
                      h.fps, h.ms, f[0], f[2], f[3], f[1], f[4], f[5], f[6], f[7], load(Gauge::Making), f[8],
                      busy_text(h.busy)));
    }
    if (table().video_memory_groups)
      if (const auto groups = table().video_memory_groups()) say(Level::Info, card_memory_line(*groups));
    side(Side::ReflexLine, 0);
    // (upstream-open/0207)
    side(Side::RecordPriorityLine, 0);
    side(Side::CardzonesReport, 0);
    side(Side::MemoryLine, 0);
    side(Side::EveryReport, 0);
  }
  if (!caption) {
    std::vector<char16_t> buffer(512, 0);
    const int n = table().window_text ? table().window_text(hwnd, buffer.data(), 512) : 0;
    const usize keep_n = static_cast<usize>(std::max(n, 0));
    if (keep_n < buffer.size()) buffer.resize(keep_n);
    caption = std::move(buffer);
  }
  std::vector<char16_t> text = *caption;
  const std::string_view name = table().build_name ? table().build_name() : std::string_view{"dev"};
  append_utf16(text, std::format(" | LarpCity {} {:.0f} fps {:.1f} ms/frame {:.0f} draws/frame", name, fps, ms, draws));
  text.push_back(0);
  if (table().set_caption) table().set_caption(hwnd, std::move(text));
}

}  // namespace larp::gpu::host
