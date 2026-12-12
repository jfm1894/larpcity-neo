// cardzones.rs's sums (gpu-mods-c-2): whether they are on, the frames, the title's phase, the waits ahead of a
// submission and how it was sent, the landed lists' stretches by name, the time between lists, the report, the names.
#include "larp/gpu/cardzones.h"

#include <algorithm>
#include <atomic>
#include <format>
#include <mutex>

#include "larp/gpu/pipeline.h"
#include "larp/gpu/queues.h"

namespace larp::gpu::cardzones {

CardzonesCalls real_cardzones_calls() noexcept;  // cardzones_win.cpp

#if !defined(_WIN32)
CardzonesCalls real_cardzones_calls() noexcept { return {}; }  // nothing to call: the module runs on Windows only
#endif

namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;

std::atomic<const CardzonesCalls*> g_calls{nullptr};

const CardzonesCalls& calls() noexcept { return cardzones_calls(); }

// times(): -1 not read yet.
std::atomic<int> g_times{-1};

// FULL, FRAMES.
std::atomic<u64> g_full{0};
std::atomic<u64> g_frames{0};

// SCOPE.
thread_local const char* t_scope = nullptr;

// WAITS, Sending::now's SUBMISSIONS, SENT.
std::array<std::atomic<u8>, 2> g_waits{};
std::atomic<u64> g_submissions{0};
thread_local Sending t_sent{};

// SUMS.
using Sums = std::map<std::string, Sum, std::less<>>;
std::array<std::mutex, 2> g_sums_lock;
std::array<std::optional<Sums>, 2> g_sums;

// SPANS.
struct Span {
  u64 start = 0;
  u64 end = 0;
  Sending sent;
  std::string last;
};
struct Spans {
  std::vector<Span> spans;
  u64 reach = 0;
  std::string last;
  u64 submission = 0;
};
std::array<std::mutex, 2> g_spans_lock;
std::array<Spans, 2> g_spans;

// READ_BACKS.
std::array<std::mutex, 2> g_read_backs_lock;
std::array<Sum, 2> g_read_backs{};

// NAMES: the names file's hash -> name, per generation of forget_env.
std::mutex g_names_lock;
std::optional<std::map<std::string, std::string, std::less<>>> g_names;

// Adds a landed list's stretches to the sums of `queue` (sum).
void sum(usize queue, std::span<const Mark> marks, std::span<const u64> t) {
  const std::scoped_lock lock(g_sums_lock[queue]);
  if (!g_sums[queue].has_value()) g_sums[queue].emplace();
  Sums& sums = *g_sums[queue];
  for (usize k = 0; k < marks.size(); ++k) {
    const u64 ticks = t[k + 1] > t[k] ? t[k + 1] - t[k] : 0;
    auto it = sums.find(marks[k].name);
    if (it == sums.end()) it = sums.emplace(marks[k].name, Sum{}).first;
    Sum& s = it->second;
    s.stretches += 1;
    s.ticks += ticks;
    s.longest = std::max(s.longest, ticks);
  }
}

const char* const kBetween = "between lists";

}  // namespace

const CardzonesCalls& cardzones_calls() noexcept {
  const CardzonesCalls* c = g_calls.load(std::memory_order_acquire);
  if (c != nullptr) return *c;
  static const CardzonesCalls real = real_cardzones_calls();
  return real;
}

void set_cardzones_calls(const CardzonesCalls& c) noexcept {
  CardzonesCalls merged = real_cardzones_calls();
  const auto take = [](auto& to, auto from) {
    if (from != nullptr) to = from;
  };
  take(merged.env, c.env);
  take(merged.read_file, c.read_file);
  take(merged.queue_clock, c.queue_clock);
  take(merged.info, c.info);
  take(merged.framewaits_report, c.framewaits_report);
  take(merged.tablefill_report, c.tablefill_report);
  take(merged.ways_report, c.ways_report);
  take(merged.device, c.device);
  take(merged.host_present, c.host_present);
  take(merged.create_query_heap, c.create_query_heap);
  take(merged.create_readback, c.create_readback);
  take(merged.map, c.map);
  take(merged.committed, c.committed);
  take(merged.release, c.release);
  take(merged.end_query, c.end_query);
  take(merged.resolve, c.resolve);
  take(merged.tracy_connected, c.tracy_connected);
  take(merged.row, c.row);
  take(merged.row_begin, c.row_begin);
  take(merged.row_end, c.row_end);
  g_calls.store(new CardzonesCalls(merged), std::memory_order_release);
}

bool times() noexcept {
  int v = g_times.load(kRelaxed);
  if (v < 0) {
    const CardzonesCalls& c = calls();
    std::optional<std::string> value;
    if (c.env != nullptr) value = c.env("LARP_CARD_TIMES");
    v = value == "full" ? 2 : (parse_times(value) ? 1 : 0);
    int expected = -1;
    if (!g_times.compare_exchange_strong(expected, v, kRelaxed)) v = expected;
  }
  return v > 0;
}

void full() noexcept { g_full.fetch_add(1, kRelaxed); }

void frame() noexcept {
  if (times()) g_frames.fetch_add(1, kRelaxed);
}

const char* title_records(const char* what) noexcept { return std::exchange(t_scope, what); }

const char* scope() noexcept { return t_scope; }

void behind(usize queue, u8 what) noexcept {
  if (times()) g_waits[queue].fetch_or(what, kRelaxed);
}

const char* behind_name(u8 behind) noexcept {
  switch (behind) {
    case 0:
      return "no wait put on the queue";
    case kWaitCopy:
      return "behind a wait for the copy queue";
    case kWaitOther:
      return "behind a wait for the other queue";
    case kWaitFetch:
      return "behind a wait for the relay's fetch";
    default:
      return "behind waits of several kinds";
  }
}

Sending sending_now(usize queue) noexcept {
  Sending s;
  s.submission = g_submissions.fetch_add(1, kRelaxed) + 1;
  const CardzonesCalls& c = calls();
  if (c.queue_clock != nullptr) {
    if (const auto clock = c.queue_clock(queue)) s.clock = clock->first;
  }
  s.behind = g_waits[queue].exchange(0, kRelaxed);
  return s;
}

void sending(usize queue) noexcept {
  if (!times()) return;
  if (t_sent.submission == 0) {
    t_sent = sending_now(queue);
  } else {
    // A wait put between a submission's sends holds lists inside it, not the next submission.
    g_waits[queue].store(0, kRelaxed);
  }
}

Sending sent_at() noexcept { return std::exchange(t_sent, Sending{}); }

void Sum::add(u64 t) noexcept {
  if (t > 0) {
    stretches += 1;
    ticks += t;
    longest = std::max(longest, t);
  }
}

void landed_sums(usize queue, std::span<const Mark> marks, std::span<const u64> t, usize closed, bool probed,
                 Sending sent) {
  sum(queue, marks, t);
  // The list's end: its close, or behind the read-back a close that measured it took first.
  u64 end = t[closed - 1];
  if (probed) {
    {
      const std::scoped_lock lock(g_read_backs_lock[queue]);
      g_read_backs[queue].add(t[closed] > end ? t[closed] - end : 0);
    }
    end = std::max(end, t[closed]);
  }
  const std::scoped_lock lock(g_spans_lock[queue]);
  g_spans[queue].spans.push_back(Span{t[0], end, sent, marks[marks.size() - 1].name});
}

Gaps between(usize queue, u64 late) {
  const std::scoped_lock lock(g_spans_lock[queue]);
  Spans& spans = g_spans[queue];
  std::vector<Span> landed = std::exchange(spans.spans, {});
  // (The Rust's sort is unstable: lists on one queue do not start at one tick.)
  std::stable_sort(landed.begin(), landed.end(), [](const Span& a, const Span& b) { return a.start < b.start; });
  Gaps gaps;
  for (Span& s : landed) {
    if (spans.reach != 0 && s.start > spans.reach) {
      const u64 gap = s.start - spans.reach;
      gaps.all.add(gap);
      u64 had = 0;
      if (s.sent.submission != 0 && s.sent.submission == spans.submission) {
        gaps.inside.add(gap);
        had = gap;
      } else if (s.sent.clock == 0) {
        gaps.unknown.add(gap);
      } else {
        const u64 cut = std::clamp(s.sent.clock, spans.reach, s.start);
        gaps.unsent.add(cut - spans.reach);
        gaps.sent.add(s.start - cut);
        const usize behind = s.sent.behind & 7;
        gaps.sent_behind[behind].add(s.start - cut);
        const u64 lead = spans.reach > s.sent.clock ? spans.reach - s.sent.clock : 0;
        gaps.sent_lead[behind].add(lead);
        if (lead < late) gaps.sent_late[behind].add(s.start - cut);
        had = s.start - cut;
      }
      if (had > 0) {
        auto it = gaps.after.find(spans.last);
        if (it == gaps.after.end()) it = gaps.after.emplace(spans.last, Sum{}).first;
        it->second.add(had);
      }
    }
    if (s.end >= spans.reach) {
      spans.reach = s.end;
      spans.last = std::move(s.last);
      spans.submission = s.sent.submission;
    }
  }
  return gaps;
}

namespace {
// Every landed interval goes into one bucket. Gaps are deliberately
// excluded, as are the overlapping summaries of draws by last stage.
std::string_view category(std::string_view name) {
  if (name.starts_with(kDraws)) {
    name.remove_prefix(kDraws.size());
    const bool pixel = name.find(" + pixel ") != name.npos || name.find("[pixel ") != name.npos;
    if (name.starts_with("mesh ") || name.find(" + mesh ") != name.npos || name.find("[mesh ") != name.npos)
      return pixel ? "mesh+pixel" : "mesh";
    if (name.starts_with("vertex ") || name.find("[vertex ") != name.npos)
      return pixel ? "vertex+pixel" : "vertex";
    return "other draws";
  }
  if (name == "draws") return "other draws";
  if (name == "dispatches" || name.starts_with("compute ") || name.find("[compute ") != name.npos)
    return "dispatch";
  if (name.starts_with("layer: ")) return "layer";
  if (name == kStart) return "list start";
  return "other";
}

std::string queue_totals(usize queue, const Sums& sums, f64 frames, u64 rate) {
  struct Bucket {
    u64 ticks = 0;
    u64 stretches = 0;
    usize kinds = 0;
    u64 small = 0;
  };
  std::map<std::string_view, Bucket> buckets;
  const f64 scale = 1000.0 / static_cast<f64>(rate) / frames;
  for (const auto& [name, s] : sums) {
    auto& b = buckets[category(name)];
    b.ticks += s.ticks;
    b.stretches += s.stretches;
    ++b.kinds;
    if (static_cast<f64>(s.ticks) * scale < 0.1) b.small += s.ticks;
  }
  std::string result = std::format("GPU totals {} queue over {:.0f} frames (ms/frame, stretches/frame, kinds, "
                                   "ms/frame in kinds below 0.1 ms/frame)",
                                   queue == queues::kGraphics ? "graphics" : "compute", frames);
  for (const auto& [key, b] : buckets) {
    result += std::format("; {} {:.4f} {:.2f} {} {:.4f}", key, static_cast<f64>(b.ticks) * scale,
                          static_cast<f64>(b.stretches) / frames, b.kinds, static_cast<f64>(b.small) * scale);
  }
  return result;
}
}  // namespace

void report() {
  if (!times()) return;
  const CardzonesCalls& c = calls();
  const f64 frames = static_cast<f64>(std::max<u64>(g_frames.exchange(0, kRelaxed), 1));
  struct Row {
    f64 ms;
    f64 n;
    f64 longest;
    std::string name;
  };
  std::vector<Row> all;
  std::array<std::pair<f64, usize>, 2> per_queue{};
  // The draws again by the program of their last stage.
  std::map<std::string, f64, std::less<>> last_stage;
  std::vector<std::string> stood;
  for (usize queue = 0; queue < 2; ++queue) {
    std::optional<u64> hz;
    if (c.queue_clock != nullptr) {
      if (const auto clock = c.queue_clock(queue); clock.has_value() && clock->second != 0) hz = clock->second;
    }
    Gaps gaps = between(queue, hz.has_value() ? *hz * kSentLateMs / 1000 : 0);
    std::optional<Sums> taken;
    {
      const std::scoped_lock lock(g_sums_lock[queue]);
      taken = std::exchange(g_sums[queue], std::nullopt);
    }
    if (!taken.has_value()) continue;
    if (!hz.has_value()) continue;
    const Sums& sums = *taken;
    const u64 rate = *hz;
    const auto ms = [rate](u64 ticks) { return static_cast<f64>(ticks) * 1e3 / static_cast<f64>(rate); };
    f64 total = -0.0;
    for (const auto& [name, s] : sums) total += ms(s.ticks);
    if (g_times.load(kRelaxed) == 2 && c.info != nullptr) c.info(queue_totals(queue, sums, frames, rate));
    per_queue[queue] = {total / frames, sums.size()};
    const char* tag = queue == 0 ? "" : " (compute queue)";
    for (const auto& [name, s] : sums) {
      if (name.starts_with(kDraws)) {
        const std::string_view programs = std::string_view(name).substr(kDraws.size());
        const usize at = programs.rfind(" + ");
        const std::string_view last = at == std::string_view::npos ? programs : programs.substr(at + 3);
        auto it = last_stage.find(last);
        if (it == last_stage.end()) it = last_stage.emplace(std::string(last), 0.0).first;
        it->second += ms(s.ticks) / frames;
      }
    }
    for (const auto& [name, s] : sums) {
      all.push_back(Row{ms(s.ticks) / frames, static_cast<f64>(s.stretches) / frames, ms(s.longest),
                        std::format("{}{}", name, tag)});
    }
    const auto gap = [&](const Sum& s, std::string name) {
      if (s.stretches > 0) {
        all.push_back(Row{ms(s.ticks) / frames, static_cast<f64>(s.stretches) / frames, ms(s.longest), std::move(name)});
      }
    };
    gap(gaps.all, std::format("{}{}", kBetween, tag));
    gap(gaps.inside, std::format("{}: lists of one submission{}", kBetween, tag));
    gap(gaps.unsent, std::format("{}: a submission not yet sent{}", kBetween, tag));
    gap(gaps.sent, std::format("{}: a submission sent and not begun{}", kBetween, tag));
    for (usize b = 0; b < 8; ++b) {
      const Sum& s = gaps.sent_behind[b];
      if (s.stretches > 0) {
        const Sum& late = gaps.sent_late[b];
        const Sum& lead = gaps.sent_lead[b];
        stood.push_back(std::format(
            "{}{} {:.3f} ms in {:.1f} stretches, of them {:.3f} ms in {:.1f} before a submission sent under {} ms "
            "before the list ahead of it ended or after; {:.1f} were sent before that, by {:.2f} ms on average and "
            "{:.2f} at most",
            behind_name(static_cast<u8>(b)), tag, ms(s.ticks) / frames, static_cast<f64>(s.stretches) / frames,
            ms(late.ticks) / frames, static_cast<f64>(late.stretches) / frames, kSentLateMs,
            static_cast<f64>(lead.stretches) / frames, ms(lead.ticks) / static_cast<f64>(std::max<u64>(lead.stretches, 1)),
            ms(lead.longest)));
      }
      gap(s, std::format("{}: a submission sent and not begun, {}{}", kBetween, behind_name(static_cast<u8>(b)), tag));
    }
    gap(gaps.unknown, std::format("{}: when a submission was sent not read{}", kBetween, tag));
    // What the read-backs of all the lists took, by those measured.
    Sum read;
    {
      const std::scoped_lock lock(g_read_backs_lock[queue]);
      read = std::exchange(g_read_backs[queue], Sum{});
    }
    read.ticks *= kProbeEvery;
    read.stretches *= kProbeEvery;
    gap(read, std::format("{}: the lists' read-backs of their timestamps, by one in {} measured{}", kBetween,
                          kProbeEvery, tag));
    if (queue == queues::kGraphics) {
      std::vector<std::pair<std::string, Sum>> after(gaps.after.begin(), gaps.after.end());
      std::stable_sort(after.begin(), after.end(),
                       [](const auto& a, const auto& b) { return a.second.ticks > b.second.ticks; });
      for (usize i = 0; i < after.size() && i < 3; ++i) {
        gap(after[i].second, std::format("{}: a list the queue had and not begun, after {}", kBetween, after[i].first));
      }
    }
  }
  std::stable_sort(all.begin(), all.end(), [](const Row& a, const Row& b) { return a.ms > b.ms; });
  std::string heaviest;
  for (usize i = 0; i < all.size() && i < 40; ++i) {
    if (i > 0) heaviest += "; ";
    heaviest += std::format("{} {:.3f} ({:.1f}, {:.3f})", all[i].name, all[i].ms, all[i].n, all[i].longest);
  }
  std::vector<std::pair<std::string, f64>> stages(last_stage.begin(), last_stage.end());
  std::stable_sort(stages.begin(), stages.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
  std::string draws;
  for (usize i = 0; i < stages.size() && i < 30; ++i) {
    if (i > 0) draws += "; ";
    draws += std::format("{} {:.3f}", stages[i].first, stages[i].second);
  }
  const f64 not_taken = static_cast<f64>(g_full.exchange(0, kRelaxed)) / frames;
  if (c.info != nullptr) {
    c.info(std::format(
        "the card's time by what ran (LARP_CARD_TIMES), per frame over {:.0f} frames: graphics queue {:.2f} ms in {} "
        "kinds, compute queue {:.2f} ms in {} kinds, {:.1f} marks not taken (list full); the heaviest as ms a frame "
        "(stretches a frame, the longest stretch in ms): {}; the draws of all pipelines by their last stage's program "
        "(the pixel program where there is one), the heaviest thirty of {} as ms a frame: {}",
        frames, per_queue[0].first, per_queue[0].second, per_queue[1].first, per_queue[1].second, not_taken, heaviest,
        stages.size(), draws));
  }
  if (c.framewaits_report != nullptr) c.framewaits_report(frames);
  if (c.tablefill_report != nullptr) c.tablefill_report(frames);
  if (c.ways_report != nullptr) c.ways_report(frames);
  if (!stood.empty() && c.info != nullptr) {
    std::string joined;
    for (usize i = 0; i < stood.size(); ++i) {
      if (i > 0) joined += "; ";
      joined += stood[i];
    }
    c.info(std::format(
        "the time submissions stood sent and not begun (LARP_CARD_TIMES), per frame over {:.0f} frames, by the waits "
        "put on their queue ahead of them: {}",
        frames, joined));
  }
}

const char* pipeline(const pipeline::HostPipeline& p) {
  if (const char* name = p.card_name.load(std::memory_order_acquire)) return name;
  std::string programs;
  for (usize i = 0; i < p.stages.size(); ++i) {
    if (i > 0) programs += " + ";
    programs += program(p.stages[i].shader->stage, p.stages[i].shader->hash);
  }
  std::string text;
  if (p.compute) {
    text = p.stages.empty() ? std::string("dispatches") : programs;
  } else {
    text = p.stages.empty() ? std::string("draws") : std::format("{}{}", kDraws, programs);
  }
  // Kept for the run (Box::leak).
  char* made = new char[text.size() + 1];
  std::copy(text.begin(), text.end(), made);
  made[text.size()] = '\0';
  const char* expected = nullptr;
  if (!p.card_name.compare_exchange_strong(expected, made, std::memory_order_acq_rel)) {
    delete[] made;
    return expected;
  }
  return made;
}

std::string program(std::string_view stage, std::string_view hash) {
  std::optional<std::string> name;
  {
    const std::scoped_lock lock(g_names_lock);
    if (!g_names.has_value()) {
      g_names.emplace();
      const CardzonesCalls& c = calls();
      std::optional<std::string> path;
      if (c.env != nullptr) path = c.env("LARP_SHADER_NAMES");
      std::optional<std::string> text;
      if (path.has_value() && c.read_file != nullptr) text = c.read_file(*path);
      // read_to_string: not UTF-8 is not read.
      if (text.has_value() && detail::utf8(*text)) {
        for (const std::string_view line : detail::lines(*text)) {
          // line.split('\t'): its first two columns.
          const usize tab = line.find('\t');
          if (tab == std::string_view::npos) continue;
          const std::string_view rest = line.substr(tab + 1);
          const std::string_view second = rest.substr(0, rest.find('\t'));
          if (second.empty()) continue;
          (*g_names)[std::string(line.substr(0, tab))] = std::string(second);
        }
      }
    }
    if (const auto it = g_names->find(hash); it != g_names->end()) name = it->second;
  }
  if (name.has_value() && times()) return std::format("{} [{} {}]", *name, stage, hash);
  if (name.has_value()) return *name;
  return std::format("{} {}", stage, hash);
}

namespace detail {

void forget_env() noexcept {
  g_times.store(-1, kRelaxed);
  const std::scoped_lock lock(g_names_lock);
  g_names.reset();
}

std::vector<std::string_view> lines(std::string_view text) {
  std::vector<std::string_view> out;
  while (!text.empty()) {
    const usize nl = text.find('\n');
    if (nl == std::string_view::npos) {
      out.push_back(text);
      break;
    }
    std::string_view line = text.substr(0, nl);
    if (line.ends_with('\r')) line.remove_suffix(1);
    out.push_back(line);
    text.remove_prefix(nl + 1);
  }
  return out;
}

bool utf8(std::string_view bytes) noexcept {
  usize i = 0;
  const usize n = bytes.size();
  const auto at = [&](usize k) { return static_cast<u8>(bytes[k]); };
  while (i < n) {
    const u8 c = at(i);
    if (c < 0x80) {
      ++i;
      continue;
    }
    usize len = 0;
    u8 lo = 0x80, hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) {
      len = 2;
    } else if (c >= 0xE0 && c <= 0xEF) {
      len = 3;
      if (c == 0xE0) lo = 0xA0;
      if (c == 0xED) hi = 0x9F;
    } else if (c >= 0xF0 && c <= 0xF4) {
      len = 4;
      if (c == 0xF0) lo = 0x90;
      if (c == 0xF4) hi = 0x8F;
    } else {
      return false;
    }
    if (i + len > n) return false;
    if (at(i + 1) < lo || at(i + 1) > hi) return false;
    for (usize k = 2; k < len; ++k) {
      if (at(i + k) < 0x80 || at(i + k) > 0xBF) return false;
    }
    i += len;
  }
  return true;
}

}  // namespace detail

}  // namespace larp::gpu::cardzones
