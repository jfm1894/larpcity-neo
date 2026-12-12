// host.rs's frame meter (larp-gpu at 06c7b857, host.rs 14549-15150, with the release patches upstream-open/0207
// and 0208 of its report: rs-patched host.rs 14558-15154): the profiler's plots at each present
// (Plots), the logged frame line's figures summed over every second since it was last said (Headline), and the
// Meter counting presented frames: the one-second figures, the lines of the five-second report, the window's
// caption. Pure text and arithmetic: every counter, other module's line, clock, log and window call is a
// `MeterCalls` entry, so the refdiff and the unit tests run on stand-ins. The diagnostics-only parts (copystat,
// TAKEN_BY_LINES, the drops and slow asks lines, the other modules' diagnostics lines) are not ported.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/log.h"

namespace larp::gpu::host {

// Every counter the meter reads (load) or takes (swap to 0), one id per element of the Rust's arrays.
enum class Gauge : u16 {
  Drawn, Dispatched, DroppedNow, TakeDropped, TakeIndirect, Started, Making, ViewsAlive, PlacedTextureSlots,
  ObjectTextureSlots, RefusedViews, HeapBufferPasses, HeapBufferMicros,
  SubmissionUs0, SubmissionUs1, Preparing0, Preparing1, CopyBack0, CopyBack1, MeshGroups0, MeshGroups1,
  BudgetSpent0, BudgetSpent1, ClampNotes0, ClampNotes1,
  Mapped0, Mapped1, Mapped2, Mapped3, MappedRead0, MappedRead1, MappedRead2, MappedRead3, MappedRead4,
  Race0, Race1, Race2, Race3, Race4, Race5, Race6, Race7, ScratchOnCard0, ScratchOnCard1,
  CardPasses0, CardPasses1, CardPasses2, Remaps0, Remaps1, Remaps2,
  ViewCalls0, ViewCalls1, ViewCalls2, ViewCalls3, ViewCalls4, ViewCalls5, ViewCalls6, ViewCalls7, ViewCalls8,
  ViewCalls9, ViewCalls10, ViewCalls11, HeapPassViews0, HeapPassViews1,
  HeapPassWhy0, HeapPassWhy1, HeapPassWhy2, HeapPassWhy3, HeapPassWhy4, Twins0, Twins1, Twins2, Twins3,
  Planes0, Planes1, Small0, Small1, Small2, MergeSettles0, MergeSettles1, MergeSettles2, MergeSettles3,
  FreedSlots0, FreedSlots1, DepthUnordered0, DepthUnordered1, DepthUnordered2, DepthUnordered3,
  CardStats0, CardStats1, CardStats2, CardStats3, CardStats4, CardStats5, CardStats6, CardStats7, CardStats8,
  CardStats9,
  Count
};
[[nodiscard]] constexpr Gauge gauge_at(Gauge first, usize i) { return static_cast<Gauge>(static_cast<usize>(first) + i); }

// The other modules' lines and per-frame calls the meter makes, in no order of their own. The last three are the
// release patches': list::record_priority_line (upstream-open/0207, a report line), pipeline::
// note_gameplay_frames(frames) and note_non_gameplay_window() (upstream-open/0208, each second: 500 or more draws
// a frame, or fewer). host-21 maps them once list.rs's and pipeline.rs's parts are ported.
enum class Side : u8 {
  OverlayFrame, CardzonesFrame, LateLine, HostmemSecond, HeapfeedLine, CopyLine, PresentsAheadLine, BackLine,
  PagerLine, MipsLine, SlotfreeLine, MadeLog, AllocatorsLog, ReflexLine, CardzonesReport, MemoryLine, EveryReport,
  RecordPriorityLine, PipelineGameplayFrames, PipelineNonGameplayWindow
};

// Times as nanoseconds of one monotonic clock (the Rust's Instant).
struct MeterCalls {
  i64 (*now_ns)() = nullptr;
  bool (*tracy_on)() = nullptr;                              // larp_tracy::ON
  void (*plot)(std::string_view name, f64 value) = nullptr;  // larp_tracy::plot!
  u64 (*load)(Gauge which) = nullptr;
  u64 (*take)(Gauge which) = nullptr;                        // swap(0) (card_stats, take_dropped/indirect too)
  void (*side)(Side which, f64 frames) = nullptr;            // frames: 0 where the Rust passes none
  std::optional<f64> (*card_clock_line)(f64 frames, f64 ms) = nullptr;
  void (*overlay_second)(std::optional<f64> busy, f64 copy_mb) = nullptr;
  std::optional<std::array<std::array<u64, 4>, 2>> (*video_memory_groups)() = nullptr;  // host_if_initialized()?
  void (*log)(Level level, std::string_view text) = nullptr;
  int (*window_text)(void* hwnd, char16_t* buffer, int len) = nullptr;  // InternalGetWindowText
  void (*set_caption)(void* hwnd, std::vector<char16_t> text) = nullptr;  // the larp-caption thread's SetWindowTextW
  std::string_view (*build_name)() = nullptr;
};
// Unset entries of `calls` keep the real ones.
void set_meter_calls(const MeterCalls& calls);
[[nodiscard]] const MeterCalls& meter_calls();

[[nodiscard]] f64 secs_f64(i64 ns);  // Duration::as_secs_f64

inline constexpr usize kPlotted = 17;
inline constexpr std::array<usize, 7> kTakenEachSecond{2, 4, 5, 6, 7, 8, 9};
inline constexpr usize kHeadlineFigures = 9;

struct Plots {
  std::optional<i64> at;
  std::array<u64, kPlotted> last{};
  static Plots make();
  [[nodiscard]] static std::array<u64, kPlotted> read();
  void frame();
  void taken(const usize* which, usize n);
};

struct HeadlineFigures {
  f64 fps = 0, ms = 0;
  std::array<f64, kHeadlineFigures> per_frame{};
  std::optional<f64> busy;
};

struct Headline {
  f64 secs = 0, frames = 0;
  std::array<f64, kHeadlineFigures> sums{};
  f64 busy = 0, busy_secs = 0;
  void add(f64 secs, f64 frames, const std::array<f64, kHeadlineFigures>& per_frame, std::optional<f64> busy);
  [[nodiscard]] HeadlineFigures figures() const;
  bool operator==(const Headline&) const = default;
};

struct Meter {
  i64 since = 0;
  u32 frames = 0;
  u64 line_frames = 0;
  Headline headline;
  u64 drawn = 0;
  i64 logged = 0;
  std::optional<i64> presented;
  std::vector<u32> intervals;
  std::optional<std::vector<char16_t>> caption;
  Plots plots;

  static Meter make();
  void intervals_line();
  void frame(void* hwnd);
  void frame_at(void* hwnd, i64 now);
};

}  // namespace larp::gpu::host
