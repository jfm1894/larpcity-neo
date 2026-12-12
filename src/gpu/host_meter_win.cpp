// host.rs's frame meter: the real MeterCalls. The counters of modules not yet wired here (load/take), the other
// modules' lines (side) but presents_ahead_line, overlay::perf::second, the profiler's plots and the card's video
// memory groups stay unset (answer 0 / do nothing) until host-21's install maps them; see scratch STATE.md.
#include "larp/gpu/host_meter.h"

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <utility>

#include "larp/gpu/host.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/pipeline.h"

#include <windows.h>

namespace larp::gpu::host {

namespace {

i64 real_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void real_side(Side which, f64 frames) {
  if (which == Side::PresentsAheadLine) presents_ahead_line();
  // upstream-open/0208: a second of play's frames (a u32 count the meter passes as f64), or one that was not.
  if (which == Side::PipelineGameplayFrames) pipeline::note_gameplay_frames(static_cast<u64>(frames));
  if (which == Side::PipelineNonGameplayWindow) pipeline::note_non_gameplay_window();
}

void real_log(Level level, std::string_view text) { log_text(level, "larp_gpu::host", text); }

int real_window_text(void* hwnd, char16_t* buffer, int len) {
  return InternalGetWindowText(static_cast<HWND>(hwnd), reinterpret_cast<wchar_t*>(buffer), len);
}

// Setting the text waits for the window's thread, so a thread of ours does it and presenting never waits; it takes
// the newest text when free (the Rust's PENDING/SETTER, host.rs 15118-15140).
struct Pending {
  std::mutex mu;
  std::optional<std::pair<void*, std::vector<char16_t>>> next;
  std::once_flag setter;
};

Pending& pending() {
  static Pending* p = new Pending;  // leaked: the setter thread lives as long as the process
  return *p;
}

void real_set_caption(void* hwnd, std::vector<char16_t> text) {
  Pending& p = pending();
  {
    const std::scoped_lock lock(p.mu);
    p.next.emplace(hwnd, std::move(text));
  }
  std::call_once(p.setter, [] {
    std::thread([] {
      Pending& q = pending();
      for (;;) {
        std::optional<std::pair<void*, std::vector<char16_t>>> next;
        {
          const std::scoped_lock lock(q.mu);
          next = std::exchange(q.next, std::nullopt);
        }
        if (next) SetWindowTextW(static_cast<HWND>(next->first), reinterpret_cast<const wchar_t*>(next->second.data()));
        else std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
    }).detach();
  });
}

std::optional<f64> real_card_clock_line(f64 frames, f64 ms) { return card_clock_line(frames, ms); }

std::string_view real_build_name() {
  if (const auto name = create_calls().build_name) return name();
  return "dev";
}

}  // namespace

namespace detail {
MeterCalls real_meter_calls() {
  MeterCalls c;
  c.now_ns = real_now_ns;
  c.side = real_side;
  c.card_clock_line = real_card_clock_line;
  c.log = real_log;
  c.window_text = real_window_text;
  c.set_caption = real_set_caption;
  c.build_name = real_build_name;
  return c;
}
}  // namespace detail

}  // namespace larp::gpu::host
