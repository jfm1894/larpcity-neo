// dlssfg.rs (larp-gpu 06c7b857), part 3d1: taking up a generator and count (switch), the inputs let go
// (forget_inputs), the swap chain's resize (before_resize) and the pacer. See dlssfg.h.
#include <d3d12.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <format>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

#include "larp/core/log.h"
#include "larp/gpu/dlssfg.h"

namespace larp::gpu::dlssfg {

namespace {

constexpr std::string_view kModule = "larp_gpu::dlssfg";
constexpr auto kRelaxed = std::memory_order_relaxed;

const DlssfgCalls& calls() { return dlssfg_calls(); }

void info(const std::string& text) {
  if (calls().log) {
    calls().log(1, text);
    return;
  }
  log_text(Level::Info, kModule, text);
}

u64 completed(void* fence) { return calls().fence_completed ? calls().fence_completed(fence) : ~u64{0}; }
Instant now() { return calls().now ? calls().now() : std::chrono::steady_clock::now(); }

}  // namespace

void forget_inputs() {
  detail::InputState& in = detail::inputs_state();
  {
    std::lock_guard held(in.pending_lock);
    // The Rust's Vec::clear: let go in order.
    while (!in.pending.empty()) in.pending.erase(in.pending.begin());
    in.pending_any.store(false, kRelaxed);
  }
  {
    std::lock_guard held(in.submitted_lock);
    in.submitted.reset();
  }
  {
    std::lock_guard held(in.copies_lock);
    in.copies.reset();
  }
}

u32 switch_to(std::optional<Presenting>& presenting, void* swap_chain, std::array<u32, 2> size, i32 format,
              Generator generator, u32 wanted) {
  detail::State& s = detail::state();
  const u32 current = generated_each();
  if (wanted == current && (wanted == 0 || running() == generator)) return current;
  if (wanted == 0) {
    if (presenting) {
      Presenting p = std::move(*presenting);
      presenting.reset();
      // The last frame's own picture before the caller presents this one; then nothing of ours runs when all of it
      // is released.
      p.catch_up();
      p.wait();
      p.land();
    }
    forget_inputs();
    s.generated_each.store(0, kRelaxed);
    s.running.store(0, kRelaxed);
    info("frame generation: off; the title's frames are presented as they are");
    return 0;
  }
  if (presenting) {
    presenting->anew = true;
    presenting->earlier.reset();
    presenting->failures = 0;
  } else {
    // Of frames before it was on, and maybe of one long before.
    forget_inputs();
    std::optional<Presenting> made = Presenting::make(swap_chain, size, format);
    if (!made) {
      give_up(generator, "no fence", [] { return std::optional<std::string>(); });
      return 0;
    }
    presenting = std::move(made);
    // The Rust's `static PACER: Once`.
    if (!detail::presenting_state().pacer_started.exchange(true) && calls().start_pacer) calls().start_pacer();
  }
  s.generated_each.store(wanted, kRelaxed);
  s.running.store(static_cast<u32>(index(generator)) + 1, kRelaxed);
  info(std::format("{} frame generation: on, {} generated to each frame of the title ({}x) generated_each={}",
                   name(generator), wanted, wanted + 1, wanted));
  return wanted;
}

void before_resize() {
  detail::PresentingState& s = detail::presenting_state();
  std::lock_guard held(s.lock);
  if (!s.presenting) return;
  Presenting& p = *s.presenting;
  s.dropped.fetch_add(p.waiting.size(), kRelaxed);
  p.waiting.clear();
  p.anchor.reset();
  p.anew = true;
  p.earlier.reset();
  p.wait();
}

void pacer(const PacerWait& wait) {
  if (calls().frame_thread) calls().frame_thread();
  if (!(calls().has_host && calls().has_host())) return;
  detail::PresentingState& s = detail::presenting_state();
  std::unique_lock held(s.lock);
  std::optional<Presenting>& presenting = s.presenting;
  for (;;) {
    if (presenting) presenting->land();
    // The first generated picture not yet made: once the card has made it, the pictures that wait move by the time
    // that took, so that each follows the one before by a whole step. Looked at every half millisecond; waited for
    // and shifted by at most anchor_wait_cap (interval / (each + 1) - margin), so the title's own picture (Kept,
    // queued at interval * each / (each + 1)) always stays strictly ahead of its next present across 2x, 3x, and 4x.
    if (presenting && presenting->anchor) {
      Presenting& p = *presenting;
      const auto [value, since] = *p.anchor;
      const bool made = completed(p.fence) >= value;
      // Instant::elapsed: none where the clock reads before `since`.
      const Nanos took = std::max(Nanos{0}, std::chrono::duration_cast<Nanos>(now() - since));
      const u32 each = std::max({static_cast<u32>(p.waiting.size()), generated_each(), u32{1}});
      const Nanos most = anchor_wait_cap(p.interval, each);
      if (made || took >= most) {
        p.anchor.reset();
        const Nanos shift = std::min(took, most);
        for (std::pair<Instant, Shown>& w : p.waiting) w.first += shift;
      } else {
        if (!wait(held, Nanos{500'000})) return;
        continue;
      }
    }
    std::optional<Instant> due;
    if (presenting && !presenting->waiting.empty()) due = presenting->waiting.front().first;
    if (!due) {
      if (!wait(held, std::nullopt)) return;
      continue;
    }
    const Instant at = *due;
    const Instant t = now();
    if (at > t) {
      if (!wait(held, std::chrono::duration_cast<Nanos>(at - t))) return;
      continue;
    }
    if (presenting) {
      if (const std::optional<std::pair<Shown, u64>> taken = take_due(presenting->waiting, t)) {
        if (taken->second != 0) s.dropped.fetch_add(taken->second, kRelaxed);
        presenting->show(taken->first);
      }
    }
  }
}

void pacer_thread() {
  pacer([](std::unique_lock<std::mutex>& held, std::optional<Nanos> at_most) {
    std::condition_variable& waiting = detail::presenting_state().waiting;
    if (at_most) {
      waiting.wait_for(held, *at_most);
    } else {
      waiting.wait(held);
    }
    return true;
  });
}

}  // namespace larp::gpu::dlssfg
