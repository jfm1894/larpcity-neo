// slotfree.rs (gpu-mods-c-1): freed view slots held back from the title's pool. See slotfree.h.
#include "larp/gpu/slotfree.h"

#include <algorithm>
#include <format>
#include <mutex>

namespace larp::gpu::slotfree {

#if defined(_WIN32)
SlotfreeCalls real_slotfree_calls() noexcept;  // slotfree_win.cpp
#else
SlotfreeCalls real_slotfree_calls() noexcept { return {}; }  // nothing to call: the module runs on Windows only
#endif

namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;

std::mutex g_mu;
detail::Queue g_queue;  // under g_mu
// Lock-free mirror of !g_queue.entries.empty(), so send skips the lock when idle.
std::atomic<bool> g_has_waiting{false};
// desc_view_pool_free as it was; 0 until the detour is placed.
std::atomic<usize> g_push{0};
std::array<std::atomic<u64>, detail::kCounts> g_frame{};
std::atomic<u64> g_most{0};
std::atomic<u64> g_early_said{0};

std::atomic<const SlotfreeCalls*> g_calls{nullptr};

void fetch_max(std::atomic<u64>& a, u64 v) noexcept {
  u64 now = a.load(kRelaxed);
  while (now < v && !a.compare_exchange_weak(now, v, kRelaxed)) {
  }
}

void finish_send(usize push, std::vector<u64> ready, u64 early, u64 waited_frames) {
  const SlotfreeCalls& c = slotfree_calls();
  if (waited_frames > 0) g_frame[detail::kWaitedFrames].fetch_add(waited_frames, kRelaxed);
  if (early > 0) {
    g_frame[detail::kEarly].fetch_add(early, kRelaxed);
    if (g_early_said.exchange(1, kRelaxed) == 0)
      c.warn(std::format("freed view slots: more than {} wait to go back to the title's pool; the oldest go back before "
                         "their lists have finished (said once; counted in the periodic line)",
                         kLimit));
  }
  if (ready.empty()) return;
  g_frame[detail::kPushed].fetch_add(ready.size(), kRelaxed);
  // desc_view_pool_free(slot) as it was: a compare-and-exchange loop on the pool's list, on any thread.
  using Push = u64 (*)(u64);
  const Push f = reinterpret_cast<Push>(push);
  for (const u64 slot : ready) {
    // Before the push: once the pool has the slot, a view written there on another thread is made at once and must
    // find no hold.
    c.texevents_slot_returning(slot);
    c.view_slot_returning(slot);
    f(slot);
  }
}

}  // namespace

const SlotfreeCalls& slotfree_calls() noexcept {
  const SlotfreeCalls* c = g_calls.load(std::memory_order_acquire);
  if (c != nullptr) return *c;
  static const SlotfreeCalls real = real_slotfree_calls();
  return real;
}

void set_slotfree_calls(const SlotfreeCalls& c) noexcept {
  SlotfreeCalls merged = real_slotfree_calls();
  const auto take = [](auto& into, auto from) {
    if (from != nullptr) into = from;
  };
  take(merged.clear_record, c.clear_record);
  take(merged.frame_current, c.frame_current);
  take(merged.host_started, c.host_started);
  take(merged.host_finished, c.host_finished);
  take(merged.texevents_slot_returning, c.texevents_slot_returning);
  take(merged.view_slot_returning, c.view_slot_returning);
  take(merged.warn, c.warn);
  g_calls.store(new SlotfreeCalls(merged), std::memory_order_release);
}

detail::Queue::Ready detail::Queue::take_ready(u64 frame, u64 started, u64 finished) {
  Ready out;
  if (entries.empty()) return out;
  // Oldest first, so the frames and the stamps rise along the queue.
  const u64 stamp_value = std::max<u64>(started, 1);
  while (stamped < entries.size()) {
    Waiting& w = entries[stamped];
    const u64 due = w.frame > ~u64{0} - kFrames ? ~u64{0} : w.frame + kFrames;  // saturating_add
    if (frame < due) break;
    w.stamp = stamp_value;
    ++stamped;
  }
  while (!entries.empty()) {
    const Waiting& w = entries.front();
    const bool over = entries.size() > kLimit;
    if (!over && (w.stamp == 0 || finished < w.stamp)) break;
    const bool was_stamped = w.stamp != 0;
    out.early += (over && (!was_stamped || finished < w.stamp)) ? 1 : 0;
    out.waited_frames += frame > w.frame ? frame - w.frame : 0;
    out.slots.push_back(w.slot);
    entries.pop_front();
    if (was_stamped) --stamped;
  }
  return out;
}

void placed(usize push) noexcept { g_push.store(push, kRelaxed); }

void defer(u64 slot) {
  const SlotfreeCalls& c = slotfree_calls();
  // A write of the record, counted as the layer's writes are (descriptor::Writing).
  c.clear_record(slot);
  g_frame[detail::kDeferred].fetch_add(1, kRelaxed);
  const usize push = g_push.load(kRelaxed);
  detail::Queue::Ready ready;
  {
    const std::lock_guard lock(g_mu);
    const u64 frame = c.frame_current();
    g_queue.push(slot, frame);
    fetch_max(g_most, g_queue.entries.size());
    if (push != 0) {
      const u64 started = c.host_started();
      const u64 finished = c.host_finished();
      ready = g_queue.take_ready(frame, started, finished);
    }
    g_has_waiting.store(!g_queue.entries.empty(), std::memory_order_release);
  }
  if (push != 0) finish_send(push, std::move(ready.slots), ready.early, ready.waited_frames);
}

void send() {
  const usize push = g_push.load(kRelaxed);
  if (push == 0 || !g_has_waiting.load(std::memory_order_acquire)) return;
  const SlotfreeCalls& c = slotfree_calls();
  detail::Queue::Ready ready;
  {
    const std::lock_guard lock(g_mu);
    if (g_queue.entries.empty()) {
      g_has_waiting.store(false, std::memory_order_release);
      return;
    }
    const u64 frame = c.frame_current();
    const u64 started = c.host_started();
    const u64 finished = c.host_finished();
    ready = g_queue.take_ready(frame, started, finished);
    if (g_queue.entries.empty()) g_has_waiting.store(false, std::memory_order_release);
  }
  finish_send(push, std::move(ready.slots), ready.early, ready.waited_frames);
}

detail::State detail::state() {
  State s;
  for (usize i = 0; i < kCounts; ++i) s.frame[i] = g_frame[i].load(kRelaxed);
  s.most = g_most.load(kRelaxed);
  s.early_said = g_early_said.load(kRelaxed);
  const std::lock_guard lock(g_mu);
  s.waiting = g_queue.entries.size();
  s.stamped = g_queue.stamped;
  s.has_waiting = g_has_waiting.load(std::memory_order_acquire);
  for (const Waiting& w : g_queue.entries) s.stamps = s.stamps * 31 + (w.stamp ^ (w.frame << 1));
  return s;
}

}  // namespace larp::gpu::slotfree
