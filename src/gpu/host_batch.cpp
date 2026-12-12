// host.rs's Batch, Gathered and HostList::run_deferred / copy_on_card (gpu-host-10; see host_batch.h).
#include "larp/gpu/shadow_copy.h"

#include "larp/gpu/host_batch.h"

#include <algorithm>
#include <mutex>
#include <thread>

#include "larp/gpu/host_list.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/safecopy.h"

namespace larp::gpu::host {

namespace {

BatchCalls g_calls = real_batch_calls();

const BatchCalls& c() noexcept { return g_calls; }

u64 now() { return c().now_us(); }

// Rust's Instant::elapsed in us from a `now_us` start.
u64 since(u64 started) { return now() - started; }

void watch_wrote(usize at, usize len) {
  if (c().watch_wrote != nullptr) c().watch_wrote(at, len);
}

void watch_ask_once_end() {
  if (c().watch_ask_once_end != nullptr) c().watch_ask_once_end();
}

struct CopyArgs {
  usize dst;
  usize src;
  usize len;
  bool title_dst;
};

void copy_step(void* context) {
  const auto* a = static_cast<const CopyArgs*>(context);
  c().copy_mapped(reinterpret_cast<u8*>(a->dst), reinterpret_cast<const u8*>(a->src), a->len, a->title_dst);
}

}  // namespace

const BatchCalls& batch_calls() noexcept { return g_calls; }

void set_batch_calls(const BatchCalls& calls) noexcept {
  const BatchCalls real = real_batch_calls();
  g_calls = calls;
  if (g_calls.now_us == nullptr) g_calls.now_us = real.now_us;
  if (g_calls.update == nullptr) g_calls.update = real.update;
  if (g_calls.take_exact == nullptr) g_calls.take_exact = real.take_exact;
  if (g_calls.writing == nullptr) g_calls.writing = real.writing;
  if (g_calls.closing == nullptr) g_calls.closing = real.closing;
  if (g_calls.offset_in == nullptr) g_calls.offset_in = real.offset_in;
  if (g_calls.carded == nullptr) g_calls.carded = real.carded;
  if (g_calls.unwatched == nullptr) g_calls.unwatched = real.unwatched;
  if (g_calls.wide_run == nullptr) g_calls.wide_run = real.wide_run;
  if (g_calls.copy_mapped == nullptr) g_calls.copy_mapped = real.copy_mapped;
  if (g_calls.stepped == nullptr) g_calls.stepped = real.stepped;
}

BatchCalls real_batch_calls() noexcept {
  BatchCalls r;
  r.now_us = [] { return now_us(); };
  r.update = [](shadow::Shadow& copy, usize address, usize len) { return copy.update(address, len); };
  r.take_exact = [](shadow::Shadow& copy, std::span<const std::pair<usize, usize>> ranges) {
    return copy.take_exact(ranges);
  };
  r.writing = [](shadow::Shadow& copy, usize address, usize len) { copy.writing(address, len); };
  r.closing = [](shadow::Shadow& copy, usize address, usize len) { copy.closing(address, len); };
  r.offset_in = [](const shadow::Shadow& copy, u64 address) { return copy.offset_in(address); };
  r.carded = [](const shadow::Shadow& copy) { return copy.carded(); };
  r.unwatched = [](const shadow::Shadow& copy) { return copy.unwatched(); };
  r.wide_run = [](std::vector<std::move_only_function<void()>> jobs) { shadow::wide_run(std::move(jobs)); };
  r.copy_mapped = [](u8* dst, const u8* src, usize len, bool title_dst) { host::copy_mapped(dst, src, len, title_dst); };
  r.stepped = [](void (*body)(void*), void* context) {
    const safecopy::Step read = safecopy::step();
    body(context);
  };
  return r;
}

BatchCounters& batch_counters() noexcept {
  static BatchCounters counters;
  return counters;
}

LatePlan& late_plan() noexcept {
  thread_local LatePlan plan;
  return plan;
}

// ---- Batch ----

Gathered& Batch::entry(const std::shared_ptr<shadow::Shadow>& shadow) {
  const auto key = reinterpret_cast<usize>(shadow.get());
  usize at = 0;
  if (const auto it = index_.find(key); it != index_.end()) {
    at = it->second;
  } else {
    index_.emplace(key, refreshes_.size());
    refreshes_.push_back(Gathered{shadow, ~usize{0}, 0, {}});
    at = refreshes_.size() - 1;
  }
  return refreshes_[at];
}

void Batch::add(const std::shared_ptr<shadow::Shadow>& shadow, usize address, usize len, u32 ask) {
  (void)ask;
  const usize end = address + len;
  Gathered& r = entry(shadow);
  r.from = std::min(r.from, address);
  r.to = std::max(r.to, end);
}

void Batch::add_exact(const std::shared_ptr<shadow::Shadow>& shadow, usize address, usize len, u32 ask) {
  (void)ask;
  Gathered& r = entry(shadow);
  r.exact.emplace_back(address, address + len);
}

bool Batch::has(const std::shared_ptr<shadow::Shadow>& shadow) const {
  return index_.contains(reinterpret_cast<usize>(shadow.get()));
}

void Batch::flush_one(const std::shared_ptr<shadow::Shadow>& shadow) {
  const auto it = index_.find(reinterpret_cast<usize>(shadow.get()));
  if (it == index_.end()) return;
  const usize at = it->second;
  index_.erase(it);
  // swap_remove: the last entry takes its place.
  Gathered gathered = std::move(refreshes_[at]);
  if (at + 1 != refreshes_.size()) refreshes_[at] = std::move(refreshes_.back());
  refreshes_.pop_back();
  if (at < refreshes_.size()) index_.insert_or_assign(reinterpret_cast<usize>(refreshes_[at].shadow.get()), at);
  update(std::move(gathered));
}

void Batch::update(Gathered gathered) {
  auto& preparing = report_counters().preparing;
  shadow::Shadow& copy = *gathered.shadow;
  // (Plain refreshes there were: `from` is their lowest address.)
  if (gathered.from <= gathered.to) {
    const u64 started = now();
    const usize copied = c().update(copy, gathered.from, gathered.to - gathered.from);
    const u64 us = since(started);
    preparing[0].fetch_add(us, std::memory_order_relaxed);
    preparing[1].fetch_add(static_cast<u64>(copied), std::memory_order_relaxed);
  }
  if (!gathered.exact.empty()) {
    const u64 started = now();
    const std::array<usize, 3> taken = c().take_exact(copy, gathered.exact);
    const u64 us = since(started);
    preparing[0].fetch_add(us, std::memory_order_relaxed);
    preparing[1].fetch_add(static_cast<u64>(taken[1]), std::memory_order_relaxed);
  }
}

void Batch::title_written() { flush(); }

void Batch::flush() {
  auto& preparing = report_counters().preparing;
  index_.clear();
  // One write-watch asking for the copies that lie close together, not one per copy (skipped when ask_once already
  // covers the submission).
  const bool ahead = refreshes_.size() > 1 && !(c().watch_kept != nullptr && c().watch_kept());
  if (ahead) {
    const u64 started = now();
    std::vector<std::pair<usize, usize>> ranges;
    for (const Gathered& r : refreshes_) {
      if (r.from <= r.to && !c().unwatched(*r.shadow)) ranges.emplace_back(r.from, r.to);
    }
    if (c().watch_ask_ahead != nullptr) c().watch_ask_ahead(ranges);
    preparing[0].fetch_add(since(started), std::memory_order_relaxed);
  }
  if (refreshes_.size() >= kWideFrom) {
    // Each copy on its own, several at a time; the time counted is the time it took, not the threads' sum.
    const u64 started = now();
    const u64 before = preparing[0].load(std::memory_order_relaxed);
    const std::thread::id me = std::this_thread::get_id();
    auto times = std::make_shared<std::array<std::atomic<u64>, 3>>();
    const u64 n = refreshes_.size();
    std::vector<std::move_only_function<void()>> jobs;
    jobs.reserve(refreshes_.size());
    for (Gathered& gathered : refreshes_) {
      jobs.emplace_back([times, me, g = std::move(gathered)]() mutable {
        const u64 at = now();
        update(std::move(g));
        const u64 us = since(at);
        (*times)[0].fetch_add(us, std::memory_order_relaxed);
        u64 seen = (*times)[1].load(std::memory_order_relaxed);
        while (seen < us && !(*times)[1].compare_exchange_weak(seen, us, std::memory_order_relaxed)) {
        }
        if (std::this_thread::get_id() == me) (*times)[2].fetch_add(us, std::memory_order_relaxed);
      });
    }
    refreshes_.clear();
    c().wide_run(std::move(jobs));
    const u64 wall = since(started);
    auto& wide = batch_counters().wide_refresh;
    const std::array<u64, 6> adds{1,
                                  wall,
                                  n,
                                  (*times)[0].load(std::memory_order_relaxed),
                                  (*times)[1].load(std::memory_order_relaxed),
                                  (*times)[2].load(std::memory_order_relaxed)};
    for (usize i = 0; i < adds.size(); ++i) wide[i].fetch_add(adds[i], std::memory_order_relaxed);
    const u64 now_preparing = preparing[0].load(std::memory_order_relaxed);
    const u64 summed = now_preparing >= before ? now_preparing - before : 0;
    const u64 took = since(started);
    preparing[0].fetch_sub(summed >= took ? summed - took : 0, std::memory_order_relaxed);
  } else {
    std::vector<Gathered> all = std::move(refreshes_);
    refreshes_.clear();
    for (Gathered& gathered : all) update(std::move(gathered));
  }
  if (ahead && c().watch_ask_ahead_done != nullptr) c().watch_ask_ahead_done();
}

}  // namespace larp::gpu::host

namespace larp::gpu::list {

using host::Batch;
using host::Planned;

void HostList::copy_on_card(const std::shared_ptr<shadow::Shadow>& source, const std::shared_ptr<shadow::Shadow>& dest,
                            usize dst, usize src, usize len, Batch& batch) const {
  const auto& c = host::batch_calls();
  const std::optional<u64> from = c.offset_in(*source, static_cast<u64>(src));
  const std::optional<u64> to = c.offset_in(*dest, static_cast<u64>(dst));
  if (!from || !to) return;
  // The source's title bytes around what the flights' shaders write.
  batch.add(source, src, len, 0);
  // The destination as title memory has it, then declared written.
  batch.add(dest, dst, len, 0);
  batch.flush_one(dest);
  c.writing(*dest, dst, len);
  {
    const std::lock_guard lock(card_declared_mu);
    card_declared.emplace_back(dest, dst, len);
  }
  host::late_plan().card_copies.push_back(host::CardCopy{source, *from, dest, *to, static_cast<u64>(len)});
}

bool HostList::run_deferred(Batch& batch) const {
  const auto& c = host::batch_calls();
  auto& preparing = host::report_counters().preparing;
  auto& card_order = host::batch_counters().card_order;
  auto& fill_late = host::batch_counters().fill_late;
  bool had_deferred = false;
  {
    const std::lock_guard lock(deferred_mu);
    const host::Deferred& d = deferred;
    had_deferred = !(d.copies.empty() && d.uploads.empty() && d.kept.empty() && d.copies_held.empty() &&
                     d.held.empty() && d.textures.empty() && d.writes.empty() && d.backs.empty() &&
                     (c.at_close_empty == nullptr || c.at_close_empty(*this)));
    // Fills held for a close that did not come: done against their sources now.
    if (c.at_close_run != nullptr) c.at_close_run(*this, false);
  }
  {
    const std::lock_guard lock(card_declared_mu);
    card_declared.clear();
  }
  {
    const std::lock_guard lock(card_closed_mu);
    card_closed.clear();
  }
  if (!had_deferred) return false;
  const std::lock_guard lock(deferred_mu);
  for (host::Step& step : deferred.copies) {
    using K = host::Step::Kind;
    // Timed only where it is counted (the CPU's copies, fills and steps of ours).
    const bool timed = step.kind == K::Copy || step.kind == K::Fill || step.kind == K::Run || step.kind == K::Host ||
                       step.kind == K::HostRead;
    const u64 started = timed ? c.now_us() : 0;
    const usize key = reinterpret_cast<usize>(&step);
    const auto& planned = host::late_plan().planned;
    const auto found = planned.find(key);
    const Planned* plan = found == planned.end() ? nullptr : &found->second;
    usize copied = 0;
    switch (step.kind) {
      case K::Copy: {
        // On the card, behind the flights (copy_late).
        if (plan != nullptr && plan->kind == Planned::Kind::Copy) {
          const auto source = plan->source;
          const auto dest = plan->dest;
          const auto extra = plan->pieces;
          copy_on_card(source, dest, step.dst, step.src, step.len, batch);
          card_order[0].fetch_add(1, std::memory_order_relaxed);
          card_order[1].fetch_add(static_cast<u64>(step.len), std::memory_order_relaxed);
          // Other copies over the destination's bytes that the submission refreshes after the copy: the same.
          for (const auto& [other, a, b] : extra) {
            copy_on_card(source, other, a, step.src + (a - step.dst), b - a, batch);
            card_order[8].fetch_add(1, std::memory_order_relaxed);
          }
          continue;
        }
        batch.title_written();
        host::CopyArgs args{step.dst, step.src, step.len, true};
        c.stepped(&host::copy_step, &args);
        // With the submission's one asking: the journal learns it.
        host::watch_wrote(step.dst, step.len);
        copied = step.len;
        break;
      }
      case K::Fill: {
        // On the card, in the list's prelude (fill_late).
        if (plan != nullptr && plan->kind == Planned::Kind::Fill) {
          const auto shadow = plan->source;
          ID3D12Resource* const chunk = plan->chunk;
          const u64 at = plan->at;
          const u64 from = plan->from;
          // The title's bytes there first; they go up ahead of the lists.
          batch.add(shadow, step.src, step.len, 0);
          {
            const std::lock_guard fills(card_fills_mu);
            card_fills.push_back(CardFill{chunk, at, shadow, from, static_cast<u64>(step.len)});
          }
          fill_late[0].fetch_add(1, std::memory_order_relaxed);
          fill_late[4].fetch_add(static_cast<u64>(step.len), std::memory_order_relaxed);
          continue;
        }
        host::CopyArgs args{step.dst, step.src, step.len, false};
        c.stepped(&host::copy_step, &args);
        copied = step.len;
        break;
      }
      case K::Refresh: {
        // What other copies' shaders write there, from them on the card behind the flights (refresh_late): those
        // bytes closed to this copy's refreshes first, until this flight lands.
        if (plan != nullptr && plan->kind == Planned::Kind::Refresh) {
          for (const auto& [source, a, b] : plan->pieces) {
            const std::optional<u64> from = c.offset_in(*source, static_cast<u64>(a));
            const std::optional<u64> to = c.offset_in(*step.copy, static_cast<u64>(a));
            if (from && to) {
              c.closing(*step.copy, a, b - a);
              {
                const std::lock_guard closed(card_closed_mu);
                card_closed.emplace_back(step.copy, a, b - a, source);
              }
              host::late_plan().card_copies.push_back(
                  host::CardCopy{source, *from, step.copy, *to, static_cast<u64>(b - a)});
              card_order[4].fetch_add(static_cast<u64>(b - a), std::memory_order_relaxed);
            }
          }
          card_order[3].fetch_add(1, std::memory_order_relaxed);
          if (!c.carded(*step.copy)) card_order[9].fetch_add(1, std::memory_order_relaxed);
        }
        batch.add(step.copy, step.src, step.len, step.ask);
        continue;
      }
      case K::Exact:
        batch.add_exact(step.copy, step.src, step.len, step.ask);
        continue;
      case K::Run:
      case K::Host:
      case K::HostRead:
        if (step.kind == K::Run) batch.title_written();
        step.work();
        // It wrote title memory, where is not known here: the submission's one asking ends.
        if (step.kind == K::Run) host::watch_ask_once_end();
        continue;
      case K::GpuWrite:
        // The shaders start from the title's data: this copy's pending refresh first; the others wait.
        if (batch.has(step.copy)) batch.flush_one(step.copy);
        c.writing(*step.copy, step.src, step.len);
        continue;
    }
    preparing[0].fetch_add(c.now_us() - started, std::memory_order_relaxed);
    preparing[1].fetch_add(static_cast<u64>(copied), std::memory_order_relaxed);
  }
  return had_deferred;
}

}  // namespace larp::gpu::list
