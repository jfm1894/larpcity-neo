// host.rs's landing of what flights did (gpu-host-14a; see host_late.h).
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_late.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <mutex>
#include <string>

#include "larp/core/log.h"
#include "larp/gpu/host_defer.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_settle.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/safecopy.h"
// After shadow_copy.h and shadow_lookup.h: the <windows.h> it brings defines `small`.
#include "larp/gpu/host_cardwork.h"

namespace larp::gpu::host {

namespace {

LateCalls g_calls = real_late_calls();

const LateCalls& c() noexcept { return g_calls; }

constexpr auto kRelaxed = std::memory_order_relaxed;

std::array<std::atomic<u64>, 2> g_land_stats{};

}  // namespace

const LateCalls& late_calls() noexcept { return g_calls; }

void set_late_calls(const LateCalls& calls) noexcept {
  const LateCalls real = real_late_calls();
  g_calls = calls;
  auto fill = [](auto& entry, auto real_entry) {
    if (entry == nullptr) entry = real_entry;
  };
  fill(g_calls.debug, real.debug);
  fill(g_calls.release_waited, real.release_waited);
  fill(g_calls.merged_stats, real.merged_stats);
  fill(g_calls.carded, real.carded);
  fill(g_calls.relay_compared, real.relay_compared);
  fill(g_calls.relay_merge, real.relay_merge);
  fill(g_calls.copy_back_with, real.copy_back_with);
  fill(g_calls.copy_back_done, real.copy_back_done);
  fill(g_calls.find_all, real.find_all);
  fill(g_calls.copyback_ran, real.copyback_ran);
  fill(g_calls.readbacks_land, real.readbacks_land);
  fill(g_calls.map, real.map);
  fill(g_calls.unmap, real.unmap);
}

LateCalls real_late_calls() noexcept {
  LateCalls r;
  r.debug = [](std::string_view text) { log_text(Level::Debug, "larp_gpu::host", text); };
  r.release_waited = [] { return queue::release_waited(); };
  r.merged_stats = [] { return shadow::merged_stats(); };
  r.carded = [](const shadow::Shadow& copy) { return copy.carded(); };
  r.relay_compared = [](shadow::Shadow& copy, usize address, usize len) { copy.relay_compared(address, len); };
  r.relay_merge = [](shadow::Shadow& copy, usize at, usize n, std::vector<u8>& now, std::vector<u8>& title) {
    return copy.relay_merge(at, n, now, title);
  };
  r.copy_back_with = [](shadow::Shadow& copy, usize address, usize len, std::vector<shadow::Range> found) {
    return copy.copy_back_with(address, len, std::move(found));
  };
  r.copy_back_done = [](shadow::Shadow& copy, std::span<const shadow::Range> ranges) { copy.copy_back_done(ranges); };
  r.find_all = [](std::span<const shadow::Scan> work) { return shadow::find_all(work); };
  r.copyback_ran = [](std::vector<copyback::Back> backs) { copyback::ran(std::move(backs)); };
  r.readbacks_land = [](std::vector<copyback::readbacks::Back> backs) {
    copyback::readbacks::land(std::move(backs));
  };
  r.map = [](ID3D12Resource* buffer) -> void* {
    void* data = nullptr;
    if (FAILED(buffer->Map(0, nullptr, &data))) return nullptr;
    return data;
  };
  r.unmap = [](ID3D12Resource* buffer) { buffer->Unmap(0, nullptr); };
  return r;
}

std::array<std::atomic<u64>, 2>& land_stats() noexcept { return g_land_stats; }

void relay_hand_back(std::span<const Declared> back) {
  std::vector<shadow::Scan> work;
  for (const auto& [copy, declared] : back) {
    if (c().carded(*copy)) continue;
    std::vector<std::pair<usize, usize>> spans;
    join_ranges(spans, declared);
    for (const auto& [from, to] : spans) c().relay_compared(*copy, from, to - from);
    for (const auto& [from, to] : spans) work.push_back(shadow::Scan{copy, from, to});
  }
  if (work.empty()) return;
  // Looked through without a lock: a piece that changes meanwhile is found now or by that flight's landing, and the
  // merge looks again under the lock.
  const std::vector<std::vector<shadow::Range>> found = c().find_all(work);
  std::vector<u8> now;
  std::vector<u8> title;
  for (usize i = 0; i < work.size() && i < found.size(); ++i) {
    usize written = 0;
    for (const auto& [at, n] : found[i]) written += c().relay_merge(*work[i].copy, at, n, now, title);
    report_counters().copy_back[1].fetch_add(static_cast<u64>(written), kRelaxed);
  }
}

void late_line(f64 frames) {
  if (!late()) return;
  auto& ls = late_stats();
  std::array<f64, 18> s{};
  for (usize i = 0; i < s.size(); ++i) s[i] = static_cast<f64>(ls[i].exchange(0, kRelaxed)) / frames;
  c().debug(std::format(
      "submissions sent ahead per frame: {:.1f} in {:.1f} settles, {:.1f} ms waiting for the card in them; settled "
      "for: a synchronous submission or present {:.1f}, a wait for a memory value {:.1f}, title memory changed under "
      "shader writes {:.1f}, title memory read {:.1f} (by a buffer copy {:.1f}, a fill of upload memory {:.1f}, "
      "another copy {:.1f}), a step of ours {:.1f}, lists in the air {:.1f}, a blocking fence wait {:.1f}; {:.1f} "
      "waits for memory values met by a flight's bottom-of-pipe write, {:.1f} fence signals set behind flights",
      s[0], s[1], s[12] / 1000.0, s[WHY_SYNC], s[WHY_VALUE], s[WHY_STALE], s[WHY_READ], s[15], s[16], s[17], s[WHY_RUN],
      s[WHY_MOST], s[WHY_FENCE], s[13], s[14]));
  {
    const u64 most = g_land_stats[0].exchange(0, kRelaxed);
    const f64 longest = static_cast<f64>(g_land_stats[1].exchange(0, kRelaxed)) / 1000.0;
    const std::array<u64, 5> waited = c().release_waited();
    std::array<f64, 5> r{};
    for (usize i = 0; i < r.size(); ++i) r[i] = static_cast<f64>(waited[i]) / 1000.0 / frames;
    c().debug(std::format(
        "landed lists: at most {} waiting at once for their reset, {:.2f} ms the longest from a landing to its reset; "
        "waiting to look at what queues hold, per frame: the title's queue calls {:.2f} ms, its presents {:.2f}, "
        "fence signals {:.2f}, the thread that looks after a landing {:.2f}, the memory value watcher {:.2f}",
        most, longest, r[0], r[1], r[2], r[3], r[4]));
  }
  {
    auto& lw = late_waited();
    std::array<f64, 11> w{};
    for (usize i = 0; i < w.size(); ++i) w[i] = static_cast<f64>(lw[i].exchange(0, kRelaxed)) / 1000.0 / frames;
    c().debug(std::format(
        "of the waiting for the card in settles, per frame, by what settled: a synchronous submission or present "
        "{:.1f} ms, a wait for a memory value {:.1f}, title memory changed under shader writes {:.1f}, title memory "
        "read {:.1f}, a step of ours {:.1f}, lists in the air {:.1f}, a blocking fence wait {:.1f}",
        w[WHY_SYNC], w[WHY_VALUE], w[WHY_STALE], w[WHY_READ], w[WHY_RUN], w[WHY_MOST], w[WHY_FENCE]));
  }
  {
    // safecopy's NOT_IN_PLACE, taken by this line (host.rs says it where its diagnostics are built).
    auto& nip = ::larp::gpu::safecopy::not_in_place_counts();
    std::array<std::array<f64, 2>, 6> k{};
    for (usize n = 0; n < k.size(); ++n) {
      k[n][0] = static_cast<f64>(nip[n][0].exchange(0, kRelaxed)) / frames;
      k[n][1] = static_cast<f64>(nip[n][1].exchange(0, kRelaxed)) / 1e6 / frames;
    }
    // Said only when there were kernel reads (the refdiff golden has no such line; none happen there).
    bool any = false;
    for (const auto& r : k) any = any || r[0] != 0;
    if (any)
    c().debug(std::format(
        "reads of title memory through the kernel per frame, by why not in place: into title memory {:.0f} ({:.1f} "
        "MB), the runtime changing the mapping {:.0f} ({:.1f} MB), the guards' lock held {:.0f} ({:.1f} MB), view "
        "memory not read-only by us now (open for writing, absent, an alias) {:.0f} ({:.1f} MB), memory the guards "
        "do not keep (write-watched heaps, windows) {:.0f} ({:.1f} MB)",
        k[0][0], k[0][1], k[2][0], k[2][1], k[3][0], k[3][1], k[4][0], k[4][1], k[5][0], k[5][1]));
  }
  {
    // Not in host.rs: pieces' system copies read in place (safecopy::read_arena_by). Said only when there were any.
    auto& ac = ::larp::gpu::safecopy::arena_counts();
    const u64 reads = ac[0].exchange(0, kRelaxed);
    const u64 bytes = ac[1].exchange(0, kRelaxed);
    const u64 faults = ac[2].exchange(0, kRelaxed);
    if (reads != 0 || faults != 0) {
      c().debug(std::format(
          "pieces' system copies in the streaming allocator's arena read in place per frame: {:.0f} ({:.2f} MB); "
          "the copy in place faulted in {} reads since the last line, read through the kernel as before (expected "
          "never)",
          static_cast<f64>(reads) / frames, static_cast<f64>(bytes) / 1e6 / frames, faults));
    }
  }
  {
    auto& rs = card_counters().relay_stats;
    std::array<f64, 5> r{};
    for (usize i = 0; i < r.size(); ++i) r[i] = static_cast<f64>(rs[i].exchange(0, kRelaxed)) / frames;
    c().debug(std::format(
        "the relay per frame: {:.1f} flights landed in {:.1f} landings by the thread that copies back, beside the "
        "submitting thread; that thread waited {:.1f} ms for the card with nothing to land and {:.1f} ms for fetches "
        "of card copies' pieces, and was {:.1f} ms landing in all (the frame line's \"copying back\" is its time; "
        "\"settles\" above are waits of other threads for it)",
        r[1], r[0], r[2] / 1000.0, r[3] / 1000.0, r[4] / 1000.0));
    if (inflight_fetch()) {
      auto& is = card_counters().inflight_stats;
      std::array<f64, 4> i{};
      for (usize k = 0; k < i.size(); ++k) i[k] = static_cast<f64>(is[k].exchange(0, kRelaxed)) / frames;
      c().debug(std::format(
          "card copies' pieces fetched inside their flights per frame: {:.1f} pieces ({:.2f} MB) merged with no "
          "fetch of their own; {:.1f} landings fetched after their flight (the wait above), {:.1f} of them because a "
          "flight's pieces overflowed the slots",
          i[0], i[1] / static_cast<f64>(1 << 20), i[3], i[2]));
    }
  }
  {
    const std::array<u64, 3> merged = c().merged_stats();
    const f64 pages = static_cast<f64>(merged[0]) / frames;
    const f64 runs = static_cast<f64>(merged[1]) / frames;
    const f64 bytes = static_cast<f64>(merged[2]) / frames;
    c().debug(std::format(
        "title bytes put in under flights' shader writes per frame: {:.0f} pages looked at, {:.0f} changed runs, "
        "{:.2f} MB",
        pages, runs, bytes / static_cast<f64>(1 << 20)));
  }
}

std::vector<Declared> declared_writes(std::span<const list::HostList* const> runs) {
  std::vector<Declared> back;
  std::unordered_map<usize, usize> by_shadow;
  auto add = [&](const shadow::ShadowRef& copy, usize address, usize len) {
    push_declared_range(
        back, by_shadow, reinterpret_cast<usize>(copy.get()), [&] { return copy; },
        shadow::Range{address, address + len});
  };
  for (const list::HostList* l : runs) {
    {
      std::lock_guard lock(l->deferred_mu);
      for (const Step& step : l->deferred.copies) {
        if (step.kind == Step::Kind::GpuWrite) add(step.copy, step.src, step.len);
      }
    }
    // What the list's card copies write (copy_late).
    std::lock_guard lock(l->card_declared_mu);
    for (const auto& [copy, address, len] : l->card_declared) add(copy, address, len);
  }
  return back;
}

void read_backs(const list::HostList& l) {
  std::vector<copyback::Back> texture_backs;
  {
    std::lock_guard lock(l.deferred_mu);
    texture_backs = std::move(l.deferred.texture_backs);
    l.deferred.texture_backs.clear();
  }
  if (!texture_backs.empty()) c().copyback_ran(std::move(texture_backs));
  std::vector<copyback::readbacks::Back> readback_backs;
  {
    std::lock_guard lock(l.deferred_mu);
    readback_backs = std::move(l.deferred.readback_backs);
    l.deferred.readback_backs.clear();
  }
  if (!readback_backs.empty()) c().readbacks_land(std::move(readback_backs));
  std::lock_guard lock(l.deferred_mu);
  for (const Back& b : l.deferred.backs) {
    // A read-back buffer of ours, written by the list that has run; the title's destination holds every row (checked
    // when the copy was recorded).
    void* data = c().map(b.buffer);
    if (data == nullptr) continue;
    const auto [row, rows, pitch] = b.rows;
    const usize stride = (row + 255) / 256 * 256;
    const auto* from = static_cast<const u8*>(data);
    for (usize line = 0; line < rows; ++line) {
      std::memcpy(reinterpret_cast<u8*>(b.dst + line * pitch), from + line * stride, row);
    }
    c().unmap(b.buffer);
  }
}

void hand_back(std::span<const Declared> back) {
  // Every range first (the pieces that differ, found on several threads), then the merges, in order. Each byte
  // compared once; only ranges that overlap or touch are joined: what lies between two was not given to shaders.
  std::vector<shadow::Scan> work;
  for (const auto& [copy, declared] : back) {
    // Done before (Host::card_back).
    if (c().carded(*copy)) continue;
    std::vector<shadow::Range> sorted = declared;
    std::sort(sorted.begin(), sorted.end());
    std::vector<shadow::Range> spans;
    for (const auto& [from, to] : sorted) {
      if (!spans.empty() && from <= spans.back().second) {
        spans.back().second = std::max(spans.back().second, to);
      } else {
        spans.emplace_back(from, to);
      }
    }
    for (const auto& [from, to] : spans) work.push_back(shadow::Scan{copy, from, to});
  }
  std::vector<std::vector<shadow::Range>> found = c().find_all(work);
  for (usize i = 0; i < work.size() && i < found.size(); ++i) {
    const usize written =
        c().copy_back_with(*work[i].copy, work[i].address, work[i].end - work[i].address, std::move(found[i]));
    report_counters().copy_back[1].fetch_add(static_cast<u64>(written), kRelaxed);
  }
  for (const auto& [copy, declared] : back) c().copy_back_done(*copy, declared);
}

}  // namespace larp::gpu::host
