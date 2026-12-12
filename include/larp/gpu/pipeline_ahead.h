// LarpCity Neo common/0001 (pipelines ahead): port of larp-gpu pipeline/make/ahead.rs of the patched release
// (scratch/gpu-switch/rs-patched). LARP_NEO_PIPELINES_AHEAD=1, off by default; Neo's performance roadmap, item 1.
//
// Without it a graphics pipeline that nothing asked for is released as soon as its blob is on disk (make.rs), and
// its first draw makes it again on the title's thread that asks: shader cache reads, the blob read and hashed whole,
// and the host's creation call, with no limit (five of 32 driven runs stood 1.8 to 8.7 s in one such call).
//
// With it, threads of this module make the likely ones once the menu's hold is over, below normal priority, and
// keep them: the pipelines are the same objects from the same blobs, made earlier and by another thread, so what
// is drawn does not change. Which ones:
// - only graphics pipelines that were warmed and released, or passed over for the blob the warm manifest names
//   (Pending::warmed): each has its blob on disk, so making one is a load, never a compile;
// - first those that share a pixel program with a pipeline that is resident already (the ones earlier runs drew,
//   drawn-pipelines.txt), then those that share any program with one, then the rest: a first use in play is most
//   often another state of a material that is on screen. That order is a guess until the in-game gate has counted
//   its hits (first_ask).
//
// What it costs is memory: about 0.12 MB of the process for each pipeline kept (11.7 GB for 95,000). So the count
// is capped by the PC's memory (budget_mib_for; LARP_NEO_PIPELINES_AHEAD_MB names the budget), and the Windows
// commit guard of the drawn pipelines holds here too; with this switch that guard also lifts again once the
// headroom is back (resumes), where the release keeps it for the whole run.
//
// LARP_NEO_PIPELINE_MISS_WORKER=1 (off by default) is the second part: a graphics pipeline that is still not made
// at its first draw in play is made by an idle worker, raised to normal priority, while the title's thread waits,
// instead of on the title's thread itself (miss_to_worker). The wait is as long; it is for telling whether the long
// creation calls belong to the title's threads.
//
// The module's state and threads are pipeline_make_win.cpp's (they use the makers' queue, priority table and
// commit guard); what decides is below, in detail, and run against the Rust's lines by refdiff gpu-pipeline-ahead.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/switch.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/pipeline_parts.h"

namespace larp::gpu::pipeline::make::ahead {

// Whether pipelines are made ahead: LARP_NEO_PIPELINES_AHEAD=1, and not a preload run (which ends when its queue
// is empty). Read once and said once.
[[nodiscard]] bool on();
// Whether the pipeline this thread is making is kept once made (Pending::make): one this module makes, a graphics
// one, while the Windows commit headroom holds (the guard of the drawn pipelines).
[[nodiscard]] bool keeps(bool compute, bool commit_low);
// A draw or dispatch asks for the pipeline with `key` for the first time (ready), `made` or not: counted once the
// title has its input, so the log says how many first uses in play found a pipeline made ahead.
void first_ask(const std::string& key, bool made);
// Whether the thread that waits for `p` leaves its making to a worker (wait_for): the switch is on, it is a
// graphics pipeline, the title has its input and a worker is idle. `p` is among the asked-for ones then (ready put
// it there), which the workers take first, raised to normal priority for it (boost_on_pop).
[[nodiscard]] bool miss_to_worker(const Pending& p);
// The menu's hold ended (note_hold_ended): starts this module's threads, once, if the switch is on and the budget
// keeps any.
void hold_ended();

namespace detail {

// What one kept graphics pipeline takes of the process's memory, for the cap: 11.7 GB for 95,000 in the release's
// own run.
inline constexpr u64 kPerPipeline = u64{128} << 10;
// The most memory the default budget takes, whatever the PC has.
inline constexpr u64 kMostDefaultMib = 4096;
// After every so many pipelines made, the commit guard and the process's growth are looked at again.
inline constexpr u64 kCheckEvery = 64;
// The headroom past the floor at which the commit guard lifts again.
inline constexpr u64 kResumeMargin = u64{2} << 30;

// The memory the pipelines made ahead may take, in MiB: what the launch names (LARP_NEO_PIPELINES_AHEAD_MB), else
// 64 MiB for each GiB the PC has past 16, up to kMostDefaultMib. A PC sold with 16 GiB (it reports 15) gets none;
// one with 32 (31 reported) gets 960 MiB, about 7,700 pipelines; one with 64 about 24,000. Memory unknown: none.
[[nodiscard]] constexpr u64 budget_mib_for(std::optional<u64> ram_gib, std::optional<u64> asked) noexcept {
  if (asked) return *asked;
  if (ram_gib) return std::min((*ram_gib > 16 ? *ram_gib - 16 : 0) * 64, kMostDefaultMib);
  return 0;
}

// How many pipelines a budget of `mib` keeps.
[[nodiscard]] constexpr u64 cap_for(u64 mib) noexcept { return (mib << 20) / kPerPipeline; }

// How many threads make them: LARP_NEO_PIPELINES_AHEAD_THREADS, 1 to 4; 2 unset or not a number (Rust's usize
// parse of the trimmed value: an optional `+`, digits, no overflow).
[[nodiscard]] constexpr usize threads_for(std::optional<std::string_view> value) noexcept {
  if (!value) return 2;
  std::string_view v = switches::detail::trimmed(*value);
  if (v.starts_with('+')) v.remove_prefix(1);
  if (v.empty()) return 2;
  usize n = 0;
  for (const char c : v) {
    if (c < '0' || c > '9') return 2;
    const usize d = static_cast<usize>(c - '0');
    if (n > (~usize{0} - d) / 10) return 2;
    n = n * 10 + d;
  }
  return std::clamp<usize>(n, 1, 4);
}

[[nodiscard]] constexpr bool keeps_for(bool ahead_thread, bool compute, bool commit_low) noexcept {
  return ahead_thread && !compute && !commit_low;
}

[[nodiscard]] constexpr bool miss_to_worker_for(bool on, bool compute, bool holding, u64 busy, u64 workers) noexcept {
  return on && !compute && !holding && busy < workers;
}

// Where a candidate stands: 0 shares a pixel program with a resident pipeline, 1 another program, 2 none.
[[nodiscard]] constexpr u8 tier(bool shares_pixel, bool shares_any) noexcept {
  if (shares_pixel) return 0;
  return shares_any ? 1 : 2;
}

// Whether a pipeline is one to make ahead: a graphics pipeline that is not a quad mask variant (those are listed
// and kept by the release itself), not made, warmed and released, asked for by nothing and not queued.
[[nodiscard]] constexpr bool candidate(bool compute, bool quad_variant, bool made, bool warmed, bool asked,
                                       bool not_queued) noexcept {
  return !compute && !quad_variant && !made && warmed && !asked && not_queued;
}

// Whether this module's threads stand back now: the title is held again, a title thread waits for a pipeline, or
// the workers have a queue (the title's creations at its world's load, which it waits for).
[[nodiscard]] constexpr bool stands_back(bool holding, u64 title_threads_waiting, u64 queued) noexcept {
  return holding || title_threads_waiting != 0 || queued != 0;
}

// Whether the process's private memory (`now`) is the budget or more past what it was when the threads started
// (`at_start`, 0 if not known). The count's figure (kPerPipeline) is an estimate, and the first measured start
// took more for each pipeline (1,653 MB for 7,680), so the measured growth ends the making too. It counts
// everything the process commits meanwhile, the title's own included: it ends early rather than late.
[[nodiscard]] constexpr bool grown_past(u64 at_start, std::optional<u64> now, u64 budget_mib) noexcept {
  return at_start != 0 && now && ((*now > at_start ? *now - at_start : 0) >> 20) >= budget_mib;
}

// Whether retention resumes at `headroom` bytes of Windows commit headroom.
[[nodiscard]] constexpr bool resumes(u64 headroom) noexcept {
  return headroom >= kDrawnLowCommitHeadroomBytes + kResumeMargin;
}

// The budget and the cap of this run, from the PC's memory and LARP_NEO_PIPELINES_AHEAD_MB's value, said with
// `say(text)` (cap() reads them once).
template <class Say>
std::pair<u64, u64> cap_in(std::optional<u64> ram_gib, std::optional<std::string_view> asked_value, Say&& say) {
  const std::optional<u64> asked = neo::mib(asked_value);
  const u64 mib = budget_mib_for(ram_gib, asked);
  const u64 cap = cap_for(mib);
  say(std::format("neo pipelines ahead: the memory they may take (LARP_NEO_PIPELINES_AHEAD_MB; 64 MB for each GiB "
                  "of the PC's memory past 16 otherwise) budget_mb={} pipelines_at_most={} ram_gib={} "
                  "named_by_the_launch={}",
                  mib, cap, ram_gib ? std::format("Some({})", *ram_gib) : std::string("None"), asked.has_value()));
  return {mib, cap};
}

// Up to `most` candidates of `all` (the title pipelines by key), the best last (taken with pop_back): warmed and
// released graphics pipelines nothing asked for, by tier and then by key (so two runs over the same cache make the
// same ones). `made_of(p)`: 0 not made, 1 made as one that cannot be made, 2 made; `skipped(shaders)`: one of
// them named by LARP_SKIP_PIPELINES. An empty `all` is the Rust's SHARED before its first pipeline: nothing said.
template <class P, class MadeOf, class Skipped, class Say>
std::vector<std::shared_ptr<P>> scan_in(const std::unordered_map<std::string, std::shared_ptr<P>>& all, u64 most,
                                        MadeOf&& made_of, Skipped&& skipped, Say&& say) {
  constexpr auto relaxed = std::memory_order_relaxed;
  if (all.empty()) return {};
  std::unordered_set<std::string_view> pixel;
  std::unordered_set<std::string_view> any;
  for (const auto& entry : all) {
    const P& p = *entry.second;
    if (!p.computes() && made_of(p) == 2) {
      for (const auto& s : p.shaders) {
        if (s->stage == "pixel") pixel.insert(s->hash);
        any.insert(s->hash);
      }
    }
  }
  std::vector<std::pair<u8, const std::shared_ptr<P>*>> found;
  for (const auto& entry : all) {
    const P& p = *entry.second;
    if (!(candidate(p.computes(), p.base != nullptr, made_of(p) != 0, p.warmed.load(relaxed),
                    p.asked.load(relaxed) != kNotAsked, p.queue_state.load(relaxed) == kNotQueued) &&
          !p.shaders.empty() && !skipped(p.shaders)))
      continue;
    const auto shares = [&](const std::unordered_set<std::string_view>& set, std::optional<std::string_view> stage) {
      return std::ranges::any_of(p.shaders, [&](const auto& s) {
        return (!stage || s->stage == *stage) && set.contains(std::string_view(s->hash));
      });
    };
    const bool shares_pixel = shares(pixel, std::string_view("pixel"));
    const bool shares_any = shares(any, std::nullopt);
    found.emplace_back(tier(shares_pixel, shares_any), &entry.second);
  }
  std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first < b.first;
    return (*a.second)->key() < (*b.second)->key();
  });
  std::array<usize, 3> by_tier{};
  for (const auto& c : found) by_tier[c.first] += 1;
  if (found.size() > most) found.resize(static_cast<usize>(most));
  say(std::format("neo pipelines ahead: candidates (warmed and released graphics pipelines nothing asked for) "
                  "taken={} share_a_pixel_program_with_a_resident_one={} share_another_program={} share_none={} "
                  "resident_pixel_programs={}",
                  found.size(), by_tier[0], by_tier[1], by_tier[2], pixel.size()));
  std::vector<std::shared_ptr<P>> out;
  out.reserve(found.size());
  for (auto c = found.rbegin(); c != found.rend(); ++c) out.push_back(*c->second);
  return out;
}

}  // namespace detail

}  // namespace larp::gpu::pipeline::make::ahead
