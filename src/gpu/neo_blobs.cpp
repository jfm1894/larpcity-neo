#include "larp/gpu/neo_blobs.h"

#include <atomic>
#include <format>

#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/neo.h"

namespace larp::gpu::neo::blobs {
namespace {

constexpr std::string_view kModule = "larp_gpu::neo::blobs";

BlobsCalls g_calls;
Switch g_on{0};

// The run is ending (end_wait was called): the writer stays at normal
// priority to the last job.
std::atomic<bool> g_ending{false};

// Whether this thread (the writer) is at normal priority now.
thread_local bool t_raised = false;

// Rust's u64 parse: an optional `+`, digits, no overflow.
std::optional<u64> parse_u64(std::string_view v) noexcept {
  if (v.starts_with('+')) v.remove_prefix(1);
  if (v.empty()) return std::nullopt;
  u64 n = 0;
  for (const char c : v) {
    if (c < '0' || c > '9') return std::nullopt;
    const u64 d = static_cast<u64>(c - '0');
    if (n > (~u64{0} - d) / 10) return std::nullopt;
    n = n * 10 + d;
  }
  return n;
}

}  // namespace

bool on() {
  return opt_out(g_on, "LARP_NEO_BLOB_WRITER",
                 "the pipeline blobs' writer runs at normal priority while its queue is long, and the end waits for "
                 "its queue");
}

void writer_pace(u64 queued) {
  if (!on()) return;
  const bool raised = t_raised;
  const bool want = wants_normal(queued, raised, g_ending.load(std::memory_order_relaxed));
  if (want == raised) return;
  t_raised = want;
  if (g_calls.set_priority != nullptr) g_calls.set_priority(want);
}

u64 flush_s(std::optional<std::string_view> value) noexcept {
  if (!value) return kFlushDefaultS;
  const std::optional<u64> s = parse_u64(switches::detail::trimmed(*value));
  if (!s) return kFlushDefaultS;
  return *s < kFlushLeastS ? kFlushLeastS : *s > kFlushMostS ? kFlushMostS : *s;
}

u64 end_wait(u64 queued) {
  if (!on()) return kFlushLeastS;
  g_ending.store(true, std::memory_order_relaxed);
  const std::optional<std::string> v = var("LARP_NEO_BLOB_FLUSH_S");
  const u64 limit = flush_s(v ? std::optional<std::string_view>(*v) : std::nullopt);
  if (queued > 0)
    say(Level::Info, kModule,
        std::format("neo pipeline blobs: writing the compiled pipelines still queued, for the next start "
                    "(LARP_NEO_BLOB_FLUSH_S) queued={} at_most_s={}",
                    queued, limit));
  return limit;
}

void ended(u64 left, std::chrono::nanoseconds waited) {
  if (!on() || !g_ending.load(std::memory_order_relaxed)) return;
  const u64 ns = waited.count() < 0 ? 0 : static_cast<u64>(waited.count());
  if (left > 0)
    say(Level::Warn, kModule,
        std::format("neo pipeline blobs: the end did not wait for every queued blob; the next start compiles those "
                    "again left={} waited_s={}",
                    left, ns / 1'000'000'000));
  else if (ns >= 100'000'000)
    say(Level::Info, kModule,
        std::format("neo pipeline blobs: every queued blob written waited_ms={}", ns / 1'000'000));
}

void set_blobs_calls(const BlobsCalls& calls) noexcept { g_calls = calls; }
const BlobsCalls& blobs_calls() noexcept { return g_calls; }

namespace detail {

void reset() noexcept {
  g_on.store(0, std::memory_order_relaxed);
  g_ending.store(false, std::memory_order_relaxed);
  t_raised = false;
}

}  // namespace detail

}  // namespace larp::gpu::neo::blobs
