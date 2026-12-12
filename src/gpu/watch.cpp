// Port of larp-gpu watch.rs (rel-src 06c7b857), the release's code: see gpu/watch.h.
#include "larp/gpu/watch.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <format>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <string_view>
#include <tuple>

namespace larp::gpu::watch {

std::atomic<u64> g_aliases[3];
std::atomic<u64> g_remaps[3];
std::atomic<u64> g_view_calls[12];
std::atomic<u64> g_views_alive{0};

namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;
constexpr u32 kWriteWatchFlagReset = 1;

WatchCalls g_calls;

usize div_ceil(usize x, usize d) { return x / d + (x % d != 0 ? 1 : 0); }
usize sat_add(usize a, usize b) { return b > ~usize{0} - a ? ~usize{0} : a + b; }

struct Journal {
  u64 asked = 0;
  std::map<usize, u64> written;
  std::vector<usize> found;
  std::vector<Run> ahead;
  u64 ahead_asked = 0;
  bool kept = false;
};
std::shared_mutex g_journal_lock;
Journal g_journal;
std::atomic<bool> g_kept{false};

struct Guards {
  std::set<usize> protected_;
  std::set<usize> clean;
  std::set<usize> absent;
  std::map<usize, std::set<usize>> alias;
  std::map<usize, std::set<usize>> alias_of;
  std::set<usize> views;
  std::map<usize, u64> guarded_at;
  std::map<usize, u64> hot;
};
std::mutex g_guards_lock;
Guards g_guards;

struct Spans {
  u64 next = 0;
  std::vector<std::tuple<u64, usize, usize>> reads;
  // number, start, end, under way, and since when (the C++'s: Remapping's `since`).
  struct Change {
    u64 id;
    usize at;
    usize end;
    bool under_way;
    u64 since;
  };
  std::vector<Change> changes;
  usize waiting = 0;
};
std::mutex g_spans_lock;
Spans g_spans;
std::condition_variable g_spans_left;

std::atomic<usize> g_changed[2] = {~usize{0}, 0};
thread_local u32 t_changing = 0;

std::mutex g_once_lock;
bool g_handler_installed_once = false;
std::atomic<bool> g_handler_installed{false};
bool g_gap_installed = false;
bool g_hot_set = false;
std::optional<u64> g_hot;

u64 now_ns() { return g_calls.now_ns != nullptr ? g_calls.now_ns() : 0; }

// Rust's f64::from_str of a trimmed string, as far as from_chars goes.
std::optional<double> parse_f64(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\n' || s.front() == '\r')) {
    s.remove_prefix(1);
  }
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\n' || s.back() == '\r')) {
    s.remove_suffix(1);
  }
  if (s.size() > 1 && s.front() == '+' && s[1] != '-' && s[1] != '+') s.remove_prefix(1);
  if (s.empty()) return std::nullopt;
  double v = 0;
  const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
  if (r.ec != std::errc{} || r.ptr != s.data() + s.size()) return std::nullopt;
  return v;
}

// How long a block written soon after its guarding rests unguarded (ns); none: off.
std::optional<u64> hot() {
  std::lock_guard l(g_once_lock);
  if (g_hot_set) return g_hot;
  std::optional<double> given;
  if (g_calls.env_guard_hot != nullptr) {
    if (auto v = g_calls.env_guard_hot()) given = parse_f64(*v);
  }
  double ms = 0.0;
  if (given) {
    ms = *given;
  } else if (g_calls.on_wine != nullptr && g_calls.on_wine()) {
    ms = 20.0;
  }
  std::optional<u64> keep;
  if (ms > 0.0 && std::isfinite(ms)) {
    keep = static_cast<u64>(std::llround(std::min(ms, 10'000.0) / 1000.0 * 1e9));
  }
  double said = 0.0;
  if (keep) {
    said = (static_cast<double>(*keep / 1'000'000'000ull) + static_cast<double>(*keep % 1'000'000'000ull) / 1e9) *
           1000.0;
  }
  if (g_calls.info != nullptr) g_calls.info(std::format("guards: hot blocks rest unguarded ms={}", said));
  g_hot_set = true;
  g_hot = keep;
  return keep;
}

bool known_view(const Guards& g, usize block) {
  return g.views.contains(block) || g.protected_.contains(block) || g.absent.contains(block);
}

// One kernel asking for pages [first, last), noted under the ahead asking.
bool ask_kernel(Journal& j, usize first, usize last) {
  usize count = (last - first) * kPage / kKernelPage;
  j.found.resize(std::max(count, j.found.size()), 0);
  u32 granularity = 0;
  const bool failed = g_calls.get_write_watch(kWriteWatchFlagReset, first * kPage, (last - first) * kPage,
                                              j.found.data(), &count, &granularity) != 0;
  if (failed) return false;
  const u64 now = j.ahead_asked;
  usize last_page = ~usize{0};
  for (usize i = 0; i < count; ++i) {
    const usize page = j.found[i] / kPage;
    if (page != last_page) {
      last_page = page;
      j.written[page] = now;
    }
  }
  return true;
}

void ask_run(Journal& j, std::span<const Run> pieces) {
  if (pieces.size() < 2) return;
  const usize first = pieces[0].first;
  usize last = first;
  for (const auto& p : pieces) last = std::max(last, p.second);
  if (ask_kernel(j, first, last)) {
    j.ahead.emplace_back(first, last);
    return;
  }
  const usize half = pieces.size() / 2;
  ask_run(j, pieces.subspan(0, half));
  ask_run(j, pieces.subspan(half));
}

std::vector<std::pair<usize, u64>> range_of(const Journal& j, usize first, usize last) {
  std::vector<std::pair<usize, u64>> out;
  for (auto it = j.written.lower_bound(first); it != j.written.end() && it->first < last; ++it) out.push_back(*it);
  return out;
}

void install_handler() {
  {
    std::lock_guard l(g_once_lock);
    if (g_handler_installed_once) return;
    g_handler_installed_once = true;
    if (g_calls.add_handler != nullptr) g_calls.add_handler(0);
  }
  g_handler_installed.store(true, std::memory_order_release);
}

void install_gap() {
  std::lock_guard l(g_once_lock);
  if (g_gap_installed) return;
  g_gap_installed = true;
  if (g_calls.add_handler != nullptr) g_calls.add_handler(1);
}

bool is_view(usize start, usize end) {
  usize at = start;
  for (;;) {
    Region info;
    const usize n = g_calls.virtual_query(at, &info);
    if (n == 0) return false;
    if (info.type == kMemMapped) return true;
    if (info.state == kMemCommit) return false;
    const usize next = sat_add(info.base, info.size);
    if (next <= at || next >= end) return true;
    at = next;
  }
}

bool set_block(usize block, u32 protection) {
  u32 old = 0;
  return g_calls.virtual_protect(block * kBlock, kBlock, protection, &old);
}

bool set_blocks(usize from, usize to, u32 protection) {
  u32 old = 0;
  return g_calls.virtual_protect(from * kBlock, (to - from) * kBlock, protection, &old);
}

usize uncommitted_end(usize block) {
  Region info;
  const usize n = g_calls.virtual_query(block * kBlock, &info);
  if (n != 0 && (info.state == kMemReserve || info.state == kMemFree)) return sat_add(info.base, info.size) / kBlock;
  return block;
}

std::vector<usize> aliases_of_block(usize at) {
  return g_calls.aliases_of_block != nullptr ? g_calls.aliases_of_block(at) : std::vector<usize>{};
}

void protect_aliases(Guards& g, usize from, usize to) {
  for (usize block = from; block < to; ++block) {
    if (!g.protected_.contains(block)) continue;
    const std::vector<usize> aliases = aliases_of_block(block * kBlock);
    if (aliases.size() >= kManyViews) {
      g_aliases[2].fetch_add(1, kRelaxed);
      continue;
    }
    if (!aliases.empty() && !g.alias_of.contains(block)) g_aliases[0].fetch_add(1, kRelaxed);
    for (const usize alias : aliases) {
      const usize a = alias / kBlock;
      const bool read_only = g.protected_.contains(a) || g.alias.contains(a);
      if (!read_only && !set_block(a, kPageReadOnly)) continue;
      g.alias[a].insert(block);
      g.alias_of[block].insert(a);
    }
  }
}

usize release_aliases(Guards& g, usize block) {
  usize opened = 0;
  std::set<usize> of;
  if (auto it = g.alias_of.find(block); it != g.alias_of.end()) {
    of = std::move(it->second);
    g.alias_of.erase(it);
  }
  for (const usize a : of) {
    auto it = g.alias.find(a);
    if (it == g.alias.end()) continue;
    it->second.erase(block);
    if (it->second.empty()) {
      g.alias.erase(it);
      if (!g.protected_.contains(a)) opened += set_block(a, kPageReadWrite) ? 1 : 0;
    }
  }
  return opened;
}

void protect(Guards& g, usize from, usize to) {
  const std::optional<u64> now = hot() ? std::optional<u64>(now_ns()) : std::nullopt;
  const auto note = [&](usize a, usize b) {
    for (usize k = a; k < b; ++k) {
      g.protected_.insert(k);
      g.clean.insert(k);
    }
    if (now) {
      for (usize k = a; k < b; ++k) g.guarded_at[k] = *now;
    }
  };
  if (set_blocks(from, to, kPageReadOnly)) {
    note(from, to);
  } else {
    for (usize block = from; block < to; ++block) {
      if (set_blocks(block, block + 1, kPageReadOnly)) {
        note(block, block + 1);
      } else if (block < uncommitted_end(block)) {
        g.absent.insert(block);
      }
    }
  }
  protect_aliases(g, from, to);
}

bool still_hot(Guards& g, usize block) {
  auto it = g.hot.find(block);
  if (it == g.hot.end()) return false;
  if (now_ns() < it->second) return true;
  g.hot.erase(it);
  return false;
}

void faulted(Guards& g, usize block) {
  const std::optional<u64> keep = hot();
  if (!keep) return;
  auto it = g.guarded_at.find(block);
  if (it == g.guarded_at.end()) return;
  const u64 at = it->second;
  g.guarded_at.erase(it);
  const u64 now = now_ns();
  if ((now >= at ? now - at : 0) < *keep) g.hot[block] = now + *keep;
}

std::vector<usize> guard_view_locked(Guards& g, usize first, usize last) {
  std::vector<usize> written;
  const std::vector<Run> dirty_runs = missing_runs(g.clean, first, last);
  if (dirty_runs.empty()) return written;
  usize uncommitted_until = first;
  for (const auto& [d_start, d_end] : dirty_runs) {
    std::optional<usize> run;
    for (usize block = d_start; block < d_end; ++block) {
      bool open = true;
      if (g.absent.contains(block)) {
        if (block >= uncommitted_until) uncommitted_until = uncommitted_end(block);
        open = block >= uncommitted_until;
        if (open) g.absent.erase(block);
      }
      if (open) {
        for (usize p = block * kBlock / kPage; p < (block + 1) * kBlock / kPage; ++p) written.push_back(p);
        if (g.protected_.contains(block)) {
          g.clean.insert(block);
          protect_aliases(g, block, block + 1);
        } else if (!g.hot.empty() && still_hot(g, block)) {
        } else {
          if (!run) run = block;
          continue;
        }
      }
      if (run) {
        const usize from = *run;
        run.reset();
        protect(g, from, block);
      }
    }
    if (run) {
      const usize from = *run;
      run.reset();
      protect(g, from, d_end);
    }
  }
  return written;
}

std::optional<std::vector<usize>> guard(usize start, usize end) {
  const usize first = start / kBlock, last = div_ceil(end, kBlock);
  std::unique_lock g(g_guards_lock);
  bool in_views = g_guards.views.contains(first);
  if (!in_views && !g_guards.protected_.contains(first) && !g_guards.absent.contains(first)) {
    g.unlock();
    if (!is_view(start, end)) return std::nullopt;
    install_handler();
    g.lock();
    in_views = g_guards.views.contains(first);
  } else if (!g_handler_installed.load(std::memory_order_acquire)) {
    g.unlock();
    install_handler();
    g.lock();
    in_views = g_guards.views.contains(first);
  }
  if (!in_views) {
    for (usize b = first; b < last; ++b) g_guards.views.insert(b);
  }
  return guard_view_locked(g_guards, first, last);
}

bool open_into(Guards& g, usize start, usize end, std::vector<usize>& to_open) {
  if (start >= end || (g.protected_.empty() && g.alias.empty())) return false;
  const usize first = start / kBlock, last = div_ceil(end, kBlock);
  if (first + 1 == last && (g.alias.empty() || !g.alias.contains(first))) {
    if (g.protected_.erase(first) != 0) {
      g.clean.erase(first);
      to_open.push_back(first);
      (void)release_aliases(g, first);
      return true;
    }
    return false;
  }
  std::vector<usize> blocks;
  for (auto it = g.protected_.lower_bound(first); it != g.protected_.end() && *it < last; ++it) blocks.push_back(*it);
  if (!g.alias.empty()) {
    for (auto it = g.alias.lower_bound(first); it != g.alias.end() && it->first < last; ++it) {
      for (const usize s : it->second) blocks.push_back(s);
    }
  }
  bool opened = false;
  for (const usize block : blocks) {
    if (g.protected_.erase(block) != 0) {
      g.clean.erase(block);
      to_open.push_back(block);
      opened = true;
    }
    opened |= release_aliases(g, block) > 0;
  }
  return opened;
}

void open_blocks(std::vector<usize> to_open) {
  if (to_open.empty()) return;
  std::sort(to_open.begin(), to_open.end());
  to_open.erase(std::unique(to_open.begin(), to_open.end()), to_open.end());
  usize i = 0;
  while (i < to_open.size()) {
    usize k = i + 1;
    while (k < to_open.size() && to_open[k] == to_open[k - 1] + 1) ++k;
    if (!set_blocks(to_open[i], to_open[k - 1] + 1, kPageReadWrite)) {
      for (usize m = i; m < k; ++m) set_block(to_open[m], kPageReadWrite);
    }
    i = k;
  }
}

bool open(Guards& g, usize start, usize end) {
  if (start >= end || (g.protected_.empty() && g.alias.empty())) return false;
  const usize first = start / kBlock, last = div_ceil(end, kBlock);
  if (first + 1 == last && g.alias.empty()) {
    if (g.protected_.erase(first) != 0) {
      g.clean.erase(first);
      set_block(first, kPageReadWrite);
      return true;
    }
    return false;
  }
  std::vector<usize> to_open;
  const bool opened = open_into(g, start, end, to_open);
  open_blocks(std::move(to_open));
  return opened;
}

void write_begins(usize at, usize len) {
  if (g_calls.finals_written != nullptr) g_calls.finals_written(at, len, false);
  const usize end = sat_add(at, len);
  std::lock_guard g(g_guards_lock);
  open(g_guards, at, end);
}

void write_told(usize at, usize len) {
  if (g_calls.texevents_ours != nullptr) g_calls.texevents_ours(at, len);
}

bool meet(usize a, usize b, usize c, usize d) { return a < d && c < b; }

void spans_wait(std::unique_lock<std::mutex>& s) {
  g_spans.waiting += 1;
  g_spans_left.wait(s);
  g_spans.waiting -= 1;
}

u64 spans_read(usize at, usize end) {
  g_spans.next += 1;
  g_spans.reads.emplace_back(g_spans.next, at, end);
  return g_spans.next;
}

// A Span's drop.
void span_gone(u64 id, bool change) {
  std::lock_guard s(g_spans_lock);
  if (change) {
    std::erase_if(g_spans.changes, [&](const Spans::Change& c) { return c.id == id; });
  } else {
    auto& r = g_spans.reads;
    auto it = std::find_if(r.begin(), r.end(), [&](const auto& x) { return std::get<0>(x) == id; });
    if (it != r.end()) {
      *it = r.back();
      r.pop_back();
    }
  }
  if (g_spans.waiting > 0) g_spans_left.notify_all();
}

void unguarded(usize at, usize len) {
  if (g_calls.views_gone != nullptr) g_calls.views_gone(at, len);
  if (len == 0) return;
  const usize first = at / kBlock, last = div_ceil(sat_add(at, len), kBlock);
  std::lock_guard l(g_guards_lock);
  Guards& g = g_guards;
  const auto unlink_alias = [&](usize a, const std::set<usize>& shown) {
    for (const usize block : shown) {
      if (auto it = g.alias_of.find(block); it != g.alias_of.end()) {
        it->second.erase(a);
        if (it->second.empty()) g.alias_of.erase(it);
      }
    }
  };
  if (first + 1 == last) {
    g.absent.erase(first);
    g.views.erase(first);
    if (!g.hot.empty()) g.hot.erase(first);
    if (!g.guarded_at.empty()) g.guarded_at.erase(first);
    if (g.protected_.erase(first) != 0) {
      g.clean.erase(first);
      (void)release_aliases(g, first);
    }
    if (!g.alias.empty()) {
      if (auto it = g.alias.find(first); it != g.alias.end()) {
        const std::set<usize> shown = std::move(it->second);
        g.alias.erase(it);
        unlink_alias(first, shown);
      }
    }
    return;
  }
  const auto in_range = [&](auto& set) {
    std::vector<usize> out;
    for (auto it = set.lower_bound(first); it != set.end(); ++it) {
      usize k = 0;
      if constexpr (requires { it->first; }) {
        k = it->first;
      } else {
        k = *it;
      }
      if (k >= last) break;
      out.push_back(k);
    }
    return out;
  };
  if (!g.absent.empty()) {
    for (const usize b : in_range(g.absent)) g.absent.erase(b);
  }
  if (!g.views.empty()) {
    for (const usize b : in_range(g.views)) g.views.erase(b);
  }
  if (!g.hot.empty() || !g.guarded_at.empty()) {
    for (const usize b : in_range(g.hot)) g.hot.erase(b);
    for (const usize b : in_range(g.guarded_at)) g.guarded_at.erase(b);
  }
  if (!g.protected_.empty()) {
    for (const usize block : in_range(g.protected_)) {
      g.protected_.erase(block);
      g.clean.erase(block);
      (void)release_aliases(g, block);
    }
  }
  if (!g.alias.empty()) {
    for (const usize a : in_range(g.alias)) {
      std::set<usize> shown;
      if (auto it = g.alias.find(a); it != g.alias.end()) {
        shown = std::move(it->second);
        g.alias.erase(it);
      }
      unlink_alias(a, shown);
    }
  }
}

bool accessible(usize at, bool write) {
  Region info;
  const usize n = g_calls.virtual_query(at, &info);
  bool can = false;
  switch (info.protect) {
    case kPageReadWrite:
    case kPageExecuteReadWrite: can = true; break;
    case kPageReadOnly:
    case kPageExecuteRead: can = !write; break;
    default: can = false;
  }
  return n != 0 && info.state == kMemCommit && can;
}

bool writable(usize at) {
  Region info;
  const usize n = g_calls.virtual_query(at, &info);
  return n != 0 && info.state == kMemCommit && info.protect == kPageReadWrite;
}

}  // namespace

const WatchCalls& watch_calls() noexcept { return g_calls; }
void set_watch_calls(const WatchCalls& calls) noexcept { g_calls = calls; }

// ---- The range algebra.

void normalize_ahead(std::vector<Run>& ahead) {
  if (ahead.size() <= 1) return;
  std::sort(ahead.begin(), ahead.end());
  usize write = 0;
  for (usize read = 1; read < ahead.size(); ++read) {
    const auto [start, end] = ahead[read];
    if (start <= ahead[write].second) {
      ahead[write].second = std::max(ahead[write].second, end);
    } else {
      ++write;
      ahead[write] = {start, end};
    }
  }
  ahead.resize(write + 1);
}

void insert_ahead_run(std::vector<Run>& ahead, usize first, usize last) {
  if (first >= last) return;
  const usize lo = static_cast<usize>(
      std::partition_point(ahead.begin(), ahead.end(), [&](const Run& r) { return r.second < first; }) -
      ahead.begin());
  usize hi = lo;
  while (hi < ahead.size() && ahead[hi].first <= last) {
    first = std::min(first, ahead[hi].first);
    last = std::max(last, ahead[hi].second);
    ++hi;
  }
  if (lo == hi) {
    ahead.insert(ahead.begin() + static_cast<std::ptrdiff_t>(lo), Run{first, last});
  } else {
    ahead[lo] = {first, last};
    if (hi > lo + 1) {
      ahead.erase(ahead.begin() + static_cast<std::ptrdiff_t>(lo + 1), ahead.begin() + static_cast<std::ptrdiff_t>(hi));
    }
  }
}

bool ahead_covers(std::span<const Run> ahead, usize first, usize last) {
  const usize i = static_cast<usize>(
      std::partition_point(ahead.begin(), ahead.end(), [&](const Run& r) { return r.first <= first; }) -
      ahead.begin());
  return i > 0 && first <= last && last <= ahead[i - 1].second;
}

std::vector<Run> ask_once_uncovered(std::vector<Run>& ahead, std::span<const Run> ranges,
                                    const std::function<bool(usize)>& is_known_view,
                                    const std::function<bool(usize, usize)>& ask) {
  std::vector<Run> added;
  for (const auto& [start, end] : ranges) {
    if (start >= end) continue;
    const usize first = start / kPage, last = div_ceil(end, kPage);
    if (ahead_covers(ahead, first, last)) continue;
    if (is_known_view(first)) continue;
    if (ask(first, last)) {
      added.emplace_back(first, last);
      insert_ahead_run(ahead, first, last);
    }
  }
  return added;
}

usize first_missing(const std::set<usize>& set, usize first, usize last) {
  if (first >= last) return last;
  usize expected = first;
  for (auto it = set.lower_bound(first); it != set.end() && *it < last; ++it) {
    if (*it != expected) break;
    ++expected;
  }
  return expected;
}

std::vector<Run> missing_runs(const std::set<usize>& set, usize first, usize last) {
  std::vector<Run> runs;
  if (first >= last) return runs;
  usize expected = first;
  for (auto it = set.lower_bound(first); it != set.end() && *it < last; ++it) {
    if (*it > expected) runs.emplace_back(expected, *it);
    expected = *it + 1;
  }
  if (expected < last) runs.emplace_back(expected, last);
  return runs;
}

// ---- The journal.

bool kept() noexcept { return g_kept.load(std::memory_order_acquire); }

void ask_ahead(std::span<const Run> ranges) {
  if (kept()) return;
  std::vector<Run> pieces;
  for (const auto& [start, end] : ranges) {
    if (start < end) pieces.emplace_back(start / kPage, div_ceil(end, kPage));
  }
  {
    std::lock_guard g(g_guards_lock);
    std::erase_if(pieces, [](const Run& p) { return known_view(g_guards, p.first); });
  }
  if (pieces.size() < 2) return;
  std::sort(pieces.begin(), pieces.end());
  std::unique_lock lock(g_journal_lock);
  Journal& j = g_journal;
  if (j.kept) return;
  j.asked += 1;
  j.ahead_asked = j.asked;
  j.ahead.clear();
  usize i = 0;
  while (i < pieces.size()) {
    const usize first = pieces[i].first;
    usize last = pieces[i].second;
    usize k = i + 1;
    while (k < pieces.size() && pieces[k].first <= last + kAheadGap &&
           std::max(last, pieces[k].second) - first <= kAheadMax) {
      last = std::max(last, pieces[k].second);
      ++k;
    }
    ask_run(j, std::span<const Run>(pieces).subspan(i, k - i));
    i = k;
  }
  normalize_ahead(j.ahead);
}

void ask_ahead_done() {
  if (kept()) return;
  std::unique_lock lock(g_journal_lock);
  if (!g_journal.kept) g_journal.ahead.clear();
}

void ask_once(std::span<const Run> ranges) {
  ask_once_end();
  ask_ahead(ranges);
  std::unique_lock lock(g_journal_lock);
  Journal& j = g_journal;
  if (j.ahead.empty()) {
    j.asked += 1;
    j.ahead_asked = j.asked;
  }
  std::vector<Run> ahead = std::move(j.ahead);
  j.ahead.clear();
  (void)ask_once_uncovered(
      ahead, ranges,
      [](usize first) {
        std::lock_guard g(g_guards_lock);
        return known_view(g_guards, first);
      },
      [&](usize first, usize last) { return ask_kernel(j, first, last); });
  j.ahead = std::move(ahead);
  j.kept = !j.ahead.empty();
  g_kept.store(j.kept, std::memory_order_release);
}

void ask_once_end() {
  if (!kept()) return;
  std::unique_lock lock(g_journal_lock);
  if (g_journal.kept) {
    g_journal.kept = false;
    g_kept.store(false, std::memory_order_release);
    g_journal.ahead.clear();
  }
}

void wrote(usize at, usize len) {
  if (!kept() || len == 0) return;
  std::unique_lock lock(g_journal_lock);
  Journal& j = g_journal;
  if (!j.kept) return;
  j.asked += 1;
  const u64 now = j.asked;
  j.ahead_asked = now;
  for (usize page = at / kPage; page < div_ceil(sat_add(at, len), kPage); ++page) j.written[page] = now;
}

std::optional<Written> asked(usize start, usize end) {
  const usize first = start / kPage, last = div_ceil(end, kPage);
  std::shared_lock lock(g_journal_lock);
  if (!ahead_covers(g_journal.ahead, first, last)) return std::nullopt;
  return Written{g_journal.ahead_asked, range_of(g_journal, first, last)};
}

std::optional<Written> writes(usize start, usize end) {
  const usize first = start / kPage, last = div_ceil(end, kPage);
  {
    std::shared_lock lock(g_journal_lock);
    if (ahead_covers(g_journal.ahead, first, last)) return Written{g_journal.ahead_asked, range_of(g_journal, first, last)};
  }
  std::unique_lock lock(g_journal_lock);
  Journal& j = g_journal;
  if (ahead_covers(j.ahead, first, last)) return Written{j.ahead_asked, range_of(j, first, last)};
  usize count = (last - first) * kPage / kKernelPage;
  j.found.resize(std::max(count, j.found.size()), 0);
  u32 granularity = 0;
  bool view = false;
  {
    std::lock_guard g(g_guards_lock);
    view = known_view(g_guards, first);
  }
  const bool failed = view || g_calls.get_write_watch(kWriteWatchFlagReset, first * kPage, (last - first) * kPage,
                                                      j.found.data(), &count, &granularity) != 0;
  std::vector<usize> guarded;
  if (failed) {
    count = 0;
    auto w = guard(first * kPage, last * kPage);
    if (!w) return std::nullopt;
    guarded = std::move(*w);
  }
  j.asked += 1;
  const u64 now = j.asked;
  usize last_page = ~usize{0};
  for (usize i = 0; i < count; ++i) {
    const usize page = j.found[i] / kPage;
    if (page != last_page) {
      last_page = page;
      j.written[page] = now;
    }
  }
  for (const usize page : guarded) j.written[page] = now;
  return Written{now, range_of(j, first, last)};
}

// ---- The guards.

void views_mapped(usize at, usize len) {
  if (len == 0) return;
  std::lock_guard l(g_guards_lock);
  if (g_guards.clean.empty()) return;
  if (g_calls.aliases_of_range == nullptr) return;
  g_calls.aliases_of_range(
      at, len, kManyViews,
      [](void*, usize a) {
        const usize block = a / kBlock;
        if (g_guards.protected_.contains(block) && g_guards.clean.erase(block) != 0) g_aliases[1].fetch_add(1, kRelaxed);
      },
      nullptr);
}

u8 read_only_why(usize at, usize len) {
  if (len == 0) return 3;
  const usize first = at / kBlock, last = div_ceil(sat_add(at, len), kBlock);
  std::unique_lock l(g_guards_lock, std::try_to_lock);
  if (!l.owns_lock()) return 1;
  const Guards& g = g_guards;
  if (first_missing(g.protected_, first, last) == last) return 0;
  for (usize b = first; b < last; ++b) {
    const bool known = g.protected_.contains(b) || g.absent.contains(b) || g.views.contains(b) || g.alias.contains(b) ||
                       g.alias_of.contains(b);
    if (!known) return 3;
  }
  return 2;
}

void opening(std::span<const Run> ranges) {
  for (const auto& [at, len] : ranges) {
    if (g_calls.finals_written != nullptr) g_calls.finals_written(at, len, true);
  }
  std::lock_guard l(g_guards_lock);
  std::vector<usize> to_open;
  for (const auto& [at, len] : ranges) open_into(g_guards, at, sat_add(at, len), to_open);
  open_blocks(std::move(to_open));
}

// ---- Our writes.

void writing(usize at, usize len) { write_begins(at, len); }
void written(usize at, usize len) { write_told(at, len); }

void our_write(usize at, usize len, const std::function<void()>& write) {
  if (g_calls.finals_written != nullptr) g_calls.finals_written(at, len, true);
  if (g_calls.bufobj_layer_writes != nullptr) g_calls.bufobj_layer_writes(at, len);
  if (g_calls.texevents_ours != nullptr) g_calls.texevents_ours(at, len);
  const usize end = sat_add(at, len);
  {
    std::lock_guard l(g_guards_lock);
    open(g_guards, at, end);
    write();
  }
  if (g_calls.heapfeed_layer_wrote != nullptr) g_calls.heapfeed_layer_wrote(at, len);
}

void kernel_write_begins(usize at, usize len) { write_begins(at, len); }
void kernel_wrote(usize at, usize len) { write_told(at, len); }

// ---- Reads in place and changes of mapping.

void title_memory_view_short(ViewShort why, usize n) {
  const usize i = 8 + static_cast<usize>(why);
  g_view_calls[i].fetch_add(n, kRelaxed);
}

void title_memory_view_call(bool map, usize pages, usize alive) {
  const usize i = map ? 0 : 2;
  g_view_calls[i].fetch_add(1, kRelaxed);
  g_view_calls[i + 1].fetch_add(pages, kRelaxed);
  g_views_alive.store(alive, kRelaxed);
}

void title_memory_view_cut(usize again) {
  g_view_calls[4].fetch_add(1, kRelaxed);
  g_view_calls[5].fetch_add(again, kRelaxed);
}

u64 title_memory_remapping(usize at, usize len) {
  install_gap();
  {
    usize v = g_changed[0].load(kRelaxed);
    while (at < v && !g_changed[0].compare_exchange_weak(v, at, kRelaxed)) {
    }
    const usize e = sat_add(at, len);
    v = g_changed[1].load(kRelaxed);
    while (e > v && !g_changed[1].compare_exchange_weak(v, e, kRelaxed)) {
    }
  }
  t_changing += 1;
  const u64 started = now_ns();
  u64 id = 0;
  {
    const usize end = sat_add(at, len);
    std::unique_lock s(g_spans_lock);
    g_spans.next += 1;
    id = g_spans.next;
    g_spans.changes.push_back({id, at, end, false, 0});
    for (;;) {
      bool busy = false;
      for (const auto& r : g_spans.reads) busy = busy || meet(std::get<1>(r), std::get<2>(r), at, end);
      for (const auto& c : g_spans.changes) busy = busy || (c.under_way && meet(c.at, c.end, at, end));
      if (!busy) break;
      spans_wait(s);
    }
    for (auto& c : g_spans.changes) {
      if (c.id == id) {
        c.under_way = true;
        break;
      }
    }
  }
  g_remaps[0].fetch_add(1, kRelaxed);
  const u64 waited = now_ns() - started;
  g_remaps[1].fetch_add(waited / 1000, kRelaxed);
  const u64 since = now_ns();
  {
    std::lock_guard s(g_spans_lock);
    for (auto& c : g_spans.changes) {
      if (c.id == id) c.since = since;
    }
  }
  return id;
}

void title_memory_remapping_done(u64 span) {
  u64 since = 0;
  {
    std::lock_guard s(g_spans_lock);
    for (const auto& c : g_spans.changes) {
      if (c.id == span) since = c.since;
    }
  }
  const u64 took = now_ns() - since;
  g_remaps[2].fetch_add(took / 1000, kRelaxed);
  t_changing = t_changing > 0 ? t_changing - 1 : 0;
  span_gone(span, true);
}

u64 title_memory_reading(usize at, usize len) {
  const usize end = sat_add(at, len);
  std::unique_lock s(g_spans_lock);
  for (;;) {
    bool busy = false;
    for (const auto& c : g_spans.changes) busy = busy || meet(c.at, c.end, at, end);
    if (!busy) break;
    spans_wait(s);
  }
  return spans_read(at, end);
}

std::optional<u64> title_memory_reading_now(usize at, usize len) {
  const usize end = sat_add(at, len);
  std::lock_guard s(g_spans_lock);
  for (const auto& c : g_spans.changes) {
    if (meet(c.at, c.end, at, end)) return std::nullopt;
  }
  return spans_read(at, end);
}

void title_memory_read_done(u64 span) { span_gone(span, false); }

void reading_by_range(usize at, usize len) { (void)title_memory_reading(at, len); }
bool reading_now_by_range(usize at, usize len) { return title_memory_reading_now(at, len).has_value(); }
void read_done_by_range(usize at, usize len) {
  const usize end = sat_add(at, len);
  u64 id = 0;
  {
    std::lock_guard s(g_spans_lock);
    for (const auto& r : g_spans.reads) {
      if (std::get<1>(r) == at && std::get<2>(r) == end) {
        id = std::get<0>(r);
        break;
      }
    }
  }
  if (id != 0) span_gone(id, false);
}
void remapping_by_range(usize at, usize len) { (void)title_memory_remapping(at, len); }
void remapping_done_by_range(usize at, usize len) {
  const usize end = sat_add(at, len);
  u64 id = 0;
  {
    std::lock_guard s(g_spans_lock);
    for (const auto& c : g_spans.changes) {
      if (c.under_way && c.at == at && c.end == end) {
        id = c.id;
        break;
      }
    }
  }
  if (id != 0) title_memory_remapping_done(id);
}

void title_memory_remapped(usize at, usize len) {
  if (g_calls.finals_remapped != nullptr) g_calls.finals_remapped(at, len);
  unguarded(at, len);
}

void title_memory_view_again(usize at, usize len) { unguarded(at, len); }

// ---- The handlers' bodies.

i32 on_write(u32 code, u32 parameters, usize what, usize at) {
  if (code != kAccessViolation || parameters < 2 || what != 1) return kContinueSearch;
  std::unique_lock l(g_guards_lock);
  if (open(g_guards, at, at + 1)) {
    faulted(g_guards, at / kBlock);
    return kContinueExecution;
  }
  return writable(at) ? kContinueExecution : kContinueSearch;
}

i32 on_gap(u32 code, u32 parameters, usize what, usize at) {
  if (code != kAccessViolation || parameters < 2) return kContinueSearch;
  if (t_changing != 0) return kContinueSearch;
  if ((what != 0 && what != 1) || at < g_changed[0].load(kRelaxed) || at >= g_changed[1].load(kRelaxed)) {
    return kContinueSearch;
  }
  const auto held = [&] {
    for (const auto& c : g_spans.changes) {
      if (c.at <= at && at < c.end) return true;
    }
    return false;
  };
  std::unique_lock s(g_spans_lock);
  if (held()) {
    while (held()) spans_wait(s);
    s.unlock();
    g_view_calls[6].fetch_add(1, kRelaxed);
    return kContinueExecution;
  }
  const bool again = accessible(at, what == 1);
  s.unlock();
  if (again) {
    g_view_calls[7].fetch_add(1, kRelaxed);
    return kContinueExecution;
  }
  return kContinueSearch;
}

namespace detail {

void reset_for_tests() {
  {
    std::unique_lock l(g_journal_lock);
    g_journal = Journal{};
  }
  g_kept.store(false);
  {
    std::lock_guard l(g_guards_lock);
    g_guards = Guards{};
  }
  {
    std::lock_guard l(g_spans_lock);
    g_spans = Spans{};
  }
  {
    std::lock_guard l(g_once_lock);
    g_handler_installed_once = false;
    g_gap_installed = false;
    g_hot_set = false;
    g_hot.reset();
  }
  g_handler_installed.store(false);
  g_changed[0].store(~usize{0});
  g_changed[1].store(0);
  t_changing = 0;
  for (auto& a : g_aliases) a.store(0);
  for (auto& a : g_remaps) a.store(0);
  for (auto& a : g_view_calls) a.store(0);
  g_views_alive.store(0);
}

usize spans_waiting() {
  std::lock_guard s(g_spans_lock);
  return g_spans.waiting;
}

GuardsHeld::GuardsHeld() { g_guards_lock.lock(); }
GuardsHeld::~GuardsHeld() { g_guards_lock.unlock(); }

}  // namespace detail

}  // namespace larp::gpu::watch
