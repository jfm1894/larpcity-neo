// What our threads wait for when the title stops making frames (stall.rs 19-419 without its tests and the
// diagnostics counts; gpu-host-g2). See stall.h.
#include "larp/gpu/stall.h"

#include <array>
#include <atomic>
#include <format>
#include <mutex>
#include <utility>

namespace larp::gpu::stall {

namespace {

StallCalls g_calls = real_stall_calls();
const StallCalls& c() noexcept { return g_calls; }

constexpr auto RX = std::memory_order_relaxed;

// A cache line of its own: only its thread writes it.
struct alignas(64) Slot {
  // The thread's id (0: free).
  std::atomic<u32> thread{0};
  std::atomic<u32> what{0};
  std::atomic<u64> arg{0};
  // Milliseconds since the process's clock began, as the coarse clock had it.
  std::atomic<u64> since{0};
};
std::array<Slot, kSlots> g_slot;

// The process's clock in milliseconds as the watching thread last read it (every 100 ms): what a note stores.
std::atomic<u64> g_coarse{0};
std::atomic<u32> g_taken{0};
// This thread's slot (u32 max: none yet; kSlots: none left).
thread_local u32 t_mine = ~u32{0};
// The Noteds of doing_begin, ended by doing_end.
thread_local std::vector<Noted> t_kept;

// The thread that last took a lock of the watch (0 the guards', 1 the journal's), and when (coarse).
std::array<std::array<std::atomic<u64>, 2>, 2> g_taker{};

// What prints every thread's stack (stacks_with), the first kept.
std::atomic<void (*)()> g_stacks{nullptr};
std::atomic<bool> g_stacks_done{false};

u64 now_ms() { return c().now_ms(); }
u32 thread_id() { return c().thread_id(); }
std::string name_of(u32 thread) { return c().name_of != nullptr ? c().name_of(thread) : std::string(); }

// The coarse clock, or the clock itself while nothing keeps it.
u64 coarse() {
  const u64 at = g_coarse.load(RX);
  return at == 0 ? now_ms() : at;
}

Slot* slot() {
  if (t_mine == ~u32{0}) {
    const u32 i = std::min<u32>(g_taken.fetch_add(1, RX), static_cast<u32>(kSlots));
    if (i < kSlots) g_slot[i].thread.store(thread_id(), RX);
    t_mine = i;
  }
  return t_mine < kSlots ? &g_slot[t_mine] : nullptr;
}

Doing from(u32 n) { return n < 12 ? static_cast<Doing>(n) : Doing::Nothing; }

void warn(const std::string& text) {
  if (c().warn != nullptr) c().warn(text);
}

// The seconds without a new frame after which the stall is said.
u64 after_s() {
  static const u64 s = [] {
    const std::optional<std::string> v = c().stall_s != nullptr ? c().stall_s() : std::nullopt;
    return parse_stall_s(v ? std::optional<std::string_view>(*v) : std::nullopt);
  }();
  return s;
}

void watch_thread() {
  Watch w{c().frame_current(), now_ms(), 0};
  for (;;) {
    c().sleep_ms(100);
    watch_step(w);
  }
}

}  // namespace

void set_stall_calls(const StallCalls& calls) noexcept { g_calls = calls; }
const StallCalls& stall_calls() noexcept { return g_calls; }

std::string_view name(Doing what) noexcept {
  constexpr std::array<std::string_view, 12> kNames{"Nothing",   "Idle",     "GuardsLock", "JournalLock",
                                                    "ReadingWait", "ChangeWait", "Handler",   "CardWait",
                                                    "LineWait",  "WideWait", "PipelineWait", "PipelineMake"};
  const auto i = static_cast<u32>(what);
  return i < kNames.size() ? kNames[i] : "Nothing";
}

Noted::~Noted() {
  if (!armed_) return;
  if (Slot* s = slot()) {
    s->what.store(what_, RX);
    s->arg.store(arg_, RX);
    s->since.store(since_, RX);
  }
}

Noted::Noted(Noted&& o) noexcept : armed_(std::exchange(o.armed_, false)), what_(o.what_), arg_(o.arg_), since_(o.since_) {}

Noted& Noted::operator=(Noted&& o) noexcept {
  if (this != &o) {
    // The one held ends first, as a drop would.
    Noted ended(std::move(*this));
    armed_ = std::exchange(o.armed_, false);
    what_ = o.what_;
    arg_ = o.arg_;
    since_ = o.since_;
  }
  return *this;
}

Noted doing(Doing what, u64 arg) {
  Noted n;
  Slot* s = slot();
  if (s == nullptr) return n;
  n.armed_ = true;
  n.what_ = s->what.load(RX);
  n.arg_ = s->arg.load(RX);
  n.since_ = s->since.load(RX);
  s->arg.store(arg, RX);
  s->since.store(coarse(), RX);
  s->what.store(static_cast<u32>(what), RX);
  return n;
}

void doing_begin(Doing what, u64 arg) { t_kept.push_back(doing(what, arg)); }

void doing_end() {
  if (t_kept.empty()) return;
  Noted last = std::move(t_kept.back());
  t_kept.pop_back();
}

void took(usize which) {
  const u64 thread = thread_id();
  const u64 at = coarse();
  if (g_taker[which][0].load(RX) != thread) g_taker[which][0].store(thread, RX);
  if (g_taker[which][1].load(RX) != at) g_taker[which][1].store(at, RX);
}

u64 parse_stall_s(std::optional<std::string_view> value) {
  if (!value) return 20;
  std::string_view v = *value;
  constexpr std::string_view kSpace = " \t\n\v\f\r";
  const usize a = v.find_first_not_of(kSpace);
  if (a == std::string_view::npos) return 20;
  v = v.substr(a, v.find_last_not_of(kSpace) - a + 1);
  // str::parse::<u64>: an optional '+', then at least one digit, nothing else, no overflow.
  if (!v.empty() && v.front() == '+') v.remove_prefix(1);
  if (v.empty()) return 20;
  u64 n = 0;
  for (const char ch : v) {
    if (ch < '0' || ch > '9') return 20;
    const u64 d = static_cast<u64>(ch - '0');
    if (n > (~u64{0} - d) / 10) return 20;
    n = n * 10 + d;
  }
  return n;
}

void start() {
  static std::once_flag once;
  if (after_s() == 0) return;
  std::call_once(once, [] {
    g_coarse.store(now_ms(), RX);
    if (c().spawn != nullptr) c().spawn(&watch_thread);
  });
}

void watch_step(Watch& w) {
  g_coarse.store(now_ms(), RX);
  if (c().host_tick != nullptr) c().host_tick();
  const u64 now = c().frame_current();
  if (now != w.frame) {
    w = Watch{now, now_ms(), 0};
    return;
  }
  const u64 s = (now_ms() - w.since_ms) / 1000;
  if ((w.said == 0 && s >= after_s()) || (w.said == 1 && s >= 3 * after_s())) {
    w.said += 1;
    say(std::format("no frame begun for {} s (frame {})", s, w.frame));
    if (w.said == 2) stacks("still no frame");
  }
}

void stacks_with(void (*dump)()) {
  void (*none)() = nullptr;
  g_stacks.compare_exchange_strong(none, dump, RX);
}

void stacks(std::string_view why) {
  void (*dump)() = g_stacks.load(RX);
  if (dump == nullptr) return;
  if (g_stacks_done.exchange(true, RX)) return;
  warn(std::format("stall: {}; every thread's stack follows (said once)", why));
  dump();
}

void say(std::string_view why) {
  const u64 now = now_ms();
  const usize taken = std::min<usize>(g_taken.load(RX), kSlots);
  std::vector<std::string> lines;
  usize idle = 0;
  for (usize i = 0; i < taken; ++i) {
    const Slot& s = g_slot[i];
    const Doing what = from(s.what.load(RX));
    if (what == Doing::Nothing) continue;
    if (what == Doing::Idle) {
      ++idle;
      continue;
    }
    const u32 thread = s.thread.load(RX);
    const u64 arg = s.arg.load(RX);
    const u64 since = s.since.load(RX);
    lines.push_back(std::format("thread {} \"{}\": {} at {:#x} for {} ms", thread, name_of(thread), name(what), arg,
                                now > since ? now - since : 0));
  }
  // What waiting queues hold: a title thread may wait for a fence whose signal a queue holds behind a wait.
  const std::vector<std::string> queues = c().held_report != nullptr ? c().held_report() : std::vector<std::string>{};
  const Locks locks = c().locks_state != nullptr ? c().locks_state() : Locks{};
  const auto taker = [&](usize w) {
    const u64 t = g_taker[w][0].load(RX);
    const u64 at = g_taker[w][1].load(RX);
    return std::format("last taken by thread {} \"{}\" {} ms ago", t, name_of(static_cast<u32>(t)),
                       now > at ? now - at : 0);
  };
  const std::string submitting = c().submitting_now != nullptr ? c().submitting_now() : std::string();
  const std::string head = std::format(
      "stall: {}; {}; {} threads of ours noted a wait ({} more idle); guards' lock {} ({}), journal's {} ({}); {}", why,
      submitting, lines.size(), idle, locks.guards_held ? "held" : "free", taker(0),
      locks.journal_held ? "held" : "free", taker(1), locks.text);
  // Into a file of its own first (stalls.log in LARP_DATA_DIR): if what stopped the title is the log itself, the
  // lines below never come out.
  if (c().data_dir != nullptr && c().append_file != nullptr) {
    if (const std::optional<std::string> dir = c().data_dir()) {
      std::vector<std::string> file{head};
      for (const std::string& l : lines) file.push_back("  " + l);
      for (const std::string& l : queues) file.push_back("  " + l);
      (void)c().append_file(*dir, file);
    }
  }
  warn(head);
  for (const std::string& l : lines) warn("  stall: " + l);
  for (const std::string& l : queues) warn("  stall: " + l);
}

namespace detail {

void set_coarse(u64 at) noexcept { g_coarse.store(at, RX); }

std::string dump(usize n) {
  const usize taken = std::min<usize>(g_taken.load(RX), kSlots);
  std::string t = std::format("  slots {}", taken);
  for (usize k = 0; k < std::min(n, taken); ++k) {
    const Slot& s = g_slot[taken - 1 - k];
    t += std::format(" {}:{}:{:x}:{}", s.thread.load(RX), s.what.load(RX), s.arg.load(RX), s.since.load(RX));
  }
  t += std::format(" taker {} {} {} {}", g_taker[0][0].load(RX), g_taker[0][1].load(RX), g_taker[1][0].load(RX),
                   g_taker[1][1].load(RX));
  return t;
}

}  // namespace detail

}  // namespace larp::gpu::stall
