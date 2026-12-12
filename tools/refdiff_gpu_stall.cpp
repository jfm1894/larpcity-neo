// refdiff gpu-stall: the C++ stall (gpu-host-g2) against stall.rs over stand-in calls that say what is asked of
// them, the same driver as the Rust's (seed 0x4057_0602): four kept threads and the driver's own noting, ending
// notes (the last, or the first out of order) and taking the watch's locks one at a time; threads of their own that
// note and end with the note kept (slots taken for good, until none are left); the coarse clock; the stall said
// (into stalls.log too); the stacks once; LARP_STALL_S's values. The slots and takers after each case.
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "larp/gpu/stall.h"

using namespace larp;
namespace st = larp::gpu::stall;

namespace {

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

std::mutex g_out_mu;
std::string g_out;
void say(const std::string& s) {
  const std::lock_guard lock(g_out_mu);
  g_out += "  ";
  g_out += s;
  g_out += '\n';
}

std::atomic<u64> g_clock{0};
bool g_data_dir = false;
bool g_open_fails = false;
st::Locks g_locks;
std::vector<std::string> g_held;
std::string g_submitting;
thread_local u32 t_thread = 1;
thread_local std::vector<std::unique_ptr<st::Noted>> t_notes;

std::string name_of(u32 thread) {
  if (thread == 0 || thread % 5 == 0) return {};
  if (thread % 3 == 0 || thread % 11 == 0 || thread % 4 == 0) return {};
  return std::format("T{}", thread);
}

st::StallCalls calls() {
  st::StallCalls c;
  c.now_ms = [] { return g_clock.load(); };
  c.thread_id = [] { return t_thread; };
  c.name_of = &name_of;
  c.frame_current = [] { return u64{0}; };
  c.host_tick = [] {};
  c.submitting_now = [] { return g_submitting; };
  c.held_report = [] { return g_held; };
  c.locks_state = [] { return g_locks; };
  c.data_dir = []() -> std::optional<std::string> {
    if (!g_data_dir) return std::nullopt;
    return std::string("D");
  };
  c.append_file = [](const std::string& dir, const std::vector<std::string>& lines) {
    say(std::format("open {}\\stalls.log{}", dir, g_open_fails ? " fails" : ""));
    if (g_open_fails) return false;
    for (const std::string& l : lines) say("file " + l);
    return true;
  };
  c.stall_s = []() -> std::optional<std::string> { return std::nullopt; };
  c.warn = [](const std::string& text) { say("W " + text); };
  c.spawn = [](void (*)()) {};
  c.sleep_ms = [](u32) {};
  return c;
}

constexpr std::array<st::Doing, 12> kAll{st::Doing::Nothing,     st::Doing::Idle,       st::Doing::GuardsLock,
                                         st::Doing::JournalLock, st::Doing::ReadingWait, st::Doing::ChangeWait,
                                         st::Doing::Handler,     st::Doing::CardWait,   st::Doing::LineWait,
                                         st::Doing::WideWait,    st::Doing::PipelineWait, st::Doing::PipelineMake};

struct Op {
  enum Kind { Note, DropLast, DropFirst, Took, Count } kind;
  u32 what = 0;
  u64 arg = 0;
};

void act(const Op& op) {
  switch (op.kind) {
    case Op::Note:
      t_notes.push_back(std::make_unique<st::Noted>(st::doing(kAll[op.what], op.arg)));
      break;
    case Op::DropLast:
      if (!t_notes.empty()) {
        std::unique_ptr<st::Noted> last = std::move(t_notes.back());
        t_notes.pop_back();
      }
      break;
    case Op::DropFirst:
      if (!t_notes.empty()) {
        std::unique_ptr<st::Noted> first = std::move(t_notes.front());
        t_notes.erase(t_notes.begin());
      }
      break;
    case Op::Took:
      st::took(static_cast<usize>(op.arg));
      break;
    case Op::Count:
      say(std::format("thread {} holds {}", t_thread, t_notes.size()));
      break;
  }
}

// A kept thread of the driver: runs one op at a time, the driver waiting for each.
struct Worker {
  std::mutex mu;
  std::condition_variable cv;
  std::optional<Op> op;
  bool done = false;
  std::thread thread;
  explicit Worker(u32 id) {
    thread = std::thread([this, id] {
      t_thread = id;
      for (;;) {
        std::unique_lock lock(mu);
        cv.wait(lock, [this] { return op.has_value(); });
        act(*op);
        op.reset();
        done = true;
        cv.notify_all();
      }
    });
    thread.detach();
  }
  void run(const Op& o) {
    std::unique_lock lock(mu);
    done = false;
    op = o;
    cv.notify_all();
    cv.wait(lock, [this] { return done; });
  }
};

void on(std::vector<std::unique_ptr<Worker>>& workers, usize w, const Op& op) {
  if (w == workers.size()) {
    act(op);
  } else {
    workers[w]->run(op);
  }
}

u32 g_transient = 0;

void dump_stacks() { say("dump of every stack"); }

constexpr std::array<std::string_view, 12> kStallS{"",     "30",  " 30 ", "0 ", "soon", "-1", "+5", "18446744073709551616",
                                                   "\t7\n", "1e3", "007",  " "};

void one_case(Mix& m, std::vector<std::unique_ptr<Worker>>& workers, u64 c) {
  say(std::format("{}:", c));
  if (c == 700) st::stacks_with(&dump_stacks);
  const u32 ops = 2 + m.below(14);
  for (u32 o = 0; o < ops; ++o) {
    const usize w = m.below(5);
    const u32 k = m.below(40);
    if (k <= 11) {
      const u32 what = m.below(4) == 0 ? 1 : m.below(12);
      u64 arg = 0;
      if (m.below(2) != 0) {
        const u64 a = m.next();
        arg = a >> m.below(64);
      }
      on(workers, w, Op{Op::Note, what, arg});
    } else if (k <= 19) {
      on(workers, w, Op{Op::DropLast});
    } else if (k <= 21) {
      on(workers, w, Op{Op::DropFirst});
    } else if (k <= 25) {
      on(workers, w, Op{Op::Took, 0, m.below(2)});
    } else if (k <= 29) {
      g_clock += m.below(3000);
    } else if (k <= 31) {
      u64 at = 0;
      if (m.below(3) != 0) {
        const u64 back = m.below(200);
        at = g_clock.load() - std::min(back, g_clock.load());
      }
      st::detail::set_coarse(at);
    } else if (k <= 33 && m.below(10) == 0) {
      const u32 id = 1000 + g_transient++;
      const u32 what = m.below(12);
      const u64 arg = m.next() & 0xffff;
      const bool keep = m.below(4) != 0;
      std::thread([id, what, arg, keep] {
        t_thread = id;
        st::Noted noted = st::doing(kAll[what], arg);
        if (keep) noted.forget();
      }).join();
    } else if (k == 34 && m.below(3) == 0) {
      g_data_dir = m.below(3) == 0;
      g_open_fails = m.below(4) == 0;
      g_locks.guards_held = m.below(2) == 0;
      g_locks.journal_held = m.below(3) == 0;
      g_locks.text = std::format("spans {}", m.below(100));
      g_held.clear();
      const u32 n = m.below(3);
      for (u32 i = 0; i < n; ++i) g_held.push_back(std::format("queue {} holds {}", i, m.below(9)));
      g_submitting = std::format("submitting {}", m.below(50));
      const std::string_view why = m.below(2) == 0 ? "no frame begun for 20 s (frame 7)" : "asked";
      st::say(why);
    } else if (k == 36) {
      st::stacks(m.below(2) == 0 ? "still no frame" : "asked");
    } else if (k == 37) {
      const u32 i = m.below(static_cast<u32>(kStallS.size()));
      const bool none = m.below(5) == 0;
      const u64 n = st::parse_stall_s(none ? std::nullopt : std::optional<std::string_view>(kStallS[i]));
      say(std::format("parse {} -> {}", none ? std::string("none") : std::to_string(i), n));
    } else if (k >= 38 || k == 35 || (k >= 32 && k <= 34)) {
      on(workers, w, Op{Op::Count});
    }
  }
  say(st::detail::dump(6));
}

}  // namespace

int gpu_stall_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-stall") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1000;
  st::set_stall_calls(calls());
  std::vector<std::unique_ptr<Worker>> workers;
  for (u32 i = 0; i < 4; ++i) workers.push_back(std::make_unique<Worker>(101 + i));
  Mix m{0x4057'0602};
  for (u64 c = 0; c < n; ++c) {
    one_case(m, workers, c);
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  std::fflush(stdout);
  std::_Exit(0);
}
