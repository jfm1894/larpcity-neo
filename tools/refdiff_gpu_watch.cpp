// refdiff gpu-watch <n>: watch.rs (gpu/watch.h, watch-1) against the Rust's lines (refdiff-rs src/gpu_watch.rs:
// watch.rs lines 19 to the end of `writable` verbatim).
// Both sides run the same stand-ins, each saying what it is asked and drawing its answer from the case's stream
// at the ask: GetWriteWatch " gw" (fails one in five; else up to five written kernel pages), VirtualQuery " vq"
// (fails one in twelve; else a region of 1-6 blocks starting up to two blocks back, committed, reserved or free,
// a view one in three, of five protections), VirtualProtect " vp" (fails one in seven), the handlers' registration
// " ah", finals " fw"/" fr", texevents " to", bufobj " bl", heapfeed " hl", titleviews " ab" (64 aliases one in
// ten, else up to three), " ar", " vg", on_wine " ow", LARP_GUARD_HOT " ev" (unset, 20, " 5 ", 0, x, 1e9), the
// clock " nw" (steps of 0-30 ms) and the info line " I[..]".
// A case: every state back to the start, then 4-31 calls over 40 blocks: ask_ahead / ask_once (0-6 ranges, one in
// ten 1 GiB away, one in forty of 1.1 GiB), their ends, wrote, asked, writes, views_mapped, read_only_why, opening,
// writing, our_write, the kernel's write, reads in place (at once, or waited for where no change held meets them),
// their ends, changes of mapping (where no read or change held meets them) and their ends, remapped, view_again,
// the view counters, the two handlers' bodies (when registered) with drawn exception records, and kept. The
// changes still held end last first; then the counters. Never two draws in one expression.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <optional>
#include <string>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/watch.h"

namespace {

using namespace larp;
using namespace larp::gpu::watch;

struct Mix {
  u64 s = 0;
  u64 next() {
    s += 0x9e37'79b9'7f4a'7c15ull;
    u64 z = s;
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

Mix g_mix;
std::string g_said;
u64 g_clock = 0;
bool g_handlers[2] = {false, false};

constexpr usize kBase = 0x100'0000;
constexpr u32 kNb = 40;

u32 r(u32 n) { return g_mix.below(n); }
template <class... A>
void say(std::format_string<A...> f, A&&... a) {
  g_said += std::format(f, std::forward<A>(a)...);
}

u32 get_write_watch(u32, usize base, usize size, usize* found, usize* count, u32*) {
  say(" gw{:x}.{:x}", base, size);
  if (r(5) == 0) {
    say("=f");
    return 1;
  }
  const usize room = *count;
  const usize k = std::min<usize>(r(6), room);
  const u32 pages = static_cast<u32>(size / 4096);
  std::vector<usize> at;
  for (usize i = 0; i < k; ++i) {
    const usize o = r(pages);
    at.push_back(base + o * 4096);
  }
  std::sort(at.begin(), at.end());
  for (usize i = 0; i < at.size(); ++i) found[i] = at[i];
  *count = k;
  say("={}", k);
  return 0;
}

usize virtual_query(usize at, Region* info) {
  say(" vq{:x}", at);
  if (r(12) == 0) {
    say("=0");
    return 0;
  }
  constexpr u32 kStates[3] = {kMemCommit, kMemReserve, kMemFree};
  constexpr u32 kProts[5] = {kPageReadWrite, kPageReadOnly, kPageExecuteRead, kPageExecuteReadWrite, kPageNoAccess};
  const u32 state = kStates[r(3)];
  const u32 type = r(3) == 0 ? kMemMapped : 0x20000u;
  const u32 prot = kProts[r(5)];
  const usize back = usize{r(3)} * kBlock;
  const usize base = (at & ~usize{0xfff}) >= back ? (at & ~usize{0xfff}) - back : 0;
  const usize size = (usize{r(6)} + 1) * kBlock;
  info->base = base;
  info->size = size;
  info->state = state;
  info->protect = prot;
  info->type = type;
  return 48;
}

bool virtual_protect(usize at, usize size, u32 prot, u32* old) {
  say(" vp{:x}.{:x}.{:x}", at, size, prot);
  if (r(7) == 0) {
    say("=f");
    return false;
  }
  *old = kPageReadWrite;
  return true;
}

void add_handler(u32 which) {
  say(" ah{}", which);
  g_handlers[which] = true;
}

std::vector<usize> aliases_of_block(usize at) {
  say(" ab{:x}", at);
  const u32 x = r(10);
  std::vector<usize> v;
  if (x == 0) {
    for (usize i = 0; i < 64; ++i) v.push_back(kBase + (i % kNb) * kBlock);
    return v;
  }
  if (x <= 3) {
    for (u32 i = 0; i < x; ++i) {
      const usize b = r(kNb);
      v.push_back(kBase + b * kBlock);
    }
  }
  return v;
}

void aliases_of_range(usize at, usize len, usize fewer, void (*f)(void*, usize), void* ctx) {
  say(" ar{:x}.{:x}.{}", at, len, fewer);
  const u32 k = r(4);
  for (u32 i = 0; i < k; ++i) {
    const usize b = r(kNb);
    const usize o = r(16);
    f(ctx, kBase + b * kBlock + o * 4096);
  }
}

WatchCalls stand_ins() {
  WatchCalls c;
  c.get_write_watch = get_write_watch;
  c.virtual_query = virtual_query;
  c.virtual_protect = virtual_protect;
  c.add_handler = add_handler;
  c.finals_written = [](usize at, usize len, bool back) { say(" fw{:x}.{:x}.{}", at, len, back ? 1 : 0); };
  c.finals_remapped = [](usize at, usize len) { say(" fr{:x}.{:x}", at, len); };
  c.texevents_ours = [](usize at, usize len) { say(" to{:x}.{:x}", at, len); };
  c.bufobj_layer_writes = [](usize at, usize len) { say(" bl{:x}.{:x}", at, len); };
  c.heapfeed_layer_wrote = [](usize at, usize len) { say(" hl{:x}.{:x}", at, len); };
  c.aliases_of_block = aliases_of_block;
  c.aliases_of_range = aliases_of_range;
  c.views_gone = [](usize at, usize len) { say(" vg{:x}.{:x}", at, len); };
  c.on_wine = [] {
    say(" ow");
    return r(2) == 0;
  };
  c.env_guard_hot = []() -> std::optional<std::string> {
    say(" ev");
    switch (r(6)) {
      case 0: return std::nullopt;
      case 1: return "20";
      case 2: return " 5 ";
      case 3: return "0";
      case 4: return "x";
      default: return "1e9";
    }
  };
  c.now_ns = [] {
    say(" nw");
    const u64 step = u64{r(16)} * 2'000'000;
    g_clock += step;
    return g_clock;
  };
  c.info = [](const std::string& line) { say(" I[{}]", line); };
  return c;
}

usize addr() {
  const usize p = r(kNb * 16);
  usize a = kBase + p * 4096;
  if (r(4) == 0) {
    const usize o = r(4096);
    a += o;
  }
  return a;
}

usize len() {
  switch (r(5)) {
    case 0: return r(4096);
    case 1: return usize{r(16)} * 4096;
    case 2: {
      const usize b = r(4);
      const usize o = r(static_cast<u32>(kBlock));
      return b * kBlock + o;
    }
    case 3: return usize{r(kNb / 2)} * kBlock;
    default: return r(3);
  }
}

std::vector<Run> ranges(bool pairs) {
  const u32 k = r(7);
  std::vector<Run> v;
  for (u32 i = 0; i < k; ++i) {
    usize s = addr();
    if (r(10) == 0) s += 0x4000'0000;
    usize n = len();
    if (r(40) == 0) n = 0x4800'0000;
    v.push_back(pairs ? Run{s, n} : Run{s, s + n});
  }
  for (const auto& [a, b] : v) say("{:x}.{:x},", a, b);
  return v;
}

void say_written(const std::optional<Written>& w) {
  if (!w) {
    say(" =-");
    return;
  }
  say(" ={}:", w->first);
  for (const auto& [p, a] : w->second) say("{:x}.{},", p, a);
}

void handler(usize which) {
  const u32 code = r(8) == 0 ? 0x8000'0001u : kAccessViolation;
  const u32 n = r(8) == 0 ? 1 : 2;
  usize what = 1;
  switch (r(4)) {
    case 0: what = 0; break;
    case 1: what = 8; break;
    default: what = 1;
  }
  const usize at = addr();
  say("{:x}.{}.{}.{:x}", code, n, what, at);
  if (!g_handlers[which]) {
    say(" =none");
    return;
  }
  const i32 rv = which == 0 ? on_write(code, n, what, at) : on_gap(code, n, what, at);
  say(" ={}", rv);
}

usize sat(usize a, usize b) { return b > ~usize{0} - a ? ~usize{0} : a + b; }

struct Held {
  usize at;
  usize len;
  u64 id;
};

bool meets(const std::vector<Held>& list, usize at, usize end) {
  for (const auto& h : list) {
    if (h.at < end && at < sat(h.at, h.len)) return true;
  }
  return false;
}

void one_case() {
  detail::reset_for_tests();
  g_clock = 1'000'000'000;
  g_handlers[0] = g_handlers[1] = false;
  std::vector<Held> reads;
  std::vector<Held> changes;
  const u32 ops = 4 + r(28);
  for (u32 op = 0; op < ops; ++op) {
    switch (r(26)) {
      case 0: {
        say(" |A");
        const auto v = ranges(false);
        ask_ahead(v);
        break;
      }
      case 1: say(" |a"); ask_ahead_done(); break;
      case 2: {
        say(" |O");
        const auto v = ranges(false);
        ask_once(v);
        break;
      }
      case 3: say(" |o"); ask_once_end(); break;
      case 4: {
        const usize a = addr();
        const usize n = len();
        say(" |w{:x}.{:x}", a, n);
        wrote(a, n);
        break;
      }
      case 5: {
        const usize a = addr();
        const usize n = len();
        say(" |k{:x}.{:x}", a, n);
        say_written(asked(a, a + n));
        break;
      }
      case 6:
      case 7:
      case 8: {
        const usize a = addr();
        const usize n = len();
        say(" |W{:x}.{:x}", a, n);
        say_written(writes(a, a + n));
        break;
      }
      case 9: {
        const usize a = addr();
        const usize n = len();
        say(" |v{:x}.{:x}", a, n);
        views_mapped(a, n);
        break;
      }
      case 10: {
        const usize a = addr();
        const usize n = len();
        say(" |y{:x}.{:x}", a, n);
        const u8 why = read_only_why(a, n);
        say(" ={}", why);
        break;
      }
      case 11: {
        say(" |p");
        const auto v = ranges(true);
        opening(v);
        break;
      }
      case 12: {
        const usize a = addr();
        const usize n = len();
        say(" |g{:x}.{:x}", a, n);
        writing(a, n);
        say(" mid");
        written(a, n);
        break;
      }
      case 13: {
        const usize a = addr();
        const usize n = len();
        say(" |u{:x}.{:x}", a, n);
        u32 v = 0;
        our_write(a, n, [&] {
          say(" body");
          v = 7;
        });
        say(" ={}", v);
        break;
      }
      case 14: {
        const usize a = addr();
        const usize n = len();
        say(" |K{:x}.{:x}", a, n);
        kernel_write_begins(a, n);
        kernel_wrote(a, n);
        break;
      }
      case 15: {
        const usize a = addr();
        const usize n = len();
        say(" |r{:x}.{:x}", a, n);
        if (const auto id = title_memory_reading_now(a, n)) {
          say(" =y");
          reads.push_back({a, n, *id});
        } else {
          say(" =n");
        }
        break;
      }
      case 16: {
        const usize a = addr();
        const usize n = len();
        say(" |R{:x}.{:x}", a, n);
        if (meets(changes, a, sat(a, n))) {
          say(" =skip");
        } else {
          const u64 id = title_memory_reading(a, n);
          reads.push_back({a, n, id});
        }
        break;
      }
      case 17: {
        say(" |d");
        if (!reads.empty()) {
          const usize i = r(static_cast<u32>(reads.size()));
          const Held h = reads[i];
          reads.erase(reads.begin() + static_cast<std::ptrdiff_t>(i));
          say("{:x}.{:x}", h.at, h.len);
          title_memory_read_done(h.id);
        }
        break;
      }
      case 18: {
        const usize a = addr();
        const usize n = len();
        say(" |M{:x}.{:x}", a, n);
        const usize e = sat(a, n);
        if (meets(reads, a, e) || meets(changes, a, e)) {
          say(" =skip");
        } else {
          const u64 id = title_memory_remapping(a, n);
          changes.push_back({a, n, id});
        }
        break;
      }
      case 19: {
        say(" |m");
        if (!changes.empty()) {
          const usize i = r(static_cast<u32>(changes.size()));
          const Held h = changes[i];
          changes.erase(changes.begin() + static_cast<std::ptrdiff_t>(i));
          say("{:x}.{:x}", h.at, h.len);
          title_memory_remapping_done(h.id);
        }
        break;
      }
      case 20: {
        const usize a = addr();
        const usize n = len();
        say(" |x{:x}.{:x}", a, n);
        title_memory_remapped(a, n);
        break;
      }
      case 21: {
        const usize a = addr();
        const usize n = len();
        say(" |X{:x}.{:x}", a, n);
        title_memory_view_again(a, n);
        break;
      }
      case 22: {
        const u32 k = r(4);
        const usize n = r(100);
        const usize alive = r(1000);
        say(" |c{}.{}.{}", k, n, alive);
        constexpr ViewShort kWhy[4] = {ViewShort::Section, ViewShort::Place, ViewShort::Placeholders, ViewShort::Joined};
        title_memory_view_short(kWhy[k], n);
        title_memory_view_call(k % 2 == 0, n, alive);
        title_memory_view_cut(alive);
        break;
      }
      case 23: say(" |F"); handler(0); break;
      case 24: say(" |G"); handler(1); break;
      default: say(" |e{}", kept() ? 1 : 0);
    }
  }
  for (const auto& h : reads) title_memory_read_done(h.id);
  while (!changes.empty()) {
    const u64 id = changes.back().id;
    changes.pop_back();
    title_memory_remapping_done(id);
  }
  const auto c = [](const std::atomic<u64>* a, usize n) {
    std::string t;
    for (usize i = 0; i < n; ++i) t += std::format("{}{}", i == 0 ? "" : ".", a[i].load());
    return t;
  };
  say(" #{} {} {} {} {}", c(g_aliases, 3), c(g_remaps, 3), c(g_view_calls, 12), g_views_alive.load(), kept() ? 1 : 0);
}

}  // namespace

int gpu_watch_run(int argc, char** argv) {
  if (argc < 3 || std::string(argv[1]) != "gpu-watch") return -1;
  const u64 n = std::strtoull(argv[2], nullptr, 10);
  const WatchCalls before = watch_calls();
  set_watch_calls(stand_ins());
  g_mix.s = 0x5a7c'1e33;
  for (u64 k = 0; k < n; ++k) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(k), g_said.c_str());
  }
  detail::reset_for_tests();
  set_watch_calls(before);
  return 0;
}
