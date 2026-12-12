// refdiff gpu-wcdemand: the C++ wcdemand (gpu-host-g5) against wcdemand.rs over stand-in calls that say what is
// asked of them (commits that fail by a mask per case, the clock in steps of 1,000 ns), the same driver as the
// Rust's (seed 0x4057_0605): sessions of 10 cases, arm/on_demand/reserved/allocated/freeing/figures and accesses
// given to the handler; the live allocations and counts after each case.
#include <cstdio>
#include <cstdlib>
#include <format>
#include <string>
#include <string_view>

#include "larp/gpu/wcdemand.h"

using namespace larp;
namespace wc = larp::gpu::wcdemand;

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

std::string g_out;
void say(const std::string& s) {
  g_out += "  ";
  g_out += s;
  g_out += '\n';
}

u64 g_clock = 0;
u64 g_presented = 0;
u64 g_commit_fail = 0;
u32 g_commit_n = 0;
bool g_handler = false;

constexpr uptr kAlloc = 0x5000;

wc::WcCalls calls() {
  wc::WcCalls c;
  c.commit = [](uptr at, usize len, u32 protect) {
    const u32 k = g_commit_n++;
    const bool fail = (g_commit_fail >> (k & 63) & 1) != 0;
    say(std::format("commit {:x}+{:x} 1000 {:x}{}", at, len, protect, fail ? " fails" : ""));
    return !fail;
  };
  c.decommit = [](uptr at, usize len) { say(std::format("decommit {:x}+{:x} 4000", at, len)); };
  c.now_ns = [] {
    const u64 t = g_clock;
    g_clock += 1000;
    return t;
  };
  c.presented = [] { return g_presented; };
  c.is_wc_heap = [](u32 kind, u64 flags, u32 protect) { return kind == 2 && flags == 0x20 && protect == 0x404; };
  c.add_handler = [] {
    say("handler 1");
    g_handler = true;
  };
  c.last_error = []() -> std::string { return "os error 1455"; };
  c.say = [](wc::Level level, const std::string& text) { say((level == wc::Level::Error ? "E " : "W ") + text); };
  return c;
}

uptr pick_at(Mix& m, uptr base, usize len) {
  switch (m.below(10)) {
    case 0:
      return 0;
    case 1:
      return base - 0x1000 + m.below(0x1000);
    case 2:
      return base + len + m.below(0x3000);
    case 3:
    case 4: {
      const usize n = wc::detail::live_count();
      if (n == 0) return base + 16 * static_cast<uptr>(m.below(0x1000));
      const u32 i = m.below(static_cast<u32>(n));
      return wc::detail::live_at(i);
    }
    default:
      return base + 16 * static_cast<uptr>(m.below(0x1000));
  }
}

void one_case(Mix& m, u64 c) {
  if (c % 10 == 0) {
    say("session");
    wc::detail::reset();
    if (m.below(6) != 0) wc::arm(m.below(8) == 0 ? 0 : kAlloc);
  }
  g_commit_n = 0;
  if (m.below(10) == 0) {
    const u64 a = m.next();
    g_commit_fail = a & m.next();
  } else {
    g_commit_fail = 0;
  }
  say(std::format("{}:", c));
  const uptr base = 0x4'0000'0000;
  const usize len = 0x100'0000;
  const u32 ops = 3 + m.below(20);
  for (u32 o = 0; o < ops; ++o) {
    const u32 op = m.below(20);
    if (op == 0) {
      const u32 kind = 1 + m.below(2);
      const u64 flags = m.below(2) == 0 ? 0x20 : 0x40;
      const u32 protect = m.below(3) == 0 ? 0x4 : 0x404;
      const bool r = wc::on_demand(kind, flags, protect);
      say(std::format("on_demand {} {:x} {:x} -> {}", kind, flags, protect, r ? 1 : 0));
    } else if (op == 1) {
      if (wc::detail::base() == 0 && m.below(2) == 0) {
        const u32 protect = 0x404 + m.below(2);
        say(std::format("reserved {:x}+{:x} {:x}", base, len, protect));
        wc::reserved(base, len, protect);
      }
    } else if (op <= 9) {
      const uptr alloc = m.below(10) == 0 ? 0x6000 : kAlloc;
      const uptr at = pick_at(m, base, len);
      usize n = 0;
      switch (m.below(4)) {
        case 0: n = 0; break;
        case 1: n = m.below(64); break;
        case 2: n = m.below(0x2000); break;
        default: n = m.below(0x8000); break;
      }
      say(std::format("allocated {:x} {:x} {:x}", alloc, at, n));
      wc::allocated(alloc, at, n);
    } else if (op <= 15) {
      const uptr alloc = m.below(10) == 0 ? 0x6000 : kAlloc;
      const uptr at = pick_at(m, base, len);
      say(std::format("freeing {:x} {:x}", alloc, at));
      wc::freeing(alloc, at);
    } else if (op == 16) {
      g_presented += m.below(4);
      const std::optional<wc::Figures> f = wc::figures();
      if (!f) {
        say("figures none");
      } else {
        say(std::format("figures {} {} {} {} {:.6f} {:.6f} {:.6f} {:.6f}", f->counts[0], f->counts[1], f->counts[2],
                        f->counts[3], f->a_frame[0], f->a_frame[1], f->a_frame[2], f->a_frame[3]));
      }
    } else {
      const i32 code = m.below(8) == 0 ? static_cast<i32>(0xC000'001Du) : static_cast<i32>(0xC000'0005u);
      const u32 params = m.below(10) == 0 ? 1 : 2;
      constexpr usize kWhat[3] = {0, 1, 8};
      const usize what = kWhat[m.below(3)];
      const uptr at = pick_at(m, base, len);
      const uptr address = 0x1'4000'0000 + static_cast<uptr>(m.below(0x10000));
      say(std::format("access {:x} {} {} {:x}", static_cast<u32>(code), params, what, at));
      if (!g_handler) {
        say("no handler");
      } else {
        say(std::format("-> {}", wc::outside_access(code, params, what, at, address) ? -1 : 0));
      }
    }
  }
  say(wc::detail::dump());
}

}  // namespace

int gpu_wcdemand_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-wcdemand") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1000;
  const wc::WcCalls saved = wc::wc_calls();
  wc::set_wc_calls(calls());
  Mix m{0x4057'0605};
  for (u64 c = 0; c < n; ++c) {
    one_case(m, c);
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  wc::detail::reset();
  wc::set_wc_calls(saved);
  return 0;
}
