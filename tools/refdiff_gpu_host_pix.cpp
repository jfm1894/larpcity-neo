// refdiff gpu-host-pix (gpu-host-17c): pix/events.rs's QueueEventStack (pix_events.cpp) and host.rs's
// queue_pix_begin_event, queue_pix_end_event and queue_pix_drop_owner (host_pix.cpp) against the Rust's lines verbatim
// on stand-in host queues (seed 0x4057_017c). Per case: in one of 30 a stack filled to about the depth cap first
// (quietly; in a quarter of those a storm of 1,030 owners past the overflow cap), then 1-40 begins, ends and owner
// drops of title queue kinds 0-3 and owners 1-5, with short, empty, NUL-holding, non-ASCII and over-long names. The
// host queues say each BeginEvent's size and the FNV-1a of its UTF-16 units, and each EndEvent; runs of one line are
// said once with their count; the touched queue's stack after each call.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_pix.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string>
#include <string_view>

#include "larp/gpu/queues.h"

using namespace larp;
namespace gp = larp::gpu;
namespace ho = larp::gpu::host;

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

std::string g_said;
bool g_quiet = false;

void say(const std::string& line) {
  if (g_quiet) return;
  g_said += line;
  g_said += '\n';
}
// What was said, runs of one line as the line and " x<count>".
std::string take_out() {
  const std::string said = std::exchange(g_said, {});
  std::string out;
  usize at = 0;
  std::string_view last;
  usize n = 0;
  auto flush = [&] {
    if (n == 0) return;
    out += last;
    if (n > 1) out += std::format(" x{}", n);
    out += '\n';
  };
  while (at < said.size()) {
    const usize end = said.find('\n', at);
    const std::string_view line(said.data() + at, end - at);
    at = end + 1;
    if (n > 0 && line == last) {
      ++n;
      continue;
    }
    flush();
    last = line;
    n = 1;
  }
  flush();
  return out;
}
u32 fnv(std::string_view bytes) {
  u32 h = 0x811c'9dc5;
  for (const char b : bytes) {
    h ^= static_cast<u8>(b);
    h *= 0x0100'0193;
  }
  return h;
}
usize id(const void* p) { return reinterpret_cast<usize>(p); }

ho::PixQueueCalls stand_calls() {
  ho::PixQueueCalls k;
  k.begin_event = [](void* queue, std::span<const char16_t> wide) {
    u32 h = 0x811c'9dc5;
    for (const char16_t u : wide) {
      for (const u8 b : {static_cast<u8>(u & 0xff), static_cast<u8>(u >> 8)}) {
        h ^= b;
        h *= 0x0100'0193;
      }
    }
    say(std::format("q{} begin 0 {} {:08x}", id(queue), wide.size() * 2, h));
  };
  k.end_event = [](void* queue) { say(std::format("q{} end", id(queue))); };
  return k;
}

constexpr std::array<std::string_view, 7> kNames{
    std::string_view("frame"),
    std::string_view(""),
    std::string_view("a\0b", 3),
    std::string_view("w\xc3\xa4rme \xf0\x9f\x98\x80"),
    std::string_view("x\xdf\xbf\xe0\xa0\x80\xef\xbf\xbf"),
    std::string_view("ab"),
    std::string_view("shadow pass"),
};
std::string name(Mix& m) {
  const u32 i = m.below(9);
  if (i < 7) return std::string(kNames[i]);
  // Long ones: past MAX_OUTPUT_CHARS, some with NULs and characters outside the BMP.
  const usize n = 1000 + usize{m.below(60)};
  std::string s;
  for (usize k = 0; k < n; ++k) {
    switch (k % 7) {
      case 0: s += "\xf0\x9f\x98\x80"; break;
      case 3: s += '\0'; break;
      default: s += 'z'; break;
    }
  }
  return s;
}
const char* outcome(gp::pix::BeginOutcome o) {
  switch (o) {
    case gp::pix::BeginOutcome::Pushed: return "Pushed";
    case gp::pix::BeginOutcome::Overflowed: return "Overflowed";
    default: return "Dropped";
  }
}
std::string say_state(ho::Host& host, u32 kind) {
  const usize q = gp::queues::for_kind(kind);
  const std::lock_guard lock(host.pix_queue_events[q]);
  const gp::pix::QueueEventStack& s = ho::queue_pix_events(q);
  std::string e;
  for (const auto& [owner, n] : s.entries()) e += std::format(" {}:{}", owner, n.size());
  std::string o;
  for (const auto& [owner, c] : s.overflow()) o += std::format(" {}:{}", owner, c);
  std::string last;
  const usize from = s.entries().size() > 4 ? s.entries().size() - 4 : 0;
  for (usize i = from; i < s.entries().size(); ++i)
    last += std::format(" {}:{}", s.entries()[i].first, s.entries()[i].second.size());
  std::string first;
  for (usize i = 0; i < s.overflow().size() && i < 4; ++i)
    first += std::format(" {}:{}", s.overflow()[i].first, s.overflow()[i].second);
  return std::format("state {} d{} [{} ] e{:08x} o{} [{} ] x{:08x}\n", q, s.entries().size(), last, fnv(e),
                     s.overflow().size(), first, fnv(o));
}

std::string one_case(Mix& m, ho::Host& host, u64 c) {
  ho::detail::reset_queue_pix_for_tests();
  std::string out = std::format("c{}:\n", c);
  if (m.below(30) == 0) {
    const u32 kind = m.below(4);
    const u32 n = 1020 + m.below(8);
    const bool storm = m.below(4) == 0;
    g_quiet = true;
    std::array<u32, 3> counts{};
    for (u32 i = 0; i < n; ++i) counts[static_cast<usize>(ho::queue_pix_begin_event(host, kind, 9, "f"))] += 1;
    if (storm)
      for (u64 owner = 100; owner < 100 + 1030; ++owner)
        counts[static_cast<usize>(ho::queue_pix_begin_event(host, kind, owner, "s"))] += 1;
    g_quiet = false;
    out += std::format("fill k{} {} storm {} -> {} {} {}\n", kind, n, storm ? 1 : 0, counts[0], counts[1], counts[2]);
  }
  const u32 ops = m.below(40) + 1;
  for (u32 i = 0; i < ops; ++i) {
    const u32 kind = m.below(4);
    const u64 owner = u64{m.below(5)} + 1;
    switch (m.below(7)) {
      case 0:
      case 1:
      case 2:
      case 3: {
        const std::string n = name(m);
        const gp::pix::BeginOutcome o = ho::queue_pix_begin_event(host, kind, owner, n);
        out += take_out();
        out += std::format("begin k{} o{} {} -> {} {}\n", kind, owner, n.size(), outcome(o),
                           gp::pix::is_tracked(o) ? 1 : 0);
        break;
      }
      case 4:
      case 5:
        ho::queue_pix_end_event(host, kind, owner);
        out += take_out();
        out += std::format("end k{} o{}\n", kind, owner);
        break;
      default:
        ho::queue_pix_drop_owner(host, kind, owner);
        out += take_out();
        out += std::format("drop k{} o{}\n", kind, owner);
        break;
    }
    out += say_state(host, kind);
  }
  return out;
}

int cases(u64 n) {
  const ho::PixQueueCalls saved = ho::pix_queue_calls();
  ho::set_pix_queue_calls(stand_calls());
  ho::Host host;
  host.queues = {reinterpret_cast<void*>(usize{2}), reinterpret_cast<void*>(usize{3})};
  Mix m{0x4057'017cull};
  std::string out;
  for (u64 c = 0; c < n; ++c) {
    out += one_case(m, host, c);
    if (out.size() > (u64{64} << 20)) {
      std::fwrite(out.data(), 1, out.size(), stdout);
      out.clear();
    }
  }
  // Not ours to let go: the stand-in objects are numbers.
  host.queues = {};
  ho::detail::reset_queue_pix_for_tests();
  ho::set_pix_queue_calls(saved);
  std::fwrite(out.data(), 1, out.size(), stdout);
  return 0;
}

}  // namespace

int gpu_host_pix_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-host-pix") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
