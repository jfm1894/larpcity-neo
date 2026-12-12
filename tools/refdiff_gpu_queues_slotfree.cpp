// `refdiff gpu-queues-slotfree <n>` (the Rust side: rd/mk.py's, queues.rs 69-456 and slotfree.rs 57-365 verbatim on
// stand-ins, with the same driver): queues.rs's LARP_ONE_QUEUE parse, for_kind, other and name, and slotfree.rs's
// queue of freed view slots. Per case a flag string (Unicode white space round it or not), a queue kind and a queue;
// then 1-24 calls: the detour placed (with a push or 0), a slot freed (records in the driver's memory, cleared through
// their address), a send. In three cases of 30,000 65,600 slots are freed with no push placed, then sent: past the
// limit. The stand-ins say every ask (frames up 0-2 per ask, submissions started up 0-3, finished 0-4 behind) and the
// push says the slot; at the end the counts, the queue and a hash of the records. Never two draws in one expression.
#include "larp/gpu/queues.h"
#include "larp/gpu/slotfree.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

using namespace larp;

namespace {

namespace qs = larp::gpu::queues;
namespace sf = larp::gpu::slotfree;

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

Mix g_mix{0};
std::string g_out;
u64 g_base = 0;
u64 g_frame = 0;
u64 g_started = 0;

u32 r(u32 n) { return g_mix.below(n); }
void said(const std::string& s) { g_out += s; }
u64 off(u64 slot) { return slot - g_base; }

u64 current() {
  const u64 up = r(3);
  g_frame += up;
  said(std::format(" f{}", g_frame));
  return g_frame;
}
u64 started() {
  const u64 up = r(4);
  g_started += up;
  said(std::format(" s{}", g_started));
  return g_started;
}
u64 finished() {
  const u64 back = r(5);
  const u64 v = g_started > back ? g_started - back : 0;
  said(std::format(" d{}", v));
  return v;
}
void clear_record(u64 slot) {
  said(std::format(" w{}", off(slot)));
  const u32 zero = 0;
  std::memcpy(reinterpret_cast<void*>(static_cast<uptr>(slot)), &zero, sizeof zero);
  said(" /w");
}
void slot_returning(u64 slot) { said(std::format(" tr{}", off(slot))); }
void view_slot_returning(u64 slot) { said(std::format(" vr{}", off(slot))); }
void warn(std::string_view text) { said(std::format(" warn<{}>", text)); }
u64 push(u64 slot) {
  said(std::format(" p{}", off(slot)));
  return 0;
}

// The flag strings of the Rust driver (UTF-8).
const std::array<std::optional<std::string_view>, 16> kFlags = {
    std::nullopt,
    "1",
    " 1",
    "1 ",
    "\t1\r\n",
    "\xE3\x80\x80" "1\xE2\x80\xA9",
    "\xC2\x85" "1\xC2\xA0",
    "\xE2\x80\x8B" "1",
    "0",
    "11",
    "",
    " ",
    "1\xEF\xBB\xBF",
    "\xE1\x9A\x80" "1\xE2\x81\x9F",
    "\xE2\x80\x80\xE2\x80\x8A" "1\xE2\x80\xAF\xE2\x80\xA8",
    "x1",
};

constexpr usize kWords = usize{1} << 13;

}  // namespace

int gpu_queues_slotfree_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-queues-slotfree") return -1;
  const u32 n = argc > 2 ? static_cast<u32>(std::strtoul(argv[2], nullptr, 10)) : 30000;
  sf::SlotfreeCalls c;
  c.clear_record = clear_record;
  c.frame_current = current;
  c.host_started = started;
  c.host_finished = finished;
  c.texevents_slot_returning = slot_returning;
  c.view_slot_returning = view_slot_returning;
  c.warn = warn;
  sf::set_slotfree_calls(c);
  std::vector<u32> mem(kWords);
  for (usize i = 0; i < kWords; ++i) mem[i] = static_cast<u32>(i) * 0x9e37'79b9u | 1;
  g_base = reinterpret_cast<uptr>(mem.data());
  const usize push_at = reinterpret_cast<usize>(&push);
  for (u32 kase = 0; kase < n; ++kase) {
    g_mix = Mix{0x5107'f2eeull ^ (u64{kase} << 20)};
    said(std::format("c{}:", kase));
    const usize pick = r(static_cast<u32>(kFlags.size()));
    const u32 kind = r(4);
    const usize q = r(2);
    said(std::format(" q{}.{}.{}.{}", qs::parse_one_queue(kFlags[pick]) ? 1 : 0, qs::for_kind(kind), qs::other(q),
                     qs::name(q)));
    const bool flood = kase % 10'000 == 7'000;
    u32 ops = 65'600;
    if (!flood) ops = 1 + r(24);
    if (flood) {
      said(" P0");
      sf::placed(0);
    }
    for (u32 k = 0; k < ops; ++k) {
      u32 op = 1;
      if (!flood) op = r(8);
      if (op == 0) {
        const bool on = r(4) != 0;
        said(std::format(" P{}", on ? 1 : 0));
        sf::placed(on ? push_at : 0);
      } else if (op <= 4) {
        const u64 at = 2 * u64{r(8'000)};
        said(std::format(" D{}", at));
        sf::defer(g_base + at);
      } else {
        said(" S");
        sf::send();
      }
    }
    if (flood) {
      said(" P1 S");
      sf::placed(push_at);
      sf::send();
    }
    const sf::detail::State s = sf::detail::state();
    said(std::format(" | {} {} {} {} {} {} m{} es{} n{} st{} hw{} x{}", s.frame[0], s.frame[1], s.frame[2], s.frame[3],
                     s.frame[4], s.frame[5], s.most, s.early_said, s.waiting, s.stamped, s.has_waiting ? 1 : 0,
                     s.stamps));
    u64 h = 0xcbf2'9ce4'8422'2325ull;
    for (const u32 w : mem)
      for (int b = 0; b < 4; ++b) h = (h ^ ((w >> (8 * b)) & 0xFF)) * 0x100'0000'01b3ull;
    std::fputs(std::format("{} h{:016x}\n", g_out, h).c_str(), stdout);
    g_out.clear();
  }
  return 0;
}
