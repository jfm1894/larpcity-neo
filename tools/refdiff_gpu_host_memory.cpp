// `refdiff gpu-host-memory <n>` (the Rust side: host.rs 13840-13996, 14092-14168, 14197-14256 verbatim, with the same
// driver on the same stand-ins): host_memory.cpp's copy_mapped (title memory to a host copy, and into title memory),
// read_into, read_title, write_mapped, wait_card and for_pieces. Title memory and the host copies are two blocks
// VirtualAlloc'd at fixed addresses, so that every address said and every 64 KiB / 4 KiB cut is the same on both
// sides; the kernel's read and write and VirtualQuery are simulated over a table of page states per case (0
// read-write, 1 read-only, 2 no access, 3 guard, 4 reserved; every k-th VirtualQuery fails, the one after it is
// stale). The stand-ins say each call. Never two draws of the Mix in one expression.
#include "larp/gpu/host_memory.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace larp;

namespace {

namespace ho = larp::gpu::host;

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

constexpr usize TITLE = 0x0000'0234'0000'0000ull;
constexpr usize HOSTC = 0x0000'0234'1000'0000ull;
constexpr usize SPAN = usize{512} << 10;
constexpr usize PAGES = SPAN >> 12;

struct Case {
  std::vector<u8> pages;
  std::pair<usize, usize> pieces{0, 0};
  std::pair<usize, usize> taken{0, 0};
  u32 safe = 0;
  u32 query_every = 0;
  bool wine = false;
};
Case g_case;
std::array<u32, 2> g_asks{};
std::string g_log;
void say(std::string_view text) {
  g_log += text;
  g_log += '\n';
}

u8 page_state(usize at) {
  if (at >= TITLE && at < TITLE + SPAN) return g_case.pages[(at - TITLE) >> 12];
  if (at >= HOSTC && at < HOSTC + SPAN) return 0;
  return 2;
}
bool readable(usize at) { return page_state(at) <= 1; }
bool writable(usize at) { return page_state(at) == 0; }
usize kernel_copy(usize src, usize dst, usize len) {
  usize done = 0;
  while (done < len) {
    const usize s = src + done;
    const usize d = dst + done;
    const usize n = std::min({len - done, 4096 - (s & 4095), 4096 - (d & 4095)});
    if (!readable(s) || !writable(d)) break;
    std::memmove(reinterpret_cast<void*>(d), reinterpret_cast<const void*>(s), n);
    done += n;
  }
  return done;
}
bool overlaps(u64 at, u64 len, std::pair<usize, usize> r) {
  return r.first < r.second && at < r.second && at + len > r.first;
}
usize addr(const void* p) { return reinterpret_cast<usize>(p); }

// ---- the stand-ins ----
bool s_read_process(const u8* src, u8* dst, usize len) {
  const usize n = kernel_copy(addr(src), addr(dst), len);
  const bool ok = n == len;
  say(std::format("rpm {:#x} {:#x} {:#x} -> {} {:#x}", addr(src), addr(dst), len, ok, n));
  return ok;
}
i32 s_write_virtual(u8* at, const u8* from, usize size) {
  const usize n = kernel_copy(addr(from), addr(at), size);
  const u32 status = n == size ? 0u : n > 0 ? 0x8000'000Du : 0xC000'0005u;
  say(std::format("ntwrite {:#x} {:#x} {:#x} -> {:#x} {:#x}", addr(at), addr(from), size, status, n));
  return static_cast<i32>(status);
}
bool s_query(const u8* p, ho::MemoryInfo* out) {
  const usize at = addr(p);
  const u32 n = ++g_asks[0];
  const u32 every = g_case.query_every;
  if (every != 0 && n % every == 0) {
    say(std::format("vq {:#x} -> failed", at));
    *out = ho::MemoryInfo{};
    return false;
  }
  const bool stale = every != 0 && n % every == 1;
  const bool title = at >= TITLE && at < TITLE + SPAN;
  const usize block = title ? TITLE : HOSTC;
  const auto state_of = [&](usize q) -> u8 { return title ? g_case.pages[q] : u8{0}; };
  const usize p0 = (at - block) >> 12;
  usize q = p0;
  while (q < PAGES && (stale || state_of(q) == state_of(p0))) ++q;
  const u8 s = state_of(p0);
  const u32 state = s == 4 ? 0x2000u : 0x1000u;
  constexpr std::array<u32, 5> kProtect = {4, 2, 1, 0x104, 0};
  const u32 protect = kProtect[s];
  const usize base = block + (p0 << 12);
  const usize region = (q - p0) << 12;
  out->base = base;
  out->region = region;
  out->state = state;
  out->protect = protect;
  say(std::format("vq {:#x} -> {:#x} {:#x} {:#x} {:#x}", at, base, region, state, protect));
  return true;
}
u32 s_wait(void* event, u32 ms) {
  say(std::format("wait {:#x} {:#x}", addr(event), ms));
  return 0;
}
bool s_on_wine() {
  say(std::format("on_wine {}", g_case.wine));
  return g_case.wine;
}
bool s_pieces_holds(u64 at, u64 len) {
  const bool h = overlaps(at, len, g_case.pieces);
  say(std::format("pieces holds {:#x}+{:#x} {}", at, len, h));
  return h;
}
void s_pieces_refused(u64 at, u64 len) { say(std::format("pieces refused 2 {:#x}+{:#x}", at, len)); }
bool s_touches_taken(usize at, usize len) {
  const bool t = overlaps(at, len, g_case.taken);
  say(std::format("touches_taken {:#x}+{:#x} {}", at, len, t));
  return t;
}
void s_stale_read(usize at, usize len, const std::source_location&) {
  say(std::format("stale_read {:#x}+{:#x}", at, len));
}
void s_layer_writes(usize at, usize len) { say(std::format("layer_writes {:#x}+{:#x}", at, len)); }
void s_writing(usize at, usize len) { say(std::format("writing {:#x}+{:#x}", at, len)); }
void s_written(usize at, usize len) { say(std::format("written {:#x}+{:#x}", at, len)); }
bool s_committed(const u8* at, usize len) {
  bool c = true;
  usize p = addr(at) & ~usize{4095};
  while (len != 0 && p < addr(at) + len) {
    if (page_state(p) == 4) c = false;
    p += 4096;
  }
  say(std::format("committed {:#x}+{:#x} {}", addr(at), len, c));
  return c;
}
bool s_safecopy_read(const u8* src, u8* dst, usize len) {
  const u32 mode = g_case.safe;
  const u32 n = ++g_asks[1];
  const bool tries = mode == 1 || (mode == 2 && n % 2 == 0);
  bool ok = false;
  if (tries) {
    ok = true;
    usize p = 0;
    while (p < len) {
      const usize s = addr(src) + p;
      const usize d = addr(dst) + p;
      if (!readable(s) || !writable(d)) ok = false;
      p += std::min(4096 - (s & 4095), 4096 - (d & 4095));
    }
    if (ok) std::memmove(dst, src, len);
  }
  say(std::format("safecopy {:#x} {:#x} {:#x} {}", addr(src), addr(dst), len, ok));
  return ok;
}
void s_not_in_place(usize why, usize len) { say(std::format("not_in_place {} {:#x}", why, len)); }
void s_step_read(u8 how) { say(std::format("step_read {}", static_cast<unsigned>(how))); }
void s_stall_doing(u32 what, u64 arg) { say(std::format("stall doing {} {}", what, arg)); }
void s_stall_done() { say("stall done"); }
void s_race(usize kind, const std::string& what) { say(std::format("race {} {}", kind, what)); }

void install() {
  ho::MemoryCalls c;
  c.read_process = s_read_process;
  c.write_virtual = s_write_virtual;
  c.query = s_query;
  c.wait = s_wait;
  c.on_wine = s_on_wine;
  c.touches_taken = s_touches_taken;
  c.stale_read = s_stale_read;
  c.layer_writes = s_layer_writes;
  c.race = s_race;
  c.pieces_holds = s_pieces_holds;
  c.pieces_refused_title_copy = s_pieces_refused;
  c.watch_writing = s_writing;
  c.watch_written = s_written;
  c.texture_committed = s_committed;
  c.safecopy_read = s_safecopy_read;
  c.safecopy_not_in_place = s_not_in_place;
  c.safecopy_step_read = s_step_read;
  c.stall_doing = s_stall_doing;
  c.stall_done = s_stall_done;
  ho::set_memory_calls(c);
}

bool blocks() {
  for (const usize b : {TITLE, HOSTC}) {
    void* p = VirtualAlloc(reinterpret_cast<void*>(b), SPAN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (addr(p) != b) {
      std::fprintf(stderr, "VirtualAlloc at %#llx failed\n", static_cast<unsigned long long>(b));
      return false;
    }
  }
  return true;
}

// ---- the driver (seed 0x4057_3e30), as the Rust's ----
constexpr std::array<const char*, 4> WHATS = {"the relay", "a mip level read back", "the relay's fetch",
                                              "a submission waited for at once"};
void fill(Mix& m) {
  const u64 seed = m.next();
  const std::array<std::pair<usize, u64>, 2> both = {
      std::pair{TITLE, seed}, std::pair{HOSTC, std::rotl(seed, 17) ^ 0x5555'5555'5555'5555ull}};
  for (const auto& [b, s] : both) {
    for (usize i = 0; i < SPAN / 8; ++i) {
      const u64 w = s ^ (static_cast<u64>(i) * 0x9E37'79B9'7F4A'7C15ull);
      std::memcpy(reinterpret_cast<void*>(b + i * 8), &w, 8);
    }
  }
}
void fnv(u64& h, const u8* bytes, usize n) {
  for (usize i = 0; i < n; ++i) {
    h ^= bytes[i];
    h *= 0x100'0000'01b3ull;
  }
}
u64 hash(usize at, usize len) {
  const usize block = at >= HOSTC ? HOSTC : TITLE;
  const usize lo = std::max(at >= 64 ? at - 64 : 0, block);
  const usize hi = std::min(at + len + 64, block + SPAN);
  u64 h = 0xcbf2'9ce4'8422'2325ull;
  fnv(h, reinterpret_cast<const u8*>(lo), hi - lo);
  return h;
}
usize length(Mix& m) {
  switch (m.below(6)) {
    case 0: return 0;
    case 1: return 1 + m.below(4096);
    case 2: return 1 + m.below(65536);
    case 3: return 65536;
    case 4: return 65536 + m.below(196'609);
    default: {
      const usize k = 1 + m.below(64);
      return k << 12;
    }
  }
}
usize offset(Mix& m, usize most) {
  switch (m.below(3)) {
    case 0: {
      const usize v = m.below(static_cast<u32>(most >> 12) + 1);
      return v << 12;
    }
    case 1: {
      const usize v = m.below(static_cast<u32>(most >> 16) + 1);
      return v << 16;
    }
    default: return m.below(static_cast<u32>(most) + 1);
  }
}
u8* at_of(usize a) { return reinterpret_cast<u8*>(a); }

void op(Mix& m) {
  switch (m.below(7)) {
    case 0: {
      const usize len = length(m);
      const usize s = offset(m, SPAN - len);
      const usize d = offset(m, SPAN - len);
      const usize src = TITLE + s, dst = HOSTC + d;
      say(std::format("copy_mapped {:#x} {:#x} {:#x} false", dst, src, len));
      ho::copy_mapped(at_of(dst), at_of(src), len, false);
      say(std::format("hash {:016x}", hash(dst, len)));
      break;
    }
    case 1: {
      const usize half = SPAN / 2;
      const usize len = std::min(length(m), half);
      const usize order = m.below(2);
      const bool from_host = m.below(3) == 0;
      const usize s = offset(m, half - len);
      const usize d = offset(m, half - len);
      const usize src = from_host ? HOSTC + s : TITLE + order * half + s;
      const usize dst = TITLE + (1 - order) * half + d;
      say(std::format("copy_mapped {:#x} {:#x} {:#x} true", dst, src, len));
      ho::copy_mapped(at_of(dst), at_of(src), len, true);
      say(std::format("hash {:016x}", hash(dst, len)));
      break;
    }
    case 2:
    case 3: {
      const bool title = m.below(2) == 0;
      const usize len = length(m);
      const usize s = offset(m, SPAN - len);
      const usize d = offset(m, SPAN - len);
      const usize src = TITLE + s, dst = HOSTC + d;
      const std::span<u8> into(at_of(dst), len);
      bool ok;
      if (title) {
        say(std::format("read_title {:#x} {:#x} {:#x}", src, dst, len));
        ok = ho::read_title(at_of(src), into);
      } else {
        say(std::format("read_into {:#x} {:#x} {:#x}", src, dst, len));
        ok = ho::read_into(at_of(src), into);
      }
      say(std::format("-> {} hash {:016x}", ok, hash(dst, len)));
      break;
    }
    case 4: {
      const usize len = length(m);
      const usize s = offset(m, SPAN - len);
      const usize d = offset(m, SPAN - len);
      const usize src = HOSTC + s, dst = TITLE + d;
      say(std::format("write_mapped {:#x} {:#x} {:#x}", dst, src, len));
      ho::write_mapped(at_of(dst), at_of(src), len);
      say(std::format("hash {:016x}", hash(dst, len)));
      break;
    }
    case 5: {
      const usize event = m.next();
      const char* what = WHATS[m.below(4)];
      say(std::format("wait_card {:#x}", event));
      ho::wait_card(reinterpret_cast<void*>(event), what);
      break;
    }
    default: {
      const usize start = m.next() >> 2;
      const usize len = m.below(1u << 20);
      const usize step = 1024 + m.below(1u << 17);
      u64 count = 0;
      u64 h = 0xcbf2'9ce4'8422'2325ull;
      ho::for_pieces(start, len, step, [&](usize at, usize n) {
        ++count;
        const u64 a = at, b = n;
        fnv(h, reinterpret_cast<const u8*>(&a), 8);
        fnv(h, reinterpret_cast<const u8*>(&b), 8);
      });
      say(std::format("for_pieces {:#x} {:#x} {:#x} -> {} {:016x}", start, len, step, count, h));
      break;
    }
  }
}

std::pair<usize, usize> range(Mix& m, u32 one_in) {
  if (m.below(one_in) != 0) return {0, 0};
  const usize a = m.below(static_cast<u32>(PAGES));
  const usize l = 1 + m.below(16);
  return {TITLE + (a << 12), TITLE + ((a + l) << 12)};
}

}  // namespace

int gpu_host_memory_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-memory") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  if (!blocks()) return 1;
  install();
  Mix m{0x4057'3e30};
  std::string all;
  for (u64 i = 0; i < n; ++i) {
    const u32 mode = m.below(4);
    std::vector<u8> pages(PAGES, 0);
    if (mode != 0) {
      usize p = 0;
      while (p < PAGES) {
        const usize run = 1 + m.below(24);
        const u32 pick = m.below(10);
        const u8 s = pick <= 5 ? 0 : pick == 6 ? 1 : pick == 7 ? 2 : pick == 8 ? 3 : 4;
        for (usize q = p; q < std::min(p + run, PAGES); ++q) pages[q] = s;
        p += run;
      }
    }
    const auto pieces = range(m, 3);
    const auto taken = range(m, 4);
    const u32 safe = m.below(3);
    constexpr std::array<u32, 3> kEvery = {0, 3, 7};
    const u32 query_every = kEvery[m.below(3)];
    const bool wine = m.below(4) == 0;
    fill(m);
    g_case = Case{std::move(pages), pieces, taken, safe, query_every, wine};
    g_asks = {0, 0};
    const u32 ops = 1 + m.below(4);
    for (u32 k = 0; k < ops; ++k) op(m);
    all += std::format("c{} mode {} pieces {:#x}-{:#x} taken {:#x}-{:#x} safe {} q {} wine {}\n", i, mode,
                       pieces.first, pieces.second, taken.first, taken.second, safe, query_every, wine);
    all += g_log;
    g_log.clear();
    if (all.size() > (1u << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::fwrite(all.data(), 1, all.size(), stdout);
  ho::set_memory_calls(ho::MemoryCalls{});
  return 0;
}
