// refdiff gpu-memory (gpu-host-g6): memory.rs's title memory by address against the Rust (larp-gpu memory.rs
// 40-812 verbatim over stand-ins, scratch/gpu-host rd/mk_titlemem.py). Seed 0x4057_0606. Every call outside the
// file is a stand-in that says what is asked of it: the host's buffers (a mask of failures per case), the copies
// (real shadow::Shadow objects whose deleter says "drop S<id>"; their buffers' flags and upload mark in a side
// table), find over a table in order, pieces' and the title's memory by address, the lists' first sights and holds,
// the view heaps' raw views, retirement. The GPU's fault notes are written into the faults' mapping between frames.
// The table persists over 8 cases; each case ends with the table's state and held().
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "larp/gpu/memory.h"

namespace mem = larp::gpu::memory;
using larp::u32;
using larp::u64;
using larp::u8;
using larp::usize;
using larp::i32;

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

constexpr u64 kMib4 = u64{4} << 20;

struct FakeBuffer {
  u64 id;
  i32 flags;
};
struct FakeList {
  u32 id;
  std::set<usize> seen;
  std::set<u64> kept;
};
struct FakeHeap {
  u32 id;
};

u64 g_frame = 0;
bool g_no_host = false;
bool g_no_card = false;
u64 g_shared_fail = 0;
u32 g_shared_n = 0;
bool g_no_dynamic = false;
u64 g_next_buffer = 1;
u32 g_next_base = 100;
std::vector<mem::ShadowRef> g_table;
std::vector<std::vector<u32>> g_maps;
// Per copy id: its buffer's flags and whether it is uploaded.
std::map<u64, std::pair<i32, bool>> g_flags;
std::array<FakeHeap, 3> g_heaps{FakeHeap{0}, FakeHeap{1}, FakeHeap{2}};

const FakeBuffer* fb(ID3D12Resource* r) { return reinterpret_cast<const FakeBuffer*>(r); }
const FakeList* fl(const mem::HostList* l) { return reinterpret_cast<const FakeList*>(l); }
FakeList* fl_mut(const mem::HostList* l) { return const_cast<FakeList*>(fl(l)); }
const FakeHeap* fh(const mem::HostHeap* h) { return reinterpret_cast<const FakeHeap*>(h); }
const mem::HostHeap* as_heap(const FakeHeap& h) { return reinterpret_cast<const mem::HostHeap*>(&h); }

std::shared_ptr<void> new_buffer(i32 flags) {
  const u64 id = g_next_buffer++;
  return std::shared_ptr<void>(new FakeBuffer{id, flags}, [](void* p) {
    auto* b = static_cast<FakeBuffer*>(p);
    say(std::format("rel B{}", b->id));
    delete b;
  });
}

u8* map(u64 bytes) {
  g_maps.emplace_back(static_cast<usize>(bytes / 4), 0x5a5a'5a5au);
  return reinterpret_cast<u8*>(g_maps.back().data());
}

mem::MemoryCalls stand_calls() {
  mem::MemoryCalls c;
  c.has_host = [] { return !g_no_host; };
  c.shared_buffer = [](u64 bytes) -> std::optional<mem::Mapped> {
    const u32 k = g_shared_n++;
    if (((g_shared_fail >> (k & 63)) & 1) != 0) {
      say(std::format("shared {:x} none", bytes));
      return std::nullopt;
    }
    std::shared_ptr<void> b = new_buffer(0);
    say(std::format("shared {:x} B{}", bytes, static_cast<FakeBuffer*>(b.get())->id));
    return mem::Mapped{std::move(b), map(bytes)};
  };
  c.card_mapped_buffer = [](u64 bytes) -> std::optional<mem::Mapped> {
    if (g_no_card) {
      say(std::format("card {:x} none", bytes));
      return std::nullopt;
    }
    std::shared_ptr<void> b = new_buffer(0);
    say(std::format("card {:x} B{}", bytes, static_cast<FakeBuffer*>(b.get())->id));
    return mem::Mapped{std::move(b), map(bytes)};
  };
  c.name = [](ID3D12Resource* b, const std::string& text) { say(std::format("name B{} {}", fb(b)->id, text)); };
  c.gpu_address = [](ID3D12Resource* b) { return u64{0x1'0000'0000} * fb(b)->id; };
  c.say = [](mem::Level level, const std::string& text) {
    say(std::format("{} {}", level == mem::Level::Warn ? "W" : "D", text));
  };
  c.frame = [] { return g_frame; };
  c.pieces_holds = [](u64 at, u64 len) { return at >= (u64{64} << 30) && at + len <= (u64{100} << 30); };
  c.committed = [](u64 at, u64 len) { return at + len <= (u64{64} << 30) && (at >> 22) % 5 != 4; };
  c.find = [](u64 address, u64 len) -> mem::ShadowRef {
    for (const mem::ShadowRef& s : g_table) {
      if (address >= s->start && address + len <= s->start + s->len) return s;
    }
    return nullptr;
  };
  c.writable = [](const mem::ShadowRef& s) { return (g_flags.at(s->id).first & 4) != 0; };
  c.uploaded = [](const mem::ShadowRef& s) { return g_flags.at(s->id).second; };
  c.refresh = [](const mem::ShadowRef& s, const mem::HostList* l, u64 address, u64 len) {
    say(std::format("refresh L{} S{} {:x}+{:x}", fl(l)->id, s->id, address, len));
  };
  c.gpu_writes = [](const mem::ShadowRef& s, const mem::HostList* l, u64 address, u64 len) {
    say(std::format("writes L{} S{} {:x}+{:x}", fl(l)->id, s->id, address, len));
  };
  c.directory_declared = [] { say("declared"); };
  c.retire = [](mem::ShadowRef s) {
    say(std::format("retire S{}", s->id));
    s.reset();
  };
  c.first_use = [](const mem::HostList* l, usize key) { return fl_mut(l)->seen.insert(key).second; };
  c.keep = [](const mem::HostList* l, ID3D12Resource* b) {
    if (fl_mut(l)->kept.insert(fb(b)->id).second) say(std::format("keep L{} B{}", fl(l)->id, fb(b)->id));
  };
  c.dynamic = [](const mem::HostHeap* h, u32 n) -> std::optional<u32> {
    if (g_no_dynamic) {
      say(std::format("dynamic H{} {} none", fh(h)->id, n));
      return std::nullopt;
    }
    const u32 base = g_next_base;
    g_next_base = base + n;
    say(std::format("dynamic H{} {} {}", fh(h)->id, n, base));
    return base;
  };
  c.null_raw_uav_at = [](const mem::HostHeap* h, u32 index) { say(std::format("null H{} {}", fh(h)->id, index)); };
  c.raw_uav_at = [](const mem::HostHeap* h, u32 index, ID3D12Resource* b, u64 offset, u64 len) {
    say(std::format("uav H{} {} B{} {:x}+{:x}", fh(h)->id, index, fb(b)->id, offset, len));
  };
  return c;
}

struct Session {
  std::vector<std::unique_ptr<FakeList>> lists;
  u64 next_shadow = 1;
};

void clear_table() {
  for (mem::ShadowRef& s : g_table) s.reset();
  g_table.clear();
}

void reset(Session& s, Mix& m) {
  say("reset");
  mem::detail::reset();
  clear_table();
  g_maps.clear();
  g_next_buffer = 1;
  g_next_base = 100;
  g_no_card = m.below(3) == 0;
  s.lists.clear();
  for (u32 i = 0; i < 3; ++i) s.lists.push_back(std::make_unique<FakeList>(FakeList{i, {}, {}}));
  s.next_shadow = 1;
}

void add_shadow(Session& s, Mix& m, u32 kind) {
  u64 start = 0;
  u64 len = 0;
  bool pieces = false;
  switch (kind) {
    case 0:
      start = u64{m.below(40)} * kMib4;
      len = kMib4;
      break;
    case 1: {
      const u64 a = u64{m.below(40)} * kMib4;
      const u64 b = u64{m.below(64)} * (u64{64} << 10);
      const u64 c = u64{m.below(4)} * 256;
      start = a + b + c;
      len = u64{1 + m.below(300)} * 4096;
      break;
    }
    case 2: {
      start = (u64{64} << 30) + u64{m.below(8)} * (u64{256} << 20);
      const u64 a = u64{1 + m.below(3)} * (u64{256} << 20);
      len = a + u64{m.below(4)} * (u64{64} << 10);
      pieces = true;
      break;
    }
    case 3:
      start = u64{m.below(10)} * 4 * kMib4;
      len = u64{1 + m.below(12)} * kMib4;
      break;
    default:
      start = u64{m.below(15000)} * kMib4;
      len = kMib4;
      break;
  }
  const i32 flags = m.below(8) == 0 ? 0 : 4;
  const bool up = m.below(6) == 0;
  const u64 id = s.next_shadow++;
  std::shared_ptr<void> buffer = new_buffer(flags);
  say(std::format("new S{} {:x}+{:x} p{} f{} u{} B{}", id, start, len, pieces ? 1 : 0, flags, up ? 1 : 0,
                  static_cast<FakeBuffer*>(buffer.get())->id));
  mem::ShadowRef shadow(new mem::Shadow, [](mem::Shadow* p) {
    say(std::format("drop S{}", p->id));
    delete p;
  });
  shadow->id = id;
  shadow->start = start;
  shadow->len = len;
  shadow->pieces = pieces;
  shadow->buffer = std::move(buffer);
  g_flags[id] = {flags, up};
  g_table.push_back(std::move(shadow));
}

u64 pick_address(Mix& m) {
  const u32 n = static_cast<u32>(g_table.size());
  const u32 v = m.below(8);
  if (v <= 4 && n > 0) {
    const auto [start, len] = g_table[m.below(n)]->span();
    return start + m.next() % (len + (u64{8} << 20));
  }
  if (v == 5) return m.next() % ((u64{1} << 37) + (u64{1} << 30));
  if (v == 6) return (u64{64} << 30) + m.next() % (u64{4} << 30);
  return m.next() % (u64{160} << 20);
}

void pick_constant(Mix& m, std::vector<u32>& out) {
  switch (m.below(5)) {
    case 0:
      out.push_back(m.below(0x1'0000));
      break;
    case 1: {
      const u64 a = pick_address(m);
      out.push_back(std::max(static_cast<u32>(a), u32{0x1'0000}));
      if (m.below(4) == 0) {
        out.push_back(m.below(0x100));
      } else {
        out.push_back(std::clamp(static_cast<u32>(a >> 32), u32{1}, u32{0xFF}));
      }
      break;
    }
    case 2: {
      const u64 a = pick_address(m);
      out.push_back(std::max(static_cast<u32>(a >> 8), u32{0x0100'0000}));
      break;
    }
    case 3:
      out.push_back(static_cast<u32>(m.next()));
      break;
    default:
      out.push_back(0x0100'0000 + m.below(0x100'0000));
      break;
  }
}

std::string dump() {
  const std::array<const mem::HostHeap*, 3> heaps{as_heap(g_heaps[0]), as_heap(g_heaps[1]), as_heap(g_heaps[2])};
  std::string t = mem::detail::dump(heaps);
  const std::array<u64, 6> h = mem::held();
  t += std::format(" held [{}, {}, {}, {}, {}, {}]", h[0], h[1], h[2], h[3], h[4], h[5]);
  return t;
}

void one_case(Session& s, Mix& m, u64 c) {
  if (c % 8 == 0) reset(s, m);
  g_shared_n = 0;
  g_shared_fail = m.below(20) == 0 ? m.next() : 0;
  g_no_host = m.below(50) == 0;
  g_no_dynamic = m.below(40) == 0;
  const u64 step = m.below(10) == 0 ? 9 : u64{m.below(4)};
  g_frame += step;
  std::string head = std::format("{}: f{}", c, g_frame);
  if (m.below(3) == 0) {
    const u32 k = m.below(5);
    std::vector<std::pair<usize, u32>> pages;
    for (u32 i = 0; i < k; ++i) {
      const usize slot = m.below(mem::kMemoryFaults);
      u32 page = 0;
      if (m.below(3) == 0) {
        page = m.below(mem::kMemoryPages);
      } else {
        page = static_cast<u32>(pick_address(m) >> 16);
      }
      pages.emplace_back(slot, page);
    }
    if (u32* faults = mem::detail::faults_data()) {
      for (const auto& [slot, page] : pages) {
        volatile u32* at = faults + slot;
        *at = page;
        head += std::format(" F{}:{:x}", slot, page);
      }
    }
  }
  say(head);
  const bool burst = m.below(400) == 0;
  if (burst) {
    say("burst");
    for (int i = 0; i < 1400; ++i) add_shadow(s, m, 4);
  }
  const u32 adds = m.below(4);
  for (u32 i = 0; i < adds; ++i) {
    const u32 kind = m.below(4);
    add_shadow(s, m, kind);
  }
  if (m.below(3) == 0) {
    const u32 n = static_cast<u32>(g_table.size());
    if (n > 0) {
      const usize i = m.below(n);
      mem::ShadowRef gone = std::move(g_table[i]);
      g_table.erase(g_table.begin() + static_cast<std::ptrdiff_t>(i));
      say(std::format("forget S{}", gone->id));
      gone.reset();
    }
  }
  for (const std::unique_ptr<FakeList>& l : s.lists) {
    if (m.below(4) == 0) {
      say(std::format("reset L{}", l->id));
      l->seen.clear();
      l->kept.clear();
    }
  }
  if (m.below(25) == 0) {
    const FakeHeap& h = g_heaps[m.below(3)];
    say(std::format("forget H{}", h.id));
    mem::forget_heap(as_heap(h));
  }
  const u32 calls = 1 + m.below(4);
  for (u32 k = 0; k < calls; ++k) {
    const FakeList& list = *s.lists[m.below(3)];
    const FakeHeap& heap = g_heaps[m.below(3)];
    std::vector<u64> addresses;
    const u32 na = m.below(4);
    for (u32 i = 0; i < na; ++i) addresses.push_back(pick_address(m));
    if (burst && k == 0) {
      for (const mem::ShadowRef& sh : g_table) addresses.push_back(sh->start);
    }
    std::vector<u32> constants;
    const u32 nc = m.below(7);
    for (u32 i = 0; i < nc; ++i) pick_constant(m, constants);
    const bool writes = m.below(2) == 0;
    std::string t = std::format("ready L{} H{} w{}", list.id, heap.id, writes ? 1 : 0);
    for (usize i = 0; i < addresses.size() && i < 8; ++i) t += std::format(" a{:x}", addresses[i]);
    if (addresses.size() > 8) t += std::format(" +{}", addresses.size() - 8);
    for (const u32 kk : constants) t += std::format(" k{:x}", kk);
    say(t);
    const std::optional<mem::Ready> r =
        mem::ready(reinterpret_cast<const mem::HostList*>(&list), as_heap(heap), addresses, constants, writes);
    say(r ? std::format("-> {:x} {:x} {}", r->directory, r->faults, r->base) : std::string("-> none"));
  }
  say(dump());
}

int cases(u64 n) {
  const mem::MemoryCalls saved = mem::memory_calls();
  mem::set_memory_calls(stand_calls());
#ifdef _WIN32
  _putenv_s("LARP_MEMORY_ORPHANS", "1");
#else
  setenv("LARP_MEMORY_ORPHANS", "1", 1);
#endif
  mem::detail::reset_orphans_switch();
  Mix m{0x4057'0606ull};
  Session s;
  for (u64 c = 0; c < n; ++c) {
    one_case(s, m, c);
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  s.lists.clear();
  mem::detail::reset();
  clear_table();
  std::fwrite(g_out.data(), 1, g_out.size(), stdout);
  g_out.clear();
  g_maps.clear();
  mem::set_memory_calls(saved);
  return 0;
}

}  // namespace

int gpu_memory_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-memory") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
