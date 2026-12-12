// refdiff gpu-wcheap <n>: wcheap.rs (gpu/wcheap.h, gpu-mods-d-4) against the Rust's lines (gpu-mods-d's harness,
// src/gpu_wcheap.rs: wcheap.rs 73-990 verbatim over stand-ins). The stand-ins are the same on both sides: the heaps at
// fixed addresses (write-combined 0x10000000, coherent 0x30000000, 1 MiB each), the taken ranges, the buffer objects
// and the readback objects in maps, the class's rule, the table's overlap answer, taken_written and object_written
// drawn from the case's stream; every call is said with its arguments and answer, a warn line in place. A case starts
// afresh and runs 1 to 14 of: the ring depths, creating, registering, create_ended, created, created_borrowed,
// borrowed_releases_seen, buffer_releasing, locked, unlocking, released, a whole creation, a seed of a stand-in map,
// a lock and its unlock, the last lock's unlock; then the counts and the open locks. Never two draws in one
// expression.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/copyback.h"
#include "larp/gpu/wcheap.h"

using namespace larp;
namespace wc = larp::gpu::wcheap;
namespace bo = larp::gpu::bufobj;
namespace fi = larp::gpu::finals;
namespace rbk = larp::gpu::copyback::readbacks;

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

Mix g_mix{0};
u32 r(u32 n) { return g_mix.below(n); }

std::string g_said;
template <class... T>
void say(std::format_string<T...> f, T&&... args) {
  g_said += std::format(f, std::forward<T>(args)...);
}
u8 b(bool v) { return v ? 1 : 0; }

std::array<u64, 16> g_count{};
void count(usize i) { ++g_count[i]; }

// ---- The stand-ins (head.rs's sb).
constexpr usize kWc = 0x1000'0000;
constexpr usize kCoh = 0x3000'0000;
constexpr usize kSpan = 0x10'0000;
constexpr usize kMax = ~usize{0};
usize sat(usize a, usize n) { return n > kMax - a ? kMax : a + n; }
bool in_range(usize lo, usize at, usize len) { return at >= lo && at < lo + kSpan && len <= lo + kSpan - at; }
bool overlap(usize s, usize e, usize at, usize len) { return s < sat(at, len) && e > at; }

std::map<usize, usize> g_taken;
std::map<usize, bo::ObjectRef> g_objects;
std::map<usize, std::shared_ptr<rbk::Readback>> g_readbacks;
u64 g_gen = 0;

bool sb_in_wc(usize at, usize len) {
  const bool v = in_range(kWc, at, len);
  say(" iw{:x}/{:x}={}", at, len, b(v));
  return v;
}
bool sb_in_coherent(usize at, usize len) {
  const bool v = in_range(kCoh, at, len);
  say(" ic{:x}/{:x}={}", at, len, b(v));
  return v;
}
bool sb_meets_wc(usize at, usize len) {
  const bool v = len > 0 && at < kWc + kSpan && sat(at, len) > kWc;
  say(" mw{:x}/{:x}={}", at, len, b(v));
  return v;
}
bool sb_take(usize start, usize len) {
  bool v = len > 0;
  if (v) {
    for (const auto& [s, e] : g_taken)
      if (overlap(s, e, start, len)) v = false;
  }
  if (v) g_taken[start] = sat(start, len);
  say(" tk{:x}/{:x}={}", start, len, b(v));
  return v;
}
bool sb_untake(usize start) {
  const bool v = g_taken.erase(start) != 0;
  say(" ut{:x}={}", start, b(v));
  return v;
}
bool sb_touches_taken(usize at, usize len) {
  bool v = false;
  for (const auto& [s, e] : g_taken)
    if (overlap(s, e, at, len)) v = true;
  say(" tt{:x}/{:x}={}", at, len, b(v));
  return v;
}
bool sb_in_taken(usize at, usize len) {
  bool v = false;
  for (const auto& [s, e] : g_taken)
    if (s <= at && sat(at, len) <= e) v = true;
  say(" it{:x}/{:x}={}", at, len, b(v));
  return v;
}
std::vector<usize> sb_taken_meeting(usize at, usize len) {
  std::vector<usize> v;
  for (const auto& [s, e] : g_taken)
    if (overlap(s, e, at, len)) v.push_back(s);
  say(" tm{:x}/{:x}=", at, len);
  for (const usize s : v) say("{:x},", s);
  return v;
}

usize obj_end(const bo::Object& o) { return sat(o.start, o.len); }
std::vector<bo::ObjectRef> remove_meeting(usize start, usize len) {
  std::vector<usize> keys;
  for (const auto& [k, o] : g_objects)
    if (overlap(o->start, obj_end(*o), start, len)) keys.push_back(k);
  std::vector<bo::ObjectRef> out;
  for (const usize k : keys) {
    out.push_back(g_objects[k]);
    g_objects.erase(k);
  }
  return out;
}
void say_list(const std::vector<bo::ObjectRef>& v) {
  for (const auto& o : v) say("{:x},", o->start);
}
void say_one(const bo::ObjectRef& o) {
  if (o != nullptr) {
    say("{:x}", o->start);
  } else {
    say("-");
  }
}
std::expected<bo::Heap, bo::Out> sb_decide(u16 bind, u16 mem_flags, usize start, usize len) {
  const u32 d = r(6);
  std::expected<bo::Heap, bo::Out> v = std::unexpected(bo::Out::Readback);
  if (d <= 2) {
    v = in_range(kWc, start, len) ? bo::Heap::WcHeap : bo::Heap::Coherent;
  } else if (d == 3) {
    v = std::unexpected(bo::Out::GpuWrite);
  } else if (d == 4) {
    v = std::unexpected(bo::Out::Elsewhere);
  }
  say(" bd{:x}/{:x}/{:x}/{:x}=", bind, mem_flags, start, len);
  if (v) {
    say("H{}", static_cast<int>(*v));
  } else {
    say("E{}", static_cast<int>(v.error()));
  }
  return v;
}
bo::ObjectRef sb_make_object(usize start, usize len, u16 bind, u16 mem_flags, bo::Heap heap, bool by_api,
                             bool borrowed) {
  say(" bn{:x}/{:x}/{:x}/{:x}/{}/{}/{}", start, len, bind, mem_flags, static_cast<int>(heap), b(by_api), b(borrowed));
  return std::make_shared<bo::Object>(start, len, bind, mem_flags, heap, by_api, borrowed);
}
std::vector<bo::ObjectRef> sb_created(const bo::ObjectRef& object) {
  auto gone = remove_meeting(object->start, object->len);
  g_objects[object->start] = object;
  say(" bc{:x}=", object->start);
  say_list(gone);
  return gone;
}
std::vector<bo::ObjectRef> sb_allocated_over(usize start, usize len) {
  auto gone = remove_meeting(start, len);
  say(" bo{:x}/{:x}=", start, len);
  say_list(gone);
  return gone;
}
void sb_left_out(bo::Out why) { say(" bl{}", static_cast<int>(why)); }
bool sb_created_borrowed(const bo::ObjectRef& object) {
  bool v = true;
  for (const auto& [k, o] : g_objects)
    if (overlap(o->start, obj_end(*o), object->start, object->len)) v = false;
  if (v) g_objects[object->start] = object;
  say(" bb{:x}={}", object->start, b(v));
  return v;
}
bool sb_meets(usize start, usize len) {
  bool v = false;
  for (const auto& [k, o] : g_objects)
    if (overlap(o->start, obj_end(*o), start, len)) v = true;
  say(" bm{:x}/{:x}={}", start, len, b(v));
  return v;
}
void sb_borrowed_out(bo::Out why) { say(" bx{}", static_cast<int>(why)); }
bo::ObjectRef sb_released(usize start) {
  bo::ObjectRef v;
  if (const auto it = g_objects.find(start); it != g_objects.end()) {
    v = it->second;
    g_objects.erase(it);
  }
  say(" br{:x}=", start);
  say_one(v);
  return v;
}
bo::ObjectRef sb_released_borrowed(usize start) {
  bo::ObjectRef v;
  if (const auto it = g_objects.find(start); it != g_objects.end() && it->second->borrowed()) {
    v = it->second;
    g_objects.erase(it);
  }
  say(" bR{:x}=", start);
  say_one(v);
  return v;
}
bo::ObjectRef sb_at(usize start) {
  bo::ObjectRef v;
  if (const auto it = g_objects.find(start); it != g_objects.end()) v = it->second;
  say(" ba{:x}=", start);
  say_one(v);
  return v;
}
bo::ObjectRef sb_holding(usize address) {
  bo::ObjectRef v;
  for (const auto& [k, o] : g_objects) {
    if (o->start <= address && address < obj_end(*o)) {
      v = o;
      break;
    }
  }
  say(" bh{:x}=", address);
  say_one(v);
  return v;
}
void sb_leave(const bo::Object& object, bo::Leave why) {
  say(" bv{:x}/{}", object.start, static_cast<int>(why));
  object.leave(why);
}
void sb_lock_opened(const bo::Object& object) { say(" bp{:x}", object.start); }
bool sb_lock_closing(const bo::Object& object) {
  say(" bq{:x}", object.start);
  return false;
}
void sb_closed(const bo::Object& object, bo::Closed how) { say(" bz{:x}/{}", object.start, static_cast<int>(how)); }

void sb_register_object(const bo::ObjectRef& object) { say(" sr{:x}", object->start); }
void sb_let_go_object(const bo::ObjectRef& object) { say(" sg{:x}", object->start); }
bool sb_let_go_taken(u64 start) {
  say(" st{:x}", start);
  return true;
}
bool sb_meets_registered(usize start, usize len) {
  const bool v = r(4) == 0;
  say(" sm{:x}/{:x}={}", start, len, b(v));
  return v;
}
std::optional<bool> sb_taken_written(u64 start) {
  const u32 d = r(3);
  say(" sw{:x}={}", start, d);
  if (d == 0) return std::nullopt;
  return d == 2;
}
bo::Closed sb_object_written(const bo::ObjectRef& object) {
  const u32 d = r(2);
  say(" so{:x}={}", object->start, d);
  return d == 0 ? bo::Closed::Sent : bo::Closed::BeforeUse;
}

void sb_rb_created(usize start, usize len, bool coherent) {
  g_readbacks[start] = std::make_shared<rbk::Readback>(start, len);
  say(" rc{:x}/{:x}/{}", start, len, b(coherent));
}
bool sb_rb_released(usize start) {
  const bool v = g_readbacks.erase(start) != 0;
  say(" rr{:x}={}", start, b(v));
  return v;
}
wc::ReadbackRef sb_rb_at(usize start) {
  wc::ReadbackRef v;
  if (const auto it = g_readbacks.find(start); it != g_readbacks.end()) v = it->second;
  say(" ra{:x}={}", start, b(v != nullptr));
  return v;
}
void sb_rb_locked(rbk::Readback& rb, bool read) { say(" rl{:x}/{}", rb.start, b(read)); }
void sb_rb_closing(rbk::Readback& rb) { say(" rz{:x}", rb.start); }

void sb_end(usize from, usize to, fi::Ended why) { say(" fe{:x}/{:x}/{}", from, to, static_cast<int>(why)); }
void sb_end_origin(fi::Class cls, usize origin, fi::Ended why) {
  say(" fo{}/{:x}/{}", static_cast<int>(cls), origin, static_cast<int>(why));
}
u64 sb_make(fi::Class cls, usize start, usize end, usize origin, const char* how) {
  const u64 g = ++g_gen;
  say(" fm{}/{:x}/{:x}/{:x}/{}={}", static_cast<int>(cls), start, end, origin, how, g);
  return g;
}
void sb_warn(std::string_view text) { say(" [W:{}]", text); }

wc::WcheapCalls stand_ins() {
  wc::WcheapCalls c;
  c.in_wc_heap = &sb_in_wc;
  c.in_coherent = &sb_in_coherent;
  c.meets_wc_heap = &sb_meets_wc;
  c.take = &sb_take;
  c.untake = &sb_untake;
  c.touches_taken = &sb_touches_taken;
  c.in_taken = &sb_in_taken;
  c.taken_meeting = &sb_taken_meeting;
  c.decide = &sb_decide;
  c.make_object = &sb_make_object;
  c.created = &sb_created;
  c.allocated_over = &sb_allocated_over;
  c.left_out = &sb_left_out;
  c.created_borrowed = &sb_created_borrowed;
  c.meets = &sb_meets;
  c.borrowed_out = &sb_borrowed_out;
  c.released = &sb_released;
  c.released_borrowed = &sb_released_borrowed;
  c.at = &sb_at;
  c.holding = &sb_holding;
  c.leave = &sb_leave;
  c.lock_opened = &sb_lock_opened;
  c.lock_closing = &sb_lock_closing;
  c.closed = &sb_closed;
  c.register_object = &sb_register_object;
  c.let_go_object = &sb_let_go_object;
  c.let_go_taken = &sb_let_go_taken;
  c.meets_registered = &sb_meets_registered;
  c.taken_written = &sb_taken_written;
  c.object_written = &sb_object_written;
  c.rb_created = &sb_rb_created;
  c.rb_released = &sb_rb_released;
  c.rb_at = &sb_rb_at;
  c.rb_locked = &sb_rb_locked;
  c.rb_closing = &sb_rb_closing;
  c.end = &sb_end;
  c.end_origin = &sb_end_origin;
  c.make = &sb_make;
  c.warn = &sb_warn;
  return c;
}

// ---- The driver (driver.rs's).
constexpr std::array<usize, 9> kBases{kWc, kWc + 0x1000, kWc + 0x2000, kWc + 0x2800, kCoh, kCoh + 0x1000,
                                      0x5000'0000, kWc + kSpan - 0x800, 0};
constexpr std::array<usize, 3> kOffs{0, 0, 0x80};
constexpr std::array<usize, 7> kLens{0, 0x100, 0x800, 0x1000, 0x2000, 0x10'0000, kMax - 0x100};
constexpr std::array<usize, 5> kSizes{0, 0x100, 0x1000, 0x3000, kMax};
constexpr std::array<u16, 8> kBinds{0x80, 0x104, 0x108, 0x100, 0x1, 0x180, 0x88, 0x0};
constexpr std::array<u16, 4> kFmts{0, 0x980, 0x280, 0x1F80};

usize addr() {
  const usize base = kBases[r(9)];
  const usize off = kOffs[r(3)];
  return base + off;
}
usize blen() { return kLens[r(7)]; }
u16 bind() { return kBinds[r(8)]; }
u16 mf() {
  const u32 k = r(4);
  const u32 a = r(2);
  const u32 bb = r(2);
  const u32 g = r(2);
  const u16 f = kFmts[r(4)];
  return static_cast<u16>(k | a << 2 | bb << 3 | g << 4 | f);
}
wc::Resource resource() {
  wc::Resource x;
  x.mem_flags = mf();
  x.bind = bind();
  x.memory = addr();
  x.len = blen();
  return x;
}
wc::Lock lock() {
  wc::Lock l;
  const bool has = r(5) != 0;
  if (has) l.resource = resource();
  const u32 p = r(6);
  if (p == 0) {
    l.ptr = 0;
  } else if (p <= 3 && l.resource) {
    l.ptr = l.resource->memory;
  } else {
    l.ptr = addr();
  }
  l.size = kSizes[r(5)];
  l.mode = static_cast<u8>(r(6));
  return l;
}
void say_lock(const wc::Lock& l) {
  say("({:x}/{:x}/{}/", l.ptr, l.size, l.mode);
  if (l.resource) {
    say("{:x}/{:x}/{:x}/{:x})", l.resource->mem_flags, l.resource->bind, l.resource->memory, l.resource->len);
  } else {
    say("-)");
  }
}
void say_res(const wc::Resource& x) { say("({:x}/{:x}/{:x}/{:x})", x.mem_flags, x.bind, x.memory, x.len); }

void reg(usize start, usize len) {
  say(" g{:x}/{:x}", start, len);
  const gpu::shadow::Registered got = wc::registering(start, len);
  switch (got.kind) {
    case gpu::shadow::Registered::Kind::Mirrored:
      count(0);
      say(">M");
      break;
    case gpu::shadow::Registered::Kind::Taken:
      count(1);
      say(">T{}", b(got.data));
      break;
    case gpu::shadow::Registered::Kind::Uploaded:
      count(2);
      say(">U{:x}", got.object->start);
      break;
  }
}

void reset() {
  wc::detail::reset_for_tests();
  g_taken.clear();
  g_objects.clear();
  g_readbacks.clear();
  g_gen = 0;
}

void one_case() {
  reset();
  std::optional<wc::Lock> last;
  const u32 n = 1 + r(14);
  for (u32 i = 0; i < n; ++i) {
    const u32 op = r(17);
    say(" o{}", op);
    switch (op) {
      case 0: {
        const bool e = r(2) == 1;
        say("{}", b(e));
        wc::ring_filling(e);
        break;
      }
      case 1: {
        const bool e = r(2) == 1;
        say("{}", b(e));
        wc::taken_rings_making(e);
        break;
      }
      case 2: {
        const bool e = r(2) == 1;
        say("{}", b(e));
        wc::object_rings_making(e);
        break;
      }
      case 3: {
        const u16 bi = bind();
        const u16 m = mf();
        const bool al = r(2) == 1;
        const bool id = r(2) == 1;
        say("({:x}/{:x}/{}/{})", bi, m, b(al), b(id));
        wc::creating(bi, m, al, id);
        break;
      }
      case 4: {
        const usize s = addr();
        const usize l = blen();
        reg(s, l);
        break;
      }
      case 5: {
        const bool ok = r(4) != 0;
        say("{}", b(ok));
        wc::create_ended(ok);
        break;
      }
      case 6: {
        const wc::Resource x = resource();
        const bool id = r(2) == 1;
        say_res(x);
        say("{}", b(id));
        wc::created(x, id);
        break;
      }
      case 7: {
        const wc::Resource x = resource();
        say_res(x);
        wc::created_borrowed(x);
        break;
      }
      case 8:
        wc::borrowed_releases_seen();
        break;
      case 9: {
        const wc::Resource x = resource();
        say_res(x);
        wc::buffer_releasing(x);
        break;
      }
      case 10: {
        const wc::Lock l = lock();
        say_lock(l);
        wc::locked(l);
        last = l;
        break;
      }
      case 11: {
        const wc::Lock l = lock();
        say_lock(l);
        wc::unlocking(l);
        break;
      }
      case 12: {
        const usize m = addr();
        const u8 k = static_cast<u8>(r(4));
        say("({:x}/{})", m, k);
        wc::released(m, k);
        break;
      }
      case 13: {
        const u16 bi = bind();
        const u16 m = mf();
        const bool al = r(4) != 0;
        const bool id = r(2) == 1;
        say("({:x}/{:x}/{}/{})", bi, m, b(al), b(id));
        wc::creating(bi, m, al, id);
        const usize start = addr();
        const usize len = blen();
        const u32 nreg = r(3);
        for (u32 k = 0; k < nreg; ++k) {
          if (k == 0) {
            reg(start, len);
          } else {
            const usize s = addr();
            const usize l = blen();
            reg(s, l);
          }
        }
        const bool same = r(4) != 0;
        const usize memory = same ? start : addr();
        wc::Resource x;
        x.mem_flags = al ? static_cast<u16>(m | 4) : static_cast<u16>(m & ~4);
        x.bind = bi;
        x.memory = memory;
        x.len = len;
        say_res(x);
        if (al) {
          count(3);
          wc::created(x, id);
        } else if (r(2) == 0) {
          count(4);
          wc::created_borrowed(x);
        }
        const bool ok = r(5) != 0;
        say("e{}", b(ok));
        wc::create_ended(ok);
        break;
      }
      case 14: {
        const u32 k = r(3);
        const usize s = addr();
        const usize l = blen();
        say("{}", k);
        if (k == 0) {
          (void)sb_take(s, l);
        } else if (k == 1) {
          sb_rb_created(s, l, false);
        } else {
          const bool lent = r(2) == 1;
          const bo::ObjectRef o = sb_make_object(s, l, 1, 4, bo::Heap::WcHeap, true, lent);
          (void)sb_created(o);
        }
        break;
      }
      case 15: {
        const wc::Lock l = lock();
        say_lock(l);
        wc::locked(l);
        if (r(2) == 0) {
          say("+");
          wc::locked(l);
        }
        say("/");
        wc::unlocking(l);
        last = l;
        break;
      }
      default: {
        const wc::Lock l = last ? *last : lock();
        say_lock(l);
        wc::unlocking(l);
        break;
      }
    }
  }
  const u64 rl = wc::read_locks_taken();
  const u64 st = wc::stale_takes();
  if (rl > 0) count(5);
  if (st > 0) count(6);
  say(" |r{}/s{}/open", rl, st);
  for (const auto& [p, e, o] : wc::detail::open_locks()) {
    count(7);
    say(" {:x}-{:x}x{}", p, e, o);
  }
}

}  // namespace

int gpu_wcheap_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-wcheap") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  const wc::WcheapCalls saved = wc::wcheap_calls();
  wc::set_wcheap_calls(stand_ins());
  g_mix = Mix{0x3c4e'a0d4};
  constexpr std::array<std::string_view, 9> kWords{" fm", " sw", " bv", " rl", " rz", " [W:", " bx", " bl", " so"};
  for (u64 i = 0; i < n; ++i) {
    g_said.clear();
    one_case();
    for (usize k = 0; k < kWords.size(); ++k)
      if (g_said.find(kWords[k]) != std::string::npos) count(8 + std::min<usize>(k, 7));
    std::printf("%llu:%s\n", static_cast<unsigned long long>(i), g_said.c_str());
  }
  reset();
  wc::set_wcheap_calls(saved);
  std::fprintf(stderr,
               "case mix (reg M/T/U, created/borrowed in 13, read-lock warn cases, stale cases, open left, fm, sw, bv, "
               "rl, rz, W, bx|bl|so):");
  for (usize i = 0; i < 16; ++i) std::fprintf(stderr, " %llu", static_cast<unsigned long long>(g_count[i]));
  std::fprintf(stderr, "\n");
  return 0;
}
