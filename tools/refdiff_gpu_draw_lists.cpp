// refdiff gpu-draw-lists <n>: draw.rs's lists of a table's host view slots
// (gpu/draw_lists.h, gpu-draw-6a) against the Rust's lines
// (refdiff-rs src/gpu_draw_lists.rs: State::stand, read_entry, built_mut,
// built_ref, place, put verbatim). Both sides run the same stand-ins, as rules
// on a table entry's number (its handle's 32-byte slot from the records'
// start), each saying what it is asked:
//   tablefill: writes(i) " wr", entries " en" (the case's layouts), add " +n:by";
//   bytes_word " bw", list_entry " le" (gpu-draw-7's; fails at the bind's
//   `fail` entry), single " sg" (the case's count of free slots: 0-1 or 16), raw_at " ra",
//   the scratch memory " sv" (16 chunks of 64 words; none when refused);
//   read_entry's staged_record " sr", quick " qk", numbered " nb", Seen's
//   named.test " nt", ready " rd", made_ready " mr", find " fd", readable
//   " rb", view " vw".
// A case: a table of 64 records at a random place, then 1-8 binds, each after
// up to 3 moves of the world (epoch, counts, part, host list, live serial, a
// record, a persistent table's writes, a layout, Seen's bits), at a root
// slot's list (transient layout 0-3) or a persistent table's (0-2), maybe
// after a new fill (prior = made, made = false, as set_table), with random reads, through the state's lent list as
// stage_lists does. After each: the result and the list (and the words its
// chunk holds where it is made). Neo patch 0008 (#3844; the Rust side is the PATCHED release draw.rs): a list
// is also broken (a record, word or place gone or one record more) before a new fill, by a 13th move of the world
// and in half the binds at the bound slot, so stands built from a list short of one are reached; the Rust's once!
// is said " sb" every time, by short_before. Never two draws in one expression.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/gpu/draw.h"
#include "larp/gpu/draw_lists.h"

using namespace larp;
namespace dr = larp::gpu::draw;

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

constexpr u32 kConstantsInHeap = u32{1} << 31;

std::string g_said;
alignas(32) std::array<std::array<u64, 4>, 64> g_records{};
u32 g_arena[1024]{};

struct World {
  u64 base = 0;
  u32 epoch = 0;
  u64 fail = 64;
  bool noscratch = false;
  u32 singles_left = 0;
  u32 singles_given = 0;
  u64 named = 0;
  std::array<u64, 3> writes{};
  std::array<std::pair<u32, std::vector<u32>>, 4> layouts;
  std::array<u32, 3> persistent_layout{};
  u64 list = 0;
  usize chunk = 0;
  usize used = 0;
} g;

u64 e_of(u64 h) { return (h - g.base) / 32; }

char kc(dr::ViewKind k) {
  switch (k) {
    case dr::ViewKind::Srv: return 's';
    case dr::ViewKind::Uav: return 'u';
    case dr::ViewKind::Cbv: return 'c';
    default: return 'p';
  }
}

u32 word_of(u64 k, u32 epoch) { return 0x100 + static_cast<u32>(k) + (k % 4 == 1 ? (epoch % 3) * 0x40 : 0); }

// The views the rules give: a constant view (of entry k) or a shader view.
struct SV {
  bool constant = false;
  u64 k = 0;
};
std::string vc(const SV& v) { return v.constant ? std::string("C") : std::format("S{}", v.k); }
struct Rec {
  u64 k;
};
struct Qk {
  u32 index;
  bool texture;
};
struct Tk {
  u32 idx;
  SV v;
  [[nodiscard]] u32 index() const { return idx; }
  [[nodiscard]] const SV& view() const { return v; }
};

std::string sc(const dr::Steady& s) {
  switch (s.kind) {
    case dr::Steady::Kind::Read: return "r";
    case dr::Steady::Kind::Any: return "a";
    case dr::Steady::Kind::Held: return s.writes ? "h1" : "h0";
    case dr::Steady::Kind::Object: return "o";
    default: return "t";
  }
}

std::optional<dr::Steady> readable_rule(dr::ViewKind kind, const SV& view, bool staged) {
  const u64 k = view.k;
  g_said += std::format(" rb{}{}{}", kc(kind), vc(view), staged ? 1 : 0);
  switch ((static_cast<u32>(k) + g.epoch) % 6) {
    case 0: return std::nullopt;
    case 1: return dr::Steady{dr::Steady::Kind::Read, false};
    case 2: return dr::Steady{dr::Steady::Kind::Any, false};
    case 3: return dr::Steady{dr::Steady::Kind::Held, k % 2 == 0};
    case 4: return dr::Steady{dr::Steady::Kind::Object, false};
    default: return dr::Steady{dr::Steady::Kind::Texture, false};
  }
}

struct Named {
  bool test(usize n) const {
    g_said += std::format(" nt{}", n);
    return ((g.named >> (n % 64)) & 1) != 0;
  }
};
struct SeenR {
  Named named;
  std::optional<dr::Lasts> ready(const dr::HostList*, usize n, dr::ViewKind kind, bool texture) {
    g_said += std::format(" rd{}{}{}", n, kc(kind), texture ? 1 : 0);
    switch ((static_cast<u32>(n) + g.epoch) % 4) {
      case 0: return dr::Lasts::Counts;
      case 1: return dr::Lasts::Opening;
      case 2: return dr::Lasts::List;
      default: return std::nullopt;
    }
  }
  void made_ready(const dr::HostList*, usize n, dr::Steady steady) { g_said += std::format(" mr{}{}", n, sc(steady)); }
};

struct RA {
  std::optional<Rec> staged_record(u64 h) const {
    const u64 k = e_of(h);
    g_said += std::format(" sr{}", k);
    return k % 4 != 0 ? std::optional<Rec>(Rec{k}) : std::nullopt;
  }
  std::optional<Qk> quick(const Rec& r) const {
    const u64 k = r.k;
    g_said += std::format(" qk{}", k);
    if (k % 5 == 3) return std::nullopt;
    return Qk{word_of(k, g.epoch) + (k % 6 == 5 ? 1u : 0u), k % 2 == 1};
  }
  std::optional<usize> numbered(u32 word) const {
    g_said += std::format(" nb{:x}", word);
    return word % 7 != 3 ? std::optional<usize>(word & 0x3f) : std::nullopt;
  }
  std::optional<Tk> find(const Rec& r) const {
    const u64 k = r.k;
    g_said += std::format(" fd{}", k);
    if (k % 3 == 0) return std::nullopt;
    return Tk{word_of(k, g.epoch) + (k % 9 == 4 ? 2u : 0u), SV{false, k}};
  }
  std::optional<dr::Steady> readable_taken(const dr::HostList*, dr::ViewKind kind, const Tk& t) const {
    return readable_rule(kind, t.view(), true);
  }
  std::optional<SV> view(u64 h) const {
    const u64 k = e_of(h);
    g_said += std::format(" vw{}", k);
    switch (k % 6) {
      case 0: return std::nullopt;
      case 1: return SV{true, k};
      default: return SV{false, k};
    }
  }
  bool is_constant(const SV& v) const { return v.constant; }
  std::optional<dr::Steady> readable(const dr::HostList*, dr::ViewKind kind, const SV& v) const {
    return readable_rule(kind, v, false);
  }
};

struct Scr {
  usize chunk = 0;
  u64 offset = 0;
  u8* to = nullptr;
};
struct PA {
  usize heap_key = 0;
  std::optional<Scr> scratch_view(u64 len) const {
    g_said += std::format(" sv{}", len);
    const usize n = static_cast<usize>(len / 4);
    if (g.noscratch || n > 64) return std::nullopt;
    if (g.used + n > 64) {
      g.chunk += 1;
      g.used = 0;
    }
    if (g.chunk >= 16) return std::nullopt;
    const usize at = g.chunk * 64 + g.used;
    const u64 offset = g.used * 4;
    g.used += n;
    return Scr{(g.chunk + 1) * 0x10, offset, reinterpret_cast<u8*>(&g_arena[at])};
  }
  void no_scratch() const {}
  static usize chunk(const Scr& v) { return v.chunk; }
  std::optional<u32> single() const {
    g_said += std::format(" sg{:x}", heap_key);
    if (g.singles_left == 0) return std::nullopt;
    g.singles_left -= 1;
    g.singles_given += 1;
    return 500 + g.singles_given;
  }
  static u64 width(const Scr& v) { return 256 * (v.chunk / 0x10); }
  void raw_at(u32 view, const Scr& v, u64 offset, u64 width) const {
    g_said += std::format(" ra{}:{}+{}+{}", view, v.chunk, offset, width);
  }
};

struct SA {
  dr::State* st = nullptr;
  usize heap_key = 0;
  bool staged_here = false;

  static u64 writes(u32 i) {
    g_said += std::format(" wr{}", i);
    return g.writes[i];
  }
  static std::optional<u32> entries(const dr::Described& d, std::vector<u32>& out) {
    u32 id = 0;
    switch (d.kind) {
      case dr::Described::Kind::None: g_said += " en-"; return std::nullopt;
      case dr::Described::Kind::Transient:
        g_said += std::format(" enT{}", d.value);
        id = static_cast<u32>(d.value);
        break;
      case dr::Described::Kind::Persistent:
        g_said += std::format(" enP{}", d.value);
        id = g.persistent_layout[d.value];
        break;
    }
    if (id == 0) return std::nullopt;
    out.insert(out.end(), g.layouts[id].second.begin(), g.layouts[id].second.end());
    return g.layouts[id].first;
  }
  static std::array<u64, 4> record(u64 h) {
    std::array<u64, 4> r{};
    std::memcpy(r.data(), reinterpret_cast<const void*>(static_cast<usize>(h)), sizeof r);
    return r;
  }
  static std::optional<u32> bytes_word(u64 h) {
    const u64 k = e_of(h);
    g_said += std::format(" bw{}", k);
    if (k % 5 == 2 && (g.epoch % 2 == 0 || k % 3 == 0)) return 0x8000'0000u | static_cast<u32>(k);
    return std::nullopt;
  }
  std::optional<dr::Entry> list_entry(std::optional<u32> title, u64 h, dr::ViewKind kind, bool read,
                                      std::optional<std::pair<dr::Own, u32>> kept) const {
    const u64 k = e_of(h);
    const std::string t = title ? std::format("{}", *title) : std::string("-");
    const std::string kp =
        kept ? std::format("{}:{:x}", static_cast<u32>(kept->first), kept->second) : std::string("-");
    g_said += std::format(" le{}:{}{}{}{}{}{:x}", k, t, kc(kind), read ? 1 : 0, staged_here ? 1 : 0, kp, heap_key);
    if (k == g.fail) return std::nullopt;
    const u32 epoch = g.epoch;
    dr::Own own = dr::Own::None;
    switch ((static_cast<u32>(k) + epoch / 2) % 7) {
      case 1:
      case 2: own = dr::Own::View; break;
      case 3: own = dr::Own::Refused; break;
      case 6: own = dr::Own::Place; break;
      default: break;
    }
    u32 word = 0;
    switch (own) {
      case dr::Own::None: word = word_of(k, epoch); break;
      case dr::Own::View:
      case dr::Own::Refused: word = 0x2000 + static_cast<u32>(k); break;
      case dr::Own::Place: word = (k % 2 == 0 ? kConstantsInHeap : 0) | (static_cast<u32>(k) * 16); break;
    }
    dr::Lasts lasts = dr::Lasts::List;
    switch ((static_cast<u32>(k) * 7 + epoch) % 3) {
      case 0: lasts = dr::Lasts::Counts; break;
      case 1: lasts = dr::Lasts::Opening; break;
      default: break;
    }
    return dr::Entry{word, (static_cast<u32>(k) + epoch) % 3 == 0, lasts, own};
  }
  std::optional<dr::Lasts> read_entry(std::optional<u32> title, u32 word, u64 h, dr::ViewKind kind) const {
    RA ra;
    SeenR seen;
    return dr::read_entry_by(ra, seen, nullptr, title, word, h, kind);
  }
  std::optional<std::pair<usize, u64>> put(std::span<const u32> words) const {
    PA pa{heap_key};
    return dr::put_by(pa, st->list_views, heap_key, words);
  }
  static void add(u32 counter, u64 by) { g_said += std::format(" +{}:{}", counter, by); }
  // Neo patch 0008's once! (the Rust side's stand-in says it every time, with its text).
  static void short_before(usize entries, usize records, usize words, usize at, u32 count) {
    g_said += std::format(
        " sb{}/{}/{}/{}/{} descriptor tables: the list before is short of a record, a word or a place for some "
        "entry; built whole (said once)",
        entries, records, words, at, count);
  }
};

std::pair<u32, std::vector<u32>> layout(Mix& m) {
  const u32 count = 1 + m.below(40);
  std::vector<u32> v;
  for (u32 k = 0; k < count; ++k) {
    if (m.below(4) != 0) {
      const u32 cls = m.below(4);
      v.push_back(k | cls << 16);
    }
  }
  if (m.below(3) == 0) std::reverse(v.begin(), v.end());
  return {count, std::move(v)};
}

shader::ResourceType kind_of(u32 n) {
  switch (n) {
    case 0: return shader::ResourceType::Srv;
    case 1: return shader::ResourceType::Uav;
    default: return shader::ResourceType::Cbv;
  }
}

void dump(const dr::State& st, bool compute, dr::At at) {
  const dr::Built& b = dr::built_ref(st, compute, at);
  std::string s = std::format(" m{} n{} c{}+{} o{} L{} p{} k{},{},{},{} r{} e[", b.made ? 1 : 0, b.count, b.chunk,
                              b.offset, b.owed, b.layout, b.prior ? 1 : 0, b.counts.moved, b.counts.buffers,
                              b.counts.textures, b.counts.objects, b.records.size());
  for (const u32 e : b.entries) s += std::format("{:x},", e);
  s += "] w[";
  for (const u32 w : b.words) s += std::format("{:x},", w);
  s += "] a[";
  for (const u16 a : b.at) s += std::format("{},", a);
  s += "] b[";
  for (const u16 k : b.bytes) s += std::format("{},", k);
  s += "] g[";
  for (const u64 o : b.owing) s += std::format("{:x},", o);
  s += "]";
  if (b.made && b.chunk != 0) {
    const usize at0 = (b.chunk / 0x10 - 1) * 64 + static_cast<usize>(b.offset / 4);
    s += " s[";
    for (usize i = 0; i < b.words.size(); ++i) s += std::format("{:x},", g_arena[at0 + i]);
    s += "]";
  }
  std::vector<std::pair<usize, u32>> views;
  for (const auto& [key, v] : st.list_views) views.emplace_back(static_cast<usize>(key.second), v);
  std::sort(views.begin(), views.end());
  s += " v[";
  for (const auto& [c, v] : views) s += std::format("{}:{},", c, v);
  s += "]";
  g_said += s;
}

void one_case(Mix& m) {
  const u64 base = reinterpret_cast<u64>(g_records.data());
  dr::State st;
  u64 part = m.below(3);
  u64 live = 1 + u64{m.below(3)};
  for (auto& slots : st.table_slots) slots.resize(3);
  if (m.below(2) == 1) st.built_pool.push_back(std::make_unique<dr::Built>());
  {
    const u32 epoch = m.below(6);
    const u32 few = m.below(4);
    const u32 singles = few == 0 ? m.below(2) : 16;
    const u64 named = m.next();
    std::array<u64, 3> writes{};
    for (u64& w : writes) w = m.below(3);
    auto l1 = layout(m);
    auto l2 = layout(m);
    auto l3 = layout(m);
    std::array<u32, 3> pl{};
    for (u32& p : pl) p = m.below(4);
    const u64 list = 1 + u64{m.below(2)};
    g.base = base;
    g.epoch = epoch;
    g.fail = 64;
    g.noscratch = false;
    g.singles_left = singles;
    g.singles_given = 0;
    g.named = named;
    g.writes = writes;
    g.layouts[0] = {0, {}};
    g.layouts[1] = std::move(l1);
    g.layouts[2] = std::move(l2);
    g.layouts[3] = std::move(l3);
    g.persistent_layout = pl;
    g.list = list;
    g.chunk = 0;
    g.used = 0;
  }
  for (usize i = 0; i < 64; ++i) {
    const u64 gen = m.below(3);
    g_records[i] = {gen, 0x1000 + i, 0, 0};
  }
  std::fill(std::begin(g_arena), std::end(g_arena), 0u);
  const u64 toff = m.below(8);
  const u64 table = base + toff * 32;
  const u64 endk = 8 + u64{m.below(56)};
  const bool odd = m.below(2) == 1;
  const u64 end = base + endk * 32 + (odd ? 7 : 0);
  const u32 first = 1000 + m.below(50);
  const bool staged_here = m.below(2) == 1;
  const usize heap_key = 0x77;
  dr::Counts now;
  now.moved = m.below(2);
  now.buffers = m.below(2);
  now.textures = m.below(2);
  now.objects = m.below(2);
  g_said += std::format(" t{} e{}{} f{} h{}", toff, endk, odd ? "+" : "", first, staged_here ? 1 : 0);
  const u32 binds = 1 + m.below(8);
  for (u32 b = 0; b < binds; ++b) {
    const u32 muts = m.below(4);
    for (u32 j = 0; j < muts; ++j) {
      const u32 what = m.below(13);
      g_said += std::format(" *{}", what);
      switch (what) {
        case 0: g.epoch += 1; break;
        case 1: now.moved += 1; break;
        case 2: now.buffers += 1; break;
        case 3: now.textures += 1; break;
        case 4: now.objects += 1; break;
        case 5: part += 1; break;
        case 6: g.list += 1; break;
        case 7: live += 1; break;
        case 8: {
          const usize i = static_cast<usize>(toff) + m.below(40);
          g_records[i][0] += 1;
          break;
        }
        case 9: {
          const usize i = m.below(3);
          g.writes[i] += 1;
          break;
        }
        case 10: {
          const usize id = 1 + static_cast<usize>(m.below(3));
          g.layouts[id] = layout(m);
          break;
        }
        case 11: {
          const u32 bit = m.below(64);
          g.named ^= u64{1} << bit;
          break;
        }
        default: {
          // Neo patch 0008 (#3844): a list whose records, words or places
          // came apart from its entries, then a new fill at its slot (so the
          // next bind there builds from it or whole, never stands on it).
          const bool c = m.below(2) == 1;
          const u32 a = m.below(5);
          dr::At ct{false, a};
          if (a >= 3) {
            const u32 i = m.below(3);
            ct = dr::At{true, i};
          }
          const u32 how = m.below(4);
          dr::Built& cb = *dr::built_mut(st, c, ct);
          switch (how) {
            case 0:
              if (!cb.records.empty()) cb.records.pop_back();
              break;
            case 1: cb.records.emplace_back(std::nullopt); break;
            case 2:
              if (!cb.words.empty()) cb.words.pop_back();
              break;
            default:
              if (!cb.at.empty()) cb.at.pop_back();
              break;
          }
          cb.prior = cb.made;
          cb.made = false;
          g_said += std::format(" ~{}{}{}{}", c ? 'c' : 'g', ct.persistent ? 'p' : 's', ct.index, how);
          break;
        }
      }
    }
    u64 fail = 64;
    if (m.below(10) == 0) fail = toff + m.below(40);
    const bool noscratch = m.below(12) == 0;
    g.fail = fail;
    g.noscratch = noscratch;
    const bool compute = m.below(2) == 1;
    const u32 a = m.below(5);
    dr::At at;
    dr::Described described;
    if (a < 3) {
      const u32 l = m.below(4);
      at = dr::At{false, a};
      described = dr::Described{dr::Described::Kind::Transient, l};
    } else {
      const u32 i = m.below(3);
      at = dr::At{true, i};
      described = dr::Described{dr::Described::Kind::Persistent, i};
    }
    const bool prior = m.below(3) == 0;
    const u32 nlen = m.below(42);
    std::vector<std::optional<shader::ResourceType>> named;
    u64 bits = 0;
    for (u32 k = 0; k < nlen; ++k) {
      if (m.below(2) == 1) {
        const u32 kind = m.below(3);
        named.emplace_back(kind_of(kind));
        bits |= u64{1} << k;
      } else {
        named.emplace_back(std::nullopt);
      }
    }
    if (m.below(4) == 0) {
      const u32 bit = m.below(64);
      bits |= u64{1} << bit;
    }
    std::vector<u64> bitv;
    if (m.below(8) != 0) bitv.push_back(bits);
    const u32 np = m.below(4);
    std::vector<u32> picks;
    for (u32 j = 0; j < np; ++j) picks.push_back(m.below(48));
    std::sort(picks.begin(), picks.end());
    picks.erase(std::unique(picks.begin(), picks.end()), picks.end());
    g_said += std::format(" #{}{}{}{}{}{}{}{} f{} r{}/{}/{}", b, compute ? 'c' : 'g', at.persistent ? 'p' : 's', at.index,
                          at.persistent ? 'P' : 'T', described.value, prior ? "!" : "", noscratch ? "x" : "", fail,
                          named.size(), bitv.empty() ? std::string("-") : std::format("{:x}", bitv[0]), picks.size());
    if (prior) {
      // A new fill at the slot (set_table): the list before is prior if it was made.
      dr::Built& pb = *dr::built_mut(st, compute, at);
      pb.prior = pb.made;
      pb.made = false;
    }
    // Neo patch 0008 (#3844): in half the binds the list at the slot, if made, has its records, words or places
    // broken and a new fill marked, so this bind builds from it (where it may) or whole.
    const u32 brk = m.below(8);
    if (brk < 4) {
      dr::Built& cb = *dr::built_mut(st, compute, at);
      if (cb.made) {
        switch (brk) {
          case 0:
            if (!cb.records.empty()) cb.records.pop_back();
            break;
          case 1: cb.records.emplace_back(std::nullopt); break;
          case 2:
            if (!cb.words.empty()) cb.words.pop_back();
            break;
          default:
            if (!cb.at.empty()) cb.at.pop_back();
            break;
        }
        cb.prior = true;
        cb.made = false;
        g_said += std::format(" ~{}", brk);
      }
    }
    const dr::Reads reads{named, bitv, picks};
    std::unique_ptr<dr::Built> lent = st.lent ? std::move(st.lent) : std::make_unique<dr::Built>();
    std::unique_ptr<dr::Built> built = std::exchange(dr::built_mut(st, compute, at), std::move(lent));
    SA sa{&st, heap_key, staged_here};
    dr::StandAt s;
    s.part = part;
    s.list = g.list;
    s.live = live;
    s.heap_key = heap_key;
    s.table = table;
    s.first = first;
    s.described = described;
    s.now = now;
    s.in_heap = dr::entries_to(end, table);
    s.title_null = 0x3ff;
    const bool stood = dr::stand_by(sa, s, reads, *built);
    st.lent = std::exchange(dr::built_mut(st, compute, at), std::move(built));
    g_said += std::format(" ={}", stood ? 1 : 0);
    dump(st, compute, at);
  }
}

}  // namespace

int gpu_draw_lists_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-draw-lists") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  Mix m{0x6a1d'57c3};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case(m);
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  return 0;
}
