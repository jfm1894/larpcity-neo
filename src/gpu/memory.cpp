// Title memory by address (memory.rs 40-812; gpu-host-g6). See memory.h.
#include "larp/gpu/memory.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <format>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace larp::gpu::memory {

namespace {

MemoryCalls g_calls = real_memory_calls();

const MemoryCalls& c() noexcept { return g_calls; }

constexpr auto RX = std::memory_order_relaxed;

void say(Level level, const std::string& text) {
  if (c().say != nullptr) c().say(level, text);
}

void name_buffer(ID3D12Resource* buffer, const std::string& text) {
  if (c().name != nullptr) c().name(buffer, text);
}

ID3D12Resource* res(const std::shared_ptr<void>& r) noexcept { return static_cast<ID3D12Resource*>(r.get()); }

// Per frame: numbers given back, pages left without a copy for want of a number (diagnostics).
std::atomic<u64> g_given_back{0};
std::atomic<u64> g_no_number{0};
// Copies let go because only this table still held them, since the start, and their bytes.
std::array<std::atomic<u64>, 2> g_orphans{};
// Per frame, what the lists of shaders that read title memory by address asked of the refreshes.
std::array<std::atomic<u64>, 5> g_whole{};
constexpr usize kWLists = 0;
constexpr usize kWRefreshed = 1;
constexpr usize kWIdle = 3;

// LARP_MEMORY_ORPHANS=1, read once (-1: not read yet).
std::atomic<int> g_orphans_on{-1};

bool orphans_let_go() {
  int on = g_orphans_on.load(RX);
  if (on < 0) {
    const char* v = std::getenv("LARP_MEMORY_ORPHANS");
    on = v != nullptr && std::string_view(v) == "1" ? 1 : 0;
    g_orphans_on.store(on, RX);
  }
  return on == 1;
}

// A numbered copy.
struct Numbered {
  ShadowRef shadow;
  // Which hand-out of its number this is (unique over the run).
  u64 id = 0;
  // The last frame something named one of its pages.
  u64 used = 0;
  // The directory pages that show it.
  std::vector<u32> pages;
  // Of a buffer of pieces: the section numbered, as its offset in the copy and its bytes.
  std::optional<std::pair<u64, u64>> section;

  // The title memory the number stands for: the copy's, or its section's.
  [[nodiscard]] std::pair<u64, u64> span() const {
    const auto [start, len] = shadow->span();
    return section ? std::pair<u64, u64>{start + section->first, section->second} : std::pair<u64, u64>{start, len};
  }
  [[nodiscard]] std::pair<usize, u64> key() const {
    return {reinterpret_cast<usize>(shadow.get()), section ? section->first : ~u64{0}};
  }
};

void c_used(Numbered& n, u64 now) { n.used = std::max(n.used, now); }

struct HeapRun {
  u32 base = 0;
  std::vector<u64> shown;
  u64 handed = 0;
};

// A host buffer, its mapping, its GPU address.
struct Buf {
  std::shared_ptr<void> buffer;
  u32* data = nullptr;
  u64 gpu = 0;
};

struct Memory {
  Buf directory;
  // CPU mirror of directory copy numbers only.
  std::vector<CopyNumber> copy_numbers;
  Buf faults;
  // Copy `n` is `copies[n - 1]`; none: a number given back, free for the next copy.
  std::vector<std::optional<Numbered>> copies;
  // Numbered copies by their copy's address and section (~0 for a whole copy).
  std::map<std::pair<usize, u64>, CopyNumber> by_shadow;
  // Zero-based copy indices given back, free.
  std::vector<CopyNumber> free;
  // Numbers handed out so far.
  u64 handed = 0;
  // Per host view heap (by address): its run.
  std::map<usize, HeapRun> heaps;
  u64 frame = ~u64{0};
  u64 now = 0;
  // Pages asked for this frame that are not the title's memory.
  std::set<u64> refused;

  static std::optional<Memory> make();
  const char* map(u64 address);
  [[nodiscard]] CopyNumber copy_number(u64 page) const { return copy_numbers[static_cast<usize>(page)]; }
  void fill(u64 page, CopyNumber n, u32 offset);
  void empty(u64 page);
  std::optional<usize> number();
  void give_back(usize n) { (void)take_back(n); }
  std::optional<Numbered> take_back(usize n);
  std::vector<ShadowRef> orphans();
  void take_faults();
  void name(u64 address) {
    (void)map(address);
    (void)map((address & ~(kCell - 1)) + kCell);
  }
};

std::mutex g_mu;
std::optional<Memory> g_memory;

// Lets the table go, its parts in the Rust's field order.
void drop_memory(std::optional<Memory>& m) {
  if (!m) return;
  m->directory.buffer.reset();
  m->copy_numbers = {};
  m->faults.buffer.reset();
  for (std::optional<Numbered>& n : m->copies) n.reset();
  m.reset();
}

std::optional<Memory> Memory::make() {
  if (c().has_host == nullptr || !c().has_host()) return std::nullopt;
  const auto make_buf = [](u64 dwords, const char* what) -> std::optional<Buf> {
    std::optional<Mapped> b = c().shared_buffer(dwords * 4);
    if (!b) return std::nullopt;
    name_buffer(res(b->buffer), std::format("title memory by address: {}", what));
    std::memset(b->data, 0, static_cast<usize>(dwords * 4));
    const u64 gpu = c().gpu_address(res(b->buffer));
    return Buf{std::move(b->buffer), reinterpret_cast<u32*>(b->data), gpu};
  };
  say(Level::Debug, "title memory by address: a shader reads or writes through raw addresses");
  const u64 dwords = u64{kMemoryPages} * 2;
  // The directory is in the card's memory where the host can map it there.
  std::optional<Buf> directory;
  if (std::optional<Mapped> b = c().card_mapped_buffer(dwords * 4)) {
    name_buffer(res(b->buffer), "title memory by address: directory, in the card's memory");
    std::memset(b->data, 0, static_cast<usize>(dwords * 4));
    const u64 gpu = c().gpu_address(res(b->buffer));
    say(Level::Debug, "title memory by address: the directory is in the card's memory");
    directory = Buf{std::move(b->buffer), reinterpret_cast<u32*>(b->data), gpu};
  } else {
    say(Level::Debug,
        "title memory by address: the host maps no buffer in the card's memory; the directory is in the PC's");
    directory = make_buf(dwords, "directory");
    if (!directory) return std::nullopt;
  }
  // The faults: in the PC's memory.
  std::optional<Buf> faults = make_buf(kMemoryFaults, "faults");
  if (!faults) return std::nullopt;
  std::optional<Memory> m(std::in_place);
  m->directory = std::move(*directory);
  m->copy_numbers.assign(kMemoryPages, 0);
  m->faults = std::move(*faults);
  m->frame = ~u64{0};
  m->now = c().frame();
  return m;
}

// Gives the page of `address` its copy, if it has none and the memory is the title's; why not (null: it has one).
const char* Memory::map(u64 address) {
  const u64 page = address / kPage;
  // The last entry stays empty: addresses past the directory read it.
  if (page >= u64{kMemoryPages} - 1) return "past the directory";
  const CopyNumber had = copy_number(page);
  if (had != 0) {
    if (usize{had} - 1 < copies.size() && copies[usize{had} - 1]) c_used(*copies[usize{had} - 1], now);
    return nullptr;
  }
  const u64 start = page * kPage;
  if (refused.contains(page)) return "not the title's memory";
  // A piece's address is no memory of the process's.
  if (!c().pieces_holds(start, kPage) && !c().committed(start, kPage)) {
    refused.insert(page);
    return "not the title's memory";
  }
  // The copy a root view at that address would get; a buffer that ends inside the page is passed over for what
  // holds all of it.
  const auto whole = [start](const ShadowRef& s) { return s && s->offset_in(start).has_value() && s->left(start) >= kPage; };
  ShadowRef shadow = c().find(start, 1);
  if (!whole(shadow)) shadow = nullptr;
  if (!shadow) {
    shadow = c().find(start, kPage);
    if (!whole(shadow)) shadow = nullptr;
  }
  if (!shadow) return "no copy holds the page";
  if (!c().writable(shadow)) return "its copy cannot be written by shaders";
  // A buffer of pieces: the section around the page.
  std::optional<std::pair<u64, u64>> section;
  if (shadow->pieces_buffer()) {
    const auto [first, len] = shadow->span();
    const u64 at = (start - first) / kSection * kSection;
    section = std::pair<u64, u64>{at, std::min(kSection, len - at)};
  }
  const std::pair<usize, u64> key{reinterpret_cast<usize>(shadow.get()), section ? section->first : ~u64{0}};
  usize n = 0;
  if (const auto it = by_shadow.find(key); it != by_shadow.end()) {
    n = usize{it->second};
  } else {
    const std::optional<usize> got = number();
    if (!got) {
      g_no_number.fetch_add(1, RX);
      static std::once_flag once;
      std::call_once(once, [] {
        say(Level::Warn, std::format("title memory by address: no number left for another copy (none given back: "
                                     "every numbered copy was named in the last frames); its pages read zeros "
                                     "COPIES={}",
                                     kCopies));
      });
      return "no number left for another copy";
    }
    n = *got;
    handed += 1;
    by_shadow.emplace(key, static_cast<CopyNumber>(n));
    // Every page the copy holds whole, not only the one asked for.
    std::vector<u32> pages;
    u64 first = 0;
    u64 len = 0;
    {
      const auto [f, l] = shadow->span();
      first = section ? f + section->first : f;
      len = section ? section->second : l;
    }
    u64 at = (first + kPage - 1) / kPage * kPage;
    while (at + kPage <= first + len && at / kPage < u64{kMemoryPages} - 1) {
      if (copy_number(at / kPage) == 0) {
        fill(at / kPage, static_cast<CopyNumber>(n + 1), static_cast<u32>(at - first));
        pages.push_back(static_cast<u32>(at / kPage));
      }
      at += kPage;
    }
    copies[n] = Numbered{shadow, handed, now, std::move(pages), section};
  }
  const u64 offset = shadow->offset_in(start).value_or(0) - (section ? section->first : 0);
  if (copy_number(page) == 0) {
    fill(page, static_cast<CopyNumber>(n + 1), static_cast<u32>(offset));
    if (n < copies.size() && copies[n]) copies[n]->pages.push_back(static_cast<u32>(page));
  }
  if (n < copies.size() && copies[n]) c_used(*copies[n], now);
  return nullptr;
}

// Fills directory entry `page`: the offset first, then the number.
void Memory::fill(u64 page, CopyNumber n, u32 offset) {
  const usize p = static_cast<usize>(page);
  copy_numbers[p] = n;
  volatile u32* entry = directory.data + p * 2;
  entry[1] = offset;
  std::atomic_thread_fence(std::memory_order_seq_cst);
  entry[0] = u32{n};
}

// Empties directory entry `page`: the number first.
void Memory::empty(u64 page) {
  const usize p = static_cast<usize>(page);
  copy_numbers[p] = 0;
  volatile u32* entry = directory.data + p * 2;
  entry[0] = 0;
  std::atomic_thread_fence(std::memory_order_seq_cst);
  entry[1] = 0;
}

// A free number (index into `copies`): a new one while there are, else one given back, else the one whose copy was
// named longest ago, if that was kIdleFrames or more ago.
std::optional<usize> Memory::number() {
  if (!free.empty()) {
    const CopyNumber n = free.back();
    free.pop_back();
    return usize{n};
  }
  if (copies.size() < kCopies) {
    copies.emplace_back();
    return copies.size() - 1;
  }
  std::optional<usize> best;
  u64 best_used = 0;
  for (usize n = 0; n < copies.size(); ++n) {
    if (!copies[n] || copies[n]->used + kIdleFrames > now) continue;
    if (!best || copies[n]->used < best_used) {
      best = n;
      best_used = copies[n]->used;
    }
  }
  if (!best) return std::nullopt;
  give_back(*best);
  if (free.empty()) return std::nullopt;
  const CopyNumber n = free.back();
  free.pop_back();
  return usize{n};
}

// Takes number `n` (an index) from its copy: its directory pages are emptied; the copy that had it.
std::optional<Numbered> Memory::take_back(usize n) {
  if (n >= copies.size() || !copies[n]) return std::nullopt;
  std::optional<Numbered> c = std::move(copies[n]);
  copies[n].reset();
  const CopyNumber number = static_cast<CopyNumber>(n + 1);
  for (const u32 page : c->pages) {
    if (copy_number(u64{page}) == number) empty(u64{page});
  }
  by_shadow.erase(c->key());
  free.push_back(static_cast<CopyNumber>(n));
  g_given_back.fetch_add(1, RX);
  return c;
}

// Takes the numbers from the copies only this table still holds and gives the copies to the caller.
std::vector<ShadowRef> Memory::orphans() {
  std::vector<usize> numbers;
  for (usize n = 0; n < copies.size(); ++n) {
    if (copies[n] && orphaned(static_cast<usize>(copies[n]->shadow.use_count()), copies[n]->used, now)) {
      numbers.push_back(n);
    }
  }
  std::vector<ShadowRef> gone;
  for (const usize n : numbers) {
    if (std::optional<Numbered> c = take_back(n)) gone.push_back(std::move(c->shadow));
  }
  if (!gone.empty()) {
    // No number was handed out, but the view heaps' slots of these show the null view from their next look on.
    handed += 1;
    g_orphans[0].fetch_add(gone.size(), RX);
    u64 bytes = 0;
    for (const ShadowRef& s : gone) bytes += s->span().second;
    g_orphans[1].fetch_add(bytes, RX);
  }
  return gone;
}

// The pages shaders found empty since the last frame: each gets its copy now.
void Memory::take_faults() {
  std::vector<u32> pages;
  for (usize i = 1; i < kMemoryFaults; ++i) {
    volatile u32* at = faults.data + i;
    const u32 page = *at;
    if (page != 0) {
      pages.push_back(page);
      *at = 0;
    }
  }
  if (!pages.empty()) {
    static std::atomic<u32> said{0};
    if (said.fetch_add(1, RX) < 50) {
      say(Level::Warn, std::format("title memory by address: shaders touched pages that had no copy (those accesses "
                                   "read 0 or were dropped); the copies are made now pages={} first={:#x}",
                                   pages.size(), u64{pages[0]} * kPage));
    }
  }
  for (const u32 page : pages) (void)map(u64{page} * kPage);
}

// What `orphans` gave, let go when this is destroyed: after the table's lock (declared before it).
struct LetGo {
  std::vector<ShadowRef> copies;
  LetGo() = default;
  LetGo(const LetGo&) = delete;
  LetGo& operator=(const LetGo&) = delete;
  ~LetGo() {
    for (ShadowRef& s : copies) c().retire(std::move(s));
  }
};

}  // namespace

void set_memory_calls(const MemoryCalls& calls) noexcept { g_calls = calls; }
const MemoryCalls& memory_calls() noexcept { return g_calls; }

std::array<u64, 6> held() {
  std::array<u64, 6> out{};
  {
    const std::lock_guard lock(g_mu);
    if (g_memory) {
      const u64 now = c().frame();
      for (const std::optional<Numbered>& n : g_memory->copies) {
        if (!n) continue;
        const u64 len = n->span().second;
        out[0] += 1;
        out[1] += len;
        if (n->used + kIdleFrames <= now) {
          out[2] += 1;
          out[3] += len;
        }
      }
    }
  }
  out[4] = g_orphans[0].load(RX);
  out[5] = g_orphans[1].load(RX);
  return out;
}

void forget_heap(const HostHeap* heap) {
  std::optional<HeapRun> gone;
  {
    const std::lock_guard lock(g_mu);
    if (g_memory) {
      if (const auto it = g_memory->heaps.find(reinterpret_cast<usize>(heap)); it != g_memory->heaps.end()) {
        gone = std::move(it->second);
        g_memory->heaps.erase(it);
      }
    }
  }
}

std::optional<Ready> ready(const HostList* list, const HostHeap* heap, std::span<const u64> addresses,
                           std::span<const u32> constants, bool writes) {
  // Declared before the table's lock: let go after it.
  LetGo let_go;
  const std::lock_guard lock(g_mu);
  if (!g_memory) g_memory = Memory::make();
  if (!g_memory) return std::nullopt;
  Memory& m = *g_memory;
  const u64 frame = c().frame();
  m.now = frame;
  if (m.frame != frame) {
    m.frame = frame;
    m.refused.clear();
    m.take_faults();
    if (orphans_let_go()) {
      std::vector<ShadowRef> gone = m.orphans();
      for (ShadowRef& s : gone) let_go.copies.push_back(std::move(s));
    }
  }
  for (const u64 address : addresses) m.name(address);
  // A title address in two constants (low dword, then bits 32 to 39), or in one in 256-byte units.
  for (usize i = 0; i < constants.size(); ++i) {
    const u32 k = constants[i];
    if (i + 1 < constants.size()) {
      const u32 high = constants[i + 1];
      if (high >= 1 && high <= 0xFF && k >= 0x1'0000) m.name(u64{k} | u64{high} << 32);
    }
    if (k >= 0x0100'0000) m.name(u64{k} << 8);
  }
  const usize key = reinterpret_cast<usize>(heap);
  if (!m.heaps.contains(key)) {
    // Held for the heap's life: not given back with a list's slots.
    const std::optional<u32> base = c().dynamic(heap, kCopies + 1);
    if (!base) return std::nullopt;
    c().null_raw_uav_at(heap, *base);
    m.heaps.emplace(key, HeapRun{*base, {}, 0});
  }
  const u64 handed = m.handed;
  HeapRun& run = m.heaps.at(key);
  if (run.handed != handed) {
    // Slots of numbers handed out (or given back) since: the copy that has the number now, or the null view.
    run.shown.resize(m.copies.size(), 0);
    for (usize n = 0; n < m.copies.size(); ++n) {
      const std::optional<Numbered>& cp = m.copies[n];
      const u64 id = cp ? cp->id : 0;
      if (run.shown[n] == id) continue;
      if (cp) {
        const u64 len = cp->span().second;
        const u64 at = cp->section ? cp->section->first : 0;
        c().raw_uav_at(heap, run.base + 1 + static_cast<u32>(n), res(cp->shadow->buffer), at, len);
      } else {
        c().null_raw_uav_at(heap, run.base + 1 + static_cast<u32>(n));
      }
      run.shown[n] = id;
    }
    run.handed = handed;
  }
  const u32 base = run.base;
  constexpr usize kRead = ~usize{0} - 0x6d;
  const bool first_read = c().first_use(list, kRead);
  // Each copy once per list, whichever list numbered it; not one nothing named in the last kIdleFrames frames.
  // Keys: bits 63 and 62 set, then the kind in bits 61..59.
  const auto key_of = [](usize kind, u64 value) -> usize {
    return usize{3} << 62 | kind << 59 | (static_cast<usize>(value) & ((usize{1} << 59) - 1));
  };
  struct Look {
    usize epoch;
    usize each;
    bool wanted;
  };
  const std::array<Look, 2> looks{Look{0, 2, true}, Look{1, 3, writes}};
  const u64 now = m.now;
  for (const Look& look : looks) {
    if (!look.wanted || !c().first_use(list, key_of(look.epoch, m.handed))) continue;
    const auto count = [](usize w, u64 bytes) {
      g_whole[w].fetch_add(1, RX);
      g_whole[w + 1].fetch_add(bytes, RX);
    };
    if (look.each == 2) g_whole[kWLists].fetch_add(1, RX);
    for (const std::optional<Numbered>& cp : m.copies) {
      if (!cp) continue;
      if (!c().first_use(list, key_of(look.each, cp->id))) continue;
      const auto [start, len] = cp->span();
      if (cp->used + kIdleFrames <= now) {
        if (look.each == 2) count(kWIdle, len);
        continue;
      }
      if (look.each == 2) {
        count(kWRefreshed, len);
        c().refresh(cp->shadow, list, start, len);
      } else if (c().uploaded(cp->shadow)) {
        // A buffer object the title made for the CPU to write and the GPU to read: not a write of it (counted).
        if (c().directory_declared != nullptr) c().directory_declared();
      } else {
        c().gpu_writes(cp->shadow, list, start, len);
      }
    }
  }
  if (first_read) {
    c().keep(list, res(m.directory.buffer));
    c().keep(list, res(m.faults.buffer));
  }
  return Ready{m.directory.gpu, m.faults.gpu, base};
}

namespace detail {

void reset() {
  std::optional<Memory> gone;
  {
    const std::lock_guard lock(g_mu);
    gone.swap(g_memory);
  }
  drop_memory(gone);
}

std::string dump(std::span<const HostHeap* const> heaps) {
  std::string t = "  d";
  const std::lock_guard lock(g_mu);
  if (!g_memory) return t + " none";
  const Memory& m = *g_memory;
  t += std::format(" h{} f{} now{} n{} r{} free", m.handed, static_cast<i64>(m.frame), m.now, m.copies.size(),
                   m.refused.size());
  for (const CopyNumber f : m.free) t += std::format(",{}", f);
  for (usize n = 0; n < m.copies.size(); ++n) {
    const std::optional<Numbered>& cp = m.copies[n];
    if (!cp) continue;
    u32 x = 0;
    for (const u32 p : cp->pages) x = std::rotl(x, 5) ^ p;
    std::string first = "-";
    if (!cp->pages.empty()) {
      const u32 p = cp->pages.front();
      first = std::format("{:x}:{}:{:x}", p, m.directory.data[usize{p} * 2], m.directory.data[usize{p} * 2 + 1]);
    }
    const std::string sec = cp->section ? std::format("{:x}/{:x}", cp->section->first, cp->section->second) : "-";
    t += std::format(" c{}=S{}#{}u{}p{}x{:x}s{}@{}", n, cp->shadow->id, cp->id, cp->used, cp->pages.size(), x, sec,
                     first);
  }
  for (usize i = 0; i < heaps.size(); ++i) {
    if (const auto it = m.heaps.find(reinterpret_cast<usize>(heaps[i])); it != m.heaps.end()) {
      u64 x = 0;
      for (const u64 v : it->second.shown) x = std::rotl(x, 7) ^ v;
      t += std::format(" H{}={}/{}/{}/{:x}", i, it->second.base, it->second.handed, it->second.shown.size(), x);
    }
  }
  usize left = 0;
  for (usize i = 0; i < kMemoryFaults; ++i) left += m.faults.data[i] != 0 ? 1 : 0;
  t += std::format(" fl{}", left);
  return t;
}

u32* faults_data() {
  const std::lock_guard lock(g_mu);
  return g_memory ? g_memory->faults.data : nullptr;
}

void reset_orphans_switch() { g_orphans_on.store(-1, RX); }

}  // namespace detail

}  // namespace larp::gpu::memory
