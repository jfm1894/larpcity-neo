// copyback.rs (larp-gpu 06c7b857), non-diagnostics code: the read Maps of textures the card writes (mapped), the
// list behind a submission that copies them and the readback objects back (behind), the copies' runs (ran), and
// install(). See copyback.h. Every call outside the module is a CopiesCalls entry (real ones in copyback_win.cpp).
#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>

#include "larp/gpu/copyback.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

namespace larp::gpu::copyback {

CopiesCalls real_copies_calls() noexcept;  // copyback_win.cpp

#if !defined(_WIN32)
CopiesCalls real_copies_calls() noexcept { return {}; }  // nothing to call: the module runs on Windows only
#endif

namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;

std::atomic<const CopiesCalls*> g_calls{nullptr};

const CopiesCalls& calls() noexcept { return copies_calls(); }

// Said once (once!): each site its own.
bool first_time(std::atomic<bool>& said) noexcept { return !said.exchange(true, kRelaxed); }
std::atomic<bool> g_once_offset, g_once_refused;

// ----- Counts -----

// Texture Maps seen (mapped): of a read lock of a texture the host writes or wrote; of a read lock of one the title
// fills that the host never wrote (left alone); of a lock that may write; whose out pointer is not a lock of
// tex_lock's for this resource. Read Maps of a texture the host writes or wrote: answered with its readback buffer;
// with title memory, as the buffer was refused, or as the lock's offset of the subresource is not 0. 7-9: the
// diagnostics check's.
constexpr usize kMapRead = 0;
constexpr usize kMapReadTitle = 1;
constexpr usize kMapWrite = 2;
constexpr usize kMapNoLock = 3;
constexpr usize kMapBuffer = 4;
constexpr usize kMapRefused = 5;
constexpr usize kMapOffset = 6;
constexpr usize N = kMapCounts;

std::array<std::atomic<u64>, N> g_ever{};

void add(usize i, u64 n) { g_ever[i].fetch_add(n, kRelaxed); }

usize le_usize(const u8* bytes) {
  usize v = 0;
  std::memcpy(&v, bytes, sizeof v);  // little-endian target
  return v;
}

// Whether the Arc in `items[index]` (its host copy) is the first occurrence of that allocation.
bool first_pointer(std::span<const Work> items, usize index) {
  const resource::HostTexture* const current = items[index].second.get();
  return std::none_of(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(index),
                      [&](const Work& item) { return item.second.get() == current; });
}

// The mode of the title's lock this Map of texture `resource` serves, if `out` is that lock. tex_lock 0x145121690
// maps a texture with Map (sub 0, the subresource's range, out = the lock itself), so `out` is a rage_tex_lock whose
// +0x30 is the title's texture, whose +0x20 is this resource, and whose +0x3C is the mode the caller set (1 read, 2
// write, 3 read-write, 4 discard, 5 no-overwrite). Anything else has no mode here.
std::optional<u8> lock_mode(resource::This resource, u8** out) {
  const CopiesCalls& c = calls();
  std::array<u8, 64> lock{};
  if (out == nullptr || !c.read_title(reinterpret_cast<usize>(out), lock)) return std::nullopt;
  const usize object = le_usize(&lock[0x30]);
  if (object == 0) return std::nullopt;
  std::array<u8, 8> d3d{};
  if (!c.read_title(object + 0x20, d3d) || le_usize(d3d.data()) != reinterpret_cast<usize>(resource)) {
    return std::nullopt;
  }
  return lock[0x3C];
}

}  // namespace

const CopiesCalls& copies_calls() noexcept {
  if (const CopiesCalls* c = g_calls.load(std::memory_order_acquire)) return *c;
  static const CopiesCalls* const real = new CopiesCalls(real_copies_calls());
  return *real;
}

void set_copies_calls(const CopiesCalls& c) noexcept {
  const CopiesCalls r = real_copies_calls();
  auto* t = new CopiesCalls(c);  // kept for the program's life: a reader may hold the old one
#define LARP_COPIES_FILL(e) \
  if (t->e == nullptr) t->e = r.e;
  LARP_COPIES_FILL(read_title)
  LARP_COPIES_FILL(title_fills)
  LARP_COPIES_FILL(host_wrote)
  LARP_COPIES_FILL(texture_buffer)
  LARP_COPIES_FILL(written)
  LARP_COPIES_FILL(record)
  LARP_COPIES_FILL(not_recorded)
  LARP_COPIES_FILL(sent)
  LARP_COPIES_FILL(ran)
  LARP_COPIES_FILL(copies)
  LARP_COPIES_FILL(readbacks_record)
  LARP_COPIES_FILL(readbacks_not_recorded)
  LARP_COPIES_FILL(readbacks_recorded)
  LARP_COPIES_FILL(frame_current)
  LARP_COPIES_FILL(bracket)
  LARP_COPIES_FILL(record_textures)
  LARP_COPIES_FILL(record_behind)
  LARP_COPIES_FILL(warn)
#undef LARP_COPIES_FILL
  g_calls.store(t, std::memory_order_release);
}

u64 map_ever(usize i) noexcept { return i < N ? g_ever[i].load(kRelaxed) : 0; }

// ----- Read Maps -----

std::optional<u8*> mapped(resource::This resource, const void* read, u8** out) {
  const CopiesCalls& c = calls();
  constexpr u8 kRead = 1;
  const std::optional<u8> mode = lock_mode(resource, out);
  if (!mode) {
    add(kMapNoLock, 1);
    return std::nullopt;
  }
  if (*mode != kRead) {
    add(kMapWrite, 1);
    return std::nullopt;
  }
  if (c.title_fills(resource) && !c.host_wrote(resource)) {
    add(kMapReadTitle, 1);
    return std::nullopt;
  }
  add(kMapRead, 1);
  // The read range's start (D3D12_RANGE::Begin): the offset the title adds to the answer.
  std::array<u8, 8> begin{};
  const usize offset =
      read == nullptr || !c.read_title(reinterpret_cast<usize>(read), begin) ? 0 : le_usize(begin.data());
  if (offset != 0) {
    add(kMapOffset, 1);
    if (first_time(g_once_offset)) {
      c.warn("a read Map of a texture the card writes adds an offset to its answer: answered with title memory, "
             "which holds no copy of the card's");
    }
    return std::nullopt;
  }
  const std::expected<usize, std::string_view> buffer =
      c.texture_buffer(reinterpret_cast<usize>(resource), Case::ReadMap);
  if (buffer) {
    add(kMapBuffer, 1);
    return reinterpret_cast<u8*>(*buffer);
  }
  add(kMapRefused, 1);
  if (first_time(g_once_refused)) {
    c.warn("a read Map of a texture the card writes has no readback buffer: answered with title memory, which "
           "holds no copy of the card's");
  }
  return std::nullopt;
}

// ----- The copies -----

ID3D12GraphicsCommandList* behind(std::span<const list::HostList* const> runs, u64 number,
                                  std::vector<usize>& moved) {
  const CopiesCalls& c = calls();
  if (runs.empty()) return nullptr;
  const list::HostList* const last = runs.back();
  // The textures read through a buffer that the runs' lists wrote.
  std::vector<Work> kept = c.written(runs);
  // The readback objects the runs' lists wrote.
  std::vector<readbacks::Copy> buffer_copies = c.copies(runs, number);
  if (kept.empty() && buffer_copies.empty()) return nullptr;
  const u64 frame = c.frame_current();
  // Every host texture copied, once. Behind the runs' lists each is in the layouts they leave it in: taken to where
  // a copy reads it, where those do not hold that, and back.
  std::vector<barriers::Texture> to;
  std::vector<barriers::Texture> from;
  for (usize i = 0; i < kept.size(); ++i) {
    if (!first_pointer(kept, i)) continue;
    const std::shared_ptr<resource::HostTexture>& copy = kept[i].second;
    auto [there, back] = c.bracket(*copy, barriers::kAccessCopySource);
    if (!there.empty()) moved.push_back(reinterpret_cast<usize>(copy.get()));
    to.insert(to.end(), there.begin(), there.end());
    from.insert(from.end(), back.begin(), back.end());
  }
  ID3D12GraphicsCommandList* const list = c.record_behind(*last, [&](ID3D12GraphicsCommandList* l) {
    // The textures are live (the runs and the work hold them).
    c.record_textures(l, to);
    c.record(l, kept);
    c.record_textures(l, from);
    c.readbacks_record(l, buffer_copies);
  });
  if (list == nullptr) {
    c.not_recorded(kept);
    c.readbacks_not_recorded(buffer_copies);
    return nullptr;
  }
  c.readbacks_recorded(last, std::move(buffer_copies), frame);
  c.sent(kept, frame);
  if (!kept.empty()) {
    std::vector<Back> backs;
    backs.reserve(kept.size());
    for (Work& w : kept) {
      backs.push_back(Back{std::move(w.first), frame});
      w.second.reset();  // as the Rust's into_iter drops it
    }
    if (c.defer_texture_backs != nullptr) c.defer_texture_backs(*last, std::move(backs));
  }
  return list;
}

void ran(std::vector<Back> backs) {
  const CopiesCalls& c = calls();
  for (Back& b : backs) {
    const std::shared_ptr<Kept> k = std::move(b.kept);  // let go at each turn, as the Rust's
    c.ran(*k, b.frame);
  }
}

// ----- In the tables that ask it -----

void install() noexcept {
  {
    resource::ResourceHooks h = resource::resource_hooks();
    h.copyback_buffers_forget = [](usize r) { forget(r); };
    h.copyback_mapped = [](resource::This r, const void* read, u8** out) -> u8* {
      return mapped(r, read, out).value_or(nullptr);
    };
    resource::set_resource_hooks(h);
  }
  {
    shadow::LookupHooks h = shadow::lookup_hooks();
    h.readback_of = [](usize start, usize len) -> std::shared_ptr<void> { return readbacks::of(start, len); };
    h.readback_copy_made = [](const std::shared_ptr<void>& rb, const shadow::ShadowRef& copy) {
      if (rb) readbacks::copy_made(*static_cast<readbacks::Readback*>(rb.get()), copy);
    };
    h.readback_sent_up = [](const std::shared_ptr<void>& rb, std::span<const u8> bytes) {
      if (rb) readbacks::sent_up(*static_cast<readbacks::Readback*>(rb.get()), bytes);
    };
    shadow::set_lookup_hooks(h);
  }
}

}  // namespace larp::gpu::copyback
