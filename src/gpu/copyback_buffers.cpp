// copyback/buffers.rs (larp-gpu 06c7b857), non-diagnostics code: see copyback.h.
#include <algorithm>
#include <map>
#include <shared_mutex>

#include "larp/gpu/copyback.h"
#include "larp/gpu/host_list.h"

namespace larp::gpu::copyback {

CopybackCalls real_copyback_calls() noexcept;  // copyback_buffers_win.cpp

#if !defined(_WIN32)
CopybackCalls real_copyback_calls() noexcept { return {}; }  // nothing to call: the module runs on Windows only
#endif

namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;

std::atomic<const CopybackCalls*> g_calls{nullptr};

const CopybackCalls& calls() noexcept { return copyback_calls(); }

// Said once (once!), and once per Case (once_by!): each site its own.
bool first_time(std::atomic<bool>& said) noexcept { return !said.exchange(true, kRelaxed); }
std::atomic<bool> g_once_make, g_once_item_pitch, g_once_item_copy;
std::array<std::atomic<bool>, kCases> g_once_parts, g_once_pitch;

// ----- Counts -----
constexpr usize ASKED = 0;  // + Case
constexpr usize AGAIN = ASKED + kCases;
constexpr usize MADE_BY = AGAIN + 1;              // + Case
constexpr usize MADE_BYTES_BY = MADE_BY + kCases;  // + Case
constexpr usize MADE = MADE_BYTES_BY + kCases;
constexpr usize MADE_BYTES = MADE + 1;
constexpr usize RELEASED = MADE + 2;
constexpr usize RELEASED_BYTES = MADE + 3;
constexpr usize REFUSED = MADE + 4;
constexpr usize PITCH_DIFFERS = MADE + 5;           // + Case
constexpr usize MORE_PARTS = PITCH_DIFFERS + kCases;  // + Case
constexpr usize ITEM_PITCH = MORE_PARTS + kCases;
constexpr usize COPIES_BY = ITEM_PITCH + 1;            // + Case
constexpr usize COPY_BYTES_BY = COPIES_BY + kCases;  // + Case
constexpr usize FIRST_COPIES = COPY_BYTES_BY + kCases;
constexpr usize RAN = FIRST_COPIES + 1;
constexpr usize LATENCY_FRAMES = FIRST_COPIES + 2;
constexpr usize LATENCY_MOST = FIRST_COPIES + 3;
constexpr usize NOT_RECORDED = FIRST_COPIES + 4;
constexpr usize ITEMS = FIRST_COPIES + 5;
constexpr usize ITEM_COPIES = FIRST_COPIES + 6;
constexpr usize ITEM_NOT_COPIED = FIRST_COPIES + 7;
constexpr usize ITEMS_FREED = FIRST_COPIES + 8;
constexpr usize N = FIRST_COPIES + 9;
static_assert(N == kBufferCounts);

std::array<std::atomic<u64>, N> g_ever{};

void add(usize i, u64 n) noexcept { g_ever[i].fetch_add(n, kRelaxed); }

usize at(Case c) noexcept { return static_cast<usize>(c); }

// A readback buffer of the layer's, mapped from its making to its release.
struct Block {
  ID3D12Resource* buffer = nullptr;
  usize data = 0;
  u64 size = 0;

  Block() noexcept = default;
  Block(ID3D12Resource* b, usize d, u64 s) noexcept : buffer(b), data(d), size(s) {}
  Block(Block&& o) noexcept : buffer(std::exchange(o.buffer, nullptr)), data(o.data), size(o.size) {}
  Block& operator=(Block&& o) noexcept {
    if (this != &o) {
      if (buffer != nullptr) calls().release(buffer);
      buffer = std::exchange(o.buffer, nullptr);
      data = o.data;
      size = o.size;
    }
    return *this;
  }
  Block(const Block&) = delete;
  Block& operator=(const Block&) = delete;
  ~Block() {
    if (buffer != nullptr) calls().release(buffer);
  }
};

// Block::make: a buffer of `size` bytes in the readback heap, mapped, zeroed; a committed buffer of its own.
std::optional<Block> make_block(u64 size) {
  if (!calls().host_present()) return std::nullopt;
  ID3D12Resource* const buffer = calls().create_readback(size);
  if (buffer == nullptr) {
    if (first_time(g_once_make))
      calls().warn(
          "readback buffers: none could be made for a texture the card writes and the CPU reads (said once)");
    return std::nullopt;
  }
  u8* const data = calls().map(buffer);
  if (data == nullptr) {
    calls().release(buffer);
    return std::nullopt;
  }
  calls().zero(data, static_cast<usize>(size));
  calls().committed(buffer);
  add(MADE, 1);
  add(MADE_BYTES, size);
  return Block(buffer, reinterpret_cast<usize>(data), size);
}

// The one place a buffer goes: retired once no submission in flight copies into it.
void release(Block block) {
  add(RELEASED, 1);
  add(RELEASED_BYTES, block.size);
  calls().retire(std::exchange(block.buffer, nullptr));
}

// A block of a Kept's buffer, its own reference taken (the Rust's k.buffer.clone()).
Block block_of(const Kept& k) {
  calls().add_ref(k.buffer);
  return Block(k.buffer, k.data, k.size);
}

struct ItemBlock {
  Block block;
  usize resource = 0;
  u32 subresource = 0;
  resource::PlacedFootprint footprint{};
  u32 rows = 0;
};

struct Kepts {
  std::map<usize, std::shared_ptr<Kept>> by_resource;
  // Asked for with a host copy already made, or owed a copy no list could take: copied behind the next submission.
  std::vector<Work> first;
  std::map<usize, ItemBlock> items;
};

std::shared_mutex g_lock;
Kepts g_kept;

}  // namespace

const CopybackCalls& copyback_calls() noexcept {
  if (const CopybackCalls* c = g_calls.load(std::memory_order_acquire)) return *c;
  static const CopybackCalls* const real = new CopybackCalls(real_copyback_calls());
  return *real;
}

void set_copyback_calls(const CopybackCalls& c) noexcept {
  const CopybackCalls r = real_copyback_calls();
  auto* t = new CopybackCalls(c);  // kept for the program's life: a reader may hold the old one
#define LARP_COPYBACK_FILL(e) \
  if (t->e == nullptr) t->e = r.e;
  LARP_COPYBACK_FILL(is_resource)
  LARP_COPYBACK_FILL(texture)
  LARP_COPYBACK_FILL(host_copy_made)
  LARP_COPYBACK_FILL(host_copy)
  LARP_COPYBACK_FILL(title_fills)
  LARP_COPYBACK_FILL(host_wrote)
  LARP_COPYBACK_FILL(host_present)
  LARP_COPYBACK_FILL(shape)
  LARP_COPYBACK_FILL(footprints)
  LARP_COPYBACK_FILL(create_readback)
  LARP_COPYBACK_FILL(map)
  LARP_COPYBACK_FILL(zero)
  LARP_COPYBACK_FILL(committed)
  LARP_COPYBACK_FILL(add_ref)
  LARP_COPYBACK_FILL(release)
  LARP_COPYBACK_FILL(retire)
  LARP_COPYBACK_FILL(copy_region)
  LARP_COPYBACK_FILL(frame_current)
  LARP_COPYBACK_FILL(copy_into_block)
  LARP_COPYBACK_FILL(warn)
  LARP_COPYBACK_FILL(debug)
#undef LARP_COPYBACK_FILL
  g_calls.store(t, std::memory_order_release);
}

Kept::~Kept() { calls().release(buffer); }

u64 ever(usize i) noexcept { return i < N ? g_ever[i].load(kRelaxed) : 0; }

// ----- A texture's buffer -----

namespace {

std::expected<usize, std::string_view> make_kept(usize resource, Case c) {
  if (!calls().is_resource(resource)) return std::unexpected("the texture's resource object is not one of the layer's");
  const std::optional<TextureFacts> desc = calls().texture(resource);
  if (!desc) return std::unexpected("the resource object is no texture, or one at a handle");
  constexpr u32 kDepth = 0x2;
  if ((desc->flags & kDepth) != 0 || desc->samples > 1) return std::unexpected("a depth or multisampled texture");
  // A host copy made before the ask may hold a write sent before it.
  std::shared_ptr<resource::HostTexture> before = calls().host_copy_made(resource);
  std::shared_ptr<resource::HostTexture> copy = before ? before : calls().host_copy(resource);
  if (!copy) return std::unexpected("no host copy of the texture");
  if (!calls().host_present()) return std::unexpected("no host");
  const CopyShape d = calls().shape(*copy);
  const u32 parts = std::max(d.mips, 1u) * (d.volume ? 1u : std::max(d.depth_or_array, 1u));
  if (parts > 1) {
    add(MORE_PARTS + at(c), 1);
    if (first_time(g_once_parts[at(c)]))
      calls().warn(
          "a texture the card writes and the CPU reads has more than one subresource: its first alone is copied");
  }
  const Footprints f = calls().footprints(*copy, 0);
  const resource::PlacedFootprint footprint = f.footprint;
  if (f.total == 0 || f.total == ~u64{0}) return std::unexpected("no copyable footprint");
  // Every row whole, the last's padding included.
  const u64 total = std::max(f.total, u64{footprint.row_pitch} * u64{f.rows} * u64{std::max(footprint.depth, 1u)});
  if (desc->console != std::optional<std::pair<bool, u64>>(std::pair<bool, u64>(true, footprint.row_pitch))) {
    add(PITCH_DIFFERS + at(c), 1);
    if (first_time(g_once_pitch[at(c)]))
      calls().warn(
          "a texture the card writes and the CPU reads is not in the plain layout with rows at its buffer's pitch "
          "(console: plain, row pitch): its readers find texels elsewhere than the console's");
  }
  std::optional<Block> block = make_block(total);
  if (!block) return std::unexpected("no read-back buffer");
  auto k = std::make_shared<Kept>(c, std::exchange(block->buffer, nullptr), block->data, block->size, footprint);
  const usize data = k->data;
  {
    std::unique_lock lock(g_lock);
    if (const auto other = g_kept.by_resource.find(resource); other != g_kept.by_resource.end()) {
      // Asked for on two threads at once: the first made stands.
      const usize first = other->second->data;
      lock.unlock();
      release(block_of(*k));
      return first;
    }
    g_kept.by_resource.emplace(resource, k);
    if (before) g_kept.first.emplace_back(k, copy);
  }
  add(MADE_BY + at(c), 1);
  add(MADE_BYTES_BY + at(c), total);
  calls().debug("readback buffers: made for a texture the card writes and the CPU reads");
  return data;
}

}  // namespace

std::expected<usize, std::string_view> texture_buffer(usize resource, Case c) {
  add(ASKED + at(c), 1);
  {
    std::shared_lock lock(g_lock);
    if (const auto k = g_kept.by_resource.find(resource); k != g_kept.by_resource.end()) {
      add(AGAIN, 1);
      return k->second->data;
    }
  }
  auto made = make_kept(resource, c);
  if (!made) add(REFUSED, 1);
  return made;
}

void forget(usize resource) {
  {
    std::shared_lock lock(g_lock);
    if (!g_kept.by_resource.contains(resource)) return;
  }
  std::shared_ptr<Kept> k;
  {
    std::unique_lock lock(g_lock);
    const auto it = g_kept.by_resource.find(resource);
    if (it == g_kept.by_resource.end()) return;
    k = std::move(it->second);
    g_kept.by_resource.erase(it);
    std::erase_if(g_kept.first, [&](const Work& f) { return f.first == k; });
  }
  release(block_of(*k));
}

std::vector<Work> written_from(
    std::span<const std::vector<std::pair<usize, std::shared_ptr<resource::HostTexture>>>> wrote) {
  std::vector<Work> work;
  bool any_first = false;
  {
    std::shared_lock lock(g_lock);
    if (g_kept.by_resource.empty()) return work;
    for (const auto& run : wrote) {
      for (const auto& [resource, copy] : run) {
        const auto k = g_kept.by_resource.find(resource);
        if (k != g_kept.by_resource.end() &&
            std::none_of(work.begin(), work.end(), [&](const Work& w) { return w.first == k->second; }))
          work.emplace_back(k->second, copy);
      }
    }
    any_first = !g_kept.first.empty();
  }
  if (any_first) {
    std::vector<Work> first;
    {
      std::unique_lock lock(g_lock);
      first = std::exchange(g_kept.first, {});
    }
    std::erase_if(first, [&](const Work& f) {
      return std::any_of(work.begin(), work.end(), [&](const Work& w) { return w.first == f.first; });
    });
    add(FIRST_COPIES, first.size());
    for (Work& f : first) work.push_back(std::move(f));
  }
  return work;
}

std::vector<Work> written(std::span<const list::HostList* const> runs) {
  std::vector<std::vector<std::pair<usize, std::shared_ptr<resource::HostTexture>>>> wrote;
  wrote.reserve(runs.size());
  for (const list::HostList* run : runs) wrote.push_back(run->wrote());
  return written_from(wrote);
}

void record(ID3D12GraphicsCommandList* list, std::span<const Work> work) {
  for (const auto& [k, copy] : work) calls().copy_region(list, k->buffer, k->footprint, copy->texture);
}

void sent(std::span<const Work> work, u64 frame) {
  for (const auto& [k, copy] : work) {
    add(COPIES_BY + at(k->case_), 1);
    add(COPY_BYTES_BY + at(k->case_), k->size);
    std::scoped_lock lock(k->in_air_lock);
    k->in_air.push_back(frame);
  }
}

void not_recorded(std::span<const Work> work) {
  add(NOT_RECORDED, work.size());
  std::unique_lock lock(g_lock);
  for (const auto& [k, copy] : work) {
    const bool live = std::any_of(g_kept.by_resource.begin(), g_kept.by_resource.end(),
                                  [&](const auto& e) { return e.second == k; });
    const bool owed = std::any_of(g_kept.first.begin(), g_kept.first.end(), [&](const Work& f) { return f.first == k; });
    if (live && !owed) g_kept.first.emplace_back(k, copy);
  }
}

void ran(Kept& k, u64 frame) {
  {
    std::scoped_lock lock(k.in_air_lock);
    if (!k.in_air.empty()) k.in_air.pop_front();
  }
  k.ran_sent.store(frame + 1, kRelaxed);
  const u64 now = calls().frame_current();
  const u64 waited = now > frame ? now - frame : 0;
  add(RAN, 1);
  add(LATENCY_FRAMES, waited);
  u64 most = g_ever[LATENCY_MOST].load(kRelaxed);
  while (most < waited && !g_ever[LATENCY_MOST].compare_exchange_weak(most, waited, kRelaxed)) {
  }
}

// ----- An item's block -----

bool card_written(usize resource) {
  if (!calls().is_resource(resource)) return false;
  const std::optional<TextureFacts> desc = calls().texture(resource);
  if (!desc) return false;
  constexpr u32 kDepth = 0x2;
  return (desc->flags & kDepth) == 0 && desc->samples <= 1 &&
         (!calls().title_fills(resource) || calls().host_wrote(resource)) && calls().host_copy(resource) != nullptr;
}

std::expected<usize, std::string_view> item_block(usize resource, u32 level, u32 slice, u32 pitch, u32 size) {
  const std::shared_ptr<resource::HostTexture> copy = calls().host_copy(resource);
  if (!copy) return std::unexpected("no host copy of the texture");
  if (!calls().host_present()) return std::unexpected("no host");
  const CopyShape d = calls().shape(*copy);
  const u32 mips = std::max(d.mips, 1u);
  const u32 subresource = d.volume ? level : level + slice * mips;
  const Footprints f = calls().footprints(*copy, subresource);
  resource::PlacedFootprint footprint = f.footprint;
  const u32 rows = f.rows;
  if (footprint.row_pitch == 0 || rows == 0) return std::unexpected("no copyable footprint of the item's level");
  constexpr u32 kPitchAlignment = 256;  // D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
  if (pitch >= footprint.row_pitch && pitch % kPitchAlignment == 0) {
    footprint.row_pitch = pitch;
  } else {
    add(ITEM_PITCH, 1);
    if (first_time(g_once_item_pitch))
      calls().warn(
          "a readback item's row pitch is not one the host's copy can write: its block's rows are at the host's");
  }
  const u64 bytes = u64{footprint.row_pitch} * u64{rows} * u64{std::max(footprint.depth, 1u)};
  std::optional<Block> block = make_block(std::max(bytes, u64{size}));
  if (!block) return std::unexpected("no read-back buffer");
  const usize data = block->data;
  add(MADE_BY + at(Case::Item), 1);
  add(MADE_BYTES_BY + at(Case::Item), block->size);
  add(ITEMS, 1);
  std::unique_lock lock(g_lock);
  // HashMap::insert: an old block at the same address (none while ours are live) is let go.
  g_kept.items.insert_or_assign(data, ItemBlock{std::move(*block), resource, subresource, footprint, rows});
  return data;
}

bool item_copy(usize list, usize block) {
  Block buffer;
  usize resource = 0;
  u32 subresource = 0;
  resource::PlacedFootprint footprint{};
  u32 rows = 0;
  {
    std::shared_lock lock(g_lock);
    const auto b = g_kept.items.find(block);
    if (b == g_kept.items.end()) return false;
    calls().add_ref(b->second.block.buffer);
    buffer = Block(b->second.block.buffer, 0, 0);
    resource = b->second.resource;
    subresource = b->second.subresource;
    footprint = b->second.footprint;
    rows = b->second.rows;
  }
  if (calls().copy_into_block(list, resource, subresource, buffer.buffer, footprint)) {
    add(ITEM_COPIES, 1);
    add(COPIES_BY + at(Case::Item), 1);
    add(COPY_BYTES_BY + at(Case::Item), u64{footprint.row_pitch} * u64{rows});
  } else {
    add(ITEM_NOT_COPIED, 1);
    if (first_time(g_once_item_copy)) calls().warn("a readback item's copy into its block was not recorded");
  }
  return true;
}

bool item_free(usize block) {
  ItemBlock b;
  {
    std::unique_lock lock(g_lock);
    const auto it = g_kept.items.find(block);
    if (it == g_kept.items.end()) return false;
    b = std::move(it->second);
    g_kept.items.erase(it);
  }
  add(ITEMS_FREED, 1);
  release(std::move(b.block));
  return true;
}

void detail::reset_buffers() {
  Kepts old;
  {
    std::unique_lock lock(g_lock);
    old = std::move(g_kept);
    g_kept = Kepts{};
  }
  while (!old.by_resource.empty()) old.by_resource.erase(old.by_resource.begin());
  for (Work& f : old.first) f = Work{};
  old.first.clear();
  while (!old.items.empty()) old.items.erase(old.items.begin());
}

}  // namespace larp::gpu::copyback
