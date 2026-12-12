// Port of larp-gpu sparse.rs (rel-src 06c7b857): see gpu/sparse.h.
#include "larp/gpu/sparse.h"

#include <algorithm>
#include <atomic>
#include <format>
#include <limits>
#include <mutex>

#include "larp/core/log.h"

namespace larp::gpu::sparse {

namespace {

constexpr std::string_view kModule = "larp_gpu::sparse";
constexpr auto kRelaxed = std::memory_order_relaxed;
// E_NOTIMPL, what an unset create_reserved answers.
constexpr i32 kNotImpl = static_cast<i32>(0x80004001u);

SparseCalls g_calls;

std::mutex g_lock;
detail::Registry g_registry;

// Whether send() has work: set under the registry's lock, read without it.
std::atomic<bool> g_pending{false};
// The device's tiled resources tier, asked once (-1: not yet).
std::atomic<i32> g_tier{-1};

// Per Class: reserved buffers alive, their bytes, bytes of chunks with memory, chunks mapped; buffers made whole in
// place of reserved ones and spans refused for want of heap memory, since the start; chunks mapped and unmapped since
// the last report.
std::atomic<u64> g_buffers[kClasses] = {};
std::atomic<u64> g_reserved[kClasses] = {};
std::atomic<u64> g_held[kClasses] = {};
std::atomic<u64> g_mapped[kClasses] = {};
std::atomic<u64> g_whole[kClasses] = {};
std::atomic<u64> g_refused[kClasses] = {};
std::atomic<u64> g_maps[kClasses] = {};
std::atomic<u64> g_unmaps[kClasses] = {};

std::atomic<bool> g_said_create{false};
std::atomic<bool> g_said_refused{false};

constexpr usize index(Class c) noexcept { return static_cast<usize>(c); }

void say(bool warn, const std::string& text) {
  if (g_calls.log) {
    g_calls.log(warn, text);
  } else {
    log_text(warn ? Level::Warn : Level::Info, kModule, text);
  }
}

bool host_present() { return g_calls.host_present && g_calls.host_present(); }

u64 now_us() { return g_calls.now_us ? g_calls.now_us() : 0; }

// The device's tiled resources tier (0 where it is not known).
i32 tier() {
  const i32 known = g_tier.load(kRelaxed);
  if (known >= 0) return known;
  const std::optional<i32> asked = g_calls.tiled_resources_tier ? g_calls.tiled_resources_tier() : std::nullopt;
  i32 tier = asked ? *asked : 0;
  // LARP_RT_WHOLE: the buffers are made whole whatever the device has, for a frame capture. LARP_WINE_NO_SPARSE
  // (on by default under Wine; =0 turns it off): no reserved buffers (a GPU VA mapping crash under Wine's sparse
  // binding at every chunk map/unmap). Whole buffers take no such path.
  const std::optional<std::string> value = g_calls.env ? g_calls.env("LARP_WINE_NO_SPARSE") : std::nullopt;
  const bool no_sparse = value ? *value != "0" : (g_calls.on_wine && g_calls.on_wine());
  if (tier >= kTier1 && no_sparse) {
    say(true, std::format("LARP_WINE_NO_SPARSE: no reserved buffers (NVIDIA GPU VA mapping crash under Wine); ray "
                          "tracing's structure memory, positions' pool and streamed geometry's buffers are made whole "
                          "(LARP_WINE_NO_SPARSE=0 to undo) tier={}",
                          tier));
    tier = 0;
    g_tier.store(tier, kRelaxed);
    return tier;
  }
  if (tier >= kTier1 && g_calls.switch_on && g_calls.switch_on("LARP_RT_WHOLE")) {
    say(false, std::format("LARP_RT_WHOLE: ray tracing's structure memory and positions' pool are made whole "
                           "although the host device has tiled resources tier={}",
                           tier));
    tier = 0;
    g_tier.store(tier, kRelaxed);
    return tier;
  }
  g_tier.store(tier, kRelaxed);
  if (tier < kTier1) {
    say(true, std::format("no tiled resources on the host device: ray tracing's structure memory and positions' pool "
                          "and the buffers of streamed geometry are made whole tier={}",
                          tier));
  } else {
    say(false, std::format("tiled resources on the host device: ray tracing's structure memory and positions' pool "
                           "are reserved buffers, mapped where they are used; the buffers of streamed geometry too "
                           "from tier 2 tier={}",
                           tier));
  }
  return tier;
}

// Chunks `first` to `last` of buffer `id` count a user less (under the registry's lock). One left with none gives
// its piece back if it is not mapped (nothing on a queue maps it), else stands idle from now.
void release(detail::Registry& r, u64 id, u32 first, u32 last) {
  const auto found = r.buffers.find(id);
  if (found == r.buffers.end()) return;
  detail::Entry& entry = found->second;
  const u64 now = now_us();
  for (u64 c64 = first; c64 <= last; ++c64) {
    const u32 c = static_cast<u32>(c64);
    const auto k = entry.chunks.find(c);
    if (k == entry.chunks.end()) continue;
    k->second.users = k->second.users > 0 ? k->second.users - 1 : 0;
    if (k->second.users > 0) continue;
    if (k->second.mapped) {
      k->second.idle_at = now;
      r.idle.emplace_back(now, id, c);
      g_pending.store(true, std::memory_order_release);
    } else {
      entry.chunks.erase(k);
      r.to_map.erase({id, c});
      g_held[index(entry.cls)].fetch_sub(entry.chunk, kRelaxed);
    }
  }
}

// A mapping to send: tiles of `resource` from `tile`, `tiles` of them, to a heap's tiles from the `offset`th of
// `heap`, or to NULL (no heap).
struct Op {
  HostRef resource;
  u32 tile = 0;
  u32 tiles = 0;
  bool has_heap = false;
  void* heap = nullptr;
  u32 offset = 0;
};

// `ops` on `queue`: one UpdateTileMappings a buffer and heap (to NULL: a buffer).
void update(void* queue, std::vector<Op>& ops) {
  const auto key = [](const Op& o) {
    return std::pair{reinterpret_cast<usize>(o.resource.get()), o.has_heap ? reinterpret_cast<usize>(o.heap) : usize{0}};
  };
  std::stable_sort(ops.begin(), ops.end(), [&](const Op& a, const Op& b) { return key(a) < key(b); });
  usize at = 0;
  while (at < ops.size()) {
    usize end = at + 1;
    while (end < ops.size() && key(ops[end - 1]) == key(ops[end])) ++end;
    std::vector<u32> xs, sizes, flags, offsets, counts;
    for (usize i = at; i < end; ++i) {
      const Op& o = ops[i];
      xs.push_back(o.tile);
      sizes.push_back(o.tiles);
      flags.push_back(o.has_heap ? kRangeNone : kRangeNull);
      offsets.push_back(o.has_heap ? o.offset : 0);
      counts.push_back(o.tiles);
    }
    if (g_calls.update_tile_mappings) {
      g_calls.update_tile_mappings(queue, ops[at].resource.get(), xs, sizes, ops[at].has_heap ? ops[at].heap : nullptr,
                                   flags, offsets, counts);
    }
    at = end;
  }
}

// What an unset retire does: the buffers let go, then the pieces, each in its order.
void let_go(std::vector<HostRef>& ended, std::vector<Piece>& back) {
  for (HostRef& e : ended) e.reset();
  for (Piece& p : back) p.held.reset();
}

}  // namespace

const SparseCalls& sparse_calls() noexcept { return g_calls; }
void set_sparse_calls(const SparseCalls& calls) noexcept { g_calls = calls; }

void whole(Class c) noexcept { g_whole[index(c)].fetch_add(1, kRelaxed); }

std::optional<u64> round_up_to_chunk(u64 size, u64 chunk) noexcept {
  if (chunk == 0) return std::nullopt;
  size = std::max<u64>(size, 1);
  const u64 remainder = size % chunk;
  if (remainder == 0) return size;
  const u64 add = chunk - remainder;
  if (size > std::numeric_limits<u64>::max() - add) return std::nullopt;
  return size + add;
}

std::optional<std::pair<u32, u32>> span_chunks(u64 width, u64 chunk, u64 at, u64 len) noexcept {
  if (chunk == 0 || at >= width) return std::nullopt;
  // A zero-length use still holds the byte at `at`. Saturation makes an oversized range cover the remaining buffer
  // instead of wrapping back to an earlier chunk.
  const u64 n = std::max<u64>(len, 1);
  const u64 sum = at > std::numeric_limits<u64>::max() - n ? std::numeric_limits<u64>::max() : at + n;
  const u64 end = std::min(sum, width);
  return std::pair{static_cast<u32>(at / chunk), static_cast<u32>((end - 1) / chunk)};
}

std::shared_ptr<Sparse> Sparse::make(u64 size, u64 chunk, u32 state, Class c) {
  if (!host_present()) return nullptr;
  if (tier() < tier_of(c) || chunk == 0 || chunk % kTile != 0) return nullptr;
  const std::optional<u64> width = round_up_to_chunk(size, chunk);
  if (!width) return nullptr;
  if (*width / chunk > u64{std::numeric_limits<u32>::max()}) return nullptr;
  Created made = g_calls.create_reserved ? g_calls.create_reserved(*width, state) : Created{kNotImpl, nullptr};
  if (made.hr < 0 || !made.made) {
    if (!g_said_create.exchange(true)) {
      const std::string error =
          made.hr < 0 ? std::format("Some(HRESULT(0x{:08X}))", static_cast<u32>(made.hr)) : std::string("None");
      say(true, std::format("a reserved buffer could not be made: made whole instead (said once) error={} size={}",
                            error, size));
    }
    return nullptr;
  }
  u64 id = 0;
  {
    std::lock_guard lock(g_lock);
    id = g_registry.next;
    g_registry.next += 1;
    detail::Entry entry;
    entry.resource = made.made;
    entry.chunk = chunk;
    entry.width = *width;
    entry.cls = c;
    g_registry.buffers.emplace(id, std::move(entry));
  }
  g_buffers[index(c)].fetch_add(1, kRelaxed);
  g_reserved[index(c)].fetch_add(*width, kRelaxed);
  return std::make_shared<Sparse>(Made{}, id, std::move(made.made), *width, chunk, c);
}

std::optional<Span> Sparse::span(u64 at, u64 len) {
  const auto range = span_chunks(width_, chunk_, at, len);
  if (!range) return std::nullopt;
  const auto [first, last] = *range;
  if (!host_present()) return std::nullopt;
  std::lock_guard lock(g_lock);
  detail::Registry& r = g_registry;
  const auto found = r.buffers.find(id_);
  if (found == r.buffers.end()) return std::nullopt;
  detail::Entry& entry = found->second;
  for (u64 c64 = first; c64 <= last; ++c64) {
    const u32 c = static_cast<u32>(c64);
    if (const auto k = entry.chunks.find(c); k != entry.chunks.end()) {
      k->second.users += 1;
      k->second.idle_at.reset();
      continue;
    }
    std::optional<Piece> tiles = g_calls.tiles ? g_calls.tiles(pool_of(class_), chunk_) : std::nullopt;
    if (tiles) {
      detail::Chunk chunk;
      chunk.users = 1;
      chunk.tiles = std::move(*tiles);
      entry.chunks.emplace(c, std::move(chunk));
      r.to_map.insert({id_, c});
      g_held[index(class_)].fetch_add(chunk_, kRelaxed);
    } else {
      if (c > first) release(r, id_, first, c - 1);
      g_refused[index(class_)].fetch_add(1, kRelaxed);
      if (!g_said_refused.exchange(true)) {
        say(true, std::format("no heap memory for a chunk of a reserved buffer: what would use it is refused (said "
                              "once, counted) bytes={}",
                              chunk_));
      }
      return std::nullopt;
    }
  }
  if (!r.to_map.empty()) g_pending.store(true, std::memory_order_release);
  return Span(shared_from_this(), first, last);
}

Sparse::~Sparse() {
  HostRef ended;
  {
    std::lock_guard lock(g_lock);
    detail::Registry& r = g_registry;
    const auto found = r.buffers.find(id_);
    if (found == r.buffers.end()) return;
    detail::Entry& entry = found->second;
    const u64 before = entry.chunks.size();
    for (auto k = entry.chunks.begin(); k != entry.chunks.end();) {
      if (k->second.mapped) {
        ++k;
      } else {
        k = entry.chunks.erase(k);
      }
    }
    const u64 freed = before - entry.chunks.size();
    g_held[index(class_)].fetch_sub(freed * chunk_, kRelaxed);
    if (entry.chunks.empty()) {
      g_reserved[index(class_)].fetch_sub(width_, kRelaxed);
      g_buffers[index(class_)].fetch_sub(1, kRelaxed);
      ended = std::move(entry.resource);
      r.buffers.erase(found);
    } else {
      entry.dead = true;
      r.dead.push_back(id_);
      g_pending.store(true, std::memory_order_release);
    }
  }
  // (a submission running now may have used it)
  if (ended) {
    if (g_calls.retire_buffer) {
      g_calls.retire_buffer(std::move(ended));
    } else {
      ended.reset();
    }
  }
}

Span& Span::operator=(Span&& other) noexcept {
  if (this != &other) {
    end();
    sparse_ = std::move(other.sparse_);
    first_ = other.first_;
    last_ = other.last_;
  }
  return *this;
}

Span::~Span() { end(); }

void Span::end() noexcept {
  if (!sparse_) return;
  {
    std::lock_guard lock(g_lock);
    release(g_registry, sparse_->id(), first_, last_);
  }
  sparse_.reset();
}

void send() {
  if (!g_pending.load(std::memory_order_acquire)) return;
  const u64 now = now_us();
  std::vector<Op> maps, unmaps;
  // Whether a chunk of the pieces' buffers is among those mapped.
  bool geometry = false;
  std::vector<Piece> back;
  std::vector<HostRef> ended;
  {
    std::lock_guard lock(g_lock);
    detail::Registry& r = g_registry;
    const std::set<std::pair<u64, u32>> to_map = std::move(r.to_map);
    r.to_map.clear();
    for (const auto& [id, c] : to_map) {
      const auto e = r.buffers.find(id);
      if (e == r.buffers.end()) continue;
      const auto k = e->second.chunks.find(c);
      if (k == e->second.chunks.end()) continue;
      if (k->second.mapped) continue;
      k->second.mapped = true;
      geometry |= e->second.cls == Class::Geometry;
      const u32 tiles = static_cast<u32>(e->second.chunk / kTile);
      Op op;
      op.resource = e->second.resource;
      op.tile = c * tiles;
      op.tiles = tiles;
      op.has_heap = true;
      op.heap = k->second.tiles.heap;
      op.offset = static_cast<u32>(k->second.tiles.at / kTile);
      maps.push_back(std::move(op));
      g_mapped[index(e->second.cls)].fetch_add(1, kRelaxed);
      g_maps[index(e->second.cls)].fetch_add(1, kRelaxed);
    }
    while (!r.idle.empty()) {
      const auto [at, id, c] = r.idle.front();
      if (at + kIdleUs > now) break;
      r.idle.pop_front();
      const auto e = r.buffers.find(id);
      if (e == r.buffers.end() || e->second.dead) continue;
      const auto k = e->second.chunks.find(c);
      if (k == e->second.chunks.end() || !k->second.mapped || k->second.users != 0 || k->second.idle_at != at) {
        continue;
      }
      const u32 tiles = static_cast<u32>(e->second.chunk / kTile);
      Op op;
      op.resource = e->second.resource;
      op.tile = c * tiles;
      op.tiles = tiles;
      unmaps.push_back(std::move(op));
      back.push_back(std::move(k->second.tiles));
      e->second.chunks.erase(k);
      const usize cls = index(e->second.cls);
      g_mapped[cls].fetch_sub(1, kRelaxed);
      g_unmaps[cls].fetch_add(1, kRelaxed);
      g_held[cls].fetch_sub(e->second.chunk, kRelaxed);
    }
    const std::vector<u64> dead = std::move(r.dead);
    r.dead.clear();
    for (const u64 id : dead) {
      const auto found = r.buffers.find(id);
      if (found == r.buffers.end()) continue;
      detail::Entry e = std::move(found->second);
      r.buffers.erase(found);
      const u32 tiles = static_cast<u32>(e.chunk / kTile);
      const usize cls = index(e.cls);
      for (auto& [c, k] : e.chunks) {
        Op op;
        op.resource = e.resource;
        op.tile = c * tiles;
        op.tiles = tiles;
        unmaps.push_back(std::move(op));
        back.push_back(std::move(k.tiles));
        g_mapped[cls].fetch_sub(1, kRelaxed);
        g_unmaps[cls].fetch_add(1, kRelaxed);
        g_held[cls].fetch_sub(e.chunk, kRelaxed);
      }
      g_reserved[cls].fetch_sub(e.width, kRelaxed);
      g_buffers[cls].fetch_sub(1, kRelaxed);
      ended.push_back(std::move(e.resource));
    }
    g_pending.store(!r.to_map.empty() || !r.idle.empty() || !r.dead.empty(), std::memory_order_release);
  }
  if (!unmaps.empty() && g_calls.tiles_send) {
    g_calls.tiles_send(true, [&unmaps](void* queue) { update(queue, unmaps); });
  }
  if (!maps.empty() && g_calls.tiles_send) {
    g_calls.tiles_send(false, [&maps](void* queue) { update(queue, maps); });
  }
  if (geometry && g_calls.geometry_tiles_sent) g_calls.geometry_tiles_sent();
  // The buffers before their pieces: no buffer left maps a piece given back.
  if (!back.empty() || !ended.empty()) {
    if (g_calls.retire) {
      g_calls.retire(std::move(ended), std::move(back));
    } else {
      let_go(ended, back);
    }
  }
}

namespace detail {

void inspect(const std::function<void(const Registry&)>& look) {
  std::lock_guard lock(g_lock);
  look(g_registry);
}

bool pending() noexcept { return g_pending.load(std::memory_order_acquire); }
i32 tier_word() noexcept { return g_tier.load(kRelaxed); }
void reset_tier() noexcept { g_tier.store(-1, kRelaxed); }

std::array<u64, 8> counts(Class c) noexcept {
  const usize i = index(c);
  return {g_buffers[i].load(kRelaxed), g_reserved[i].load(kRelaxed), g_held[i].load(kRelaxed),
          g_mapped[i].load(kRelaxed),  g_whole[i].load(kRelaxed),    g_refused[i].load(kRelaxed),
          g_maps[i].load(kRelaxed),    g_unmaps[i].load(kRelaxed)};
}

}  // namespace detail

}  // namespace larp::gpu::sparse
