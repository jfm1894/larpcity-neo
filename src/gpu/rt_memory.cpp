// rt.rs's memory: the positions' pool, the prebuilt structures' slabs, the title's structure memory's blocks
// (gpu/rt_memory.h). rt.rs 06c7b857: pool_bytes 112-134, Range..copy_len 316-496, slabs 1254-1376, blocks..
// window_opened 1399-1667.
#include "larp/gpu/rt_memory.h"

#include <algorithm>
#include <format>
#include <mutex>

#include "larp/core/switch.h"
#include "larp/gpu/bvh.h"
#include "larp/gpu/pager.h"

namespace larp::gpu::rt {

namespace {

PoolCalls g_calls;

std::mutex g_pool_lock;
std::optional<Pool> g_pool;
std::mutex g_slabs_lock;
Slabs g_slabs;
std::mutex g_blocks_lock;
Blocks g_blocks;
std::atomic<u64> g_met{0};

u64 round_up(u64 v, u64 step) noexcept { return (v + step - 1) / step * step; }

bool is_ready() { return g_calls.ready != nullptr && g_calls.ready(); }
bool is_made() { return g_calls.made != nullptr && g_calls.made(); }
void bump(usize i) { c(i).fetch_add(1, std::memory_order_relaxed); }

// Rust's u64::from_str: an optional '+', then one or more ASCII digits, no overflow.
std::optional<u64> parse_u64(std::string_view t) noexcept {
  if (t.starts_with('+')) t.remove_prefix(1);
  if (t.empty()) return std::nullopt;
  u64 v = 0;
  for (const char ch : t) {
    if (ch < '0' || ch > '9') return std::nullopt;
    const u64 d = static_cast<u64>(ch - '0');
    if (v > (~u64{0} - d) / 10) return std::nullopt;
    v = v * 10 + d;
  }
  return v;
}

}  // namespace

const PoolCalls& pool_calls() noexcept { return g_calls; }
void set_pool_calls(const PoolCalls& calls) noexcept { g_calls = calls; }

u64 pool_bytes_of(std::optional<std::string_view> value) noexcept {
  u64 mb = kPoolMb;
  if (value) {
    if (const std::optional<u64> v = parse_u64(switches::detail::trimmed(*value)); v && *v >= 1 && *v < 4096) mb = *v;
  }
  return mb << 20;
}

u64 pool_bytes() {
  std::optional<std::string> v;
  if (g_calls.env_pool_mb != nullptr) v = g_calls.env_pool_mb();
  return pool_bytes_of(v ? std::optional<std::string_view>(*v) : std::nullopt);
}

std::optional<u64> Runs::take(u64 len) {
  const auto it = std::find_if(free_.begin(), free_.end(), [len](const auto& e) { return e.second >= len; });
  if (it == free_.end()) return std::nullopt;
  const u64 at = it->first;
  const u64 free = it->second;
  free_.erase(it);
  if (free > len) free_.emplace(at + len, free - len);
  return at;
}

void Runs::give(u64 at, u64 len) {
  u64 from = at;
  u64 n = len;
  if (auto it = free_.lower_bound(at); it != free_.begin()) {
    --it;
    if (it->first + it->second == at) {
      from = it->first;
      n += it->second;
      free_.erase(it);
    }
  }
  if (const auto after = free_.find(at + len); after != free_.end()) {
    n += after->second;
    free_.erase(after);
  }
  free_.insert_or_assign(from, n);
}

std::mutex& pool_lock() noexcept { return g_pool_lock; }
std::optional<Pool>& pool_now() noexcept { return g_pool; }

void set_pool(std::optional<Pool> pool) {
  std::optional<Pool> old;
  {
    const std::scoped_lock held(g_pool_lock);
    old = std::move(g_pool);
    g_pool = std::move(pool);
  }
}

Range::~Range() {
  const std::scoped_lock held(g_pool_lock);
  if (!g_pool) return;
  Pool& p = *g_pool;
  p.free.give(at_, len_);
  p.used -= len_;
  if (array_) {
    p.arrays -= 1;
    p.array_bytes -= len_;
  } else {
    p.copies -= 1;
    p.copy_bytes -= len_;
    p.triangles -= triangles_;
  }
}

std::shared_ptr<Range> allocate(u64 len, u64 triangles, bool array) {
  len = round_up(std::max<u64>(len, 16), 16);
  std::optional<u64> at;
  Reserved reserved;
  {
    const std::scoped_lock held(g_pool_lock);
    if (!g_pool) return nullptr;
    Pool& p = *g_pool;
    at = p.free.take(len);
    if (at) {
      p.used += len;
      p.most = std::max(p.most, p.used);
      if (array) {
        p.arrays += 1;
        p.array_bytes += len;
      } else {
        p.copies += 1;
        p.copy_bytes += len;
        p.triangles += triangles;
      }
    }
    reserved = p.reserved;
  }
  // (a range refused here goes, outside the pool's lock, and gives its bytes back)
  std::shared_ptr<Range> r;
  if (at) {
    r = std::make_shared<Range>(*at, len, triangles, array);
    if (reserved) {
      Held span = g_calls.sparse_span != nullptr ? g_calls.sparse_span(reserved, *at, len) : nullptr;
      if (span) {
        r->span_ = std::move(span);
      } else {
        r.reset();
      }
    }
  }
  if (!r) pos(array ? kXArraysRefused : kXRefused).fetch_add(1, std::memory_order_relaxed);
  return r;
}

u32 triangles_of(const GeometryDesc& d) noexcept {
  if (d.vertex_count == 0 || d.vertex_start == 0) return 0;
  if (d.index_format == 0) return d.vertex_count / 3;  // DXGI_FORMAT_UNKNOWN
  return d.index_count / 3;
}

std::pair<u64, u64> copy_len(std::span<const GeometryDesc> geometries) noexcept {
  u64 triangles = 0;
  for (const GeometryDesc& g : geometries) triangles += triangles_of(g);
  return {4 * (static_cast<u64>(geometries.size()) + 2) + 36 * triangles, triangles};
}

std::mutex& slabs_lock() noexcept { return g_slabs_lock; }
Slabs& slabs_now() noexcept { return g_slabs; }
std::mutex& blocks_lock() noexcept { return g_blocks_lock; }
Blocks& blocks_now() noexcept { return g_blocks; }

std::optional<Lease> Lease::take(u64 size) {
  const u64 len = round_up(std::max<u64>(size, 1), 256);
  const std::scoped_lock held(g_slabs_lock);
  Slabs& s = g_slabs;
  std::optional<std::pair<u64, u64>> found;
  if (len <= kSlabOwn) {
    for (auto& [id, b] : s.by_id) {
      if (const std::optional<u64> at = b.free.take(len)) {
        found = std::pair<u64, u64>{id, *at};
        break;
      }
    }
  }
  if (!found) {
    const u64 whole = len > kSlabOwn ? len : kSlab;
    std::optional<std::pair<HostRef, Reserved>> made = structure_buffer(whole, "ray tracing prebuilt structures", false);
    if (!made) return std::nullopt;
    HostRef resource = std::move(made->first);
    made.reset();
    if (g_calls.name != nullptr) g_calls.name(resource, "host ray tracing: prebuilt structures");
    const u64 gpu = g_calls.gpu(resource);
    Runs free(whole);
    const std::optional<u64> at = free.take(len);
    if (!at) return std::nullopt;
    const u64 id = s.next;
    s.next += 1;
    s.by_id.insert_or_assign(id, Slab{std::move(resource), gpu, whole, std::move(free), 0});
    bump(kCSlabsMade);
    found = std::pair<u64, u64>{id, *at};
  }
  const auto it = s.by_id.find(found->first);
  if (it == s.by_id.end()) return std::nullopt;
  Slab& b = it->second;
  b.used += len;
  Lease l;
  l.live_ = true;
  l.slab_ = found->first;
  l.at_ = found->second;
  l.len_ = len;
  l.resource_ = b.resource;
  l.gpu_ = b.gpu + found->second;
  s.leases += 1;
  s.leased += len;
  return l;
}

Lease& Lease::operator=(Lease&& other) noexcept {
  if (this != &other) {
    end();
    live_ = other.live_;
    slab_ = other.slab_;
    at_ = other.at_;
    len_ = other.len_;
    resource_ = std::move(other.resource_);
    gpu_ = other.gpu_;
    other.live_ = false;
  }
  return *this;
}

void Lease::end() noexcept {
  if (!live_) return;
  live_ = false;
  std::optional<Slab> emptied;
  {
    const std::scoped_lock held(g_slabs_lock);
    Slabs& s = g_slabs;
    s.leases -= 1;
    s.leased -= len_;
    if (const auto it = s.by_id.find(slab_); it != s.by_id.end()) {
      Slab& b = it->second;
      b.free.give(at_, len_);
      b.used -= len_;
      if (b.used == 0) {
        emptied = std::move(b);
        s.by_id.erase(it);
      }
    }
  }
  if (emptied) {
    bump(kCSlabsReleased);
    if (g_calls.retire != nullptr) g_calls.retire(std::move(emptied->resource));
  }
}

std::optional<std::pair<HostRef, Reserved>> structure_buffer(u64 size, const char* what, bool reserved) {
  std::vector<std::pair<HostRef, Reserved>> aside;
  for (;;) {
    Reserved sparse;
    if (reserved && g_calls.sparse_make != nullptr) {
      sparse = g_calls.sparse_make(size, kBlockChunk, kStateStructures, sparse::Class::Structures);
    }
    std::pair<HostRef, Reserved> made;
    if (sparse) {
      HostRef resource = g_calls.sparse_resource(sparse);
      if (g_calls.note_buffer != nullptr) g_calls.note_buffer(what, resource, size);
      made = {std::move(resource), std::move(sparse)};
    } else {
      if (reserved && g_calls.sparse_whole != nullptr) g_calls.sparse_whole(sparse::Class::Structures);
      HostRef b = g_calls.buffer != nullptr ? g_calls.buffer(size, kStateStructures, what) : nullptr;
      if (!b) return std::nullopt;
      made = {std::move(b), nullptr};
    }
    const u64 gpu = g_calls.gpu(made.first);
    const u64 width = g_calls.width(made.first);
    if (g_calls.meets_window == nullptr || !g_calls.meets_window(gpu, width)) return made;
    bump(kCAside);
    if (aside.size() >= kAsideMost) {
      if (g_calls.said_aside != nullptr) g_calls.said_aside(kAsideMost + 1, size);
      return std::nullopt;
    }
    aside.push_back(std::move(made));
  }
}

u64 block(u64 size, void* ctx, u64 (*title)(void* ctx, u64 size)) {
  if (!is_ready()) return title(ctx, size);
  std::optional<std::pair<HostRef, Reserved>> made = structure_buffer(size, "ray tracing structure memory", true);
  if (!made) {
    bump(kCBlocksTitle);
    static std::once_flag said;
    std::call_once(said, [size] {
      if (g_calls.said_block_title != nullptr) g_calls.said_block_title(size);
    });
    const u64 at = title(ctx, size);
    if (at != 0) {
      const std::scoped_lock held(g_blocks_lock);
      g_blocks.title.insert(at);
    }
    return at;
  }
  HostRef resource = std::move(made->first);
  Reserved sparse = std::move(made->second);
  if (g_calls.name != nullptr) g_calls.name(resource, std::format("host ray tracing: structure memory, {} bytes", size));
  const u64 gpu = g_calls.gpu(resource);
  const u64 width = g_calls.width(resource);
  {
    const std::scoped_lock held(g_blocks_lock);
    g_blocks.by_gpu.insert_or_assign(gpu, Block{std::move(resource), std::move(sparse), size, width, false});
  }
  bump(kCBlocksMade);
  if (g_calls.said_block_made != nullptr) g_calls.said_block_made(gpu, size);
  return gpu;
}

namespace {
void end_at(u64 at) {
  if (g_calls.end_at != nullptr) g_calls.end_at(at);
}
void arrays_end(u64 at, u64 len) {
  if (g_calls.arrays_end != nullptr) g_calls.arrays_end(at, len);
}
bool in_arena(u64 at) { return g_calls.in_arena != nullptr && g_calls.in_arena(at); }
u64 handed_out(u64 at) { return g_calls.handed_out != nullptr ? g_calls.handed_out(at) : 0; }
}  // namespace

bool freed(u64 at) {
  if (at == 0 || !is_made()) return true;
  // The title's arena first: its entries take a lock of the title's.
  if (in_arena(at) && handed_out(at) != 0) {
    end_at(at);
    arrays_end(at, 1);
    return true;
  }
  std::optional<Block> block;
  bool title = false;
  {
    const std::scoped_lock held(g_blocks_lock);
    if (const auto it = g_blocks.by_gpu.find(at); it != g_blocks.by_gpu.end()) {
      block = std::move(it->second);
      g_blocks.by_gpu.erase(it);
    } else {
      title = g_blocks.title.erase(at) > 0;
    }
  }
  if (block) {
    if (g_calls.ended_in != nullptr) g_calls.ended_in(at, block->len);
    arrays_end(at, block->len);
    bump(kCBlocksReleased);
    // (a reserved block's memory goes once no span of it is left either)
    if (g_calls.retire_block != nullptr) g_calls.retire_block(std::move(block->resource), std::move(block->reserved));
    return false;
  }
  if (!title) {
    bump(kCFreedNeither);
    static std::atomic<u32> said{0};
    if (said.fetch_add(1, std::memory_order_relaxed) < 8 && g_calls.said_freed_neither != nullptr) {
      g_calls.said_freed_neither(at);
    }
    end_at(at);
    arrays_end(at, 1);
  }
  return true;
}

std::optional<RangeAt> range_at(u64 dest) {
  const bool arena = in_arena(dest);
  const u64 handed = arena ? handed_out(dest) : 0;
  const std::scoped_lock held(g_blocks_lock);
  auto it = g_blocks.by_gpu.upper_bound(dest);
  if (it == g_blocks.by_gpu.begin()) return std::nullopt;
  --it;
  const u64 base = it->first;
  Block& b = it->second;
  if (dest >= base + b.len) return std::nullopt;
  u64 range = 0;
  if (arena) {
    b.arena = true;
    range = handed;
  } else if (dest == base) {
    range = b.len;
  }
  RangeAt out{b.resource, range, std::nullopt};
  if (b.reserved) out.reserved = std::pair<Reserved, u64>{b.reserved, dest - base};
  return out;
}

std::optional<std::pair<HostRef, Held>> placed(u64 dest, u64 need, const char* what) {
  const auto refuse = [dest](std::optional<usize> why) -> std::optional<std::pair<HostRef, Held>> {
    if (why) bump(*why);
    if (g_calls.gone_at != nullptr) g_calls.gone_at(dest);
    return std::nullopt;
  };
  std::optional<RangeAt> r = range_at(dest);
  if (!r || r->range == 0) return refuse(kCUnplaced);
  if (need > r->range) {
    static std::atomic<u32> said{0};
    if (said.fetch_add(1, std::memory_order_relaxed) < 8 && g_calls.said_larger != nullptr) {
      g_calls.said_larger(dest, need, r->range, what);
    }
    return refuse(kCLarger);
  }
  if (!r->reserved) return std::pair<HostRef, Held>{std::move(r->resource), nullptr};
  Held span =
      g_calls.sparse_span != nullptr ? g_calls.sparse_span(r->reserved->first, r->reserved->second, need) : nullptr;
  if (span) return std::pair<HostRef, Held>{std::move(r->resource), std::move(span)};
  return refuse(std::nullopt);
}

void window_opened(u64 base, u64 len) {
  const auto meets = [base, len](u64 gpu, u64 width) { return gpu < base + len && base < gpu + width; };
  u64 n = 0;
  {
    const std::scoped_lock held(g_blocks_lock);
    for (const auto& [gpu, b] : g_blocks.by_gpu) n += meets(gpu, b.width) ? 1 : 0;
  }
  {
    const std::scoped_lock held(g_slabs_lock);
    for (const auto& [id, b] : g_slabs.by_id) n += meets(b.gpu, b.len) ? 1 : 0;
  }
  if (n > 0) {
    g_met.fetch_add(n, std::memory_order_relaxed);
    if (g_calls.said_met != nullptr) g_calls.said_met(n);
  }
}

std::atomic<u64>& met_at_open() noexcept { return g_met; }

void install_memory() noexcept {
  pager::PagerHooks p = pager::pager_hooks();
  p.rt_window_opened = [](u64 base, u64 len) { window_opened(base, len); };
  pager::set_pager_hooks(p);
  bvh::BvhCalls b = bvh::bvh_calls();
  b.rt_block = [](u64 size, void* ctx, u64 (*title)(void* ctx, u64 size)) { return block(size, ctx, title); };
  b.rt_freed = [](u64 at) { return freed(at); };
  bvh::set_bvh_calls(b);
}

}  // namespace larp::gpu::rt
