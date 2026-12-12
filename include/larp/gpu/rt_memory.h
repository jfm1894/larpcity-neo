// rt.rs's memory (port of larp-gpu rt.rs at 06c7b857, rt-3 of gpu-mods-a): the positions' pool and its ranges
// (pool_bytes, Runs, Pool, Range, allocate, triangles_of, copy_len), the prebuilt structures' slabs and their leases
// (Slab, Slabs, Lease), and the blocks of the title's structure memory (Block, Blocks, structure_buffer, block,
// freed, range_at, placed, window_opened). Diagnostics only and not ported: slab_counts, block_counts.
//
// Host buffers are opaque here: a buffer is a `HostRef` (ID3D12Resource, released with its last holder), a reserved
// buffer a `Reserved` (a sparse::Sparse) and a span of one a `Held` (a sparse::Span); every ask outside these lines
// (making, naming and retiring buffers, the reserved buffers' spans, the window and arena asks, Ready and the map of
// records, made by later steps, and the lines said) is a `PoolCalls` entry. real_pool_calls() (rt_memory_win.cpp)
// are the real ones (ready/made and buffer: rt_ready.h's; end_at, ended_in and gone_at: rt_map.h's, which
// install_map() fills too); arrays_end is rt-7's (rt_record.h; null: no array to end). install_memory() (called by rt::install()) fills
// PagerHooks::rt_window_opened and BvhCalls rt_block/rt_freed.
#pragma once

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/rt.h"
#include "larp/gpu/sparse.h"

namespace larp::gpu::rt {

using HostRef = sparse::HostRef;
using Reserved = std::shared_ptr<void>;
using Held = std::shared_ptr<void>;

inline constexpr u64 kPoolMb = 512;
inline constexpr u64 kPoolChunk = u64{1} << 20;
inline constexpr u64 kBlockChunk = u64{64} << 10;
inline constexpr u64 kSlab = u64{4} << 20;
inline constexpr u64 kSlabOwn = kSlab / 2;
inline constexpr usize kAsideMost = 16;
// D3D12_RESOURCE_STATE_UNORDERED_ACCESS, _RAYTRACING_ACCELERATION_STRUCTURE.
inline constexpr u32 kStateUnordered = 0x8;
inline constexpr u32 kStateStructures = 0x400000;

// The pool's size from LARP_RT_POSITIONS_MB's value (UTF-8; none: unset): MiB, 1 to 4095, else kPoolMb.
[[nodiscard]] u64 pool_bytes_of(std::optional<std::string_view> value) noexcept;
[[nodiscard]] u64 pool_bytes();

// Free runs of a range of bytes, taken first fit: offset to length, none touching another.
class Runs {
 public:
  explicit Runs(u64 len) { free_.emplace(0, len); }
  [[nodiscard]] std::optional<u64> take(u64 len);
  void give(u64 at, u64 len);
  [[nodiscard]] const std::map<u64, u64>& free() const noexcept { return free_; }

 private:
  std::map<u64, u64> free_;
};

struct Pool {
  u64 size = 0;
  Reserved reserved;
  Runs free;
  u64 used = 0;
  u64 most = 0;
  u64 copies = 0;
  u64 copy_bytes = 0;
  u64 triangles = 0;
  u64 arrays = 0;
  u64 array_bytes = 0;
  Pool(u64 size_, Reserved reserved_) : size(size_), reserved(std::move(reserved_)), free(size_) {}
};

// A range of the pool: a copy (its triangles) or an instance array. Its bytes go back to the pool (if one stands)
// when the last holder lets it go; it holds the span of its bytes in a reserved pool.
class Range {
 public:
  Range(u64 at, u64 len, u64 triangles, bool array) noexcept
      : at_(at), len_(len), triangles_(triangles), array_(array) {}
  Range(const Range&) = delete;
  Range& operator=(const Range&) = delete;
  ~Range();
  [[nodiscard]] u64 at() const noexcept { return at_; }
  [[nodiscard]] u64 len() const noexcept { return len_; }
  [[nodiscard]] u64 triangles() const noexcept { return triangles_; }
  [[nodiscard]] bool array() const noexcept { return array_; }
  [[nodiscard]] const Held& span() const noexcept { return span_; }

 private:
  friend std::shared_ptr<Range> allocate(u64 len, u64 triangles, bool array);
  u64 at_;
  u64 len_;
  u64 triangles_;
  bool array_;
  Held span_;
};

// The pool made (Ready's make_copies), or none (tests); a range alive gives its bytes to the pool standing then.
void set_pool(std::optional<Pool> pool);
// `f(const Pool*)` under the pool's lock (null: none).
[[nodiscard]] std::mutex& pool_lock() noexcept;
[[nodiscard]] std::optional<Pool>& pool_now() noexcept;
template <class F>
auto with_pool(F&& f) {
  const std::scoped_lock held(pool_lock());
  const std::optional<Pool>& p = pool_now();
  return f(p ? &*p : nullptr);
}

// A range of `len` bytes (on 16), or null when the pool has no room (or no memory for its span: counted).
[[nodiscard]] std::shared_ptr<Range> allocate(u64 len, u64 triangles, bool array);
[[nodiscard]] u32 triangles_of(const GeometryDesc& d) noexcept;
// (bytes, triangles) of a copy of `geometries`.
[[nodiscard]] std::pair<u64, u64> copy_len(std::span<const GeometryDesc> geometries) noexcept;

// A structure's range of a slab (moved from: holds nothing).
class Lease {
 public:
  [[nodiscard]] static std::optional<Lease> take(u64 size);
  // A lease of nothing (gives no range back) with these fields: for the refdiff and tests.
  [[nodiscard]] static Lease standing(HostRef resource, u64 gpu, u64 len, u64 slab) noexcept {
    Lease l;
    l.slab_ = slab;
    l.len_ = len;
    l.resource_ = std::move(resource);
    l.gpu_ = gpu;
    return l;
  }
  Lease(Lease&& other) noexcept { *this = std::move(other); }
  Lease& operator=(Lease&& other) noexcept;
  Lease(const Lease&) = delete;
  Lease& operator=(const Lease&) = delete;
  ~Lease() { end(); }
  [[nodiscard]] u64 slab() const noexcept { return slab_; }
  [[nodiscard]] u64 at() const noexcept { return at_; }
  [[nodiscard]] u64 len() const noexcept { return len_; }
  [[nodiscard]] const HostRef& resource() const noexcept { return resource_; }
  [[nodiscard]] u64 gpu() const noexcept { return gpu_; }

 private:
  Lease() noexcept = default;
  void end() noexcept;
  bool live_ = false;
  u64 slab_ = 0;
  u64 at_ = 0;
  u64 len_ = 0;
  HostRef resource_;
  u64 gpu_ = 0;
};

struct Slab {
  HostRef resource;
  u64 gpu = 0;
  u64 len = 0;
  Runs free;
  u64 used = 0;
};
struct Slabs {
  std::map<u64, Slab> by_id;
  u64 next = 0;
  u64 leases = 0;
  u64 leased = 0;
};
struct Block {
  HostRef resource;
  Reserved reserved;
  u64 len = 0;
  u64 width = 0;
  bool arena = false;
};
struct Blocks {
  std::map<u64, Block> by_gpu;
  std::set<u64> title;
};
// `f(const Slabs&)` / `f(const Blocks&)` under their locks.
[[nodiscard]] std::mutex& slabs_lock() noexcept;
[[nodiscard]] Slabs& slabs_now() noexcept;
[[nodiscard]] std::mutex& blocks_lock() noexcept;
[[nodiscard]] Blocks& blocks_now() noexcept;
template <class F>
auto with_slabs(F&& f) {
  const std::scoped_lock held(slabs_lock());
  return f(static_cast<const Slabs&>(slabs_now()));
}
template <class F>
auto with_blocks(F&& f) {
  const std::scoped_lock held(blocks_lock());
  return f(static_cast<const Blocks&>(blocks_now()));
}

// A buffer of `size` bytes in the structures' state whose card range does not meet streamed memory's (those that
// do are set aside, at most kAsideMost, then let go); reserved where `reserved` asks and one can be made.
[[nodiscard]] std::optional<std::pair<HostRef, Reserved>> structure_buffer(u64 size, const char* what, bool reserved);
// In place of xmem_alloc_wc_256_or_break(size): the block's card address (`title` makes it without Ready or buffer).
u64 block(u64 size, void* ctx, u64 (*title)(void* ctx, u64 size));
// In place of xmem_free_bvh(at): true where the title's own function runs after.
bool freed(u64 at);
struct RangeAt {
  HostRef resource;
  u64 range = 0;
  std::optional<std::pair<Reserved, u64>> reserved;
};
[[nodiscard]] std::optional<RangeAt> range_at(u64 dest);
// Where a build or copy at `dest` of `need` host bytes goes: its block's buffer (and the span of its bytes in a
// reserved block), or none (counted; the record at `dest` ends).
[[nodiscard]] std::optional<std::pair<HostRef, Held>> placed(u64 dest, u64 need, const char* what);
// Streamed memory's range [base, base + len) was reserved.
void window_opened(u64 base, u64 len);
[[nodiscard]] std::atomic<u64>& met_at_open() noexcept;

struct PoolCalls {
  // Ready made (made at the ask), and made without making it (rt-4).
  bool (*ready)() = nullptr;
  bool (*made)() = nullptr;
  // sparse::Sparse::make, Sparse::span (null: none), Sparse::resource, sparse::whole.
  Reserved (*sparse_make)(u64 size, u64 chunk, u32 state, sparse::Class c) = nullptr;
  Held (*sparse_span)(const Reserved& reserved, u64 at, u64 len) = nullptr;
  HostRef (*sparse_resource)(const Reserved& reserved) = nullptr;
  void (*sparse_whole)(sparse::Class c) = nullptr;
  // rt.rs's buffer (rt-4; null: none).
  HostRef (*buffer)(u64 size, u32 state, const char* what) = nullptr;
  void (*note_buffer)(const char* what, const HostRef& buffer, u64 size) = nullptr;
  void (*name)(const HostRef& buffer, const std::string& text) = nullptr;
  u64 (*gpu)(const HostRef& buffer) = nullptr;
  u64 (*width)(const HostRef& buffer) = nullptr;
  bool (*meets_window)(u64 at, u64 len) = nullptr;
  bool (*in_arena)(u64 at) = nullptr;
  u64 (*handed_out)(u64 at) = nullptr;
  // host::retire of a slab's buffer, of a block's (buffer, reserved buffer).
  void (*retire)(HostRef buffer) = nullptr;
  void (*retire_block)(HostRef buffer, Reserved reserved) = nullptr;
  // rt-5/rt-7: the record at `at` ends, the arrays in [at, at + len) end, the records named in [at, at + len)
  // go and end (map, gone, ended), the record at `dest` goes.
  void (*end_at)(u64 at) = nullptr;
  void (*arrays_end)(u64 at, u64 len) = nullptr;
  void (*ended_in)(u64 at, u64 len) = nullptr;
  void (*gone_at)(u64 dest) = nullptr;
  // The lines: every buffer met the window (tries, size), no buffer for a block (once), a free of neither (the
  // first 8), a host size over the title's range (the first 8), buffers met at the window's opening, a block made
  // (trace).
  void (*said_aside)(usize tries, u64 size) = nullptr;
  void (*said_block_title)(u64 size) = nullptr;
  void (*said_freed_neither)(u64 at) = nullptr;
  void (*said_larger)(u64 at, u64 need, u64 range, const char* what) = nullptr;
  void (*said_met)(u64 n) = nullptr;
  void (*said_block_made)(u64 at, u64 size) = nullptr;
  // LARP_RT_POSITIONS_MB (UTF-8), if set.
  std::optional<std::string> (*env_pool_mb)() = nullptr;
};
[[nodiscard]] const PoolCalls& pool_calls() noexcept;
void set_pool_calls(const PoolCalls& calls) noexcept;
[[nodiscard]] PoolCalls real_pool_calls() noexcept;

// PagerHooks::rt_window_opened, BvhCalls rt_block/rt_freed (each table read first, others kept).
void install_memory() noexcept;

}  // namespace larp::gpu::rt
