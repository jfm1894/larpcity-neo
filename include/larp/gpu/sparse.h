// Port of larp-gpu sparse.rs (rel-src 06c7b857): buffers whose card memory follows their use (ray tracing's
// structure memory and positions' pool, the buffers of streamed geometry's pieces), named by addresses that must not
// change but used in a part of their size.
//
// A Sparse is a D3D12 reserved buffer (CreateReservedResource): its address range is its whole size, and card memory
// is mapped into it chunk by chunk, a chunk a whole number of 64 KiB tiles (UpdateTileMappings). The memory of a
// chunk is a piece of a heap of heaps.h (kind Card, heaps::Tiles), counted in the memory account (the pool of the
// buffer's Class) while the chunk holds it and back in the heaps when it does not. Below tiled resources tier 1, or
// where the creation fails, Sparse::make makes nothing and the caller makes the buffer whole.
//
// What uses bytes of a buffer holds a Span of them (Sparse::span): each chunk it touches counts one more user, and a
// chunk with no memory takes its piece then, at the call. The span's end counts the users down. A chunk is unmapped
// (no memory), taken (its piece, the mapping not yet on a queue) or mapped. A taken chunk whose users go to none
// gives its piece back at once; a mapped chunk with no user for kIdleUs is unmapped at a later send(). A piece goes
// back to the heaps only after its mapping to NULL has run (retired with the submission), and a buffer that ends maps
// its chunks to NULL before its pieces go.
//
// send() (from Host::submit, under the submission lock, ahead of the submission's lists): every taken chunk mapped
// on the graphics queue, every chunk idle for kIdleUs and every mapped chunk of an ended buffer mapped to NULL there,
// its piece going back once the submission has finished; Host::geometry_tiles_sent where a chunk of the pieces'
// buffers was mapped.
//
// Every outside call (host.rs's host, now_us, retire, tiles_send and geometry_tiles_sent, the device's tier query,
// CreateReservedResource and the queue's UpdateTileMappings, heaps::tiles, the environment and tracing) is a
// SparseCalls entry; host objects are opaque HostRefs (a buffer's raw pointer is its ID3D12Resource*). The counts
// (BUFFERS .. UNMAPS) are kept as the Rust keeps them; only the diagnostics report reads them (detail::counts).
// Lock order: the registry's lock is taken under rt's and pieces' locks, never before one; under it only heaps'.
#pragma once

#include <array>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/hostmem.h"

namespace larp::gpu::sparse {

using HostRef = std::shared_ptr<void>;

// D3D12's tile.
inline constexpr u64 kTile = 65536;
// How long a mapped chunk stands with no user before it is unmapped, in microseconds.
inline constexpr u64 kIdleUs = 2'000'000;
// D3D12_TILED_RESOURCES_TIER_1 and _2.
inline constexpr i32 kTier1 = 1;
inline constexpr i32 kTier2 = 2;
// D3D12_TILE_RANGE_FLAG_NONE and _NULL.
inline constexpr u32 kRangeNone = 0;
inline constexpr u32 kRangeNull = 1;

// What a buffer is for, for the counts.
enum class Class : usize {
  Positions = 0,   // the positions' pool
  Structures = 1,  // the title's structure memory
  Geometry = 2,    // the buffers of streamed geometry's pieces
};
inline constexpr usize kClasses = 3;

// The pool of the memory account its chunks' memory is counted in.
[[nodiscard]] constexpr hostmem::Pool pool_of(Class c) noexcept {
  return c == Class::Geometry ? hostmem::Pool::Geometry : hostmem::Pool::RayTracing;
}
// The least tiled resources tier a buffer of it is reserved at: where nothing touches a chunk that is not mapped,
// the first; where a read or a late write may (the pieces' buffers), the second.
[[nodiscard]] constexpr i32 tier_of(Class c) noexcept { return c == Class::Geometry ? kTier2 : kTier1; }

// A piece of a heap's memory with no buffer in it (heaps::Tiles in the program): `held` gives it back when the last
// reference goes; `heap` (its ID3D12Heap*) and `at` (bytes in it, on a tile) for the mapping.
struct Piece {
  HostRef held;
  void* heap = nullptr;
  u64 at = 0;
};

// CreateReservedResource's answer: its HRESULT and the buffer (null: none).
struct Created {
  i32 hr = 0;
  HostRef made;
};

struct SparseCalls {
  // host::host().is_some(). Unset: no host (nothing is made, no span is taken).
  bool (*host_present)() = nullptr;
  // The host device's CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS): its TiledResourcesTier (nullopt: the query
  // failed). Unset: failed.
  std::optional<i32> (*tiled_resources_tier)() = nullptr;
  // std::env::var(name) (nullopt: unset). Unset: nullopt.
  std::optional<std::string> (*env)(const char* name) = nullptr;
  // host::on_wine(). Unset: false.
  bool (*on_wine)() = nullptr;
  // larp_core::switch::on(name). Unset: false.
  bool (*switch_on)(const char* name) = nullptr;
  // The host device's CreateReservedResource of a buffer `width` bytes wide (row-major, unordered access, one
  // sample) starting in `state` (D3D12_RESOURCE_STATES). Unset: E_NOTIMPL.
  Created (*create_reserved)(u64 width, u32 state) = nullptr;
  // heaps::tiles(device, Kind::Card, pool, len) (nullopt: none). Unset: none.
  std::optional<Piece> (*tiles)(hostmem::Pool pool, u64 len) = nullptr;
  // host::now_us(). Unset: 0.
  u64 (*now_us)() = nullptr;
  // host::retire(resource): a buffer ended with no chunk mapped. Unset: let go now.
  void (*retire_buffer)(HostRef&& resource) = nullptr;
  // host::retire((ended, back)): the buffers are let go before the pieces, each in its order. Unset: let go now.
  void (*retire)(std::vector<HostRef>&& ended, std::vector<Piece>&& back) = nullptr;
  // Host::tiles_send(unmap, run): run(queue) with the graphics queue, unmappings behind every compute flight in the
  // air, mappings marked so that compute submissions go behind them. Unset: nothing is run.
  void (*tiles_send)(bool unmap, const std::function<void(void* queue)>& run) = nullptr;
  // Host::geometry_tiles_sent(). Unset: nothing.
  void (*geometry_tiles_sent)() = nullptr;
  // queue->UpdateTileMappings(resource, n regions at (x, 0, 0, subresource 0) of sizes[i] tiles (no box), heap,
  // n ranges of flags[i] at heap tile offsets[i] of counts[i] tiles, D3D12_TILE_MAPPING_FLAG_NONE); heap null: to
  // NULL. Unset: nothing.
  void (*update_tile_mappings)(void* queue, void* resource, std::span<const u32> xs, std::span<const u32> sizes,
                               void* heap, std::span<const u32> flags, std::span<const u32> offsets,
                               std::span<const u32> counts) = nullptr;
  // The module's lines (tracing's info/warn). Unset: core log.
  void (*log)(bool warn, const std::string& text) = nullptr;
};

[[nodiscard]] const SparseCalls& sparse_calls() noexcept;
void set_sparse_calls(const SparseCalls& calls) noexcept;

class Span;

// A reserved buffer, mapped where it is used. Its memory is let go when the last holder lets it go: the owner and
// every Span of it.
class Sparse : public std::enable_shared_from_this<Sparse> {
  struct Made {};

 public:
  // A reserved buffer of `size` bytes (on `chunk`, whole tiles) starting in `state`, with unordered access, nothing
  // mapped. Null below the tiled resources tier its class needs (tier_of) or where it cannot be made (said once):
  // the caller makes the buffer whole.
  [[nodiscard]] static std::shared_ptr<Sparse> make(u64 size, u64 chunk, u32 state, Class c);

  Sparse(Made, u64 id, HostRef resource, u64 width, u64 chunk, Class c) noexcept
      : id_(id), resource_(std::move(resource)), width_(width), chunk_(chunk), class_(c) {}
  Sparse(const Sparse&) = delete;
  Sparse& operator=(const Sparse&) = delete;
  // Its chunks that are not mapped give their pieces back now; those mapped are mapped to NULL at the next send(),
  // and the buffer goes then.
  ~Sparse();

  // The buffer (its width the size asked for, on its chunk).
  [[nodiscard]] const HostRef& resource() const noexcept { return resource_; }
  // A span of the `len` bytes at `at` (from its start): every chunk they touch counts a user more, and one with no
  // memory takes a piece of a heap now. None (counted, said once) where a piece cannot be had: nothing is taken.
  // None too for bytes past its end.
  [[nodiscard]] std::optional<Span> span(u64 at, u64 len);

  [[nodiscard]] u64 id() const noexcept { return id_; }
  [[nodiscard]] u64 width() const noexcept { return width_; }
  [[nodiscard]] u64 chunk() const noexcept { return chunk_; }
  [[nodiscard]] Class cls() const noexcept { return class_; }

 private:
  u64 id_;
  HostRef resource_;
  u64 width_;
  u64 chunk_;
  Class class_;
};

// Chunks `first` to `last` of a Sparse in use: mapped from the next submission on, and not unmapped while the span
// is held. Moved from: holds nothing.
class Span {
 public:
  Span(std::shared_ptr<Sparse> sparse, u32 first, u32 last) noexcept
      : sparse_(std::move(sparse)), first_(first), last_(last) {}
  Span(Span&& other) noexcept = default;
  Span& operator=(Span&& other) noexcept;
  Span(const Span&) = delete;
  Span& operator=(const Span&) = delete;
  ~Span();

  // Its chunks: the buffer's id, the first and the last.
  [[nodiscard]] std::tuple<u64, u32, u32> chunks() const noexcept { return {sparse_->id(), first_, last_}; }

 private:
  void end() noexcept;
  std::shared_ptr<Sparse> sparse_;
  u32 first_ = 0;
  u32 last_ = 0;
};

// A buffer of `c` was made whole where a reserved one was asked for (counted).
void whole(Class c) noexcept;

// The buffers' queue operations, ahead of the lists of the submission being prepared (Host::submit, under the
// submission lock).
void send();

// Round a non-empty byte width up to whole chunks without overflowing.
[[nodiscard]] std::optional<u64> round_up_to_chunk(u64 size, u64 chunk) noexcept;
// The inclusive chunk range touched by a byte span, clamped to the buffer.
[[nodiscard]] std::optional<std::pair<u32, u32>> span_chunks(u64 width, u64 chunk, u64 at, u64 len) noexcept;

namespace detail {
// The registry's parts, as the Rust's (tests and the refdiff read them).
struct Chunk {
  u32 users = 0;
  Piece tiles;
  bool mapped = false;
  std::optional<u64> idle_at;
};
struct Entry {
  HostRef resource;
  u64 chunk = 0;
  u64 width = 0;
  Class cls = Class::Positions;
  std::map<u32, Chunk> chunks;
  bool dead = false;
};
struct Registry {
  std::map<u64, Entry> buffers;
  u64 next = 0;
  std::set<std::pair<u64, u32>> to_map;
  std::deque<std::tuple<u64, u64, u32>> idle;
  std::vector<u64> dead;
};
// `look` with the registry, under its lock.
void inspect(const std::function<void(const Registry&)>& look);
// PENDING; TIER (-1: not asked yet).
[[nodiscard]] bool pending() noexcept;
[[nodiscard]] i32 tier_word() noexcept;
// Tests: the tier asked again at the next making.
void reset_tier() noexcept;
// A class's counts: buffers, reserved, held, mapped, whole, refused, maps, unmaps (none taken).
[[nodiscard]] std::array<u64, 8> counts(Class c) noexcept;
}  // namespace detail

}  // namespace larp::gpu::sparse
