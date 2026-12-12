// rt.rs's map (port of larp-gpu rt.rs at 06c7b857, rt-5a of gpu-mods-a): the layer's record of each host structure
// by its name (Structure, MAP), the post-build buffers the card writes compacted sizes into (PostBuild, SLOTS,
// size_copied), the bottom levels alive as a top level's instance pass reads them (BOTTOMS, bottom, put, gone,
// live_parts, Live, live) and what a top level holds of them (Holds; keep_holds, keep_span), and the ends of records
// (end_at, ended, released). The heap slots' records (Shown, Slots, HEAP_SLOTS) are here because ended() lets a
// slot's record go; rt-5b shows and remakes them. Not ported: the diagnostics' maps (ENDED, MADE, TOPS).
//
// What it asks of the host list (first, hold, the deferred write of a mapped qword), Ready, a span's chunks and
// host::retire are `MapCalls` entries; real_map_calls() (rt_map_win.cpp) are the real ones. install_map() (called
// by rt::install()) fills PoolCalls end_at/ended_in/gone_at, ListHooks::rt_size_copied and PagerHooks::rt_released.
#pragma once

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/rt_memory.h"
#include "larp/gpu/rt_ready.h"

namespace larp::gpu::list {
struct HostList;
}

namespace larp::gpu::rt {

// A layer buffer the host builds of one call write their compacted sizes into (D3D12 post-build information), a
// qword a structure built with ALLOW_COMPACTION: mapped, zero until the card has written it.
struct PostBuild {
  HostRef resource;
  u8* data = nullptr;
};
// A post-build buffer and the qword in it.
using PostSlot = std::pair<std::shared_ptr<PostBuild>, u32>;

// What a top level holds of the bottom levels alive when it was built (Live): the buffers they lie in, each once,
// the prebuilt ones' leases and the spans of the others' bytes in a reserved block.
struct Holds {
  std::vector<HostRef> buffers;
  std::vector<std::shared_ptr<Lease>> leases;
  std::vector<Held> spans;
};

// The layer's record of a host structure, by its name in the map.
struct Structure {
  // The buffer it lies in (its block's, or its slab's), its card address and the host's size of it.
  HostRef resource;
  u64 gpu = 0;
  u64 size = 0;
  // Its range of a slab (a prebuilt structure's); null: one the title allocates.
  std::shared_ptr<Lease> lease;
  // One the title allocates in a reserved block: the span of its bytes; null in a slab or a block made whole.
  Held span;
  bool top = false;
  // Built with ALLOW_UPDATE.
  bool updatable = false;
  // A top level: the bottom levels alive when it was built.
  std::shared_ptr<Holds> holds;
  // A bottom level's copy of its positions, a top level's instance array.
  std::shared_ptr<Range> range;
  // A top level: the copies of the bottom levels alive when it was built.
  std::shared_ptr<std::vector<std::shared_ptr<Range>>> ranges;
  // Built with ALLOW_COMPACTION.
  bool compactable = false;
  // Where the card writes the compacted size of the full build it stands on; of its newest update.
  std::optional<PostSlot> compacted;
  std::optional<PostSlot> updated;

  // The qword of `slot` as the card wrote it (0 until then; read volatile).
  [[nodiscard]] static u64 qword(const PostSlot& slot) noexcept;
  // The size a compaction copy recorded now compacts it to, if the card has written it: not 0 and no more than the
  // structure (the newest update's where written, else the full build's).
  [[nodiscard]] std::optional<u64> compacted_size() const noexcept;
  // Its newest update's compacted size, written, is not its full build's.
  [[nodiscard]] bool resized() const noexcept;
};

using Map = std::map<u64, Structure>;

// MAP: the host structures by name, in address order (none until the first put).
[[nodiscard]] std::shared_mutex& map_lock() noexcept;
[[nodiscard]] std::optional<Map>& map_now() noexcept;
template <class F>
auto with_map(F&& f) {
  const std::unique_lock held(map_lock());
  return f(map_now());
}
template <class F>
auto with_map_read(F&& f) {
  const std::shared_lock held(map_lock());
  return f(static_cast<const std::optional<Map>&>(map_now()));
}

// SLOTS: the last answer of each post-build slot of the title's staging buffer (its address): the post-build
// buffer and the address of the qword in its mapping.
using Slot = std::pair<std::shared_ptr<PostBuild>, usize>;
[[nodiscard]] std::mutex& slots_lock() noexcept;
[[nodiscard]] std::map<u64, Slot>& slots_now() noexcept;

// The title copies `len` bytes from `from` to `to` on `l` (its CopyBufferRegion). True if `from` is a post-build
// slot the host answered: the host's size is stored at `to` when the list has run, in place of the copy.
bool size_copied(const list::HostList* l, usize to, usize from, u64 len);

// BOTTOMS: changes of what a top level's instance pass reads of the bottom levels in the map (from 1).
[[nodiscard]] std::atomic<u64>& bottoms() noexcept;
// What the instance pass reads of a bottom level (card address, buffer, copy, the chunks of its span); none for a
// top level.
using Chunks = std::tuple<u64, u32, u32>;
using Bottom = std::tuple<u64, usize, usize, std::optional<Chunks>>;
[[nodiscard]] std::optional<Bottom> bottom(const Structure& s);
// Maps `s` at `at`.
void put(Map& m, u64 at, Structure s);
// Takes the structure mapped at `at` out.
std::optional<Structure> gone(Map& m, u64 at);

// One entry of the map as live_parts takes it.
struct LiveItem {
  bool top = false;
  u64 address = 0;
  u64 gpu = 0;
  u32 offset = 0;
  const HostRef* buffer = nullptr;
  const std::shared_ptr<Lease>* lease = nullptr;  // null: none
  const Held* span = nullptr;                     // null: none
  const std::shared_ptr<Range>* range = nullptr;  // null: none
};
struct LiveParts {
  std::vector<u64> table;
  std::vector<u32> offsets;
  std::vector<HostRef> buffers;
  std::vector<std::shared_ptr<Lease>> leases;
  std::vector<Held> spans;
  std::vector<std::shared_ptr<Range>> ranges;
};
// The bottom levels' entries (table and offsets one per bottom level; the rest only those present).
[[nodiscard]] LiveParts live_parts(const std::vector<LiveItem>& items, usize count);

// The bottom levels alive, as a top level's instance pass reads them: (name, card address) pairs in the names'
// order, the pool offset of each one's copy (kNone: none), what a top level built from it holds, the copies.
inline constexpr u32 kNone = 0xFFFFFFFFu;
struct Live {
  std::vector<u64> table;
  std::vector<u32> offsets;
  std::shared_ptr<Holds> holds;
  std::shared_ptr<std::vector<std::shared_ptr<Range>>> ranges;
};
// Lives made (TABLES).
[[nodiscard]] std::atomic<u64>& tables() noexcept;
// The one made last while no bottom level changed since, else made here.
[[nodiscard]] std::shared_ptr<Live> live();
// Lets the kept Live go (tests and the refdiff, before their stand-ins go).
void live_forget() noexcept;

// `list` keeps what a top level holds until it is reset (the set once); the span of a structure's bytes (once).
void keep_holds(const list::HostList* list, const std::shared_ptr<Holds>& holds);
void keep_span(const list::HostList* list, const Held& span);

// The record at `at` ends, as the title gives the memory there back (counted: freed, or freed with none there).
void end_at(u64 at);
// The structure at `at`, taken out of the map, ends: a heap slot's record of it goes (retired), then it drops.
void ended(u64 at, std::optional<Structure> gone);
// The streaming allocator takes back [at, at + len) of its arena: the prebuilt structures named in it end.
void released(usize at, usize len);
// PoolCalls::ended_in: the records named in [at, at + len) go and end (a block freed).
void ended_in(u64 at, u64 len);
// PoolCalls::gone_at: the record at `dest` goes.
void gone_at(u64 dest);

// ---- the heap slots' records (rt-5b shows them) ----

// A top level as a heap slot shows it and keeps it.
struct Shown {
  HostRef resource;
  u64 gpu = 0;
  Held span;
  std::shared_ptr<Holds> holds;
};
// By the title slot's handle: the title address of the top level its view names and what it shows (none: a null
// view, made before Ready); by title address, the newest top level whose build has finished.
struct Slots {
  std::map<u64, std::pair<u64, std::optional<Shown>>> by_handle;
  std::map<u64, Shown> built;
};
[[nodiscard]] std::mutex& heap_slots_lock() noexcept;
[[nodiscard]] std::optional<Slots>& heap_slots_now() noexcept;

// ---- calls ----

struct MapCalls {
  // Ready if it is made (rt_ready.h's made(); null: none).
  const Ready* (*made)() = nullptr;
  // HostList::first(id), hold(thing), defer_write(to, Written::Mapped(at), bytes).
  bool (*first)(const list::HostList* list, usize id) = nullptr;
  void (*hold)(const list::HostList* list, std::shared_ptr<void> thing) = nullptr;
  void (*defer_write_mapped)(const list::HostList* list, u8* to, usize at, usize bytes) = nullptr;
  // sparse::Span::chunks of a span (a sparse::Span).
  Chunks (*span_chunks)(const Held& span) = nullptr;
  // host::retire of a heap slot's record.
  void (*retire_shown)(Shown shown) = nullptr;
};
[[nodiscard]] const MapCalls& map_calls() noexcept;
void set_map_calls(const MapCalls& calls) noexcept;
[[nodiscard]] MapCalls real_map_calls() noexcept;

// PoolCalls end_at/ended_in/gone_at, ListHooks::rt_size_copied, PagerHooks::rt_released (each table read first,
// the others' entries kept).
void install_map() noexcept;

}  // namespace larp::gpu::rt
