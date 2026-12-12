// host.rs's lists' scratch memory and indirect budget (gpu-host-9a; host.rs 4019-4032, 4146-4310, 4886-4895,
// 4924-4946's part, 12925-13194): the scratch chunks lists share (Chunk, Scratch, Spare, SPARE, take_chunk,
// give_chunks, scratch_buffer, SCRATCH_ON_CARD), the part of a list's Deferred these use (its uploads, whether the
// budget is zeroed, the indirect scratch used), and the statics the budget's step adds to (MESH_GROUPS,
// BUDGET_SPENT, CLAMP_NOTES). HostList's methods on them (upload, scratch, scratch_view, scratch_kept, budget,
// card_budget_out, indirect_scratch, indirect_slot) are declared in host_list.h and defined in host_scratch.cpp.
// Every call outside the file goes through ScratchCalls, so the refdiff runs it on stand-ins.
#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/hostmem.h"

struct ID3D12GraphicsCommandList;
struct ID3D12Resource;

namespace larp::gpu::list {
struct HostList;
}  // namespace larp::gpu::list

namespace larp::gpu::host {

// A list's scratch chunk (SCRATCH_CHUNK) and a list's first (SCRATCH_FIRST: most lists put a few constants or a
// rectangle's corners there); the most bytes of chunks kept while no list holds them (SPARE_MOST).
inline constexpr u64 kScratchChunk = u64{4} << 20;
inline constexpr u64 kScratchFirst = u64{256} << 10;
inline constexpr u64 kSpareMost = u64{128} << 20;

// What the scratch and budget call outside host_scratch.cpp. Objects are the caller's references unless said.
struct ScratchCalls {
  // host::host().is_some() (the Rust's `host()?`). Unset: host().
  bool (*host_present)() = nullptr;
  // Host::card_mapped_buffer(Pool::Bind, size), Host::upload_buffer(pool, size) and Host::shared_buffer(Pool::Bind,
  // size): the buffer and its mapping (nullopt: none; also with no host). Unset: the host's.
  std::optional<std::pair<ID3D12Resource*, u8*>> (*card_mapped_buffer)(u64 size) = nullptr;
  std::optional<std::pair<ID3D12Resource*, u8*>> (*upload_buffer)(hostmem::Pool pool, u64 size) = nullptr;
  std::optional<std::pair<ID3D12Resource*, u8*>> (*shared_buffer)(u64 size) = nullptr;
  // Host::uav_buffer(Pool::Bind, size) (null: none). Unset: the host's.
  ID3D12Resource* (*uav_buffer)(u64 size) = nullptr;
  // heaps::buffer(host's device, Kind::Card, Pool::Bind, size, COMMON, ALLOW_UNORDERED_ACCESS) (null: none). Unset:
  // heaps'.
  ID3D12Resource* (*heaps_buffer)(u64 size) = nullptr;
  // made::at(what, bytes) for `caller`. Unset: BufferCalls::made_at (nothing until made.rs).
  void (*made_at)(const char* what, u64 bytes, const std::source_location& caller) = nullptr;
  // host::name(object, text): text() is asked only where names are on. Unset: host::name.
  void (*name)(ID3D12Resource* object, const std::function<std::string()>& text) = nullptr;
  // GetGPUVirtualAddress, AddRef and Release on a buffer. Unset: the real ones (host_scratch_win.cpp).
  u64 (*gpu_address)(ID3D12Resource* buffer) = nullptr;
  void (*add_ref)(ID3D12Resource* buffer) = nullptr;
  void (*release)(ID3D12Resource* buffer) = nullptr;
  // Whether the list is an ID3D12GraphicsCommandList2 (the Rust's cast), and its WriteBufferImmediate of
  // (address, value) pairs, no modes. Unset: the real ones.
  bool (*has_list2)(ID3D12GraphicsCommandList* list) = nullptr;
  void (*write_buffer_immediate)(ID3D12GraphicsCommandList* list, std::span<const std::pair<u64, u32>> writes) = nullptr;
  // HostList::defer_host (the Deferred's Step::Host) and HostList::keep, the reference handed over (the object
  // kept, then the caller's reference released). Unset: HostList's (gpu-host-9b1).
  void (*defer_host)(const list::HostList& list, std::function<void()> step) = nullptr;
  void (*keep)(const list::HostList& list, ID3D12Resource* object) = nullptr;
};
[[nodiscard]] const ScratchCalls& scratch_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_scratch_calls(const ScratchCalls& calls) noexcept;
[[nodiscard]] ScratchCalls real_scratch_calls() noexcept;

// A chunk of upload memory for lists' scratch data: the buffer (a reference the chunk holds), its mapping and its
// host GPU address; `card`: in a GPU upload heap (SCRATCH_ON_CARD), so the card may copy into it.
struct Chunk {
  ID3D12Resource* buffer = nullptr;
  usize data = 0;
  u64 gpu = 0;
  bool card = false;

  Chunk() = default;
  Chunk(ID3D12Resource* b, usize d, u64 g, bool c) noexcept : buffer(b), data(d), gpu(g), card(c) {}
  Chunk(Chunk&& other) noexcept;
  Chunk& operator=(Chunk&& other) noexcept;
  Chunk(const Chunk&) = delete;
  Chunk& operator=(const Chunk&) = delete;
  ~Chunk();
};

// Upload chunks handed out front to back: the chunks (each with its bytes), the one in use and the bytes used in
// it. Destroyed, it gives its chunks back (give_chunks).
struct Scratch {
  std::vector<std::pair<Chunk, u64>> chunks;
  usize current = 0;
  u64 used = 0;

  Scratch() = default;
  Scratch(const Scratch&) = delete;
  Scratch& operator=(const Scratch&) = delete;
  ~Scratch();
};

// Things of some sizes that nothing holds now, kept for whoever next asks for one of the same size.
template <class T>
struct Spare {
  std::vector<std::pair<T, u64>> kept;
  u64 bytes = 0;

  // A kept thing of `size` bytes, the one given last.
  std::optional<T> take(u64 size) {
    for (usize at = kept.size(); at-- > 0;) {
      if (kept[at].second == size) {
        bytes -= size;
        std::optional<T> thing(std::move(kept[at].first));
        kept.erase(kept.begin() + static_cast<std::ptrdiff_t>(at));
        return thing;
      }
    }
    return std::nullopt;
  }
  // Keeps `thing` (`size` bytes) unless that takes the kept bytes past `most`: then it comes back.
  std::optional<T> give(T thing, u64 size, u64 most) {
    if (bytes + size > most) return std::optional<T>(std::move(thing));
    bytes += size;
    kept.emplace_back(std::move(thing), size);
    return std::nullopt;
  }
};

// A scratch chunk of `size` bytes: one kept (SPARE) or a new one (nullopt: none could be made).
[[nodiscard]] std::optional<Chunk> take_chunk(u64 size);
// A list is done with `chunks`: kept for the next list, or freed past kSpareMost (outside the lock, in order).
void give_chunks(std::vector<std::pair<Chunk, u64>> chunks);
// A buffer of `size` bytes for scratch memory: in the card's memory (SCRATCH_ON_CARD) if the host can, else upload
// memory. The buffer (the caller's reference), its mapping, whether it is in the card's memory.
struct ScratchBuffer {
  ID3D12Resource* buffer = nullptr;
  u8* data = nullptr;
  bool card = false;
};
[[nodiscard]] std::optional<ScratchBuffer> scratch_buffer(
    u64 size, const std::source_location& caller = std::source_location::current());

// A list's Deferred, whose uploads, budget_zeroed and indirect_used these use: host_defer.h (gpu-host-9b1).

// The statics the budget's step and scratch_buffer add to.
struct ScratchCounters {
  // Scratch chunks made in the card's memory, and their bytes (SCRATCH_ON_CARD).
  std::array<std::atomic<u64>, 2> scratch_on_card{};
  // Indirect mesh dispatches since the last frame line: the largest group count a record asked for, and the
  // groups asked in all (MESH_GROUPS).
  std::array<std::atomic<u64>, 2> mesh_groups{};
  // The most one list's run spent of its budget, and the runs that spent all of it (BUDGET_SPENT).
  std::array<std::atomic<u64>, 2> budget_spent{};
  // What the clamp noted about the records it bounded: those whose counts it changed, and all (CLAMP_NOTES).
  std::array<std::atomic<u64>, 2> clamp_notes{};
};
[[nodiscard]] ScratchCounters& scratch_counters() noexcept;

// The budget's step at a submission: the notes the list's last run left in the mapped words at `at` taken into
// MESH_GROUPS, BUDGET_SPENT and CLAMP_NOTES, then the ten words zeroed.
void budget_taken(usize at) noexcept;

namespace detail {
// Tests, refdiff: SPARE's kept chunks and bytes.
[[nodiscard]] std::pair<usize, u64> spare_state() noexcept;
// Tests: SPARE emptied, its chunks freed (counted as give_chunks frees them).
void clear_spare() noexcept;
}  // namespace detail

}  // namespace larp::gpu::host
