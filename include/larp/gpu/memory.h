// Title memory by address (port of larp-gpu memory.rs at 06c7b857; the release patches leave the file as it was),
// for translated shaders that read and write through raw 40-bit addresses (larp::shader::emit's memory slot: the
// title's programs that walk the console's ray-tracing structures). Per 64 KiB page of title address space the
// directory names the host copy that holds the page (shadow.h's copies, the same every other access uses) and the
// page's offset in it; per host view heap a run of slots holds a raw unordered access view of each numbered copy
// (slot 0 of the run: a null view); the faults are the pages shaders found empty, read once a frame, so their copies
// exist from the next frame on. Before a dispatch `ready` makes ready what its root views and root constants name.
//
// Everything this asks outside the file (the host's buffers and their names, the copies' lookups, refreshes and
// declared writes, the list's first sights and holds, the view heap's slots, the frame, the log, retirement) is a
// `MemoryCalls` entry; real_memory_calls() (memory_win.cpp) are the real ones. fill_memory_hooks() sets
// draw's DrawHooks::memory_ready, shadow's LookupHooks::memory_held and descriptor's
// DescriptorHooks::memory_forget_heap; nothing calls it until host-21's install. Diagnostics only and not ported:
// directory_in_pc, where_text, numbered, report (their counters are kept).
#pragma once

#include <array>
#include <atomic>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/shadow_copy.h"

struct ID3D12Resource;

namespace larp::gpu::list {
struct HostList;
}
namespace larp::gpu::descriptor::host {
class HostHeap;
}

namespace larp::gpu::memory {

using list::HostList;
using descriptor::host::HostHeap;
using shadow::Shadow;
using shadow::ShadowRef;

// Copies that can be numbered (the run of heap slots is one longer).
inline constexpr u32 kCopies = 1023;
using CopyNumber = u16;
static_assert(kCopies <= 0xFFFF);
// A window of memory outside buffers (shadow.rs).
inline constexpr u64 kCell = u64{4} << 20;
// A directory page.
inline constexpr u64 kPage = u64{1} << 16;
// A buffer of pieces is numbered in sections of this size (pieces::kLarge).
inline constexpr u64 kSection = u64{256} << 20;
// larp::shader::emit's kMemoryPages and kMemoryFaults.
inline constexpr u32 kMemoryPages = u32{1} << 21;
inline constexpr u32 kMemoryFaults = 4096;
// A number is given back only if nothing named its copy for this many frames.
inline constexpr u64 kIdleFrames = 8;

// A host buffer and its mapping; `buffer` releases the buffer with its last holder.
struct Mapped {
  std::shared_ptr<void> buffer;
  u8* data = nullptr;
};

enum class Level : u8 { Debug, Warn };

struct MemoryCalls {
  // host() is there.
  bool (*has_host)() = nullptr;
  // Host::shared_buffer(Pool::Bind, bytes) / Host::card_mapped_buffer(Pool::Bind, bytes): nullopt, none.
  std::optional<Mapped> (*shared_buffer)(u64 bytes) = nullptr;
  std::optional<Mapped> (*card_mapped_buffer)(u64 bytes) = nullptr;
  // host::name (the text is made only where names are on: here always).
  void (*name)(ID3D12Resource* buffer, const std::string& text) = nullptr;
  u64 (*gpu_address)(ID3D12Resource* buffer) = nullptr;
  // The log (tracing's debug!/warn!).
  void (*say)(Level level, const std::string& text) = nullptr;
  // frame::current.
  u64 (*frame)() = nullptr;
  // pieces::holds, texture::committed.
  bool (*pieces_holds)(u64 at, u64 len) = nullptr;
  bool (*committed)(u64 at, u64 len) = nullptr;
  // shadow::find.
  ShadowRef (*find)(u64 address, u64 len) = nullptr;
  // The copy's buffer allows unordered access (GetDesc's Flags); Shadow::uploaded.
  bool (*writable)(const ShadowRef& copy) = nullptr;
  bool (*uploaded)(const ShadowRef& copy) = nullptr;
  // Shadow::refresh (ask: Ask::sizeless(Who::RtWhole)), Shadow::gpu_writes, bufobj::directory_declared.
  void (*refresh)(const ShadowRef& copy, const HostList* list, u64 address, u64 len) = nullptr;
  void (*gpu_writes)(const ShadowRef& copy, const HostList* list, u64 address, u64 len) = nullptr;
  void (*directory_declared)() = nullptr;
  // host::retire.
  void (*retire)(ShadowRef copy) = nullptr;
  // HostList::first_use / keep.
  bool (*first_use)(const HostList* list, usize key) = nullptr;
  void (*keep)(const HostList* list, ID3D12Resource* object) = nullptr;
  // HostHeap::dynamic / null_raw_uav_at / raw_uav_at.
  std::optional<u32> (*dynamic)(const HostHeap* heap, u32 n) = nullptr;
  void (*null_raw_uav_at)(const HostHeap* heap, u32 index) = nullptr;
  void (*raw_uav_at)(const HostHeap* heap, u32 index, ID3D12Resource* buffer, u64 offset, u64 len) = nullptr;
};
void set_memory_calls(const MemoryCalls& calls) noexcept;
[[nodiscard]] const MemoryCalls& memory_calls() noexcept;
// The real ones (memory_win.cpp; elsewhere: none).
[[nodiscard]] MemoryCalls real_memory_calls() noexcept;

// What a draw binds.
struct Ready {
  u64 directory = 0;
  u64 faults = 0;
  // The view heap slot of the null view; copy `n`'s view is `n` further.
  u32 base = 0;
};

// Whether a numbered copy is let go: only the table holds it (`holders` 1) and nothing named it for kIdleFrames
// frames.
[[nodiscard]] constexpr bool orphaned(usize holders, u64 used, u64 now) noexcept {
  return holders == 1 && used + kIdleFrames <= now;
}

// For the memory line (shadow's memory_line): the copies numbered now and their bytes, of them those nothing
// named in the last kIdleFrames frames and their bytes, and the copies let go as orphans since the start (and bytes).
[[nodiscard]] std::array<u64, 6> held();
// Drops the run record of a host heap being destroyed (descriptor's Heap drop).
void forget_heap(const HostHeap* heap);
// Before a draw whose shader reads title memory by address: what its root arguments name gets its copies, every
// numbered copy has its view in `heap`'s run and is brought up to date when `list` is submitted (and, with
// `writes`, copied back after). None if the host cannot hold it; the draw is then dropped.
[[nodiscard]] std::optional<Ready> ready(const HostList* list, const HostHeap* heap, std::span<const u64> addresses,
                                         std::span<const u32> constants, bool writes);

// Sets draw's memory_ready, shadow's LookupHooks::memory_held and descriptor's memory_forget_heap (each table read
// first, its other entries kept). The calls are real_memory_calls() unless set_memory_calls replaced them.
void fill_memory_hooks() noexcept;

namespace detail {
// The table, for the refdiff and tests: lets it go (its parts in the Rust's field order).
void reset();
// A line of the table's state (the refdiff's dump), " none" with no table.
[[nodiscard]] std::string dump(std::span<const HostHeap* const> heaps);
// The faults' mapping (null with no table).
[[nodiscard]] u32* faults_data();
// LARP_MEMORY_ORPHANS read again (tests).
void reset_orphans_switch();
}  // namespace detail

}  // namespace larp::gpu::memory
