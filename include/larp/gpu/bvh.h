// Port of larp-gpu bvh.rs (Rust 06c7b857), its release code: the console's ray-tracing structure builder at its
// API boundary. The title's calls into the builder DLL are hooked at its imports (apps/larp places them), and the
// two title functions every block of structure memory comes from and goes back through are detoured beside them.
// While the host has ray tracing the DLL's prebuild is answered with the host device's sizes and its build,
// rehydrate and copy make host structures alone (rt.rs); the title's structure memory is the layer's buffers on
// the card. Without host ray tracing the prebuild is the DLL's own and the two memory functions run as they were.
//
// What this needs of others (host memory reads, pieces' readable copies, the title's arena entries, rt.rs until it
// is ported, the info line) is a `BvhCalls` entry; real_bvh_calls() (bvh_win.cpp) are the real ones. Not ported:
// the diagnostics (alloc_failures, walker_bound, report, WALKERS, timing_line).
#pragma once

#include <array>
#include <optional>
#include <span>

#include "larp/core/base.h"
#include "larp/gpu/descriptor.h"

namespace larp::gpu::bvh {

struct BvhCalls {
  // host::read_into: title memory at `at` into `dst`; false if not readable.
  bool (*read_into)(u64 at, std::span<u8> dst) = nullptr;
  // pieces::readable(at, len, Reader::PackedIndices): the system copy of a piece's address, else `at`.
  u64 (*pieces_readable)(u64 at, u64 len) = nullptr;
  // The title's allocator's size entry (vtable +0x48) and owns entry (+0xC0) at `entry`, called as the title
  // calls them: (arena, address).
  u64 (*arena_size)(u64 entry, u64 arena, u64 at) = nullptr;
  u8 (*arena_owns)(u64 entry, u64 arena, u64 at) = nullptr;
  // The DLL's prebuild at `function` (as the title's import was bound), called as the title calls it.
  void (*console_prebuild)(usize function, usize self, const u8* inputs, const u8* stream, u8* info) = nullptr;
  // rt.rs: prebuild (null: none, the DLL answers), built, rehydrated, copied (null: nothing), block (null: the
  // title's own function), freed (null: true, the title's function runs).
  std::optional<std::array<u64, 3>> (*rt_prebuild)(u64 inputs, u64 stream) = nullptr;
  void (*rt_built)(usize list, u32 count, const u8* descs) = nullptr;
  void (*rt_rehydrated)(usize list, u32 count, const u8* descs, const u64* cpu) = nullptr;
  void (*rt_copied)(usize list, u64 dest, u64 source, u32 mode) = nullptr;
  u64 (*rt_block)(u64 size, void* ctx, u64 (*title)(void* ctx, u64 size)) = nullptr;
  bool (*rt_freed)(u64 at) = nullptr;
  // now_hooked's info line.
  void (*said_hooked)() = nullptr;
};
[[nodiscard]] const BvhCalls& bvh_calls() noexcept;
void set_bvh_calls(const BvhCalls& calls) noexcept;
// The real calls (bvh_win.cpp; the rt entries null until rt.rs fills them).
[[nodiscard]] BvhCalls real_bvh_calls() noexcept;

// Whether the calls are hooked: only then are host structures built.
[[nodiscard]] bool hooked() noexcept;

// The bytes of an index buffer in the console's packed format (DXGI format 53) at `ib`: a 12-byte header whose
// first dword's low 17 bits count 16-byte block records after it, then a dword per triangle (the second header
// dword counts them), then 16-bit indices placed by the records. 0 if the header cannot be read; the bytes are
// read from the system copy of a piece's address.
[[nodiscard]] u64 packed_indices(u64 ib);
// The arithmetic of packed_indices, pure: header dwords `d0`, `d1` and the block records read (empty where there
// are none or they could not be read: the furthest placement is then the format's maximum).
[[nodiscard]] u64 packed_indices_len(u32 d0, u32 d1, std::span<const u8> records) noexcept;

// The address a view of a ray-tracing structure names: a shader view of dimension 11 (RAYTRACING_ACCELERATION_
// STRUCTURE), its Location in the description's dwords 4 and 5, not 0. Only with the builder's calls hooked.
[[nodiscard]] std::optional<u64> structure_view(const descriptor::View& view) noexcept;

// In place of the DLL's GetRaytracingAccelerationStructurePrebuildInfo(inputs, stream, info): `info` (24 bytes)
// is the host's answer (rt.rs), or without host ray tracing the DLL's own.
void prebuild(usize self, const u8* inputs, const u8* stream, u8* info);
// In place of BuildRaytracingAccelerationStructureBatched2X(list, count, descs).
void build(usize self, usize list, u32 count, const u8* descs);
// In place of RehydrateRaytracingAccelerationStructureBatched2X(list, count, descs, cpu): S_OK (0).
i32 rehydrate(usize self, usize list, u32 count, const u8* descs, const u64* cpu);
// In place of CopyRaytracingAccelerationStructure(list, destination, source, mode).
void copy(usize self, usize list, u64 dest, u64 source, u32 mode);

// In place of xmem_alloc_wc_256_or_break(size): a host buffer's card address (rt.rs), or `title(ctx, size)`.
[[nodiscard]] u64 structure_block(u64 size, void* ctx, u64 (*title)(void* ctx, u64 size));
// In place of xmem_free_bvh(at): true where the title's own function is to run as well.
[[nodiscard]] bool structure_freed(u64 at);
// The hooks are in place; `console_prebuild` is what the prebuild's import was bound to.
void now_hooked(usize console_prebuild);
// The addresses of the title's arena global and its allocation-failure counts (0 / none: not known).
void arena_at(usize global, std::optional<usize> failures);

// The size of the range the title's arena handed out at `at`, 0 where it did not or without an arena. Takes a
// title lock: call with no lock of the layer held.
[[nodiscard]] u64 handed_out(u64 at);
// Whether `at` lies in the title's arena's block; false without an arena. A title lock, as handed_out.
[[nodiscard]] bool in_arena(u64 at);

namespace detail {
// For tests and refdiff: hooked off, the console prebuild, arena and failures 0.
void reset_for_tests() noexcept;
}  // namespace detail

}  // namespace larp::gpu::bvh
