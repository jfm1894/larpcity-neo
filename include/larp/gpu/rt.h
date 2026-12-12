// Port of larp-gpu rt.rs (Rust 06c7b857), its release code, in steps (gpu-mods-a rt-2..rt-7). rt.rs builds host
// ray-tracing structures in place of the console's: the title's prebuild, build, rehydrate and copy calls into the
// builder DLL (bvh.rs hooks them) are answered by the host device's structures, built from the title's
// descriptions.
//
// rt-2, here: the description side. Why a structure gets no host structure (Refusal), the counters (C, POS), the
// vertex formats the host builds from (component, vertex_bytes), the D3D12 inputs and geometry descriptions as the
// host takes them (header, describe, host_inputs) and the prebuild in place of the DLL's. What it needs of others
// (title memory reads, Ready until rt-4 makes it, the host device's prebuild, the warn line) is an `RtCalls` entry;
// real_rt_calls() (rt_win.cpp) are the real ones. count(hash) and the per-program counts (P) come with their
// callers in rt-5. Not ported: the diagnostics (counter names, the report, Refusal::name, the structure checks).
#pragma once

#include <array>
#include <atomic>
#include <expected>
#include <map>
#include <mutex>
#include <optional>
#include <span>

#include "larp/core/base.h"

namespace larp::gpu::rt {

// ---- counts ----

// Positions' counts (POS): copies written (and of them in their own range again), their triangles, copies refused
// (no room), copies of a copy, instance arrays written, arrays refused, (diagnostics: 7, 8), arrays moved.
inline constexpr usize kXWritten = 0;
inline constexpr usize kXInPlace = 1;
inline constexpr usize kXTriangles = 2;
inline constexpr usize kXRefused = 3;
inline constexpr usize kXCopied = 4;
inline constexpr usize kXArrays = 5;
inline constexpr usize kXArraysRefused = 6;
inline constexpr usize kXArraysMoved = 9;
inline constexpr usize kPosCount = 10;

// The calls' and structures' counts (C), as rt.rs numbers them.
inline constexpr usize kCBuilds = 0;
inline constexpr usize kCUpdates = 1;
inline constexpr usize kCRehydrates = 2;
inline constexpr usize kCCopies = 3;
inline constexpr usize kCUpdateWithout = 4;
inline constexpr usize kCTops = 5;
inline constexpr usize kCFreed = 6;
inline constexpr usize kCFreedOther = 7;
inline constexpr usize kCCopyWithout = 8;
inline constexpr usize kCNoMemory = 9;
inline constexpr usize kCNoList = 10;
inline constexpr usize kCInPlace = 11;
inline constexpr usize kCDecoded = 12;
inline constexpr usize kCPositions = 13;
inline constexpr usize kCPositionVertices = 14;
inline constexpr usize kCCallBuilds = 15;
inline constexpr usize kCCallRehydrates = 16;
inline constexpr usize kCCallCopies = 17;
inline constexpr usize kCCompacted = 18;
inline constexpr usize kCCompactedFrom = 19;
inline constexpr usize kCCompactedTo = 20;
inline constexpr usize kCCompactUnflagged = 21;
inline constexpr usize kCCompactUnread = 22;
inline constexpr usize kCCopyOtherMode = 23;
inline constexpr usize kCPostAsked = 24;
inline constexpr usize kCPostGiven = 25;
inline constexpr usize kCPostUnflagged = 26;
inline constexpr usize kCPostNoCopy = 27;
inline constexpr usize kCPostOtherType = 28;
inline constexpr usize kCPostNoBuffer = 29;
inline constexpr usize kCTransforms = 30;
inline constexpr usize kCPrebuildBottom = 31;
inline constexpr usize kCPrebuildTop = 32;
inline constexpr usize kCPrebuildConsole = 33;
inline constexpr usize kCPrebuildStream = 34;
inline constexpr usize kCEndedWithMemory = 35;
inline constexpr usize kCEndedUnleased = 36;
inline constexpr usize kCRehydrateOver = 37;
// 38: diagnostics only (C_NAMED_ENDED).
inline constexpr usize kCSlabsMade = 39;
inline constexpr usize kCSlabsReleased = 40;
inline constexpr usize kCBlocksMade = 41;
inline constexpr usize kCBlocksReleased = 42;
inline constexpr usize kCBlocksTitle = 43;
inline constexpr usize kCLarger = 44;
inline constexpr usize kCUnplaced = 45;
inline constexpr usize kCFreedNeither = 46;
inline constexpr usize kCAside = 47;
inline constexpr usize kCScratchNone = 48;
inline constexpr usize kCScratchNotOwned = 49;
inline constexpr usize kCScratchShort = 50;
inline constexpr usize kCScratchUnaligned = 51;
inline constexpr usize kCUpdateResized = 52;
// Builds refused, by Refusal, from here; prebuilds answered 0, by Refusal, from kCPrebuildZero.
inline constexpr usize kCRefused = 53;

// Why a structure gets no host structure. Those header() and describe() find (a format, a stride, procedural, the
// layout, a description that cannot be read) are of the description alone, and the prebuild answers 0 for them;
// the others only a build's buffers show.
enum class Refusal : u8 {
  VertexFormat,
  IndexFormat,
  // A stride that is not a multiple of the vertex format's component (the description), or a buffer's host address
  // that is not on its element's size (the build).
  Alignment,
  // A vertex, index or instance buffer with no host copy.
  NoCopy,
  Procedural,
  // Descriptions through an array of pointers.
  Layout,
  // A description that cannot be read.
  Unreadable,
  // Vertex format 16 whose header (the 32 bytes before the vertex buffer) is not readable title memory.
  Header,
};
inline constexpr std::array<Refusal, 8> kRefusals = {Refusal::VertexFormat, Refusal::IndexFormat, Refusal::Alignment,
                                                     Refusal::NoCopy,       Refusal::Procedural,  Refusal::Layout,
                                                     Refusal::Unreadable,   Refusal::Header};
[[nodiscard]] usize index(Refusal r) noexcept;
// A build refused.
void count(Refusal r) noexcept;
// A prebuild answered 0.
void zero(Refusal r) noexcept;

inline constexpr usize kCPrebuildZero = kCRefused + kRefusals.size();
inline constexpr usize kCCount = kCPrebuildZero + kRefusals.size();

// The counters (rt.rs's statics C, POS, TIER and MET_AT_OPEN), for the process's life.
[[nodiscard]] std::atomic<u64>& c(usize i) noexcept;
[[nodiscard]] std::atomic<u64>& pos(usize i) noexcept;
[[nodiscard]] std::atomic<u64>& tier() noexcept;

// ---- D3D12's structures as the host passes them (rt_win.cpp checks them against d3d12.h) ----

// D3D12_RAYTRACING_GEOMETRY_DESC with its triangles (56 bytes).
struct GeometryDesc {
  i32 type = 0;  // D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES
  i32 flags = 0;
  u64 transform3x4 = 0;
  i32 index_format = 0;
  i32 vertex_format = 0;
  u32 index_count = 0;
  u32 vertex_count = 0;
  u64 index_buffer = 0;
  u64 vertex_start = 0;
  u64 vertex_stride = 0;
};
static_assert(sizeof(GeometryDesc) == 56);

// D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS (24 bytes): the instances' address for a top level, the
// geometries' array for a bottom level.
struct Inputs {
  i32 type = 0;  // 0 top level, 1 bottom level
  i32 flags = 0;
  u32 num_descs = 0;
  i32 descs_layout = 0;  // D3D12_ELEMENTS_LAYOUT_ARRAY
  union {
    u64 instance_descs = 0;
    const GeometryDesc* geometry_descs;
  };
};
static_assert(sizeof(Inputs) == 24);

// D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO.
struct PrebuildInfo {
  u64 result = 0;
  u64 scratch = 0;
  u64 update_scratch = 0;
};

// ---- the description side ----

// The component bytes of a vertex format the host builds from (tier 1.1), none for others.
[[nodiscard]] std::optional<u64> component(u32 format) noexcept;
// The bytes of one vertex of a format component() takes.
[[nodiscard]] u64 vertex_bytes(u32 format) noexcept;

// Geometries of one bottom level the host builds and sizes at most (the rest of a longer list are not built).
inline constexpr u32 kMostGeometries = 1u << 16;

// The 24-byte D3D12 inputs at `at` (type, flags, count, layout, pointer) as the host takes them: the level, the
// D3D12 build flags (the title's bits above them dropped), the count, the title address of the instance or geometry
// descriptions. A layout other than an array is refused (with descriptions to read).
struct Header {
  bool top = false;
  u32 flags = 0;
  u32 count = 0;
  u64 descs = 0;
};
[[nodiscard]] std::expected<Header, Refusal> header(u64 at);

// A geometry description as the host builds it, from its 56 bytes alone (describe), and the title's side of it that
// the build reads buffers by: the title's index and vertex formats, the description's transform field (an address,
// or at a prebuild a marker: 0 none, else one), index and vertex counts, index and vertex buffers (title
// addresses), stride (the low 15 bits), corner swap (stride bit 15).
struct Described {
  GeometryDesc desc;
  u32 index_format = 0;
  u32 vertex_format = 0;
  u64 transform = 0;
  u32 indices = 0;
  u32 vertices = 0;
  u64 ib = 0;
  u64 vb = 0;
  u64 stride = 0;
  bool swap = false;
};
// The geometry description (56 bytes) at `g` in host form, reading no buffer. Format 16 (quantised positions) is
// decoded to R32G32B32_FLOAT with a stride of 12, the packed index format 53 to R16_UINT, three indices a triangle.
// Each address the build will have (a transform where the field is not 0, an index buffer where there is an index
// format, a vertex buffer where there are vertices) is `stand_in` here, the others 0.
[[nodiscard]] std::expected<Described, Refusal> describe(u64 g, u64 stand_in);

// D3D12 inputs of a structure: `count` instances at `instances` for a top level, `geometries` for a bottom level.
[[nodiscard]] Inputs host_inputs(bool top, u32 flags, u32 count, std::span<const GeometryDesc> geometries,
                                 u64 instances) noexcept;

// The instance counts the title asked top-level sizes for (prebuild): the host's size to the largest count answered
// with it. Hold the lock while using the map.
struct TopAsks {
  std::mutex lock;
  std::map<u64, u32> by_size;
};
[[nodiscard]] TopAsks& top_asks() noexcept;

// ---- calls ----

struct RtCalls {
  // host::read_into: title memory at `at` into `dst`; false if not readable.
  bool (*read_into)(u64 at, std::span<u8> dst) = nullptr;
  // ready(): made at the first ask; its empty top level's address, none without host ray tracing (the builder's
  // calls not hooked, or Ready could not be made). Null: none. Real: rt_ready.h's ready().
  std::optional<u64> (*ready_empty_gpu)() = nullptr;
  // Ready's device's GetRaytracingAccelerationStructurePrebuildInfo(inputs, info) (real: Ready made, through
  // ReadyCalls::prebuild).
  void (*device_prebuild)(const Inputs& inputs, PrebuildInfo& info) = nullptr;
  // The warn line of a prebuild with a stream description (said once).
  void (*said_stream)(u64 stream) = nullptr;
};
[[nodiscard]] const RtCalls& rt_calls() noexcept;
void set_rt_calls(const RtCalls& calls) noexcept;
// The real calls (rt_win.cpp).
[[nodiscard]] RtCalls real_rt_calls() noexcept;

// Reads a T of title memory (none at 0).
template <class T>
[[nodiscard]] std::optional<T> read(u64 at) {
  if (at == 0 || rt_calls().read_into == nullptr) return std::nullopt;
  T v{};
  if (!rt_calls().read_into(at, std::span<u8>(reinterpret_cast<u8*>(&v), sizeof(T)))) return std::nullopt;
  return v;
}

// In place of the DLL's GetRaytracingAccelerationStructurePrebuildInfo(inputs, stream, info): the sizes (result,
// scratch, update scratch) the title is told for a structure of the 24-byte D3D12 inputs at `inputs`, the host
// device's prebuild of them; 0 for inputs the layer does not build by their description (counted by why), which the
// title takes as no structure. None without host ray tracing: the console library answers (bvh). A stream
// description that is not null is said once, counted and not read.
[[nodiscard]] std::optional<std::array<u64, 3>> prebuild(u64 inputs, u64 stream);

// Fills bvh's BvhCalls::rt_prebuild (the rest of the table as it was), then install_memory(), install_map(),
// install_show(), install_jobs() and install_record().
void install() noexcept;

}  // namespace larp::gpu::rt
