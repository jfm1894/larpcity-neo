// rt.rs's Ready (port of larp-gpu rt.rs at 06c7b857, rt-4 of gpu-mods-a): what host ray tracing needs, made once
// at the first ask (ready, made, make_ready), the positions' pool and its passes (Copies, make_copies, which sets
// rt-3's pool), the empty top level (make_empty), the layer's buffers (buffer), UAV barriers and our compute passes
// (Pass, RootShape, pass) with their five HLSL sources verbatim (rt_ready_hlsl.cpp: DECODE, POSITIONS, INSTANCES,
// TRIANGLES, COPY). Not ported: Ready's counts mapping (diagnostics only).
//
// Host objects are opaque HostRefs (each holds one reference: a device, a resource, a root signature, a pipeline,
// a compiled blob, a list). Every D3D12, compiler and host ask is a `ReadyCalls` entry; making, naming and the
// reserved pool's asks go through rt-3's PoolCalls as there. real_ready_calls() (rt_ready_win.cpp) are the real
// ones; new_list, keep, close and execute (Host::new_list and HostList's, host.rs step 15a) and made_at (made.rs)
// stay null until those land: until then make_empty, so Ready, is none.
#pragma once

#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "larp/core/base.h"
#include "larp/gpu/rt.h"
#include "larp/gpu/rt_memory.h"
#include "larp/shader/emit/sites.h"

namespace larp::gpu::rt {

// The first dwords of the counts buffer: the sites' counters, the instance misses, then the samples of the
// committed hits.
inline constexpr u32 kCountDwords = shader::emit::sites::kSamplesAt + shader::emit::sites::kSamples;
// What a replacement that reads positions counts, from this dword of the counts buffer (byte 34000).
inline constexpr u32 kPositionCountsAt = 34000 / 4;
inline constexpr u32 kPositionCounts = 16;
static_assert(kCountDwords <= kPositionCountsAt);
// Dwords of the counts buffer.
inline constexpr u32 kCountsDwords = kPositionCountsAt + kPositionCounts;
// Bytes of vertex format 16's header before the vertex buffer (kPositions).
inline constexpr u64 kHeader = 32;
// D3D12_RAYTRACING_TIER_1_1.
inline constexpr i32 kTier11 = 11;

// ---- our passes ----

// A compute pass of ours: its root signature and pipeline.
struct Pass {
  HostRef root;
  HostRef pso;
};

// Root parameters: `constants` constants at b0, then root SRVs and UAVs from register 0 each.
struct RootShape {
  u32 constants = 0;
  u32 srvs = 0;
  u32 uavs = 0;
};
inline constexpr RootShape kDecodeRoot{4, 1, 1};
// kInstances: the copies' offsets beside the table (t2), the instance array (u2).
inline constexpr RootShape kInstancesRoot{4, 3, 3};
inline constexpr RootShape kTrianglesRoot{16, 3, 1};
inline constexpr RootShape kCopyRoot{4, 0, 1};

// A root parameter as host.rs's root_param_constants / root_param_descriptor make them: 32-bit constants (`values`
// at b<reg>), or a root SRV / UAV at t<reg> / u<reg>; space 0, visible to all.
struct RootParam {
  enum class Kind : u8 { Constants, Srv, Uav };
  Kind kind = Kind::Constants;
  u32 reg = 0;
  u32 values = 0;
};

// The HLSL of our passes, as rt.rs has them (rt_ready_hlsl.cpp).
extern const std::string_view kDecode;
extern const std::string_view kPositions;
extern const std::string_view kInstances;
extern const std::string_view kTriangles;
extern const std::string_view kCopy;

// The bytes kDecode writes for `triangles` triangles, on 256 bytes: 12 a pair.
[[nodiscard]] u64 decoded_indices(u32 triangles) noexcept;

// D3D12_RESOURCE_BARRIER with its UAV member (32 bytes; rt_ready_win.cpp checks it against d3d12.h).
struct Barrier {
  i32 type = 0;
  i32 flags = 0;
  void* resource = nullptr;
  u64 rest[2] = {};
};
static_assert(sizeof(Barrier) == 32);
// D3D12_RESOURCE_BARRIER_TYPE_UAV.
inline constexpr i32 kBarrierUav = 2;
// A UAV barrier of every resource; of `resource` (borrowed: the barrier holds no reference).
[[nodiscard]] Barrier uav_barrier() noexcept;
[[nodiscard]] Barrier uav_barrier_for(const HostRef& resource) noexcept;

// D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC (48 bytes).
struct BuildDesc {
  u64 dest = 0;
  Inputs inputs{};
  u64 source = 0;
  u64 scratch = 0;
};
static_assert(sizeof(BuildDesc) == 48);

// ---- Ready ----

// The positions' pool and passes.
struct Copies {
  // The pool, held for the process's life: a reserved buffer mapped where its ranges lie, or one made whole.
  HostRef pool;
  u64 gpu = 0;
  // Our pass that writes a bottom level's copy (kTriangles), that copies a range of the pool to another (kCopy),
  // and kInstances, which also writes the instance array.
  Pass triangles;
  Pass copy;
  Pass instances;
};

// What the host side needs, made once: the device's ray-tracing interface (ID3D12Device5), our passes, the empty
// top level and the counts' buffer, with their card addresses.
struct Ready {
  HostRef device;
  Pass decode;
  Pass positions;
  HostRef empty;
  u64 empty_gpu = 0;
  HostRef counts;
  u64 counts_gpu = 0;
  Copies copies;
};

// Ready, made at the first ask (and the line said where it cannot be); null without the builder's hooks or below
// ray-tracing tier 1.1. For the process's life.
[[nodiscard]] const Ready* ready();
// Ready if it is made, without making it.
[[nodiscard]] const Ready* made() noexcept;
[[nodiscard]] std::optional<Ready> make_ready();
// The pool (in unordered access for good) and its passes; sets rt-3's pool. A reserved buffer where one can be
// made, else whole.
[[nodiscard]] std::optional<Copies> make_copies(const HostRef& device, u64 size);
// The empty top level, built on a list of ours and run now (`device`: Ready's).
[[nodiscard]] HostRef make_empty(const HostRef& device);
// A device-local buffer that shaders may write, starting in `state`; `what` it is for (null: none, counted).
[[nodiscard]] HostRef buffer(u64 size, u32 state, const char* what);
// One of our passes, `source` compiled for a root signature of `shape` (none: said).
[[nodiscard]] std::optional<Pass> pass(const HostRef& device, const char* what, std::string_view source,
                                       const RootShape& shape);
// Pass::bind: its root signature and pipeline on the open list `list` (ID3D12GraphicsCommandList).
void bind(const Pass& p, void* list);

// ---- calls ----

// D3DCompile's answer: failed (with the error blob's text where there is one), or the code (null: none given).
struct Compiled {
  bool failed = false;
  HostRef code;
  std::optional<std::string> errors;
};

struct ReadyCalls {
  // bvh::hooked().
  bool (*hooked)() = nullptr;
  // host()'s device (null: no host).
  HostRef (*host_device)() = nullptr;
  // host::raytracing_tier of the device (none: unknown).
  std::optional<i32> (*raytracing_tier)(const HostRef& device) = nullptr;
  // The device as ID3D12Device5 (null: not one).
  HostRef (*device5)(const HostRef& device) = nullptr;
  // Host::shared_buffer(Pool::RayTracing, size): the buffer and its mapping (none: none).
  std::optional<std::pair<HostRef, u8*>> (*shared_buffer)(u64 size) = nullptr;
  // heaps::buffer(device, Kind::Card, Pool::RayTracing, size, state, ALLOW_UNORDERED_ACCESS) (null: none).
  HostRef (*heaps_buffer)(const HostRef& device, u64 size, u32 state) = nullptr;
  // made::at(what, size).
  void (*made_at)(const char* what, u64 size) = nullptr;
  // CreateCommittedResource of a buffer of `width` in the default heap, ALLOW_UNORDERED_ACCESS, in `state`: the
  // resource (null where D3D12 gave none), or the error's text.
  std::expected<HostRef, std::string> (*committed)(const HostRef& device, u64 width, u32 state) = nullptr;
  // hostmem::committed(Pool::RayTracing, the default heap, buffer).
  void (*hostmem_committed)(const HostRef& buffer) = nullptr;
  // ID3D12Device5::GetRaytracingAccelerationStructurePrebuildInfo.
  void (*prebuild)(const HostRef& device, const Inputs& inputs, PrebuildInfo& info) = nullptr;
  // Host::new_list (null: none), its list as ID3D12GraphicsCommandList4 (null: not one), the build on that,
  // HostList::keep, close and Host::execute of the one list.
  HostRef (*new_list)() = nullptr;
  HostRef (*list4)(const HostRef& list) = nullptr;
  void (*build)(const HostRef& list4, const BuildDesc& desc) = nullptr;
  void (*keep)(const HostRef& list, const HostRef& object) = nullptr;
  void (*close)(const HostRef& list) = nullptr;
  void (*execute)(const HostRef& list) = nullptr;
  // D3DCompile(source, no name, no defines or includes, "main", "cs_5_1", 0, 0).
  Compiled (*compile)(std::string_view source) = nullptr;
  // host::root_signature_from_params (null: failed).
  HostRef (*root_signature)(const HostRef& device, std::span<const RootParam> params) = nullptr;
  // CreateComputePipelineState of `code` under `root`, or the error's text.
  std::expected<HostRef, std::string> (*pipeline)(const HostRef& device, const HostRef& root,
                                                  const HostRef& code) = nullptr;
  // SetComputeRootSignature and SetPipelineState on `list`.
  void (*set_root)(void* list, const HostRef& root) = nullptr;
  void (*set_pipeline)(void* list, const HostRef& pso) = nullptr;
  // The lines: host ray tracing off (warn), the device's tier (info), the tier too low (warn), the pool or its
  // passes not made (warn, MiB), on (info, MiB), no buffer (warn), a pass that does not compile / has no pipeline.
  void (*said_off)() = nullptr;
  void (*said_tier)(i32 tier) = nullptr;
  void (*said_tier_low)() = nullptr;
  void (*said_no_pool)(u64 mb) = nullptr;
  void (*said_on)(u64 mb) = nullptr;
  void (*said_no_buffer)(const std::string& error, u64 size) = nullptr;
  void (*said_compile)(const char* what, const std::string& errors) = nullptr;
  void (*said_no_pipeline)(const char* what, const std::string& error) = nullptr;
};
[[nodiscard]] const ReadyCalls& ready_calls() noexcept;
void set_ready_calls(const ReadyCalls& calls) noexcept;
[[nodiscard]] ReadyCalls real_ready_calls() noexcept;

}  // namespace larp::gpu::rt
