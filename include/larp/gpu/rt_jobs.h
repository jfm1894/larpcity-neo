// rt.rs's calls (port of larp-gpu rt.rs at 06c7b857, rt-6 of gpu-mods-a): the builder DLL's build, rehydrate and
// copy calls answered by host structures. A call's descriptions are read into jobs (Job, job, geometry, post_asks,
// title_scratch: the host copies they read are noted, COPIES), sized by the host device (size_job), placed in the
// title's structure memory (rt-3's placed) and recorded on the title's list (record: the copies brought up to date,
// then rt-7's record_jobs); a copy is recorded here (copied). place_transforms and next_indexed are rt-7's helpers.
// Not ported: the diagnostics (the jobs' instance descriptions and sources, leaf_flags, the TOPS/MADE records, the
// transforms' check).
//
// What it asks outside rt.rs (Ready, the device's prebuild, placed and allocate, the host copies, the list's
// recording and its commands, scratch, the draw state, pieces' readable copy, bvh's packed_indices, record_jobs, the
// lines) is a `JobCalls` entry; real_job_calls() (rt_jobs_win.cpp) are the real ones (record_jobs null until rt-7:
// no passes). install_jobs() (called by rt::install()) fills BvhCalls rt_built/rt_rehydrated/rt_copied.
#pragma once

#include <array>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/rt.h"
#include "larp/gpu/rt_map.h"
#include "larp/gpu/rt_memory.h"
#include "larp/gpu/rt_ready.h"

namespace larp::gpu::list {
struct HostList;
struct RecordState;
}  // namespace larp::gpu::list

namespace larp::gpu::rt {

// Thread groups a pass of ours dispatches at most in x (D3D12's limit is 65535).
inline constexpr u32 kMostPassGroups = 65535;
// D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE, _COMPACT; POSTBUILD_INFO_COMPACTED_SIZE.
inline constexpr u32 kCopyClone = 0;
inline constexpr u32 kCopyCompact = 1;
inline constexpr u32 kPostCompactedSize = 0;

// A host copy of title memory as the jobs read it (shadow::Shadow): the copy (opaque), whether the card owns the
// memory, the title range it copies and its card address.
struct Copy {
  std::shared_ptr<void> shadow;
  bool owned = false;
  u64 start = 0;
  u64 len = 0;
  u64 gpu_base = 0;
  [[nodiscard]] u64 left(u64 at) const noexcept { return start + len > at ? start + len - at : 0; }
  [[nodiscard]] u64 gpu(u64 at) const noexcept { return gpu_base + (at - start); }
};

// A packed index buffer to decode: the geometry, the source (host address on 16 and its bias), its triangles, the
// corner swap.
struct Decode {
  usize geometry = 0;
  std::pair<u64, u64> source;
  u32 triangles = 0;
  bool swap = false;
};
// Quantised positions (vertex format 16) to decode: the geometry, the source of the header and vertices, the
// vertices, the stride.
struct Positions {
  usize geometry = 0;
  std::pair<u64, u64> source;
  u32 vertices = 0;
  u32 stride = 0;
};
// A geometry's 3x4 transform: the geometry, its title address, its 48 bytes as read at the call (place_transforms
// puts them in the list's upload memory).
struct Transform {
  usize geometry = 0;
  u64 at = 0;
  std::array<u32, 12> bytes{};
};

// One structure of a call, as the host builds it.
struct Job {
  u64 dest = 0;
  bool top = false;
  u32 flags = 0;
  u32 count = 0;
  // Bottom level: the geometry descriptions (host addresses), what to decode, the transforms.
  std::vector<GeometryDesc> geometries;
  std::vector<Decode> decodes;
  std::vector<Positions> positions;
  std::vector<Transform> transforms;
  // Top level: the title's instance array (host address, its bias from 16 bytes), its range (rt-7).
  std::optional<std::pair<u64, u32>> instances;
  std::shared_ptr<Range> array;
  // The host's sizes of the structure, built in full (size_job).
  PrebuildInfo info;
  // A build's: the block its destination lies in (none for a rehydrate's), the span of its bytes in a reserved
  // block and the bytes it was taken for, its range of the title's scratch (host address, bytes).
  std::optional<HostRef> block;
  std::optional<std::pair<Held, u64>> span;
  std::optional<std::pair<u64, u64>> scratch;
  // Where the title asks for the structure's compacted size.
  std::vector<u64> posts;
};

// In place of the DLL's BuildRaytracingAccelerationStructureBatched2X(list, count, descs).
void built(usize list, u32 count, const u8* descs);
// In place of RehydrateRaytracingAccelerationStructureBatched2X(list, count, descs, cpu): full builds.
void rehydrated(usize list, u32 count, const u8* descs, const u64* cpu);
// In place of CopyRaytracingAccelerationStructure(list, dest, source, mode).
void copied(usize list, u64 dest, u64 source, u32 mode);

// The scratch the title gave the build at `dest`: (host address, bytes to the next build's range of `all` or the
// copy's end); none (counted, the record at `dest` ends) without one, not owned by the card, or not on 256 bytes.
[[nodiscard]] std::optional<std::pair<u64, u64>> title_scratch(u64 dest, u64 at, std::span<const u64> all);
// The compacted-size asks of the 80-byte build description at `d` (others counted, said once per type).
[[nodiscard]] std::vector<u64> post_asks(u64 d);
// The host form of the D3D12 inputs at `inputs` for a structure at `dest` (none: refused, the record ends).
[[nodiscard]] std::optional<Job> job(u64 dest, u64 inputs);
// The host's sizes of `job` built in full, into job.info.
void size_job(const Ready& ready, Job& job);
// A geometry description at `g` in host form with the build's addresses, and what to decode, its transform; the
// host copies it reads go into `copies`.
struct Geometry {
  GeometryDesc desc;
  std::optional<std::tuple<std::pair<u64, u64>, u32, bool>> decode;
  std::optional<std::pair<std::pair<u64, u64>, u32>> positions;
  std::optional<std::pair<u64, std::array<u32, 12>>> transform;
};
[[nodiscard]] std::expected<Geometry, Refusal> geometry(u64 g, std::vector<std::tuple<Copy, u64, u64>>& copies);
// The jobs' transforms into `l`'s upload memory (none: the jobs with transforms are taken out, their records end).
void place_transforms(const list::HostList* l, std::vector<Job>& jobs);
// Records `jobs` on the host list of the title's list `list` (the copies they read brought up to date first).
void record(usize list, std::vector<Job> jobs, bool rehydrate);
// The host copies the jobs being made read (this thread's), with the title range; record takes them.
[[nodiscard]] std::vector<std::tuple<Copy, u64, u64>>& copies_now() noexcept;

// The next entry for a job index from an index-sorted table (null: none).
// (`items`: a vector or span of (index, T) pairs.)
template <class Items>
[[nodiscard]] auto next_indexed(const Items& items, usize& cursor, usize index)
    -> const typename Items::value_type::second_type* {
  while (cursor < items.size() && items[cursor].first < index) ++cursor;
  if (cursor >= items.size()) return nullptr;
  if (items[cursor].first != index) return nullptr;
  return &items[cursor++].second;
}

// ---- calls ----

struct JobCalls {
  // rt_ready.h's ready() (made at the ask) and made() (null: none).
  const Ready* (*ready)() = nullptr;
  const Ready* (*made)() = nullptr;
  // Ready's device's GetRaytracingAccelerationStructurePrebuildInfo (ReadyCalls::prebuild).
  void (*prebuild)(const Ready& ready, const Inputs& inputs, PrebuildInfo& info) = nullptr;
  // rt-3's placed and allocate.
  std::optional<std::pair<HostRef, Held>> (*placed)(u64 dest, u64 need, const char* what) = nullptr;
  std::shared_ptr<Range> (*allocate)(u64 len, u64 triangles, bool array) = nullptr;
  // shadow::find(at, len) (none: no copy); Shadow::refresh(list, at, len, its ask) of a copy.
  std::optional<Copy> (*find)(u64 at, u64 len) = nullptr;
  void (*refresh)(const list::HostList* list, const Copy& copy, u64 at, u64 len) = nullptr;
  // list::with_recording: `body` on the host list and draw state of the title's list `list`; false: not one of ours.
  bool (*with_recording)(usize list,
                         const std::function<void(const list::HostList*, list::RecordState*)>& body) = nullptr;
  // The list as ID3D12GraphicsCommandList4 (null: not one; borrowed), its ResourceBarrier of UAV barriers and
  // CopyRaytracingAccelerationStructure.
  void* (*list4)(const list::HostList* list) = nullptr;
  void (*barriers)(void* list4, std::span<const Barrier> barriers) = nullptr;
  void (*copy_structure)(void* list4, u64 dest, u64 source, u32 mode) = nullptr;
  // Pass::bind on the list, SetComputeRoot32BitConstants, SetComputeRootUnorderedAccessView, Dispatch.
  void (*bind)(const Pass& pass, const list::HostList* list) = nullptr;
  void (*constants)(const list::HostList* list, u32 index, std::span<const u32> values, u32 offset) = nullptr;
  void (*root_uav)(const list::HostList* list, u32 index, u64 gpu) = nullptr;
  void (*dispatch)(const list::HostList* list, u32 x, u32 y, u32 z) = nullptr;
  // HostList::noted_barrier, keep(resource), hold of two ranges, scratch(len) (none: no upload memory).
  void (*noted_barrier)(const list::HostList* list) = nullptr;
  void (*keep)(const list::HostList* list, const HostRef& resource) = nullptr;
  void (*hold_ranges)(const list::HostList* list, std::array<std::shared_ptr<Range>, 2> ranges) = nullptr;
  std::optional<std::pair<u64, u8*>> (*scratch)(const list::HostList* list, u64 len) = nullptr;
  // The draw state's host_compute_lost.
  void (*host_compute_lost)(list::RecordState* state) = nullptr;
  // pieces::readable(at, len, Reader::Header) (null: `at`); bvh::packed_indices(ib) (null: 0).
  u64 (*pieces_readable)(u64 at, u64 len) = nullptr;
  u64 (*packed_indices)(u64 ib) = nullptr;
  // rt-7's record_jobs: whether passes of ours were recorded (null: none).
  bool (*record_jobs)(const Ready& ready, const list::HostList* list, std::vector<Job> jobs, bool rehydrate) = nullptr;
  // The lines (warn): a build's scratch not in memory the card owns (once), post-build information of another type
  // (once per type), a copy of another mode (once per mode).
  void (*said_scratch_not_owned)(u64 at) = nullptr;
  void (*said_post_other)(u32 kind, u64 dest) = nullptr;
  void (*said_copy_other)(u32 mode) = nullptr;
};
[[nodiscard]] const JobCalls& job_calls() noexcept;
void set_job_calls(const JobCalls& calls) noexcept;
[[nodiscard]] JobCalls real_job_calls() noexcept;

// BvhCalls rt_built/rt_rehydrated/rt_copied (the table read first, its other entries kept).
void install_jobs() noexcept;

}  // namespace larp::gpu::rt
