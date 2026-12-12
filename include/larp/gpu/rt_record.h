// rt.rs's recording of host structure builds (port of larp-gpu rt.rs at 06c7b857, rt-7 of gpu-mods-a): record_jobs
// records a call's jobs (rt_jobs.h) on the title's list: the packed indices and quantised positions decoded, the top
// levels' instances written with their instance arrays (instance_array, ARRAYS), the builds into the structures'
// memory (placed, a prebuilt structure's range of a slab or the mapped one's), each record put in the map, the
// bottom levels' copies of their positions (write_copies), the compacted sizes the title asks for answered
// (post_build, give_sizes). arrays_end lets the arrays named in memory the title gives back go. Not ported: the
// diagnostics (count_instances, the TOPS/MADE records).
//
// What it asks outside rt.rs's ported items (buffers, card addresses, names, the list's commands beyond rt-6's,
// Lease::take, range_at, shown_built, the host's shared scratch, pieces, bufobj, regions, cardzones, the host copies'
// upload state and card writes) is a `RecordCalls` entry; real_record_calls() (rt_record_win.cpp) are the real ones.
// The list's own commands (cast, barriers, bind, constants, UAV views, dispatch, keep, scratch, allocate) are rt-6's
// JobCalls. install_record() (called by rt::install()) fills JobCalls::record_jobs and PoolCalls::arrays_end.
#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/rt.h"
#include "larp/gpu/rt_jobs.h"
#include "larp/gpu/rt_map.h"
#include "larp/gpu/rt_memory.h"
#include "larp/gpu/rt_ready.h"

namespace larp::gpu::list {
struct HostList;
}  // namespace larp::gpu::list

namespace larp::gpu::rt {

// D3D12's (and the title's build descriptions') ALLOW_COMPACTION build flag.
inline constexpr u32 kAllowCompaction = 0x2;
// D3D12_RESOURCE_STATE_COMMON, _UNORDERED_ACCESS, _NON_PIXEL_SHADER_RESOURCE, _COPY_SOURCE.
inline constexpr u32 kStateCommon = 0;
inline constexpr u32 kStateUnorderedAccess = 0x8;
inline constexpr u32 kStateNonPixelShaderResource = 0x40;
inline constexpr u32 kStateCopySource = 0x800;
// D3D12_RESOURCE_BARRIER_TYPE_TRANSITION and D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES.
inline constexpr i32 kBarrierTransition = 0;
inline constexpr u32 kAllSubresources = 0xFFFFFFFFu;

// host.rs's transition: a transition barrier of `resource` (borrowed) from `before` to `after`, all subresources.
[[nodiscard]] Barrier transition_barrier(const HostRef& resource, u32 before, u32 after) noexcept;
// A transition barrier's states (before, after) as transition_barrier put them.
[[nodiscard]] std::pair<u32, u32> transition_states(const Barrier& b) noexcept;

// D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC.
struct PostbuildDesc {
  u64 dest = 0;
  u32 type = 0;
};

// SCRATCH_MOST: bytes of the layer's own scratch (a rehydrate call's builds) of one call, the most.
[[nodiscard]] std::atomic<u64>& scratch_most() noexcept;

// ARRAYS: the top levels' instance arrays by the structure's name, from its first build until the title gives the
// memory at that name back (arrays_end). Taken with no other lock of rt.rs held but the pool's inside it.
[[nodiscard]] std::mutex& arrays_lock() noexcept;
[[nodiscard]] std::map<u64, std::shared_ptr<Range>>& arrays_now() noexcept;
// The title gives `len` bytes of structure memory at `at` back: the instance arrays of the top levels named there go
// (a list or record that holds one keeps it until it is reset or replaced).
void arrays_end(u64 at, u64 len);
// The range of top-level `job`'s instance array: one for the structure's name, at one place from its first build on,
// for the largest count the title asked a top-level size for that fits the range it gave the structure and no less
// than this build's (a larger build gets a new one, counted). Null when the pool has no room (the record ends).
[[nodiscard]] std::shared_ptr<Range> instance_array(const Job& job);

// A PostBuild of `qwords` qwords, zeroed; null (counted: no memory) when it cannot be made (none without a host).
[[nodiscard]] std::shared_ptr<PostBuild> post_build(u64 qwords);

// One build of record_jobs: its description, its job's index, its qword of the post-build buffer (none: none).
struct BuildEntry {
  BuildDesc desc;
  usize job = 0;
  std::optional<u32> slot;
};
// After the builds on `l`: each compacted-size ask of a structure built here answered from `post` (into a staging
// slot the card owns by a deferred write, else into the host copy of the destination by a copy, declared written);
// the others counted.
void give_sizes(const list::HostList* l, const std::shared_ptr<PostBuild>& post, std::span<const Job> jobs,
                std::span<const BuildEntry> descs);
// The copies of the bottom levels of `writes` (the job's index, its range): kTriangles a geometry.
void write_copies(const Copies& copies, const list::HostList* l, std::span<const Job> jobs,
                  std::span<const std::pair<usize, std::shared_ptr<Range>>> writes);
// rt.rs's record_jobs: `jobs` recorded on `l`; whether a pass of ours ran (JobCalls::record_jobs).
bool record_jobs(const Ready& ready, const list::HostList* l, std::vector<Job> jobs, bool rehydrate);

// ---- calls ----

struct RecordCalls {
  // rt-4's buffer(size, state, what) (null: none); a buffer's card address; host::name.
  HostRef (*buffer)(u64 size, u32 state, const char* what) = nullptr;
  u64 (*gpu)(const HostRef& buffer) = nullptr;
  void (*name)(const HostRef& buffer, const char* text) = nullptr;
  // The list's ResourceBarrier (rt-6's JobCalls::barriers is its List4's) and SetComputeRootShaderResourceView;
  // BuildRaytracingAccelerationStructure on its List4 (`info` null: none); CopyBufferRegion(dest, at, source, from,
  // bytes).
  void (*list_barriers)(const list::HostList* list, std::span<const Barrier> barriers) = nullptr;
  void (*root_srv)(const list::HostList* list, u32 index, u64 gpu) = nullptr;
  void (*build)(void* list4, const BuildDesc& desc, const PostbuildDesc* info) = nullptr;
  void (*copy_region)(const list::HostList* list, const HostRef& dest, u64 at, const HostRef& source, u64 from,
                      u64 bytes) = nullptr;
  // HostList::used_pipeline, cardzones::own, HostList::defer_write of a mapped qword (Written::Mapped(from)).
  void (*used_pipeline)(const list::HostList* list, const char* name) = nullptr;
  void (*zone_own)(const list::HostList* list, const char* name) = nullptr;
  void (*defer_write_mapped)(const list::HostList* list, u64 dest, const u8* from, usize bytes) = nullptr;
  // The list holds a range, a lease, a top level's copies (until it is reset).
  void (*hold_range)(const list::HostList* list, std::shared_ptr<Range> range) = nullptr;
  void (*hold_lease)(const list::HostList* list, std::shared_ptr<Lease> lease) = nullptr;
  void (*hold_ranges)(const list::HostList* list, std::shared_ptr<std::vector<std::shared_ptr<Range>>> ranges) = nullptr;
  // rt-3's Lease::take (null: none), range_at's bytes given (none: none); rt-5b's shown_built.
  std::shared_ptr<Lease> (*lease_take)(u64 size) = nullptr;
  std::optional<u64> (*range_given)(u64 dest) = nullptr;
  void (*shown_built)(const list::HostList* list, u64 dest, const HostRef& resource, u64 gpu, const Held& span,
                      const std::shared_ptr<Holds>& holds) = nullptr;
  // Whether there is a host (false: no post-build buffer, not counted); its shared scratch of the ray-tracing pool
  // (none: none).
  bool (*has_host)() = nullptr;
  std::optional<std::pair<HostRef, u8*>> (*shared_scratch)(u64 size) = nullptr;
  // pieces::holds, pieces::refused(Refused::PostBuild, ..), bufobj::destination, regions::owned.
  bool (*pieces_holds)(u64 at, u64 len) = nullptr;
  void (*pieces_refused)(u64 at, u64 len) = nullptr;
  void (*bufobj_destination)(usize at, usize len) = nullptr;
  bool (*regions_owned)(usize at, usize len) = nullptr;
  // A host copy's upload state (Shadow::uploaded), Shadow::gpu_writes, and its buffer (the copy's resource).
  bool (*copy_uploaded)(const Copy& copy) = nullptr;
  void (*gpu_writes)(const list::HostList* list, const Copy& copy, u64 at, u64 len) = nullptr;
  HostRef (*copy_buffer)(const Copy& copy) = nullptr;
};
[[nodiscard]] const RecordCalls& record_calls() noexcept;
void set_record_calls(const RecordCalls& calls) noexcept;
[[nodiscard]] RecordCalls real_record_calls() noexcept;

// JobCalls::record_jobs and PoolCalls::arrays_end (each table read first, its other entries kept).
void install_record() noexcept;

}  // namespace larp::gpu::rt
