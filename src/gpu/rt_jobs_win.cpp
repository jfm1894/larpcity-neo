// rt.rs's calls: the real JobCalls (gpu/rt_jobs.h): Ready and its device's prebuild, rt-3's placed and allocate, the
// host copies (shadow::find, Shadow::refresh), the title list's recording and the D3D12 commands on it, its scratch,
// keep and hold, the draw state, pieces' readable copy, bvh's packed_indices, rt-7's record_jobs and the warn lines.
#include "larp/gpu/rt_jobs.h"
// (the copies' headers before windows.h, whose rpcndr.h defines `small`)
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include <windows.h>
#include <d3d12.h>

#include <format>
#include <memory>
#include <string>
#include <utility>

#include "larp/core/log.h"
#include "larp/gpu/bvh.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/list.h"
#include "larp/gpu/pieces.h"
#include "larp/gpu/rt_record.h"

namespace larp::gpu::rt {

static_assert(kCopyClone == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE);
static_assert(kCopyCompact == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT);
static_assert(kPostCompactedSize == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE);

namespace {

// The ask the other callers of Shadow::refresh give (askwhy is not ported).
constexpr u32 kAsk = 0;

}  // namespace

JobCalls real_job_calls() noexcept {
  JobCalls c;
  c.ready = [] { return rt::ready(); };
  c.made = [] { return rt::made(); };
  c.prebuild = [](const Ready& ready, const Inputs& inputs, PrebuildInfo& info) {
    if (ready_calls().prebuild != nullptr) ready_calls().prebuild(ready.device, inputs, info);
  };
  c.placed = [](u64 dest, u64 need, const char* what) { return rt::placed(dest, need, what); };
  c.allocate = [](u64 len, u64 triangles, bool array) { return rt::allocate(len, triangles, array); };
  c.find = [](u64 at, u64 len) -> std::optional<Copy> {
    shadow::ShadowRef s = shadow::find(at, len);
    if (!s) return std::nullopt;
    Copy copy;
    copy.owned = s->owned();
    copy.start = s->start;
    copy.len = s->len;
    copy.gpu_base = s->gpu_base;
    copy.shadow = std::move(s);
    return copy;
  };
  c.refresh = [](const list::HostList* l, const Copy& copy, u64 at, u64 len) {
    shadow::Shadow::refresh(std::static_pointer_cast<shadow::Shadow>(copy.shadow),
                            const_cast<void*>(static_cast<const void*>(l)), at, len, kAsk);
  };
  c.with_recording = [](usize list,
                        const std::function<void(const list::HostList*, list::RecordState*)>& body) {
    std::optional<list::Recording> recording = list::recording(reinterpret_cast<object::This>(list));
    if (!recording) return false;
    body(recording->host, recording->state);
    return true;
  };
  c.list4 = [](const list::HostList* l) -> void* {
    ID3D12GraphicsCommandList4* l4 = nullptr;
    if (l->list == nullptr || FAILED(l->list->QueryInterface(IID_PPV_ARGS(&l4))) || l4 == nullptr) return nullptr;
    // Borrowed: the host list holds the list.
    l4->Release();
    return l4;
  };
  c.barriers = [](void* l4, std::span<const Barrier> barriers) {
    static_cast<ID3D12GraphicsCommandList4*>(l4)->ResourceBarrier(
        static_cast<UINT>(barriers.size()), reinterpret_cast<const D3D12_RESOURCE_BARRIER*>(barriers.data()));
  };
  c.copy_structure = [](void* l4, u64 dest, u64 source, u32 mode) {
    static_cast<ID3D12GraphicsCommandList4*>(l4)->CopyRaytracingAccelerationStructure(
        dest, source, static_cast<D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE>(mode));
  };
  c.bind = [](const Pass& pass, const list::HostList* l) { rt::bind(pass, l->list); };
  c.constants = [](const list::HostList* l, u32 index, std::span<const u32> values, u32 offset) {
    l->list->SetComputeRoot32BitConstants(index, static_cast<UINT>(values.size()), values.data(), offset);
  };
  c.root_uav = [](const list::HostList* l, u32 index, u64 gpu) { l->list->SetComputeRootUnorderedAccessView(index, gpu); };
  c.dispatch = [](const list::HostList* l, u32 x, u32 y, u32 z) { l->list->Dispatch(x, y, z); };
  c.noted_barrier = [](const list::HostList* l) { l->noted_barrier(); };
  c.keep = [](const list::HostList* l, const HostRef& resource) {
    l->keep_resource(static_cast<ID3D12Resource*>(resource.get()));
  };
  c.hold_ranges = [](const list::HostList* l, std::array<std::shared_ptr<Range>, 2> ranges) {
    l->hold(std::make_shared<std::array<std::shared_ptr<Range>, 2>>(std::move(ranges)));
  };
  c.scratch = [](const list::HostList* l, u64 len) { return l->scratch(len); };
  c.host_compute_lost = [](list::RecordState* state) { reinterpret_cast<draw::State*>(state)->host_compute_lost(); };
  c.pieces_readable = [](u64 at, u64 len) { return pieces::readable(at, len, pieces::Reader::Header); };
  c.packed_indices = [](u64 ib) { return bvh::packed_indices(ib); };
  c.record_jobs = [](const Ready& ready, const list::HostList* l, std::vector<Job> jobs, bool rehydrate) {
    return rt::record_jobs(ready, l, std::move(jobs), rehydrate);
  };
  c.said_scratch_not_owned = [](u64 at) {
    LARP_LOG(Warn, "gpu", "host ray tracing: a build's scratch is not in memory the card owns; refused",
             log_arg("at", std::format("{:#x}", at)));
  };
  c.said_post_other = [](u32 kind, u64 dest) {
    LARP_LOG(Warn, "gpu",
             "host ray tracing: the title asks for post-build information of a type other than the compacted size; "
             "not answered",
             log_arg("kind", kind), log_arg("dest", std::format("{:#x}", dest)));
  };
  c.said_copy_other = [](u32 mode) {
    LARP_LOG(Warn, "gpu",
             "host ray tracing: a structure copy of a mode other than clone and compact; made as a clone",
             log_arg("mode", mode));
  };
  return c;
}

}  // namespace larp::gpu::rt
