// rt.rs's recording of host structure builds: the real RecordCalls (gpu/rt_record.h): rt-4's buffer, card
// addresses, host::name, the list's commands beyond rt-6's (ResourceBarrier, SetComputeRootShaderResourceView,
// BuildRaytracingAccelerationStructure, CopyBufferRegion), used_pipeline, cardzones::own, the deferred write of a
// mapped qword, holds, rt-3's Lease::take and range_at, rt-5b's shown_built, the host's shared scratch, pieces,
// bufobj, regions and the host copies' upload state, card writes and buffers.
#include "larp/gpu/rt_record.h"
// (the copies' headers before windows.h, whose rpcndr.h defines `small`)
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include <windows.h>
#include <d3d12.h>

#include <cstddef>
#include <memory>
#include <string>
#include <utility>

#include "larp/gpu/bufobj.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/pieces.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/rt_show.h"

namespace larp::gpu::rt {

static_assert(kAllowCompaction == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION);
static_assert(kStateCommon == D3D12_RESOURCE_STATE_COMMON);
static_assert(kStateUnorderedAccess == D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
static_assert(kStateNonPixelShaderResource == D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
static_assert(kStateCopySource == D3D12_RESOURCE_STATE_COPY_SOURCE);
static_assert(kBarrierTransition == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION);
static_assert(kAllSubresources == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES);
// transition_barrier's layout: the transition member after the type and flags.
static_assert(offsetof(D3D12_RESOURCE_BARRIER, Transition) == offsetof(Barrier, resource));
static_assert(offsetof(D3D12_RESOURCE_TRANSITION_BARRIER, Subresource) == 8);
static_assert(offsetof(D3D12_RESOURCE_TRANSITION_BARRIER, StateBefore) == 12);
static_assert(offsetof(D3D12_RESOURCE_TRANSITION_BARRIER, StateAfter) == 16);
static_assert(sizeof(PostbuildDesc) == sizeof(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC));
static_assert(offsetof(PostbuildDesc, type) ==
              offsetof(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC, InfoType));
static_assert(sizeof(BuildDesc) == sizeof(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC));

namespace {

ID3D12Resource* res(const HostRef& r) { return static_cast<ID3D12Resource*>(r.get()); }

// A reference of ours (released with the last holder).
HostRef held(ID3D12Resource* object) {
  return HostRef(object, [](void* p) { static_cast<IUnknown*>(p)->Release(); });
}

}  // namespace

RecordCalls real_record_calls() noexcept {
  RecordCalls c;
  c.buffer = [](u64 size, u32 state, const char* what) { return rt::buffer(size, state, what); };
  c.gpu = [](const HostRef& b) -> u64 { return res(b)->GetGPUVirtualAddress(); };
  c.name = [](const HostRef& b, const char* text) { host::name(b.get(), [text] { return std::string(text); }); };
  c.list_barriers = [](const list::HostList* l, std::span<const Barrier> barriers) {
    l->list->ResourceBarrier(static_cast<UINT>(barriers.size()),
                             reinterpret_cast<const D3D12_RESOURCE_BARRIER*>(barriers.data()));
  };
  c.root_srv = [](const list::HostList* l, u32 index, u64 gpu) { l->list->SetComputeRootShaderResourceView(index, gpu); };
  c.build = [](void* l4, const BuildDesc& desc, const PostbuildDesc* info) {
    static_cast<ID3D12GraphicsCommandList4*>(l4)->BuildRaytracingAccelerationStructure(
        reinterpret_cast<const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC*>(&desc), info != nullptr ? 1 : 0,
        reinterpret_cast<const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC*>(info));
  };
  c.copy_region = [](const list::HostList* l, const HostRef& dest, u64 at, const HostRef& source, u64 from,
                     u64 bytes) { l->list->CopyBufferRegion(res(dest), at, res(source), from, bytes); };
  c.used_pipeline = [](const list::HostList* l, const char* name) { l->used_pipeline(name); };
  c.zone_own = [](const list::HostList* l, const char* name) { cardzones::own(*l, name); };
  c.defer_write_mapped = [](const list::HostList* l, u64 dest, const u8* from, usize bytes) {
    l->defer_write(reinterpret_cast<u8*>(static_cast<usize>(dest)),
                   queue::Written{queue::Written::Kind::Mapped, reinterpret_cast<u64>(from)}, bytes);
  };
  c.hold_range = [](const list::HostList* l, std::shared_ptr<Range> range) { l->hold(std::move(range)); };
  c.hold_lease = [](const list::HostList* l, std::shared_ptr<Lease> lease) { l->hold(std::move(lease)); };
  c.hold_ranges = [](const list::HostList* l, std::shared_ptr<std::vector<std::shared_ptr<Range>>> ranges) {
    l->hold(std::move(ranges));
  };
  c.lease_take = [](u64 size) -> std::shared_ptr<Lease> {
    std::optional<Lease> lease = Lease::take(size);
    return lease ? std::make_shared<Lease>(std::move(*lease)) : nullptr;
  };
  c.range_given = [](u64 dest) -> std::optional<u64> {
    const std::optional<RangeAt> r = range_at(dest);
    return r ? std::optional<u64>(r->range) : std::nullopt;
  };
  c.shown_built = [](const list::HostList* l, u64 dest, const HostRef& resource, u64 gpu, const Held& span,
                     const std::shared_ptr<Holds>& holds) { rt::shown_built(l, dest, resource, gpu, span, holds); };
  c.has_host = [] { return host::host() != nullptr; };
  c.shared_scratch = [](u64 size) -> std::optional<std::pair<HostRef, u8*>> {
    host::Host* h = host::host();
    if (h == nullptr) return std::nullopt;
    const std::optional<host::MappedBuffer> b = h->shared_scratch(hostmem::Pool::RayTracing, size);
    if (!b || b->buffer == nullptr) return std::nullopt;
    return std::pair<HostRef, u8*>(held(b->buffer), b->data);
  };
  c.pieces_holds = [](u64 at, u64 len) { return pieces::holds(at, len); };
  c.pieces_refused = [](u64 at, u64 len) { pieces::refused(pieces::Refused::PostBuild, at, len); };
  c.bufobj_destination = [](usize at, usize len) { bufobj::destination(at, len); };
  c.regions_owned = [](usize at, usize len) { return regions::owned(at, len); };
  c.copy_uploaded = [](const Copy& copy) {
    return static_cast<const shadow::Shadow*>(copy.shadow.get())->is_uploaded();
  };
  c.gpu_writes = [](const list::HostList* l, const Copy& copy, u64 at, u64 len) {
    shadow::Shadow::gpu_writes(std::static_pointer_cast<shadow::Shadow>(copy.shadow),
                               const_cast<void*>(static_cast<const void*>(l)), at, len);
  };
  c.copy_buffer = [](const Copy& copy) -> HostRef {
    return static_cast<const shadow::Shadow*>(copy.shadow.get())->buffer;
  };
  return c;
}

}  // namespace larp::gpu::rt
