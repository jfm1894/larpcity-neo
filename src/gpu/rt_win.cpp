// rt.rs's real calls for rt-2 (title memory reads, Ready's empty top level and its device's prebuild, the warn
// line). See gpu/rt.h.
#include <windows.h>
#include <d3d12.h>

#include <cstddef>
#include <format>
#include <mutex>

#include "larp/core/log.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/rt.h"
#include "larp/gpu/rt_ready.h"

namespace larp::gpu::rt {

static_assert(sizeof(GeometryDesc) == sizeof(D3D12_RAYTRACING_GEOMETRY_DESC));
static_assert(offsetof(GeometryDesc, flags) == offsetof(D3D12_RAYTRACING_GEOMETRY_DESC, Flags));
static_assert(offsetof(GeometryDesc, transform3x4) ==
              offsetof(D3D12_RAYTRACING_GEOMETRY_DESC, Triangles.Transform3x4));
static_assert(offsetof(GeometryDesc, index_format) ==
              offsetof(D3D12_RAYTRACING_GEOMETRY_DESC, Triangles.IndexFormat));
static_assert(offsetof(GeometryDesc, vertex_format) ==
              offsetof(D3D12_RAYTRACING_GEOMETRY_DESC, Triangles.VertexFormat));
static_assert(offsetof(GeometryDesc, index_count) ==
              offsetof(D3D12_RAYTRACING_GEOMETRY_DESC, Triangles.IndexCount));
static_assert(offsetof(GeometryDesc, vertex_count) ==
              offsetof(D3D12_RAYTRACING_GEOMETRY_DESC, Triangles.VertexCount));
static_assert(offsetof(GeometryDesc, index_buffer) ==
              offsetof(D3D12_RAYTRACING_GEOMETRY_DESC, Triangles.IndexBuffer));
static_assert(offsetof(GeometryDesc, vertex_start) ==
              offsetof(D3D12_RAYTRACING_GEOMETRY_DESC, Triangles.VertexBuffer.StartAddress));
static_assert(offsetof(GeometryDesc, vertex_stride) ==
              offsetof(D3D12_RAYTRACING_GEOMETRY_DESC, Triangles.VertexBuffer.StrideInBytes));
static_assert(sizeof(Inputs) == sizeof(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS));
static_assert(offsetof(Inputs, num_descs) ==
              offsetof(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS, NumDescs));
static_assert(offsetof(Inputs, instance_descs) ==
              offsetof(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS, InstanceDescs));
static_assert(sizeof(PrebuildInfo) == sizeof(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO));
static_assert(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL == 0 &&
              D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL == 1 && D3D12_ELEMENTS_LAYOUT_ARRAY == 0 &&
              D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES == 0 && DXGI_FORMAT_R32G32B32_FLOAT == 6 &&
              DXGI_FORMAT_R16_UINT == 57);

RtCalls real_rt_calls() noexcept {
  RtCalls c;
  c.read_into = [](u64 at, std::span<u8> dst) {
    return host::read_into(reinterpret_cast<const u8*>(static_cast<usize>(at)), dst);
  };
  c.ready_empty_gpu = []() -> std::optional<u64> {
    const Ready* r = ready();
    return r != nullptr ? std::optional<u64>(r->empty_gpu) : std::nullopt;
  };
  c.device_prebuild = [](const Inputs& inputs, PrebuildInfo& info) {
    const Ready* r = made();
    if (r == nullptr || ready_calls().prebuild == nullptr) return;
    ready_calls().prebuild(r->device, inputs, info);
  };
  c.said_stream = [](u64 stream) {
    LARP_LOG(Warn, "gpu",
             "host ray tracing: a prebuild with a stream description; answered with the host's sizes of its inputs, "
             "the description not read",
             log_arg("stream", std::format("{:#x}", stream)));
  };
  return c;
}

}  // namespace larp::gpu::rt
