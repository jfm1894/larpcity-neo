// host.rs's plane pass and twin copies (larp-gpu at 06c7b857, host.rs 3568-4005): WRITE_STATES; the pass that draws
// the twin of a depth plane into the plane (PLANE_CORNERS/STEPS/FLOATS, the ring of PLANE_VIEWS views, PlanePass's
// root signatures and pipelines per kind of twin and depth format, record_plane_pass); host::compile (D3DCompile);
// record_twin_copy (a barrier's range of a depth texture into its colour twin or back, whole subresources through
// the twin's buffer for a stencil plane). Every D3D12 and D3DCompile call, the log and Host::dsv are `PlanesCalls`
// entries (host_planes_win.cpp fills the real ones), so the refdiff and the unit tests run on stand-ins.
// The counters are resource.h's g_twins[2..3] and g_planes (the Rust's resource::TWINS and PLANES).
#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d12.h>

#include <array>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/log.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/resource.h"

namespace larp::gpu::host {

// The host states in which a texture is written (target, unordered access, depth write, stream out, copy and
// resolve destination, video writes, ray-tracing structure): a list whose uses of a texture have none of them only
// reads it.
inline constexpr u32 kWriteStates =
    0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000 | 0x2'0000 | 0x8'0000 | 0x40'0000 | 0x80'0000;

// The pass that draws the twin of a depth plane into the plane: one triangle over each mip of each slice, its pixel
// shader writing the twin's texel as the depth, with the depth test "always" and no stencil. A 16-bit twin holds
// whole steps of 1/65535; the depth written is the step times the float nearest 1/65535 (0x37800080), the float the
// title's own draws compute, so the host turns the same float into the same 24 bits (host.rs's comment says more).
inline constexpr std::string_view kPlaneCorners = R"(
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
)";
inline constexpr std::string_view kPlaneSteps = R"(
Texture2DArray<uint> twin : register(t0);
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
)";
inline constexpr std::string_view kPlaneFloats = R"(
Texture2DArray<float> twin : register(t0);
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
)";

// Views of twins the pass reads, in a heap of ours used as a ring (a view must last until its list has run; with a
// pass for each command that writes a twin of a depth plane, a handful a frame, the ring is far from coming round).
inline constexpr u32 kPlaneViews = 256;

// What D3DCompile gave: its error where it failed (the windows crate's), the errors blob's bytes where it put one
// out, the code blob's bytes where it put one out.
struct Compiled {
  std::optional<WinError> error;
  std::optional<std::string> errors;
  std::optional<std::vector<u8>> code;
};

// Every call of the pass and the copies outside host_planes.cpp. Objects the entries make are references the pass
// keeps for the process (or gives back through `release`).
struct PlanesCalls {
  // host::host().is_some().
  bool (*host)() = nullptr;
  // The device's CreateDescriptorHeap, the heap's CPU and GPU starts, GetDescriptorHandleIncrementSize.
  std::expected<ID3D12DescriptorHeap*, WinError> (*create_descriptor_heap)(const D3D12_DESCRIPTOR_HEAP_DESC& desc) =
      nullptr;
  usize (*heap_cpu_start)(ID3D12DescriptorHeap* heap) = nullptr;
  u64 (*heap_gpu_start)(ID3D12DescriptorHeap* heap) = nullptr;
  u32 (*increment_size)(D3D12_DESCRIPTOR_HEAP_TYPE kind) = nullptr;
  // D3DCompile(source, "larp", no defines or includes, entry, target, 0, 0).
  Compiled (*d3d_compile)(std::string_view source, const char* entry, const char* target) = nullptr;
  // host.rs's root_signature_from_params (a version-1 root signature, no static samplers or flags).
  std::expected<ID3D12RootSignature*, WinError> (*root_signature)(std::span<const D3D12_ROOT_PARAMETER> params) =
      nullptr;
  std::expected<ID3D12PipelineState*, WinError> (*create_pipeline)(const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc) =
      nullptr;
  // Release of an object made above that is let go (a root signature whose pipeline failed).
  void (*release)(IUnknown* object) = nullptr;
  // GetDesc of a resource.
  D3D12_RESOURCE_DESC (*desc)(ID3D12Resource* resource) = nullptr;
  // Host::dsv(texture, Some(desc)): the CPU handle.
  usize (*dsv)(ID3D12Resource* texture, const D3D12_DEPTH_STENCIL_VIEW_DESC& desc) = nullptr;
  void (*create_srv)(ID3D12Resource* resource, const D3D12_SHADER_RESOURCE_VIEW_DESC& desc, usize cpu) = nullptr;
  // shows::wrote(cpu, Some(resource), what).
  void (*shows_wrote)(usize cpu, ID3D12Resource* resource, const char* what) = nullptr;
  // The list's commands: SetDescriptorHeaps of the one heap, SetGraphicsRootSignature, SetPipelineState,
  // IASetPrimitiveTopology, SetGraphicsRootDescriptorTable, OMSetRenderTargets(0, None, false, Some(depth)),
  // RSSetViewports and RSSetScissorRects of one each, DrawInstanced, CopyResource, CopyTextureRegion(to, 0, 0, 0,
  // from, None), ResourceBarrier of one transition.
  void (*set_descriptor_heap)(ID3D12GraphicsCommandList* list, ID3D12DescriptorHeap* heap) = nullptr;
  void (*set_root_signature)(ID3D12GraphicsCommandList* list, ID3D12RootSignature* root) = nullptr;
  void (*set_pipeline)(ID3D12GraphicsCommandList* list, ID3D12PipelineState* pipeline) = nullptr;
  void (*set_topology)(ID3D12GraphicsCommandList* list, D3D_PRIMITIVE_TOPOLOGY topology) = nullptr;
  void (*set_root_table)(ID3D12GraphicsCommandList* list, u32 index, u64 gpu) = nullptr;
  void (*set_depth_target)(ID3D12GraphicsCommandList* list, usize dsv) = nullptr;
  void (*set_viewport)(ID3D12GraphicsCommandList* list, const D3D12_VIEWPORT& viewport) = nullptr;
  void (*set_scissor)(ID3D12GraphicsCommandList* list, const D3D12_RECT& rect) = nullptr;
  void (*draw)(ID3D12GraphicsCommandList* list, u32 vertices, u32 instances, u32 first_vertex,
               u32 first_instance) = nullptr;
  void (*copy_resource)(ID3D12GraphicsCommandList* list, ID3D12Resource* to, ID3D12Resource* from) = nullptr;
  void (*copy_region)(ID3D12GraphicsCommandList* list, const D3D12_TEXTURE_COPY_LOCATION& to,
                      const D3D12_TEXTURE_COPY_LOCATION& from) = nullptr;
  void (*barrier)(ID3D12GraphicsCommandList* list, const Transition& transition) = nullptr;
  // tracing's lines (target larp_gpu::host).
  void (*log)(Level level, std::string_view text) = nullptr;
};
// Unset entries of `calls` keep the real ones.
void set_planes_calls(const PlanesCalls& calls);
[[nodiscard]] const PlanesCalls& planes_calls();

// host::compile: function `entry` of `source` compiled for `target` with the system's compiler; where it fails, the
// compiler's errors are logged ("shaders of ours: one did not compile: ...").
[[nodiscard]] std::expected<std::vector<u8>, WinError> compile(std::string_view source, const char* entry,
                                                               const char* target);

// Records into `list` the pass that draws `plane`, the twin of the depth plane of `depth`, into that plane: `depth`
// in the depth-write state, `plane` readable by pixel shaders. Sets the list's descriptor heap, graphics root
// signature, pipeline, depth target, viewport, scissor and topology and puts none of them back.
void record_plane_pass(ID3D12GraphicsCommandList* list, ID3D12Resource* depth, ID3D12Resource* plane);

// Records into `list` the copy of the subresources `sub` (a barrier's range) of depth texture `depth` into its
// colour twin (`colour`) or of the twin's into the depth texture: as they are where the twin has no buffer; for the
// twin of a stencil plane, that plane alone and whole, through the twin's buffer.
void record_twin_copy(ID3D12GraphicsCommandList* list, const resource::HostTexture& depth, const resource::Twin& twin,
                      const std::array<u32, 6>& sub, bool colour);

// Sets, from the functions above, HostListCalls' record_twin_copy and record_plane_pass and PresentHooks'
// host_compile; every other entry of those tables is kept. Nothing of the running program calls it yet (host-21's
// install will).
void fill_planes_hooks();

namespace detail {
// The real PlanesCalls (host_planes_win.cpp).
[[nodiscard]] PlanesCalls real_planes_calls();
// Tests and refdiffs: forgets the pass (its heap, ring and pipelines), as a new process would start; leaks what it
// held.
void reset_plane_pass();
// String::from_utf8_lossy.
[[nodiscard]] std::string utf8_lossy(std::string_view bytes);
}  // namespace detail

}  // namespace larp::gpu::host
