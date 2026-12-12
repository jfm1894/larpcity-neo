// See gpu/draw.h: the commands draw.rs records, as D3D12 calls on the host
// list's command list (ListHooks::host_list_commands).
#include <d3d12.h>

#include "larp/gpu/bufobj.h"
#include "larp/gpu/bvh.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/draw_bind.h"
#include "larp/gpu/draw_rects.h"
#include "larp/gpu/resource.h"

namespace larp::gpu::draw {

namespace {

ID3D12GraphicsCommandList* commands(const HostList* list) {
  const auto hooks = list::list_hooks();
  return hooks.host_list_commands != nullptr ? hooks.host_list_commands(list) : nullptr;
}

void root_argument(const HostList* list, bool compute, u32 param, Arg kind, u64 value) {
  ID3D12GraphicsCommandList* const l = commands(list);
  if (l == nullptr) return;
  switch (kind) {
    case Arg::Srv:
      compute ? l->SetComputeRootShaderResourceView(param, value) : l->SetGraphicsRootShaderResourceView(param, value);
      break;
    case Arg::Cbv:
      compute ? l->SetComputeRootConstantBufferView(param, value) : l->SetGraphicsRootConstantBufferView(param, value);
      break;
    case Arg::Uav:
      compute ? l->SetComputeRootUnorderedAccessView(param, value)
              : l->SetGraphicsRootUnorderedAccessView(param, value);
      break;
    case Arg::Table:
      compute ? l->SetComputeRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE{value})
              : l->SetGraphicsRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE{value});
      break;
    case Arg::Constants: break;
  }
}

void root_constants(const HostList* list, bool compute, u32 param, std::span<const u32> words, u32 offset) {
  ID3D12GraphicsCommandList* const l = commands(list);
  if (l == nullptr) return;
  const auto count = static_cast<UINT>(words.size());
  if (compute) {
    l->SetComputeRoot32BitConstants(param, count, words.data(), offset);
  } else {
    l->SetGraphicsRoot32BitConstants(param, count, words.data(), offset);
  }
}

void set_viewports(const HostList* list, std::span<const Viewport> viewports) {
  static_assert(sizeof(Viewport) == sizeof(D3D12_VIEWPORT));
  if (ID3D12GraphicsCommandList* const l = commands(list))
    l->RSSetViewports(static_cast<UINT>(viewports.size()), reinterpret_cast<const D3D12_VIEWPORT*>(viewports.data()));
}

void set_scissors(const HostList* list, std::span<const Rect> rects) {
  static_assert(sizeof(Rect) == sizeof(D3D12_RECT));
  if (ID3D12GraphicsCommandList* const l = commands(list))
    l->RSSetScissorRects(static_cast<UINT>(rects.size()), reinterpret_cast<const D3D12_RECT*>(rects.data()));
}

void set_blend_factor(const HostList* list, const std::array<f32, 4>* factor) {
  if (ID3D12GraphicsCommandList* const l = commands(list)) l->OMSetBlendFactor(factor != nullptr ? factor->data() : nullptr);
}

void set_stencil_ref(const HostList* list, u32 reference) {
  if (ID3D12GraphicsCommandList* const l = commands(list)) l->OMSetStencilRef(reference);
}

void set_depth_bounds(const HostList* list, f32 min, f32 max) {
  ID3D12GraphicsCommandList* const l = commands(list);
  if (l == nullptr) return;
  // (host.rs keeps the list's ID3D12GraphicsCommandList7; asked here until
  // it is ported.)
  ID3D12GraphicsCommandList1* l1 = nullptr;
  if (SUCCEEDED(l->QueryInterface(IID_PPV_ARGS(&l1)))) {
    l1->OMSetDepthBounds(min, max);
    l1->Release();
  }
}

void set_topology(const HostList* list, u32 host_topology) {
  if (ID3D12GraphicsCommandList* const l = commands(list))
    l->IASetPrimitiveTopology(static_cast<D3D_PRIMITIVE_TOPOLOGY>(host_topology));
}

void set_targets(const HostList* list, std::span<const usize> rtvs, const usize* dsv) {
  ID3D12GraphicsCommandList* const l = commands(list);
  if (l == nullptr) return;
  static_assert(sizeof(usize) == sizeof(D3D12_CPU_DESCRIPTOR_HANDLE));
  const auto* views = reinterpret_cast<const D3D12_CPU_DESCRIPTOR_HANDLE*>(rtvs.data());
  const auto* depth = reinterpret_cast<const D3D12_CPU_DESCRIPTOR_HANDLE*>(dsv);
  l->OMSetRenderTargets(static_cast<UINT>(rtvs.size()), rtvs.empty() ? nullptr : views, FALSE, depth);
}

std::optional<u64> view_address(u64 handle) {
  const std::optional<descriptor::View> v = descriptor::view(handle);
  if (!v) return std::nullopt;
  if (const auto range = descriptor::host::buffer_range(*v)) return range->first;
  return bvh::structure_view(*v);
}

std::optional<u64> structure_view(u64 handle) {
  const std::optional<descriptor::View> v = descriptor::view(handle);
  return v ? bvh::structure_view(*v) : std::nullopt;
}

std::optional<std::pair<u64, u32>> texture_size(usize resource) {
  ID3D12Resource* const texture = resource::host_resource(reinterpret_cast<object::This>(resource));
  if (texture == nullptr) return std::nullopt;
  const D3D12_RESOURCE_DESC d = texture->GetDesc();
  return std::pair<u64, u32>{d.Width, d.Height};
}

void vertex_buffers(const HostList* list, std::span<const VertexView> views) {
  static_assert(sizeof(VertexView) == sizeof(D3D12_VERTEX_BUFFER_VIEW));
  if (ID3D12GraphicsCommandList* const l = commands(list))
    l->IASetVertexBuffers(0, static_cast<UINT>(views.size()),
                          reinterpret_cast<const D3D12_VERTEX_BUFFER_VIEW*>(views.data()));
}

void vertex_buffer_at(const HostList* list, u32 slot, const VertexView& view) {
  if (ID3D12GraphicsCommandList* const l = commands(list)) {
    const D3D12_VERTEX_BUFFER_VIEW v{view.address, view.size, view.stride};
    l->IASetVertexBuffers(slot, 1, &v);
  }
}

void index_buffer(const HostList* list, const IndexView& view) {
  if (ID3D12GraphicsCommandList* const l = commands(list)) {
    const D3D12_INDEX_BUFFER_VIEW v{view.address, view.size, static_cast<DXGI_FORMAT>(view.format)};
    l->IASetIndexBuffer(&v);
  }
}

u32 texture_format(ID3D12Resource* texture) {
  return texture != nullptr ? static_cast<u32>(texture->GetDesc().Format) : 0;
}

void descriptor_heaps(const HostList* list, std::span<ID3D12DescriptorHeap* const> heaps) {
  if (ID3D12GraphicsCommandList* const l = commands(list))
    l->SetDescriptorHeaps(static_cast<UINT>(heaps.size()), heaps.empty() ? nullptr : heaps.data());
}

void root_signature(const HostList* list, bool compute, ID3D12RootSignature* root) {
  ID3D12GraphicsCommandList* const l = commands(list);
  if (l == nullptr) return;
  if (compute) {
    l->SetComputeRootSignature(root);
  } else {
    l->SetGraphicsRootSignature(root);
  }
}

void pipeline_state(const HostList* list, ID3D12PipelineState* pso) {
  if (ID3D12GraphicsCommandList* const l = commands(list)) l->SetPipelineState(pso);
}

void compute_root_constant(const HostList* list, u32 param, u32 value, u32 dword) {
  if (ID3D12GraphicsCommandList* const l = commands(list)) l->SetComputeRoot32BitConstant(param, value, dword);
}

void dispatch(const HostList* list, u32 x, u32 y, u32 z) {
  if (ID3D12GraphicsCommandList* const l = commands(list)) l->Dispatch(x, y, z);
}

// The list as an ID3D12GraphicsCommandList6 (the Rust's cast). One object:
// the reference the query adds is let go at once, the host list's own
// keeps it.
ID3D12GraphicsCommandList6* mesh_commands(const HostList* list) {
  ID3D12GraphicsCommandList* const l = commands(list);
  if (l == nullptr) return nullptr;
  ID3D12GraphicsCommandList6* l6 = nullptr;
  if (FAILED(l->QueryInterface(IID_PPV_ARGS(&l6))) || l6 == nullptr) return nullptr;
  l6->Release();
  return l6;
}

void dispatch_mesh(ID3D12GraphicsCommandList6* l6, u32 x, u32 y, u32 z) {
  if (l6 != nullptr) l6->DispatchMesh(x, y, z);
}

std::array<u64, 3> texture_desc(ID3D12Resource* texture) {
  if (texture == nullptr) return {};
  const D3D12_RESOURCE_DESC d = texture->GetDesc();
  return {d.Width, d.Height, static_cast<u64>(d.Format)};
}

void draw_instanced(const HostList* list, u32 count, u32 instances, u32 first, u32 first_instance) {
  if (ID3D12GraphicsCommandList* const l = commands(list)) l->DrawInstanced(count, instances, first, first_instance);
}

void draw_indexed_instanced(const HostList* list, u32 count, u32 instances, u32 first, i32 base, u32 first_instance) {
  if (ID3D12GraphicsCommandList* const l = commands(list))
    l->DrawIndexedInstanced(count, instances, first, base, first_instance);
}

void indirect_command(const HostList* list, const HostRef& signature, u32 max, const HostRef& buffer, u64 at,
                      const HostRef* count, u64 count_offset) {
  if (ID3D12GraphicsCommandList* const l = commands(list)) {
    ID3D12Resource* const counts = count != nullptr ? static_cast<ID3D12Resource*>(count->get()) : nullptr;
    l->ExecuteIndirect(static_cast<ID3D12CommandSignature*>(signature.get()), max,
                       static_cast<ID3D12Resource*>(buffer.get()), at, counts, count_offset);
  }
}

}  // namespace

void install_defaults() noexcept {
  DrawHooks h = draw_hooks();
  h.root_argument = root_argument;
  h.root_constants = root_constants;
  h.viewports = set_viewports;
  h.scissors = set_scissors;
  h.blend_factor = set_blend_factor;
  h.stencil_ref = set_stencil_ref;
  h.depth_bounds = set_depth_bounds;
  h.topology = set_topology;
  h.targets = set_targets;
  h.texture_format = texture_format;
  h.view_address = view_address;
  h.structure_view = structure_view;
  h.texture_size = texture_size;
  h.list_uses = [](const HostList* list, usize resource, u32 state) {
    list::uses(list, reinterpret_cast<object::This>(resource), state);
  };
  h.vertex_buffers = vertex_buffers;
  h.index_buffer = index_buffer;
  h.bufobj_opened = [] { return bufobj::opened(); };
  h.descriptor_heaps = descriptor_heaps;
  h.root_signature = root_signature;
  h.pipeline_state = pipeline_state;
  h.compute_root_constant = compute_root_constant;
  h.dispatch = dispatch;
  h.mesh_commands = mesh_commands;
  h.dispatch_mesh = dispatch_mesh;
  h.texture_desc = texture_desc;
  h.draw_instanced = draw_instanced;
  h.draw_indexed_instanced = draw_indexed_instanced;
  h.vertex_buffer_at = vertex_buffer_at;
  h.execute_indirect = indirect_command;
  // State::rectangles (draw_rects.cpp): rectangles are expanded, not dropped.
  h.rectangles = [](const State& state, const HostList* list, u32 count, u32 first) {
    return draw::rectangles(state, list, count, first);
  };
  // State::bind (draw_bind.cpp): prepare_for's draws are bound, not dropped.
  h.bind = [](State& state, const HostList* list, const pipeline::HostPipeline& p, bool compute) {
    return draw::bind(state, list, p, compute);
  };
  set_draw_hooks(h);
}

}  // namespace larp::gpu::draw
