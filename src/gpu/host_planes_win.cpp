// host.rs's plane pass and twin copies: the real PlanesCalls (the host's device, D3DCompile, the list's commands),
// and fill_planes_hooks. Host::dsv is list.h's ListHooks::host_dsv and shows::wrote PresentHooks::shows_wrote until
// their steps land (unset: a null handle, nothing noted).
#include "larp/gpu/host_planes.h"

#include <d3dcommon.h>

#include <string>

#include "larp/gpu/host.h"
#include "larp/gpu/list.h"
#include "larp/gpu/present_hooks.h"
#include "larp/gpu/root.h"

namespace larp::gpu::host {

namespace {

ID3D12Device* device() {
  Host* const h = host();
  return h != nullptr ? h->device : nullptr;
}

bool real_host() { return host() != nullptr; }

std::expected<ID3D12DescriptorHeap*, WinError> real_create_descriptor_heap(const D3D12_DESCRIPTOR_HEAP_DESC& desc) {
  ID3D12Device* const d = device();
  if (d == nullptr) return std::unexpected(error_empty());
  ID3D12DescriptorHeap* heap = nullptr;
  const HRESULT hr = d->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&heap));
  if (FAILED(hr)) return std::unexpected(error_from_thread(hr));
  if (heap == nullptr) return std::unexpected(error_empty());
  return heap;
}

usize real_heap_cpu_start(ID3D12DescriptorHeap* heap) { return heap->GetCPUDescriptorHandleForHeapStart().ptr; }
u64 real_heap_gpu_start(ID3D12DescriptorHeap* heap) { return heap->GetGPUDescriptorHandleForHeapStart().ptr; }

u32 real_increment_size(D3D12_DESCRIPTOR_HEAP_TYPE kind) {
  ID3D12Device* const d = device();
  return d != nullptr ? d->GetDescriptorHandleIncrementSize(kind) : 0;
}

// d3dcompiler_47's D3DCompile, as the windows crate links it.
using CompileFn = HRESULT(WINAPI*)(const void* data, SIZE_T size, const char* name, const void* defines, void* include,
                                   const char* entry, const char* target, UINT flags1, UINT flags2, ID3DBlob** code,
                                   ID3DBlob** errors);
CompileFn compiler() {
  static const CompileFn f = [] {
    const HMODULE m = LoadLibraryW(L"d3dcompiler_47.dll");
    return m != nullptr ? reinterpret_cast<CompileFn>(reinterpret_cast<void*>(GetProcAddress(m, "D3DCompile")))
                        : nullptr;
  }();
  return f;
}

std::string blob_bytes(ID3DBlob* blob) {
  return std::string(static_cast<const char*>(blob->GetBufferPointer()), blob->GetBufferSize());
}

Compiled real_d3d_compile(std::string_view source, const char* entry, const char* target) {
  Compiled out;
  const CompileFn compile = compiler();
  if (compile == nullptr) {
    out.error = error_from_hresult(HRESULT_FROM_WIN32(ERROR_PROC_NOT_FOUND));
    return out;
  }
  ID3DBlob* code = nullptr;
  ID3DBlob* errors = nullptr;
  const HRESULT hr =
      compile(source.data(), source.size(), "larp", nullptr, nullptr, entry, target, 0, 0, &code, &errors);
  if (FAILED(hr)) out.error = error_from_thread(hr);
  if (errors != nullptr) {
    out.errors = blob_bytes(errors);
    errors->Release();
  }
  if (code != nullptr) {
    const std::string bytes = blob_bytes(code);
    out.code = std::vector<u8>(bytes.begin(), bytes.end());
    code->Release();
  }
  return out;
}

// host.rs's root_signature_from_params: a version-1 root signature with no static samplers or flags, serialized by
// the host's D3D12SerializeRootSignature.
std::expected<ID3D12RootSignature*, WinError> real_root_signature(std::span<const D3D12_ROOT_PARAMETER> params) {
  ID3D12Device* const d = device();
  if (d == nullptr) return std::unexpected(error_empty());
  D3D12_ROOT_SIGNATURE_DESC desc{};
  desc.NumParameters = static_cast<UINT>(params.size());
  desc.pParameters = params.data();
  desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
  ID3DBlob* blob = nullptr;
  const HRESULT hr = root::serialize(reinterpret_cast<const root::Desc*>(&desc), D3D_ROOT_SIGNATURE_VERSION_1,
                                     reinterpret_cast<void**>(&blob), nullptr);
  if (FAILED(hr)) return std::unexpected(error_from_thread(hr));
  if (blob == nullptr) return std::unexpected(error_empty());
  ID3D12RootSignature* root = nullptr;
  const HRESULT made = d->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root));
  blob->Release();
  if (FAILED(made)) return std::unexpected(error_from_thread(made));
  if (root == nullptr) return std::unexpected(error_empty());
  return root;
}

std::expected<ID3D12PipelineState*, WinError> real_create_pipeline(const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc) {
  ID3D12Device* const d = device();
  if (d == nullptr) return std::unexpected(error_empty());
  ID3D12PipelineState* pipeline = nullptr;
  const HRESULT hr = d->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&pipeline));
  if (FAILED(hr)) return std::unexpected(error_from_thread(hr));
  if (pipeline == nullptr) return std::unexpected(error_empty());
  return pipeline;
}

void real_release(IUnknown* object) {
  if (object != nullptr) object->Release();
}

D3D12_RESOURCE_DESC real_desc(ID3D12Resource* resource) { return resource->GetDesc(); }

usize real_dsv(ID3D12Resource* texture, const D3D12_DEPTH_STENCIL_VIEW_DESC& desc) {
  const auto dsv = list::list_hooks().host_dsv;
  return dsv != nullptr ? dsv(texture, &desc) : 0;
}

void real_create_srv(ID3D12Resource* resource, const D3D12_SHADER_RESOURCE_VIEW_DESC& desc, usize cpu) {
  ID3D12Device* const d = device();
  if (d != nullptr) d->CreateShaderResourceView(resource, &desc, D3D12_CPU_DESCRIPTOR_HANDLE{cpu});
}

void real_shows_wrote(usize cpu, ID3D12Resource* resource, const char* what) {
  const auto wrote = present::present_hooks().shows_wrote;
  if (wrote != nullptr) wrote(cpu, resource, what);
}

void real_set_descriptor_heap(ID3D12GraphicsCommandList* list, ID3D12DescriptorHeap* heap) {
  list->SetDescriptorHeaps(1, &heap);
}
void real_set_root_signature(ID3D12GraphicsCommandList* list, ID3D12RootSignature* root) {
  list->SetGraphicsRootSignature(root);
}
void real_set_pipeline(ID3D12GraphicsCommandList* list, ID3D12PipelineState* pipeline) {
  list->SetPipelineState(pipeline);
}
void real_set_topology(ID3D12GraphicsCommandList* list, D3D_PRIMITIVE_TOPOLOGY topology) {
  list->IASetPrimitiveTopology(topology);
}
void real_set_root_table(ID3D12GraphicsCommandList* list, u32 index, u64 gpu) {
  list->SetGraphicsRootDescriptorTable(index, D3D12_GPU_DESCRIPTOR_HANDLE{gpu});
}
void real_set_depth_target(ID3D12GraphicsCommandList* list, usize dsv) {
  const D3D12_CPU_DESCRIPTOR_HANDLE depth{dsv};
  list->OMSetRenderTargets(0, nullptr, FALSE, &depth);
}
void real_set_viewport(ID3D12GraphicsCommandList* list, const D3D12_VIEWPORT& viewport) {
  list->RSSetViewports(1, &viewport);
}
void real_set_scissor(ID3D12GraphicsCommandList* list, const D3D12_RECT& rect) { list->RSSetScissorRects(1, &rect); }
void real_draw(ID3D12GraphicsCommandList* list, u32 vertices, u32 instances, u32 first_vertex, u32 first_instance) {
  list->DrawInstanced(vertices, instances, first_vertex, first_instance);
}
void real_copy_resource(ID3D12GraphicsCommandList* list, ID3D12Resource* to, ID3D12Resource* from) {
  list->CopyResource(to, from);
}
void real_copy_region(ID3D12GraphicsCommandList* list, const D3D12_TEXTURE_COPY_LOCATION& to,
                      const D3D12_TEXTURE_COPY_LOCATION& from) {
  list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
}
void real_barrier(ID3D12GraphicsCommandList* list, const Transition& t) {
  const D3D12_RESOURCE_BARRIER b = transition(t);
  list->ResourceBarrier(1, &b);
}

void real_log(Level level, std::string_view text) { log_text(level, "larp_gpu::host", text); }

// The hooks' forms.
void hook_record_twin_copy(ID3D12GraphicsCommandList* list, const std::shared_ptr<resource::HostTexture>& depth,
                           const std::shared_ptr<resource::Twin>& twin, const std::array<u32, 6>& sub, bool colour) {
  record_twin_copy(list, *depth, *twin, sub, colour);
}

std::optional<std::vector<u8>> hook_compile(std::string_view source, const char* entry, const char* target) {
  auto code = compile(source, entry, target);
  if (!code) return std::nullopt;
  return std::move(*code);
}

}  // namespace

namespace detail {
PlanesCalls real_planes_calls() {
  PlanesCalls c;
  c.host = real_host;
  c.create_descriptor_heap = real_create_descriptor_heap;
  c.heap_cpu_start = real_heap_cpu_start;
  c.heap_gpu_start = real_heap_gpu_start;
  c.increment_size = real_increment_size;
  c.d3d_compile = real_d3d_compile;
  c.root_signature = real_root_signature;
  c.create_pipeline = real_create_pipeline;
  c.release = real_release;
  c.desc = real_desc;
  c.dsv = real_dsv;
  c.create_srv = real_create_srv;
  c.shows_wrote = real_shows_wrote;
  c.set_descriptor_heap = real_set_descriptor_heap;
  c.set_root_signature = real_set_root_signature;
  c.set_pipeline = real_set_pipeline;
  c.set_topology = real_set_topology;
  c.set_root_table = real_set_root_table;
  c.set_depth_target = real_set_depth_target;
  c.set_viewport = real_set_viewport;
  c.set_scissor = real_set_scissor;
  c.draw = real_draw;
  c.copy_resource = real_copy_resource;
  c.copy_region = real_copy_region;
  c.barrier = real_barrier;
  c.log = real_log;
  return c;
}
}  // namespace detail

void fill_planes_hooks() {
  // set_host_list_calls puts the real entries under the ones given: start from the table as it stands.
  HostListCalls now = host_list_calls();
  now.record_twin_copy = hook_record_twin_copy;
  now.record_plane_pass = record_plane_pass;
  set_host_list_calls(now);
  present::PresentHooks hooks = present::present_hooks();
  hooks.host_compile = hook_compile;
  present::set_present_hooks(hooks);
}

}  // namespace larp::gpu::host
