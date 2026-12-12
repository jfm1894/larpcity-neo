// mvfg.rs (rel-src 06c7b857)'s outside calls: the real MvfgCalls entries (the environment as std::env::var reads it,
// the host's device and D3D12, host::compile as the windows crate calls D3DCompile, hostmem, residency, the command
// list's calls) and install().
#include <Windows.h>
#include <d3d12.h>
#include <d3dcommon.h>

#include <chrono>
#include <format>
#include <string>
#include <string_view>

#include "env_win.h"
#include "larp/core/log.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_planes.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/mvfg.h"
#include "larp/gpu/residency.h"
#include "larp/gpu/root.h"

namespace larp::gpu::mvfg {

namespace {

using host::WinError;

// HRESULT::ok: Err of the code with the thread's error info, as `?` takes it.
WinError failed(HRESULT hr) { return host::error_from_thread(static_cast<i32>(hr)); }

std::optional<std::string> env(const char* name) {
  const std::string_view n(name);
  return env::var(std::wstring(n.begin(), n.end()).c_str());
}

u64 clock_ms() {
  return static_cast<u64>(
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

ID3D12Device* host_device() {
  host::Host* h = host::host();
  return h != nullptr ? h->device : nullptr;
}

std::expected<std::optional<std::vector<u8>>, WinError> serialize_root_signature(
    const D3D12_ROOT_SIGNATURE_DESC* desc) {
  ID3DBlob* blob = nullptr;
  const HRESULT hr = root::serialize(reinterpret_cast<const root::Desc*>(desc), D3D_ROOT_SIGNATURE_VERSION_1,
                                     reinterpret_cast<void**>(&blob), nullptr);
  if (FAILED(hr)) {
    if (blob != nullptr) blob->Release();
    return std::unexpected(failed(hr));
  }
  if (blob == nullptr) return std::optional<std::vector<u8>>();
  const u8* at = static_cast<const u8*>(blob->GetBufferPointer());
  std::vector<u8> bytes(at, at + blob->GetBufferSize());
  blob->Release();
  return std::optional<std::vector<u8>>(std::move(bytes));
}

std::expected<ID3D12RootSignature*, WinError> create_root_signature(ID3D12Device* device, u32 node_mask,
                                                                     const u8* bytes, usize size) {
  ID3D12RootSignature* root = nullptr;
  const HRESULT hr = device->CreateRootSignature(node_mask, bytes, size, IID_PPV_ARGS(&root));
  if (FAILED(hr)) return std::unexpected(failed(hr));
  if (root == nullptr) return std::unexpected(host::error_empty());
  return root;
}

std::expected<ID3D12DescriptorHeap*, WinError> create_descriptor_heap(ID3D12Device* device,
                                                                       const D3D12_DESCRIPTOR_HEAP_DESC* desc) {
  ID3D12DescriptorHeap* heap = nullptr;
  const HRESULT hr = device->CreateDescriptorHeap(desc, IID_PPV_ARGS(&heap));
  if (FAILED(hr)) return std::unexpected(failed(hr));
  if (heap == nullptr) return std::unexpected(host::error_empty());
  return heap;
}

usize heap_cpu_start(ID3D12DescriptorHeap* heap) { return heap->GetCPUDescriptorHandleForHeapStart().ptr; }
u64 heap_gpu_start(ID3D12DescriptorHeap* heap) { return heap->GetGPUDescriptorHandleForHeapStart().ptr; }

u32 increment_size(ID3D12Device* device, u32 type) {
  return device->GetDescriptorHandleIncrementSize(static_cast<D3D12_DESCRIPTOR_HEAP_TYPE>(type));
}

// d3dcompiler_47's D3DCompile, as the windows crate links it.
using Compile = HRESULT(WINAPI*)(const void* data, SIZE_T size, const char* name, const void* defines, void* include,
                                 const char* entry, const char* target, UINT flags1, UINT flags2, ID3DBlob** code,
                                 ID3DBlob** errors);
Compile compiler() {
  static const Compile f = [] {
    HMODULE m = LoadLibraryW(L"d3dcompiler_47.dll");
    return m != nullptr ? reinterpret_cast<Compile>(reinterpret_cast<void*>(GetProcAddress(m, "D3DCompile")))
                        : nullptr;
  }();
  return f;
}

// host::compile: the code, or the compiler's error (its text said by the host's line).
std::expected<std::vector<u8>, WinError> compile(std::string_view source, const char* entry, const char* target) {
  const Compile d3d_compile = compiler();
  if (d3d_compile == nullptr) return std::unexpected(failed(HRESULT_FROM_WIN32(ERROR_PROC_NOT_FOUND)));
  ID3DBlob* code = nullptr;
  ID3DBlob* errors = nullptr;
  const HRESULT compiled = d3d_compile(source.data(), source.size(), "larp", nullptr, nullptr, entry, target, 0, 0,
                                       &code, &errors);
  if (FAILED(compiled)) {
    const WinError e = failed(compiled);
    if (errors != nullptr) {
      const std::string_view text(static_cast<const char*>(errors->GetBufferPointer()), errors->GetBufferSize());
      log_text(Level::Warn, "larp_gpu::host",
               std::format("shaders of ours: one did not compile: {}", host::detail::utf8_lossy(text)));
      errors->Release();
    }
    if (code != nullptr) code->Release();
    return std::unexpected(e);
  }
  if (errors != nullptr) errors->Release();
  if (code == nullptr) return std::unexpected(host::error_empty());
  const u8* at = static_cast<const u8*>(code->GetBufferPointer());
  std::vector<u8> bytes(at, at + code->GetBufferSize());
  code->Release();
  return bytes;
}

std::expected<ID3D12PipelineState*, WinError> create_compute_pipeline(ID3D12Device* device,
                                                                       const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc) {
  ID3D12PipelineState* pso = nullptr;
  const HRESULT hr = device->CreateComputePipelineState(desc, IID_PPV_ARGS(&pso));
  if (FAILED(hr)) return std::unexpected(failed(hr));
  if (pso == nullptr) return std::unexpected(host::error_empty());
  return pso;
}

std::expected<void, WinError> create_committed_resource(ID3D12Device* device, const D3D12_HEAP_PROPERTIES* heap,
                                                        u32 heap_flags, const D3D12_RESOURCE_DESC* desc, u32 state,
                                                        const D3D12_CLEAR_VALUE* clear, ID3D12Resource** made) {
  const HRESULT hr = device->CreateCommittedResource(heap, static_cast<D3D12_HEAP_FLAGS>(heap_flags), desc,
                                                     static_cast<D3D12_RESOURCE_STATES>(state), clear,
                                                     IID_PPV_ARGS(made));
  if (FAILED(hr)) return std::unexpected(failed(hr));
  return {};
}

void hostmem_committed(const D3D12_HEAP_PROPERTIES* heap, ID3D12Resource* resource) {
  hostmem::committed(hostmem::Pool::FrameGen, *heap, resource);
}

void set_residency(ID3D12Device* device, ID3D12Resource* resource) {
  residency::set_resource(device, resource, residency::Priority::Critical);
}

void resource_desc(ID3D12Resource* resource, D3D12_RESOURCE_DESC* out) { *out = resource->GetDesc(); }

void create_srv(ID3D12Device* device, ID3D12Resource* resource, const D3D12_SHADER_RESOURCE_VIEW_DESC* desc,
                usize cpu) {
  device->CreateShaderResourceView(resource, desc, D3D12_CPU_DESCRIPTOR_HANDLE{cpu});
}

void create_uav(ID3D12Device* device, ID3D12Resource* resource, ID3D12Resource* counter,
                const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc, usize cpu) {
  device->CreateUnorderedAccessView(resource, counter, desc, D3D12_CPU_DESCRIPTOR_HANDLE{cpu});
}

void set_descriptor_heaps(ID3D12GraphicsCommandList* list, u32 count, ID3D12DescriptorHeap* const* heaps) {
  list->SetDescriptorHeaps(count, heaps);
}

void set_compute_root_signature(ID3D12GraphicsCommandList* list, ID3D12RootSignature* root) {
  list->SetComputeRootSignature(root);
}

void set_pipeline_state(ID3D12GraphicsCommandList* list, ID3D12PipelineState* pipeline) {
  list->SetPipelineState(pipeline);
}

void set_compute_root_constants(ID3D12GraphicsCommandList* list, u32 index, u32 count, const void* data, u32 offset) {
  list->SetComputeRoot32BitConstants(index, count, data, offset);
}

void set_compute_root_table(ID3D12GraphicsCommandList* list, u32 index, u64 gpu) {
  list->SetComputeRootDescriptorTable(index, D3D12_GPU_DESCRIPTOR_HANDLE{gpu});
}

void dispatch(ID3D12GraphicsCommandList* list, u32 x, u32 y, u32 z) { list->Dispatch(x, y, z); }

void resource_barrier(ID3D12GraphicsCommandList* list, u32 count, const D3D12_RESOURCE_BARRIER* barriers) {
  list->ResourceBarrier(count, barriers);
}

void copy_resource(ID3D12GraphicsCommandList* list, ID3D12Resource* to, ID3D12Resource* from) {
  list->CopyResource(to, from);
}

void release(void* object) { static_cast<IUnknown*>(object)->Release(); }

}  // namespace

void install() noexcept {
  MvfgCalls c;
  c.env = &env;
  c.clock_ms = &clock_ms;
  c.host_device = &host_device;
  c.serialize_root_signature = &serialize_root_signature;
  c.create_root_signature = &create_root_signature;
  c.create_descriptor_heap = &create_descriptor_heap;
  c.heap_cpu_start = &heap_cpu_start;
  c.heap_gpu_start = &heap_gpu_start;
  c.increment_size = &increment_size;
  c.compile = &compile;
  c.create_compute_pipeline = &create_compute_pipeline;
  c.create_committed_resource = &create_committed_resource;
  c.hostmem_committed = &hostmem_committed;
  c.set_residency = &set_residency;
  c.resource_desc = &resource_desc;
  c.create_srv = &create_srv;
  c.create_uav = &create_uav;
  c.set_descriptor_heaps = &set_descriptor_heaps;
  c.set_compute_root_signature = &set_compute_root_signature;
  c.set_pipeline_state = &set_pipeline_state;
  c.set_compute_root_constants = &set_compute_root_constants;
  c.set_compute_root_table = &set_compute_root_table;
  c.dispatch = &dispatch;
  c.resource_barrier = &resource_barrier;
  c.copy_resource = &copy_resource;
  c.release = &release;
  set_mvfg_calls(c);
}

}  // namespace larp::gpu::mvfg
