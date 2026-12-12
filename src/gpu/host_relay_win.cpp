// host.rs's card work: the real RelayCalls (D3DCompile as the windows crate links it, the D3D12 calls, the Host's
// buffers, host::name, the root signatures, shadow::card_dirty, cardzones' layers, host::fail, the log). The five Host
// methods of other steps stay unset (host-21 points them at the Host's).
// shadow_copy.h first: <windows.h> (host_cardwork.h's) defines `small`.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_relay.h"

#include <d3dcommon.h>

#include <string>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/host_report.h"

namespace larp::gpu::host {

namespace {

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

Compiled real_compile(std::string_view source, const char* name, const char* entry, const char* target, bool errors) {
  Compiled out;
  const CompileFn compile = compiler();
  if (compile == nullptr) {
    out.error = error_from_hresult(HRESULT_FROM_WIN32(ERROR_PROC_NOT_FOUND));
    return out;
  }
  ID3DBlob* code = nullptr;
  ID3DBlob* error_blob = nullptr;
  const HRESULT hr = compile(source.data(), source.size(), name, nullptr, nullptr, entry, target, 0, 0, &code,
                             errors ? &error_blob : nullptr);
  if (FAILED(hr)) out.error = error_from_thread(hr);
  if (error_blob != nullptr) {
    out.errors = std::string(static_cast<const char*>(error_blob->GetBufferPointer()), error_blob->GetBufferSize());
    error_blob->Release();
  }
  if (code != nullptr) {
    const auto* p = static_cast<const u8*>(code->GetBufferPointer());
    out.code = std::vector<u8>(p, p + code->GetBufferSize());
    code->Release();
  }
  return out;
}

std::expected<ID3D12PipelineState*, WinError> real_pso(ID3D12Device* device, ID3D12RootSignature* root,
                                                       std::span<const u8> code) {
  if (device == nullptr) return std::unexpected(error_empty());
  D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
  desc.pRootSignature = root;
  desc.CS.pShaderBytecode = code.data();
  desc.CS.BytecodeLength = code.size();
  ID3D12PipelineState* pso = nullptr;
  const HRESULT hr = device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso));
  if (FAILED(hr)) return std::unexpected(error_from_thread(hr));
  if (pso == nullptr) return std::unexpected(error_empty());
  return pso;
}

std::expected<void, WinError> checked(HRESULT hr) {
  if (FAILED(hr)) return std::unexpected(error_from_thread(hr));
  return {};
}

}  // namespace

RelayCalls real_relay_calls() noexcept {
  RelayCalls r;
  r.shared_buffer = [](Host& host, hostmem::Pool pool, u64 size) { return host.shared_buffer(pool, size); };
  r.uav_buffer = [](Host& host, hostmem::Pool pool, u64 size) { return host.uav_buffer(pool, size); };
  r.name = [](ID3D12Resource* object, std::string_view text) { name(object, [&] { return std::string(text); }); };
  r.compare_root = card_compare_root_signature;
  r.fetch_root = card_fetch_root_signature;
  r.card_dirty = shadow::card_dirty;
  r.layer = cardzones::layer;
  r.layer_close = cardzones::layer_close;
  r.fail = [](std::string what) { host::fail(std::move(what)); };
  r.warn = [](std::string_view text) { log_text(Level::Warn, "larp_gpu::host", text); };
  r.debug = [](std::string_view text) { log_text(Level::Debug, "larp_gpu::host", text); };
  r.compile = real_compile;
  r.create_compute_pso = real_pso;
  r.allocator_reset = [](ID3D12CommandAllocator* allocator) { return checked(allocator->Reset()); };
  r.list_reset = [](ID3D12GraphicsCommandList* list, ID3D12CommandAllocator* allocator) {
    return checked(list->Reset(allocator, nullptr));
  };
  r.close = [](ID3D12GraphicsCommandList* list) { return checked(list->Close()); };
  r.cast_list = [](ID3D12GraphicsCommandList* list) -> std::expected<ID3D12CommandList*, WinError> {
    ID3D12CommandList* out = nullptr;
    const HRESULT hr = list->QueryInterface(IID_PPV_ARGS(&out));
    if (FAILED(hr)) return std::unexpected(error_from_thread(hr));
    return out;
  };
  r.copy_buffer_region = [](ID3D12GraphicsCommandList* list, ID3D12Resource* to, u64 to_at, ID3D12Resource* from,
                            u64 from_at, u64 bytes) { list->CopyBufferRegion(to, to_at, from, from_at, bytes); };
  r.transitions = [](ID3D12GraphicsCommandList* list, std::span<const Transition> barriers) {
    std::vector<D3D12_RESOURCE_BARRIER> made;
    made.reserve(barriers.size());
    for (const Transition& t : barriers) made.push_back(transition(t));
    list->ResourceBarrier(static_cast<UINT>(made.size()), made.data());
  };
  r.uav_barrier = [](ID3D12GraphicsCommandList* list) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    b.UAV.pResource = nullptr;
    list->ResourceBarrier(1, &b);
  };
  r.set_root_signature = [](ID3D12GraphicsCommandList* list, ID3D12RootSignature* root) {
    list->SetComputeRootSignature(root);
  };
  r.set_pipeline_state = [](ID3D12GraphicsCommandList* list, ID3D12PipelineState* pso) { list->SetPipelineState(pso); };
  r.set_srv = [](ID3D12GraphicsCommandList* list, u32 index, u64 address) {
    list->SetComputeRootShaderResourceView(index, address);
  };
  r.set_uav = [](ID3D12GraphicsCommandList* list, u32 index, u64 address) {
    list->SetComputeRootUnorderedAccessView(index, address);
  };
  r.set_constants = [](ID3D12GraphicsCommandList* list, u32 index, u32 count, const u32* data, u32 offset) {
    list->SetComputeRoot32BitConstants(index, count, data, offset);
  };
  r.dispatch = [](ID3D12GraphicsCommandList* list, u32 x, u32 y, u32 z) { list->Dispatch(x, y, z); };
  r.execute = [](void* queue, ID3D12CommandList* list) {
    ID3D12CommandList* const lists[1] = {list};
    static_cast<ID3D12CommandQueue*>(queue)->ExecuteCommandLists(1, lists);
  };
  r.gpu_address = [](ID3D12Resource* resource) -> u64 { return resource->GetGPUVirtualAddress(); };
  return r;
}

}  // namespace larp::gpu::host
