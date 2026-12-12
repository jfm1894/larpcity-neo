// rt.rs's Ready: the real ReadyCalls (gpu/rt_ready.h). new_list, keep, close and execute (Host::new_list and
// HostList's, host.rs step 15a) and made_at (made.rs) stay null until those land.
#include <windows.h>
#include <d3d12.h>
#include <d3dcommon.h>

#include <cstddef>
#include <format>
#include <string>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/bvh.h"
#include "larp/gpu/heaps.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_adapter.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_pure.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/root.h"
#include "larp/gpu/rt_ready.h"

namespace larp::gpu::rt {

static_assert(sizeof(Barrier) == sizeof(D3D12_RESOURCE_BARRIER));
static_assert(offsetof(Barrier, flags) == offsetof(D3D12_RESOURCE_BARRIER, Flags));
static_assert(offsetof(Barrier, resource) == offsetof(D3D12_RESOURCE_BARRIER, UAV.pResource));
static_assert(kBarrierUav == D3D12_RESOURCE_BARRIER_TYPE_UAV && D3D12_RESOURCE_BARRIER_FLAG_NONE == 0);
static_assert(sizeof(BuildDesc) == sizeof(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC));
static_assert(offsetof(BuildDesc, inputs) == offsetof(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, Inputs));
static_assert(offsetof(BuildDesc, source) ==
              offsetof(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, SourceAccelerationStructureData));
static_assert(offsetof(BuildDesc, scratch) ==
              offsetof(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, ScratchAccelerationStructureData));
static_assert(kTier11 == D3D12_RAYTRACING_TIER_1_1);
static_assert(kStateStructures == D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE &&
              kStateUnordered == D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

namespace {

// The caller's reference to a COM object as a HostRef (null: none).
HostRef held(IUnknown* object) {
  if (object == nullptr) return nullptr;
  return HostRef(object, [](void* p) { static_cast<IUnknown*>(p)->Release(); });
}

template <class T>
T* as(const HostRef& r) {
  return static_cast<T*>(r.get());
}

// The windows crate's Error's text of an HRESULT.
std::string error_of(HRESULT hr) { return host::error_text(host::error_new(hr, host::system_message(hr))); }

// d3dcompiler_47's D3DCompile, as the windows crate links it.
using Compile = HRESULT(WINAPI*)(const void* data, SIZE_T size, const char* name, const void* defines,
                                 void* include, const char* entry, const char* target, UINT flags1, UINT flags2,
                                 ID3DBlob** code, ID3DBlob** errors);
Compile compiler() {
  static const Compile f = [] {
    HMODULE m = LoadLibraryW(L"d3dcompiler_47.dll");
    return m != nullptr ? reinterpret_cast<Compile>(reinterpret_cast<void*>(GetProcAddress(m, "D3DCompile")))
                        : nullptr;
  }();
  return f;
}

D3D12_ROOT_PARAMETER param_of(const RootParam& p) {
  D3D12_ROOT_PARAMETER out{};
  out.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  if (p.kind == RootParam::Kind::Constants) {
    out.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    out.Constants = D3D12_ROOT_CONSTANTS{p.reg, 0, p.values};
  } else {
    out.ParameterType = p.kind == RootParam::Kind::Srv ? D3D12_ROOT_PARAMETER_TYPE_SRV : D3D12_ROOT_PARAMETER_TYPE_UAV;
    out.Descriptor = D3D12_ROOT_DESCRIPTOR{p.reg, 0};
  }
  return out;
}

}  // namespace

ReadyCalls real_ready_calls() noexcept {
  ReadyCalls c;
  c.hooked = [] { return bvh::hooked(); };
  c.host_device = []() -> HostRef {
    host::Host* h = host::host();
    if (h == nullptr || h->device == nullptr) return nullptr;
    h->device->AddRef();
    return held(h->device);
  };
  c.raytracing_tier = [](const HostRef& d) { return host::raytracing_tier(as<ID3D12Device>(d)); };
  c.device5 = [](const HostRef& d) -> HostRef {
    void* out = nullptr;
    if (FAILED(as<ID3D12Device>(d)->QueryInterface(__uuidof(ID3D12Device5), &out))) return nullptr;
    return held(static_cast<ID3D12Device5*>(out));
  };
  c.shared_buffer = [](u64 size) -> std::optional<std::pair<HostRef, u8*>> {
    host::Host* h = host::host();
    if (h == nullptr) return std::nullopt;
    std::optional<host::MappedBuffer> b = h->shared_buffer(hostmem::Pool::RayTracing, size);
    if (!b || b->buffer == nullptr) return std::nullopt;
    return std::pair<HostRef, u8*>(held(b->buffer), b->data);
  };
  c.heaps_buffer = [](const HostRef& d, u64 size, u32 state) {
    return held(heaps::buffer(as<ID3D12Device>(d), heaps::Kind::Card, static_cast<heaps::Pool>(hostmem::Pool::RayTracing),
                              size, state, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
  };
  c.committed = [](const HostRef& d, u64 width, u32 state) -> std::expected<HostRef, std::string> {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = width;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc = DXGI_SAMPLE_DESC{1, 0};
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ID3D12Resource* made = nullptr;
    const HRESULT hr = as<ID3D12Device>(d)->CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_NONE, &desc, static_cast<D3D12_RESOURCE_STATES>(state), nullptr, IID_PPV_ARGS(&made));
    if (FAILED(hr)) return std::unexpected(error_of(hr));
    return held(made);
  };
  c.hostmem_committed = [](const HostRef& b) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    hostmem::committed(hostmem::Pool::RayTracing, heap, as<ID3D12Resource>(b));
  };
  c.prebuild = [](const HostRef& d, const Inputs& inputs, PrebuildInfo& info) {
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO out{};
    as<ID3D12Device5>(d)->GetRaytracingAccelerationStructurePrebuildInfo(
        reinterpret_cast<const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS*>(&inputs), &out);
    info = PrebuildInfo{out.ResultDataMaxSizeInBytes, out.ScratchDataSizeInBytes, out.UpdateScratchDataSizeInBytes};
  };
  c.list4 = [](const HostRef& list) -> HostRef {
    void* out = nullptr;
    if (FAILED(as<ID3D12GraphicsCommandList>(list)->QueryInterface(__uuidof(ID3D12GraphicsCommandList4), &out))) {
      return nullptr;
    }
    return held(static_cast<ID3D12GraphicsCommandList4*>(out));
  };
  c.build = [](const HostRef& l4, const BuildDesc& desc) {
    as<ID3D12GraphicsCommandList4>(l4)->BuildRaytracingAccelerationStructure(
        reinterpret_cast<const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC*>(&desc), 0, nullptr);
  };
  c.compile = [](std::string_view source) {
    Compiled out;
    const Compile compile = compiler();
    if (compile == nullptr) {
      out.failed = true;
      return out;
    }
    ID3DBlob* code = nullptr;
    ID3DBlob* errors = nullptr;
    const HRESULT hr =
        compile(source.data(), source.size(), nullptr, nullptr, nullptr, "main", "cs_5_1", 0, 0, &code, &errors);
    if (FAILED(hr)) {
      out.failed = true;
      if (errors != nullptr) {
        out.errors = std::string(static_cast<const char*>(errors->GetBufferPointer()), errors->GetBufferSize());
      }
      if (code != nullptr) code->Release();
    } else {
      out.code = held(code);
    }
    if (errors != nullptr) errors->Release();
    return out;
  };
  c.root_signature = [](const HostRef& d, std::span<const RootParam> params) -> HostRef {
    std::vector<D3D12_ROOT_PARAMETER> ps;
    ps.reserve(params.size());
    for (const RootParam& p : params) ps.push_back(param_of(p));
    D3D12_ROOT_SIGNATURE_DESC desc{};
    desc.NumParameters = static_cast<UINT>(ps.size());
    desc.pParameters = ps.data();
    desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
    ID3DBlob* blob = nullptr;
    const HRESULT hr = root::serialize(reinterpret_cast<const root::Desc*>(&desc), D3D_ROOT_SIGNATURE_VERSION_1,
                                       reinterpret_cast<void**>(&blob), nullptr);
    if (FAILED(hr) || blob == nullptr) return nullptr;
    ID3D12RootSignature* out = nullptr;
    const HRESULT made =
        as<ID3D12Device>(d)->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&out));
    blob->Release();
    return SUCCEEDED(made) ? held(out) : nullptr;
  };
  c.pipeline = [](const HostRef& d, const HostRef& root, const HostRef& code) -> std::expected<HostRef, std::string> {
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = as<ID3D12RootSignature>(root);
    desc.CS = D3D12_SHADER_BYTECODE{as<ID3DBlob>(code)->GetBufferPointer(), as<ID3DBlob>(code)->GetBufferSize()};
    ID3D12PipelineState* pso = nullptr;
    const HRESULT hr = as<ID3D12Device>(d)->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso));
    if (FAILED(hr)) return std::unexpected(error_of(hr));
    return held(pso);
  };
  c.set_root = [](void* list, const HostRef& root) {
    static_cast<ID3D12GraphicsCommandList*>(list)->SetComputeRootSignature(as<ID3D12RootSignature>(root));
  };
  c.set_pipeline = [](void* list, const HostRef& pso) {
    static_cast<ID3D12GraphicsCommandList*>(list)->SetPipelineState(as<ID3D12PipelineState>(pso));
  };
  c.said_off = [] {
    LARP_LOG(Warn, "gpu",
             "host ray tracing: off, the title's build, rehydrate and copy calls make no structures, and the "
             "dispatches of the programs translated with host queries are dropped");
  };
  c.said_tier = [](i32 tier) {
    LARP_LOG(Info, "gpu", "host ray tracing: the device's ray-tracing tier", log_arg("tier", host::tier_text(tier)));
  };
  c.said_tier_low = [] {
    LARP_LOG(Warn, "gpu", "host ray tracing: needs tier 1.1 (inline ray queries, the tier-1.1 vertex formats)");
  };
  c.said_no_pool = [](u64 mb) {
    LARP_LOG(Warn, "gpu",
             "host ray tracing: the positions' pool or passes could not be made (its size: LARP_RT_POSITIONS_MB)",
             log_arg("mb", mb));
  };
  c.said_on = [](u64 mb) {
    LARP_LOG(Info, "gpu", "host ray tracing: on, the triangles' positions are copied into a pool", log_arg("mb", mb));
  };
  c.said_no_buffer = [](const std::string& error, u64 size) {
    LARP_LOG(Warn, "gpu", "host ray tracing: no buffer", log_arg("error", error), log_arg("size", size));
  };
  c.said_compile = [](const char* what, const std::string& errors) {
    LARP_LOG(Warn, "gpu", "host ray tracing: a pass of ours does not compile", log_arg("what", what),
             log_arg("errors", errors));
  };
  c.said_no_pipeline = [](const char* what, const std::string& error) {
    LARP_LOG(Warn, "gpu", "host ray tracing: a pass of ours has no pipeline", log_arg("what", what),
             log_arg("error", error));
  };
  return c;
}

}  // namespace larp::gpu::rt
