// indirect.rs with D3D12 and the layer's modules (gpu-mods-a-1): the clamp
// made once (clamp, make, make_from, root_signature; own_pipeline), the
// templates of gpu/indirect.h over the host list's commands, budget and
// indirect slot and barriers::wait, and install(). See gpu/indirect.h.
#include "larp/gpu/indirect.h"

#include <format>
#include <memory>
#include <mutex>
#include <string>

#include "larp/core/log.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/draw_dispatch.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/list.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/root.h"

#include <windows.h>
#include <d3d12.h>
#include <d3dcommon.h>

namespace larp::gpu::indirect {

// What the clamp writes is what the draws execute.
static_assert(kSplit == draw::kSplit && kPart == draw::kPart && kPartBytes == draw::kPartBytes);

namespace {

constexpr std::string_view kModule = "larp_gpu::indirect";

// The clamp's root signature and pipeline, made once for the process.
struct Clamp {
  ID3D12RootSignature* root = nullptr;
  ID3D12PipelineState* pso = nullptr;
};

// HRESULT of the windows crate's Error::empty (no code).
constexpr HRESULT kEmpty = 0;

std::string hresult_text(HRESULT hr) { return std::format("{:#010x}", static_cast<u32>(hr)); }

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

// host.rs's root_param_constants / root_param_descriptor / root_signature_from_params (a version-1 root signature
// with no static samplers or flags, serialized by the host's D3D12SerializeRootSignature).
D3D12_ROOT_PARAMETER param_constants(u32 reg, u32 values) {
  D3D12_ROOT_PARAMETER p{};
  p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  p.Constants = D3D12_ROOT_CONSTANTS{reg, 0, values};
  p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  return p;
}
D3D12_ROOT_PARAMETER param_descriptor(D3D12_ROOT_PARAMETER_TYPE type, u32 reg) {
  D3D12_ROOT_PARAMETER p{};
  p.ParameterType = type;
  p.Descriptor = D3D12_ROOT_DESCRIPTOR{reg, 0};
  p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  return p;
}

// Constants b0 (six words), SRVs t0..t1, and UAVs u0..u1.
HRESULT root_signature(ID3D12Device* device, ID3D12RootSignature** out) {
  const D3D12_ROOT_PARAMETER params[] = {
      param_constants(0, 6),
      param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
      param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
      param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
      param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
  };
  D3D12_ROOT_SIGNATURE_DESC desc{};
  desc.NumParameters = static_cast<UINT>(std::size(params));
  desc.pParameters = params;
  desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
  ID3DBlob* blob = nullptr;
  HRESULT hr = root::serialize(reinterpret_cast<const root::Desc*>(&desc), D3D_ROOT_SIGNATURE_VERSION_1,
                               reinterpret_cast<void**>(&blob), nullptr);
  if (FAILED(hr)) return hr;
  if (blob == nullptr) return kEmpty;
  hr = device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(out));
  blob->Release();
  return hr;
}

// The clamp compiled from `source` (make_from). Its HRESULT on failure (kEmpty: the windows crate's empty error).
HRESULT make_from(ID3D12Device* device, std::string_view source, Clamp& out) {
  const Compile compile = compiler();
  if (compile == nullptr) return HRESULT_FROM_WIN32(ERROR_PROC_NOT_FOUND);
  ID3DBlob* code = nullptr;
  ID3DBlob* errors = nullptr;
  const HRESULT compiled =
      compile(source.data(), source.size(), "clamp", nullptr, nullptr, "main", "cs_5_1", 0, 0, &code, &errors);
  if (FAILED(compiled)) {
    if (errors != nullptr) {
      const std::string_view text(static_cast<const char*>(errors->GetBufferPointer()), errors->GetBufferSize());
      log_text(Level::Warn, kModule, std::format("argument clamp: its shader did not compile: {}", text));
      errors->Release();
    }
    if (code != nullptr) code->Release();
    return compiled;
  }
  if (errors != nullptr) errors->Release();
  if (code == nullptr) return kEmpty;
  ID3D12RootSignature* root = nullptr;
  if (const HRESULT hr = root_signature(device, &root); FAILED(hr) || root == nullptr) {
    code->Release();
    return FAILED(hr) ? hr : kEmpty;
  }
  D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
  desc.pRootSignature = root;
  desc.CS = D3D12_SHADER_BYTECODE{code->GetBufferPointer(), code->GetBufferSize()};
  ID3D12PipelineState* pso = nullptr;
  const HRESULT hr = device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso));
  code->Release();
  if (FAILED(hr) || pso == nullptr) {
    root->Release();
    return FAILED(hr) ? hr : kEmpty;
  }
  out = Clamp{root, pso};
  return S_OK;
}

// make: on the host's device; no host is the windows crate's empty error.
HRESULT make(Clamp& out) {
  host::Host* h = host::host();
  if (h == nullptr) return kEmpty;
  return make_from(h->device, kSource, out);
}

// clamp(): made at the first ask, kept for the process (the Rust's OnceLock<Option<Clamp>>).
const Clamp* clamp() {
  static const std::unique_ptr<Clamp> made = [] {
    Clamp c;
    if (const HRESULT hr = make(c); hr != S_OK) {
      log_text(Level::Warn, kModule,
               std::format("no argument clamp: indirect execution dropped (error {})", hresult_text(hr)));
      return std::unique_ptr<Clamp>{};
    }
    return std::make_unique<Clamp>(c);
  }();
  return made.get();
}

// What the templates ask, of D3D12 and the layer's modules.
struct Real {
  static u64 gpu(ID3D12Resource* r) { return r->GetGPUVirtualAddress(); }
  static ID3D12GraphicsCommandList* commands(const list::HostList* list) { return list->list; }
  static void set_root_signature(ID3D12GraphicsCommandList* l, const Clamp& c) { l->SetComputeRootSignature(c.root); }
  static void set_pipeline(ID3D12GraphicsCommandList* l, const Clamp& c) { l->SetPipelineState(c.pso); }
  static void root_uav(ID3D12GraphicsCommandList* l, u32 index, u64 at) { l->SetComputeRootUnorderedAccessView(index, at); }
  static void root_srv(ID3D12GraphicsCommandList* l, u32 index, u64 at) { l->SetComputeRootShaderResourceView(index, at); }
  static void root_constants(ID3D12GraphicsCommandList* l, const Constants& k) {
    l->SetComputeRoot32BitConstants(0, 6, k.data(), 0);
  }
  static void dispatch(ID3D12GraphicsCommandList* l, u32 x) { l->Dispatch(x, 1, 1); }
  static const Clamp* clamp() { return indirect::clamp(); }
  static std::optional<u64> budget(const list::HostList* list) { return list->budget(); }
  static std::optional<std::pair<ID3D12Resource*, u64>> indirect_slot(const list::HostList* list, u64 bytes) {
    return list->indirect_slot(bytes);
  }
  static void wait_clamp_after(const list::HostList* list) { barriers::wait(list, list::Wait::ClampAfter); }
};

}  // namespace

std::optional<std::pair<ID3D12Resource*, u64>> bound_split(const list::HostList* list, ID3D12Resource* src,
                                                           u64 src_offset) {
  Real a;
  return bound_split_by(a, list, src, src_offset);
}

ID3D12PipelineState* own_pipeline() {
  const Clamp* c = clamp();
  return c != nullptr ? c->pso : nullptr;
}

void install() noexcept {
  draw::DrawHooks d = draw::draw_hooks();
  d.indirect_bounded = [](std::string_view hash) { return bounded(hash).has_value(); };
  d.indirect_bound_split = [](const list::HostList* list, const draw::HostRef& buffer,
                              u64 offset) -> std::optional<std::pair<draw::HostRef, u64>> {
    const auto split = bound_split(list, static_cast<ID3D12Resource*>(buffer.get()), offset);
    if (!split) return std::nullopt;
    // The Rust's owned clone of the scratch buffer: a reference of its own.
    split->first->AddRef();
    return std::pair{draw::HostRef(static_cast<void*>(split->first),
                                   [](void* p) { static_cast<ID3D12Resource*>(p)->Release(); }),
                     split->second};
  };
  draw::set_draw_hooks(d);
  pipeline::PipelineHooks p = pipeline::pipeline_hooks();
  p.indirect_own_pipeline = &own_pipeline;
  pipeline::set_pipeline_hooks(p);
}

}  // namespace larp::gpu::indirect
