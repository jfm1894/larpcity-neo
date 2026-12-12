// sharpen.rs (rel-src 06c7b857), part 2's outside calls: the real SharpenCalls entries (the host's device and
// D3D12, host::compile as the windows crate calls D3DCompile, hostmem, residency, cardzones, the host list and its
// draw state, the frame) and install(), which also sets FsrCalls::sharpen_strength and NgxCalls::sharpen_record.
#include <Windows.h>
#include <d3d12.h>
#include <d3dcommon.h>

#include <format>
#include <span>
#include <string>
#include <string_view>

#include "larp/core/log.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/fsr.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/residency.h"
#include "larp/gpu/root.h"
#include "larp/gpu/sharpen.h"

namespace larp::gpu::sharpen {

namespace {

using host::WinError;

// HRESULT::ok: Err of the code with the thread's error info, as `?` takes it.
WinError failed(HRESULT hr) { return host::error_from_thread(static_cast<i32>(hr)); }

ID3D12Device* host_device() {
  host::Host* h = host::host();
  return h != nullptr ? h->device : nullptr;
}

u64 frame_current() { return frame::current(); }

std::expected<std::vector<u8>, WinError> serialize_root_signature(const D3D12_ROOT_SIGNATURE_DESC* desc) {
  ID3DBlob* blob = nullptr;
  const HRESULT hr = root::serialize(reinterpret_cast<const root::Desc*>(desc), D3D_ROOT_SIGNATURE_VERSION_1,
                                     reinterpret_cast<void**>(&blob), nullptr);
  if (FAILED(hr)) {
    if (blob != nullptr) blob->Release();
    return std::unexpected(failed(hr));
  }
  if (blob == nullptr) return std::unexpected(host::error_empty());
  const u8* at = static_cast<const u8*>(blob->GetBufferPointer());
  std::vector<u8> bytes(at, at + blob->GetBufferSize());
  blob->Release();
  return bytes;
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

// String::from_utf8_lossy: each maximal invalid part is one U+FFFD.
std::string utf8_lossy(std::string_view s) {
  std::string out;
  usize i = 0;
  while (i < s.size()) {
    const u8 c = static_cast<u8>(s[i]);
    if (c < 0x80) {
      out += static_cast<char>(c);
      ++i;
      continue;
    }
    usize n = 0;
    u8 lo = 0x80;
    u8 hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) {
      n = 1;
    } else if (c >= 0xE0 && c <= 0xEF) {
      n = 2;
      if (c == 0xE0) lo = 0xA0;
      if (c == 0xED) hi = 0x9F;
    } else if (c >= 0xF0 && c <= 0xF4) {
      n = 3;
      if (c == 0xF0) lo = 0x90;
      if (c == 0xF4) hi = 0x8F;
    } else {
      out += "\xEF\xBF\xBD";
      ++i;
      continue;
    }
    usize k = 1;
    for (; k <= n && i + k < s.size(); ++k) {
      const u8 b = static_cast<u8>(s[i + k]);
      if (b < (k == 1 ? lo : 0x80) || b > (k == 1 ? hi : 0xBF)) break;
    }
    if (k == n + 1) {
      out.append(s.substr(i, n + 1));
    } else {
      out += "\xEF\xBF\xBD";
    }
    i += k;
  }
  return out;
}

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
      log_text(Level::Warn, "larp_gpu::host", std::format("shaders of ours: one did not compile: {}", utf8_lossy(text)));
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

void resource_desc(ID3D12Resource* resource, D3D12_RESOURCE_DESC* out) { *out = resource->GetDesc(); }

i32 check_feature_support(ID3D12Device* device, u32 feature, void* data, u32 size) {
  return static_cast<i32>(device->CheckFeatureSupport(static_cast<D3D12_FEATURE>(feature), data, size));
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
  hostmem::committed(hostmem::Pool::Sharpen, *heap, resource);
}

void set_residency(ID3D12Device* device, ID3D12Resource* resource) {
  residency::set_resource(device, resource, residency::Priority::Critical);
}

void create_srv(ID3D12Device* device, ID3D12Resource* resource, const D3D12_SHADER_RESOURCE_VIEW_DESC* desc,
                usize cpu) {
  device->CreateShaderResourceView(resource, desc, D3D12_CPU_DESCRIPTOR_HANDLE{cpu});
}

void create_uav(ID3D12Device* device, ID3D12Resource* resource, ID3D12Resource* counter,
                const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc, usize cpu) {
  device->CreateUnorderedAccessView(resource, counter, desc, D3D12_CPU_DESCRIPTOR_HANDLE{cpu});
}

ID3D12GraphicsCommandList* command_list(const list::HostList* list) { return list->list; }

void cardzones_own(const list::HostList* list, const char* name) { cardzones::own(*list, name); }

void record_textures(ID3D12GraphicsCommandList* list, const barriers::Texture* barriers, usize count) {
  barriers::record_textures(list, std::span<const barriers::Texture>(barriers, count));
}

void copy_texture_region(ID3D12GraphicsCommandList* list, const D3D12_TEXTURE_COPY_LOCATION* dst, u32 x, u32 y,
                         u32 z, const D3D12_TEXTURE_COPY_LOCATION* src, const D3D12_BOX* box) {
  list->CopyTextureRegion(dst, x, y, z, src, box);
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

void keep(const list::HostList* list, ID3D12Resource* resource) { list->keep_resource(resource); }

void after_foreign(list::RecordState* state, const list::HostList* list) {
  reinterpret_cast<draw::State*>(state)->after_foreign(list);
}

void add_ref(void* object) { static_cast<IUnknown*>(object)->AddRef(); }
void release(void* object) { static_cast<IUnknown*>(object)->Release(); }

}  // namespace

void install() {
  SharpenCalls s = sharpen_calls();
  s.host_device = &host_device;
  s.frame_current = &frame_current;
  s.serialize_root_signature = &serialize_root_signature;
  s.create_root_signature = &create_root_signature;
  s.create_descriptor_heap = &create_descriptor_heap;
  s.heap_cpu_start = &heap_cpu_start;
  s.heap_gpu_start = &heap_gpu_start;
  s.increment_size = &increment_size;
  s.compile = &compile;
  s.create_compute_pipeline = &create_compute_pipeline;
  s.resource_desc = &resource_desc;
  s.check_feature_support = &check_feature_support;
  s.create_committed_resource = &create_committed_resource;
  s.hostmem_committed = &hostmem_committed;
  s.set_residency = &set_residency;
  s.create_srv = &create_srv;
  s.create_uav = &create_uav;
  s.command_list = &command_list;
  s.cardzones_own = &cardzones_own;
  s.record_textures = &record_textures;
  s.copy_texture_region = &copy_texture_region;
  s.set_descriptor_heaps = &set_descriptor_heaps;
  s.set_compute_root_signature = &set_compute_root_signature;
  s.set_pipeline_state = &set_pipeline_state;
  s.set_compute_root_constants = &set_compute_root_constants;
  s.set_compute_root_table = &set_compute_root_table;
  s.dispatch = &dispatch;
  s.keep = &keep;
  s.after_foreign = &after_foreign;
  s.add_ref = &add_ref;
  s.release = &release;
  set_sharpen_calls(s);
  fsr::FsrCalls f = fsr::fsr_calls();
  f.sharpen_strength = [] { return strength(); };
  fsr::set_fsr_calls(f);
  dlss::NgxCalls n = dlss::ngx_calls();
  n.sharpen_record = [](const list::HostList* list, list::RecordState* state, ID3D12Resource* output, bool hdr) {
    record(list, state, output, hdr);
  };
  dlss::set_ngx_calls(n);
}

}  // namespace larp::gpu::sharpen
