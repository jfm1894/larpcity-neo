// sharpen.rs (rel-src 06c7b857), part 2: the pass (Pass, pass, Pass::new/pipeline/make/copy), usable and record; see
// gpu/sharpen.h. Every D3D12 call and every outside call is a SharpenCalls entry; the diagnostics-only ones
// (shows::wrote, list.note_op) are left out. A D3D12 object held is a reference of ours: add_ref where the Rust clones
// it, release where it drops it.
#include <d3d12.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <limits>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "larp/core/log.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/fsr.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/layouts.h"
#include "larp/gpu/sharpen.h"

namespace larp::gpu::sharpen {

namespace {

constexpr std::string_view kModule = "larp_gpu::sharpen";
// The first subresource, as a barrier's range.
constexpr std::array<u32, 6> kFirst{0, 0, 0, 0, 0, 0};

const SharpenCalls& calls() { return sharpen_calls(); }

void say(int level, const std::string& text) {
  if (calls().log) {
    calls().log(level, text);
    return;
  }
  const Level l = level >= 3 ? Level::Error : level == 2 ? Level::Warn : level == 1 ? Level::Info : Level::Debug;
  log_text(l, kModule, text);
}

void add_ref(void* object) {
  if (object != nullptr && calls().add_ref) calls().add_ref(object);
}
void release(void* object) {
  if (object != nullptr && calls().release) calls().release(object);
}

// Passes recorded since the start; copies of the output made since the start.
std::atomic<u64> g_passes{0};
std::atomic<u64> g_made{0};

// Rust's Debug of a str: quoted, with \t \r \n \\ \" \0 and the other ASCII controls escaped.
std::string str_debug(std::string_view s) {
  std::string out = "\"";
  for (const char c : s) {
    switch (c) {
      case '\t': out += "\\t"; break;
      case '\r': out += "\\r"; break;
      case '\n': out += "\\n"; break;
      case '\\': out += "\\\\"; break;
      case '"': out += "\\\""; break;
      case '\0': out += "\\0"; break;
      default:
        if (static_cast<u8>(c) < 0x20 || c == 0x7F) {
          out += std::format("\\u{{{:x}}}", static_cast<u8>(c));
        } else {
          out += c;
        }
    }
  }
  return out + "\"";
}

// windows::core::Error's Debug: Error { code: HRESULT(0x........), message: ".." }.
std::string error_debug(const host::WinError& e) {
  const std::string message = e.info ? *e.info : host::system_message(e.code());
  return std::format("Error {{ code: HRESULT({}), message: {} }}", host::hresult_text(e.code()), str_debug(message));
}

// Result<(), Error>'s Debug.
std::string result_debug(const std::expected<void, host::WinError>& r) {
  return r ? std::string("Ok(())") : std::format("Err({})", error_debug(r.error()));
}

// The windows crate's derived Debug of D3D12_RESOURCE_DESC.
std::string desc_debug(const D3D12_RESOURCE_DESC& d) {
  return std::format(
      "D3D12_RESOURCE_DESC {{ Dimension: D3D12_RESOURCE_DIMENSION({}), Alignment: {}, Width: {}, Height: {}, "
      "DepthOrArraySize: {}, MipLevels: {}, Format: DXGI_FORMAT({}), SampleDesc: DXGI_SAMPLE_DESC {{ Count: {}, "
      "Quality: {} }}, Layout: D3D12_TEXTURE_LAYOUT({}), Flags: D3D12_RESOURCE_FLAGS({}) }}",
      static_cast<i32>(d.Dimension), d.Alignment, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels,
      static_cast<i32>(d.Format), d.SampleDesc.Count, d.SampleDesc.Quality, static_cast<i32>(d.Layout),
      static_cast<i32>(d.Flags));
}

host::WinError unset() { return host::error_empty(); }

// What the pass records with: the heap of its views, the root signature, a pipeline for each mode (SDR, linear HDR;
// made at its first pass, null if it could not be), and our texture.
struct Pass {
  ID3D12DescriptorHeap* views = nullptr;
  usize cpu = 0;
  u64 gpu = 0;
  u32 step = 0;
  std::atomic<u32> next{0};
  ID3D12RootSignature* root = nullptr;
  std::mutex pipelines_lock;
  // nullopt: not made yet; null: could not be.
  std::array<std::optional<ID3D12PipelineState*>, 2> pipelines;
  std::mutex copy_lock;
  ID3D12Resource* copy = nullptr;

  ID3D12PipelineState* pipeline(ID3D12Device* device, bool hdr);
  std::expected<ID3D12PipelineState*, host::WinError> make(ID3D12Device* device, bool hdr);
  ID3D12Resource* copy_for(ID3D12Device* device, const D3D12_RESOURCE_DESC& desc, bool hdr);
};

// The process's one pass (made: tried; pass: null if it could not be made).
std::mutex g_pass_lock;
bool g_pass_made = false;
std::unique_ptr<Pass> g_pass;

// Pass::new.
std::expected<std::unique_ptr<Pass>, host::WinError> make_pass(ID3D12Device* device) {
  const SharpenCalls& c = calls();
  const u32 kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  auto range = [](D3D12_DESCRIPTOR_RANGE_TYPE type, u32 at) {
    D3D12_DESCRIPTOR_RANGE r{};
    r.RangeType = type;
    r.NumDescriptors = 1;
    r.BaseShaderRegister = 0;
    r.RegisterSpace = 0;
    r.OffsetInDescriptorsFromTableStart = at;
    return r;
  };
  // t0, then u0.
  const std::array<D3D12_DESCRIPTOR_RANGE, 2> ranges{range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0),
                                                    range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1)};
  std::array<D3D12_ROOT_PARAMETER, 2> params{};
  // host::root_param_constants(0, CONSTANTS).
  params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  params[0].Constants = D3D12_ROOT_CONSTANTS{0, 0, kConstants};
  params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  params[1].DescriptorTable = D3D12_ROOT_DESCRIPTOR_TABLE{static_cast<u32>(ranges.size()), ranges.data()};
  params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  // s0: NIS's `samplerLinearClamp`.
  D3D12_STATIC_SAMPLER_DESC sampler{};
  sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
  sampler.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  sampler.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  sampler.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
  sampler.MaxLOD = std::numeric_limits<f32>::max();
  sampler.ShaderRegister = 0;
  sampler.RegisterSpace = 0;
  sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  D3D12_ROOT_SIGNATURE_DESC desc{};
  desc.NumParameters = static_cast<u32>(params.size());
  desc.pParameters = params.data();
  desc.NumStaticSamplers = 1;
  desc.pStaticSamplers = &sampler;
  desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
  std::expected<std::vector<u8>, host::WinError> blob =
      c.serialize_root_signature ? c.serialize_root_signature(&desc) : std::unexpected(unset());
  if (!blob) return std::unexpected(blob.error());
  std::expected<ID3D12RootSignature*, host::WinError> root =
      c.create_root_signature ? c.create_root_signature(device, 0, blob->data(), blob->size())
                              : std::unexpected(unset());
  if (!root) return std::unexpected(root.error());
  D3D12_DESCRIPTOR_HEAP_DESC heap{};
  heap.Type = static_cast<D3D12_DESCRIPTOR_HEAP_TYPE>(kind);
  heap.NumDescriptors = kViews;
  heap.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
  heap.NodeMask = 0;
  std::expected<ID3D12DescriptorHeap*, host::WinError> views =
      c.create_descriptor_heap ? c.create_descriptor_heap(device, &heap) : std::unexpected(unset());
  if (!views) {
    release(*root);
    return std::unexpected(views.error());
  }
  auto pass = std::make_unique<Pass>();
  pass->cpu = c.heap_cpu_start ? c.heap_cpu_start(*views) : 0;
  pass->gpu = c.heap_gpu_start ? c.heap_gpu_start(*views) : 0;
  pass->step = c.increment_size ? c.increment_size(device, kind) : 0;
  pass->views = *views;
  pass->root = *root;
  return pass;
}

Pass* pass(ID3D12Device* device) {
  std::lock_guard held(g_pass_lock);
  if (!g_pass_made) {
    std::expected<std::unique_ptr<Pass>, host::WinError> made = make_pass(device);
    if (made) {
      g_pass = std::move(*made);
    } else {
      give_up(std::format("its heap or root signature ({})", host::error_text(made.error())));
    }
    g_pass_made = true;
  }
  return g_pass.get();
}

// The pipeline of the linear HDR mode (`hdr`) or the SDR one.
ID3D12PipelineState* Pass::pipeline(ID3D12Device* device, bool hdr) {
  std::lock_guard held(pipelines_lock);
  std::optional<ID3D12PipelineState*>& slot = pipelines[hdr ? 1 : 0];
  if (!slot) {
    std::expected<ID3D12PipelineState*, host::WinError> made = make(device, hdr);
    if (made) {
      slot = *made;
    } else {
      give_up(std::format("its pipeline, HDR {} ({})", hdr, host::error_text(made.error())));
      slot = nullptr;
    }
  }
  return *slot;
}

std::expected<ID3D12PipelineState*, host::WinError> Pass::make(ID3D12Device* device, bool hdr) {
  const SharpenCalls& c = calls();
  std::expected<std::vector<u8>, host::WinError> code =
      c.compile ? c.compile(source(hdr), "main", "cs_5_1") : std::unexpected(unset());
  if (!code) return std::unexpected(code.error());
  D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
  desc.pRootSignature = root;
  desc.CS = D3D12_SHADER_BYTECODE{code->data(), code->size()};
  return c.create_compute_pipeline ? c.create_compute_pipeline(device, &desc) : std::unexpected(unset());
}

// Our texture for an output of `desc`: the one there is if it has the output's size and format, else a new one in the
// common layout. A reference of the caller's.
ID3D12Resource* Pass::copy_for(ID3D12Device* device, const D3D12_RESOURCE_DESC& desc, bool hdr) {
  const SharpenCalls& c = calls();
  std::lock_guard held(copy_lock);
  if (copy != nullptr) {
    D3D12_RESOURCE_DESC d{};
    if (c.resource_desc) c.resource_desc(copy, &d);
    if (d.Width == desc.Width && d.Height == desc.Height && d.Format == desc.Format) {
      add_ref(copy);
      return copy;
    }
  }
  if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.DepthOrArraySize != 1 ||
      desc.SampleDesc.Count != 1) {
    give_up(std::format("the output is no plain 2D texture ({})", desc_debug(desc)));
    return nullptr;
  }
  if (!usable(device, static_cast<i32>(desc.Format))) {
    give_up(std::format("the output's format {} cannot be sampled and stored by shaders on this host",
                        static_cast<i32>(desc.Format)));
    return nullptr;
  }
  D3D12_RESOURCE_DESC made_desc = desc;
  made_desc.MipLevels = 1;
  made_desc.Alignment = 0;
  made_desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
  made_desc.Flags = D3D12_RESOURCE_FLAG_NONE;
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  ID3D12Resource* made = nullptr;
  const std::expected<void, host::WinError> result =
      c.create_committed_resource ? c.create_committed_resource(device, &heap, D3D12_HEAP_FLAG_NONE, &made_desc,
                                                                D3D12_RESOURCE_STATE_COMMON, nullptr, &made)
                                  : std::unexpected(unset());
  if (!result || made == nullptr) {
    give_up(std::format("a copy of the output ({}x{}, format {}: {})", desc.Width, desc.Height,
                        static_cast<i32>(desc.Format), result_debug(result)));
    release(made);
    return nullptr;
  }
  if (c.hostmem_committed) c.hostmem_committed(&heap, made);
  if (c.set_residency) c.set_residency(device, made);
  g_made.fetch_add(1, std::memory_order_relaxed);
  say(1, std::format("sharpening: NVIDIA Image Scaling on DLSS's picture; a copy of the output made for its size and "
                     "format size={}x{} format={} mode={} strength={}",
                     desc.Width, desc.Height, static_cast<i32>(desc.Format), hdr ? "linear HDR" : "SDR",
                     fsr::detail::f32_text(strength())));
  add_ref(made);
  ID3D12Resource* old = copy;
  copy = made;
  release(old);
  return made;
}

// u32::div_ceil.
constexpr u32 div_ceil(u32 a, u32 b) noexcept { return a / b + (a % b != 0 ? 1 : 0); }

}  // namespace

bool usable(ID3D12Device* device, i32 format) {
  D3D12_FEATURE_DATA_FORMAT_SUPPORT support{};
  support.Format = static_cast<DXGI_FORMAT>(format);
  const i32 asked = calls().check_feature_support
                        ? calls().check_feature_support(device, D3D12_FEATURE_FORMAT_SUPPORT, &support,
                                                        static_cast<u32>(sizeof(support)))
                        : static_cast<i32>(E_FAIL);
  return asked >= 0 && (support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE) != 0 &&
         (support.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) != 0 &&
         (support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE) != 0;
}

void record(const list::HostList* list, list::RecordState* state, ID3D12Resource* output, bool hdr) {
  const SharpenCalls& c = calls();
  detail::note_dlss(std::max<u64>(c.frame_current ? c.frame_current() : 0, 1), hdr);
  const f32 strength = sharpen::strength();
  if (strength <= 0.0f || given_up()) return;
  if (output == nullptr) return;
  ID3D12Device* device = c.host_device ? c.host_device() : nullptr;
  if (device == nullptr) return;
  Pass* pass = sharpen::pass(device);
  if (pass == nullptr) return;
  ID3D12PipelineState* pipeline = pass->pipeline(device, hdr);
  if (pipeline == nullptr) return;
  D3D12_RESOURCE_DESC desc{};
  if (c.resource_desc) c.resource_desc(output, &desc);
  ID3D12Resource* copy = pass->copy_for(device, desc, hdr);
  if (copy == nullptr) return;
  const u32 width = static_cast<u32>(desc.Width);
  const u32 height = desc.Height;
  const Config constants = config(strength, width, height, hdr);
  const u32 slot = pass->next.fetch_add(1, std::memory_order_relaxed) % (kViews / 2) * 2;
  auto cpu = [&](u32 at) { return pass->cpu + static_cast<usize>((slot + at) * pass->step); };
  D3D12_SHADER_RESOURCE_VIEW_DESC read{};
  read.Format = desc.Format;
  read.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  read.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  read.Texture2D.MostDetailedMip = 0;
  read.Texture2D.MipLevels = 1;
  D3D12_UNORDERED_ACCESS_VIEW_DESC write{};
  write.Format = desc.Format;
  write.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
  write.Texture2D.MipSlice = 0;
  write.Texture2D.PlaneSlice = 0;
  auto location = [](ID3D12Resource* texture) {
    D3D12_TEXTURE_COPY_LOCATION l{};
    l.pResource = texture;
    l.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    l.SubresourceIndex = 0;
    return l;
  };
  const std::array<barriers::Texture, 2> output_around =
      barriers::around(output, kFirst, barriers::kLayoutUnorderedAccess, barriers::kAccessCopySource);
  const std::array<barriers::Texture, 2> copy_around =
      barriers::around(copy, kFirst, barriers::kLayoutCommon, barriers::kAccessCopyDest);
  if (c.cardzones_own) c.cardzones_own(list, "layer: NIS sharpening of DLSS's picture");
  ID3D12GraphicsCommandList* l = c.command_list ? c.command_list(list) : nullptr;
  if (c.create_srv) c.create_srv(device, copy, &read, cpu(0));
  if (c.create_uav) c.create_uav(device, output, nullptr, &write, cpu(1));
  const std::array<barriers::Texture, 2> there{output_around[0], copy_around[0]};
  if (c.record_textures) c.record_textures(l, there.data(), there.size());
  const D3D12_TEXTURE_COPY_LOCATION dst = location(copy);
  const D3D12_TEXTURE_COPY_LOCATION src = location(output);
  if (c.copy_texture_region) c.copy_texture_region(l, &dst, 0, 0, 0, &src, nullptr);
  const std::array<barriers::Texture, 2> back{output_around[1], copy_around[1]};
  if (c.record_textures) c.record_textures(l, back.data(), back.size());
  ID3D12DescriptorHeap* const heaps[1] = {pass->views};
  if (c.set_descriptor_heaps) c.set_descriptor_heaps(l, 1, heaps);
  if (c.set_compute_root_signature) c.set_compute_root_signature(l, pass->root);
  if (c.set_pipeline_state) c.set_pipeline_state(l, pipeline);
  if (c.set_compute_root_constants) c.set_compute_root_constants(l, 0, kConstants, &constants, 0);
  if (c.set_compute_root_table) c.set_compute_root_table(l, 1, pass->gpu + static_cast<u64>(slot * pass->step));
  if (c.dispatch) c.dispatch(l, div_ceil(width, kBlock), div_ceil(height, kBlock), 1);
  if (c.keep) c.keep(list, copy);
  if (c.after_foreign) c.after_foreign(state, list);
  g_passes.fetch_add(1, std::memory_order_relaxed);
  release(copy);
}

namespace detail {

void forget_pass_for_tests() {
  std::unique_ptr<Pass> gone;
  {
    std::lock_guard held(g_pass_lock);
    gone = std::move(g_pass);
    g_pass_made = false;
  }
  if (!gone) return;
  release(gone->views);
  release(gone->root);
  for (const std::optional<ID3D12PipelineState*>& p : gone->pipelines)
    if (p) release(*p);
  release(gone->copy);
}

PassCounts pass_counts() noexcept {
  return {g_passes.load(std::memory_order_relaxed), g_made.load(std::memory_order_relaxed)};
}

}  // namespace detail

}  // namespace larp::gpu::sharpen
