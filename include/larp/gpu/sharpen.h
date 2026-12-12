// sharpen.rs (rel-src 06c7b857), part 1: sharpening of the upscaled picture, one strength for whichever upscaler
// answers the title's (the layer's settings, ask). FSR sharpens with its own RCAS, given the strength in its dispatch
// (fsr, FsrCalls::sharpen_strength, which install() sets); DLSS has none of its own, so an NVIDIA Image Scaling pass
// of the layer's, in its sharpen-only mode, runs on DLSS's output where the dispatch stands (part 2: the pass). With
// the title's own upscaler nothing is sharpened. Off by default.
//
// Here: the strength asked, the pass's constants (NIS's NVSharpenUpdateConfig), the shader's source (NIS's HLSL,
// third_party/nis, MIT, embedded as sharpen.rs embeds it), the pass given up for the run, and the settings menu's line.
// Part 2 (sharpen_pass.cpp, Windows): the pass itself (its heap, root signature and pipelines, made once per process;
// our copy of the output; usable; record). Every outside call is a `SharpenCalls` entry, every D3D12 call too;
// install() (sharpen_win.cpp) sets the real ones.
#pragma once

#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/host_device.h"

struct ID3D12Device;
struct ID3D12Resource;
struct ID3D12RootSignature;
struct ID3D12DescriptorHeap;
struct ID3D12PipelineState;
struct ID3D12GraphicsCommandList;
struct D3D12_ROOT_SIGNATURE_DESC;
struct D3D12_DESCRIPTOR_HEAP_DESC;
struct D3D12_COMPUTE_PIPELINE_STATE_DESC;
struct D3D12_RESOURCE_DESC;
struct D3D12_HEAP_PROPERTIES;
struct D3D12_CLEAR_VALUE;
struct D3D12_SHADER_RESOURCE_VIEW_DESC;
struct D3D12_UNORDERED_ACCESS_VIEW_DESC;
struct D3D12_TEXTURE_COPY_LOCATION;
struct D3D12_BOX;

namespace larp::gpu::list {
struct HostList;
struct RecordState;
}  // namespace larp::gpu::list
namespace larp::gpu::barriers {
struct Texture;
}  // namespace larp::gpu::barriers

namespace larp::gpu::sharpen {

struct SharpenCalls {
  // larp_core::i18n::text(key). Unset: the key.
  std::string (*i18n_text)(std::string_view key) = nullptr;
  // larp_core::i18n::format(key, args). Unset: the key.
  std::string (*i18n_format)(std::string_view key, std::span<const std::string> args) = nullptr;
  // dlss::upscaler(). Unset: dlss::upscaler().
  u32 (*upscaler)() = nullptr;
  // The module's lines: level 0 debug, 1 info, 2 warn, 3 error. Unset: core log.
  void (*log)(int level, const std::string& text) = nullptr;

  // ---- part 2, the pass: unset entries do nothing (a failure where they answer one: Error::empty) ----
  // host::host()'s device (null: no host). Unset: no host.
  ID3D12Device* (*host_device)() = nullptr;
  // frame::current(). Unset: 0.
  u64 (*frame_current)() = nullptr;
  // D3D12SerializeRootSignature(desc, version 1, &blob, None): the blob's bytes (no blob: Error::empty).
  std::expected<std::vector<u8>, host::WinError> (*serialize_root_signature)(const D3D12_ROOT_SIGNATURE_DESC* desc) =
      nullptr;
  // device.CreateRootSignature(node_mask, bytes).
  std::expected<ID3D12RootSignature*, host::WinError> (*create_root_signature)(ID3D12Device* device, u32 node_mask,
                                                                             const u8* bytes, usize size) = nullptr;
  // device.CreateDescriptorHeap(desc).
  std::expected<ID3D12DescriptorHeap*, host::WinError> (*create_descriptor_heap)(
      ID3D12Device* device, const D3D12_DESCRIPTOR_HEAP_DESC* desc) = nullptr;
  // heap.GetCPUDescriptorHandleForHeapStart().ptr, heap.GetGPUDescriptorHandleForHeapStart().ptr.
  usize (*heap_cpu_start)(ID3D12DescriptorHeap* heap) = nullptr;
  u64 (*heap_gpu_start)(ID3D12DescriptorHeap* heap) = nullptr;
  // device.GetDescriptorHandleIncrementSize(type).
  u32 (*increment_size)(ID3D12Device* device, u32 type) = nullptr;
  // host::compile(source, entry, target): D3DCompile's code (its errors said by the host's line).
  std::expected<std::vector<u8>, host::WinError> (*compile)(std::string_view source, const char* entry,
                                                            const char* target) = nullptr;
  // device.CreateComputePipelineState(desc).
  std::expected<ID3D12PipelineState*, host::WinError> (*create_compute_pipeline)(
      ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc) = nullptr;
  // resource.GetDesc() into *out. Unset: *out left as it is.
  void (*resource_desc)(ID3D12Resource* resource, D3D12_RESOURCE_DESC* out) = nullptr;
  // device.CheckFeatureSupport(feature, data, size): its HRESULT. Unset: E_FAIL.
  i32 (*check_feature_support)(ID3D12Device* device, u32 feature, void* data, u32 size) = nullptr;
  // device.CreateCommittedResource(heap, heap_flags, desc, state, clear, &made): the windows crate's Result<()>;
  // *made as the call left it (a reference of the caller's).
  std::expected<void, host::WinError> (*create_committed_resource)(ID3D12Device* device,
                                                                   const D3D12_HEAP_PROPERTIES* heap, u32 heap_flags,
                                                                   const D3D12_RESOURCE_DESC* desc, u32 state,
                                                                   const D3D12_CLEAR_VALUE* clear,
                                                                   ID3D12Resource** made) = nullptr;
  // hostmem::committed(Pool::Sharpen, heap, resource); residency::set_resource(device, resource, Critical).
  void (*hostmem_committed)(const D3D12_HEAP_PROPERTIES* heap, ID3D12Resource* resource) = nullptr;
  void (*set_residency)(ID3D12Device* device, ID3D12Resource* resource) = nullptr;
  // device.CreateShaderResourceView(resource, desc, cpu); device.CreateUnorderedAccessView(resource, counter, desc,
  // cpu).
  void (*create_srv)(ID3D12Device* device, ID3D12Resource* resource, const D3D12_SHADER_RESOURCE_VIEW_DESC* desc,
                     usize cpu) = nullptr;
  void (*create_uav)(ID3D12Device* device, ID3D12Resource* resource, ID3D12Resource* counter,
                     const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc, usize cpu) = nullptr;
  // The host list's command list (list.list). Unset: null.
  ID3D12GraphicsCommandList* (*command_list)(const list::HostList* list) = nullptr;
  // cardzones::own(list, name).
  void (*cardzones_own)(const list::HostList* list, const char* name) = nullptr;
  // barriers::record_textures(list, barriers[0..count]).
  void (*record_textures)(ID3D12GraphicsCommandList* list, const barriers::Texture* barriers, usize count) = nullptr;
  // The command list's CopyTextureRegion, SetDescriptorHeaps, SetComputeRootSignature, SetPipelineState,
  // SetComputeRoot32BitConstants, SetComputeRootDescriptorTable and Dispatch.
  void (*copy_texture_region)(ID3D12GraphicsCommandList* list, const D3D12_TEXTURE_COPY_LOCATION* dst, u32 x, u32 y,
                              u32 z, const D3D12_TEXTURE_COPY_LOCATION* src, const D3D12_BOX* box) = nullptr;
  void (*set_descriptor_heaps)(ID3D12GraphicsCommandList* list, u32 count, ID3D12DescriptorHeap* const* heaps) = nullptr;
  void (*set_compute_root_signature)(ID3D12GraphicsCommandList* list, ID3D12RootSignature* root) = nullptr;
  void (*set_pipeline_state)(ID3D12GraphicsCommandList* list, ID3D12PipelineState* pipeline) = nullptr;
  void (*set_compute_root_constants)(ID3D12GraphicsCommandList* list, u32 index, u32 count, const void* data,
                                     u32 offset) = nullptr;
  void (*set_compute_root_table)(ID3D12GraphicsCommandList* list, u32 index, u64 gpu) = nullptr;
  void (*dispatch)(ID3D12GraphicsCommandList* list, u32 x, u32 y, u32 z) = nullptr;
  // list.keep(resource) (a reference of the list's own until its reset).
  void (*keep)(const list::HostList* list, ID3D12Resource* resource) = nullptr;
  // state.after_foreign(list).
  void (*after_foreign)(list::RecordState* state, const list::HostList* list) = nullptr;
  // IUnknown AddRef and Release of a D3D12 object (the windows crate's clone and drop).
  void (*add_ref)(void* object) = nullptr;
  void (*release)(void* object) = nullptr;
};
[[nodiscard]] const SharpenCalls& sharpen_calls() noexcept;
void set_sharpen_calls(const SharpenCalls& calls) noexcept;

// Asks for a strength, 0 (off) to 1 (one not finite: 0); taken at the next dispatch.
void ask(double strength) noexcept;
// The strength asked for, 0 (off) to 1.
[[nodiscard]] f32 strength() noexcept;

// NISOptimizer (NIS_Config.h) for sharpening alone on NVIDIA's cards: 32 by 32 pixels to a group of 128 threads.
inline constexpr u32 kBlock = 32;
inline constexpr u32 kThreads = 128;
// Views in the pass's heap, used as a ring: a pass writes two.
inline constexpr u32 kViews = 64;

// NISConfig (NIS_Config.h), the shader's constants in their order.
struct Config {
  f32 detect_ratio;
  f32 detect_thres;
  f32 min_contrast_ratio;
  f32 ratio_norm;
  f32 contrast_boost;
  f32 eps;
  f32 sharp_start_y;
  f32 sharp_scale_y;
  f32 sharp_strength_min;
  f32 sharp_strength_scale;
  f32 sharp_limit_min;
  f32 sharp_limit_scale;
  f32 scale[2];
  f32 dst_norm[2];
  f32 src_norm[2];
  u32 input_viewport[4];
  u32 output_viewport[4];
  f32 reserved[2];
};
// The constants' 32-bit values.
inline constexpr u32 kConstants = sizeof(Config) / 4;
static_assert(kConstants == 28);

// NVSharpenUpdateConfig (NIS_Config.h) for the whole of a width x height texture, sharpness `sharpness`, linear HDR
// (`hdr`) or SDR.
[[nodiscard]] Config config(f32 sharpness, u32 width, u32 height, bool hdr) noexcept;

// The shader's source: NIS's options ahead of its main file, its header in the place the main file includes it.
[[nodiscard]] std::string source(bool hdr);

// A failure of the pass: said once, the pass given up for the run (the first why is kept).
void give_up(std::string why);
// Why the pass was given up (nullopt: it was not).
[[nodiscard]] std::optional<std::string> given_up();

// For the settings menu: which sharpener runs, or why none.
[[nodiscard]] std::string status();

// ---- part 2 (sharpen_pass.cpp, Windows) ----

// Whether shaders on the host can sample `format` (a DXGI_FORMAT) and store to it through a typed unordered access
// view.
[[nodiscard]] bool usable(ID3D12Device* device, i32 format);
// A DLSS evaluation was recorded into `list` (dlss's dispatch), writing `output` (the host texture of the title's
// output) in linear HDR (`hdr`, the context's FFX_HDR) or not: where a strength is asked, the pass is recorded behind
// it, and the title's state is set again by its next draw or dispatch (state.after_foreign).
void record(const list::HostList* list, list::RecordState* state, ID3D12Resource* output, bool hdr);

// Sets the real SharpenCalls entries of part 2 (every other entry kept), FsrCalls::sharpen_strength (strength())
// and NgxCalls::sharpen_record (record()); every other entry of fsr's and dlss's tables is kept (sharpen_win.cpp).
void install();

namespace detail {
// NIS_Main.hlsl and NIS_Scaler.h's text (sharpen_nis.cpp).
[[nodiscard]] const std::string& nis_main();
[[nodiscard]] const std::string& nis_scaler();
// The frame of the last DLSS evaluation (0: none yet) and whether it was HDR, as record() notes them.
void note_dlss(u64 frame, bool hdr) noexcept;
[[nodiscard]] std::pair<u64, bool> last_dlss() noexcept;
// The strength, the given-up why and the last DLSS evaluation back to the start's (tests and the refdiff).
void reset_for_tests();
// The pass (heap, root signature, pipelines, our copy) forgotten, its objects released in the Rust's drop order
// (views, root, SDR pipeline, HDR pipeline, copy): made again at the next record (tests and the refdiff's worlds).
void forget_pass_for_tests();
// Passes recorded and copies of the output made, since the start.
struct PassCounts {
  u64 passes, made;
};
[[nodiscard]] PassCounts pass_counts() noexcept;
}  // namespace detail

}  // namespace larp::gpu::sharpen
