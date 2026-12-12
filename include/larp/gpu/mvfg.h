// The layer's own frame generation from the title's motion vectors and depth (port of larp-gpu mvfg.rs): the third of
// dlssfg's generators, beside NVIDIA's and AMD's. It needs neither vendor's runtime, so it runs on any card, and it
// generates one to five frames to each of the title's (2x to 6x).
//
// B's texels are carried to the time being generated (the nearest wins a place), the gaps that leaves get their motion
// from a pyramid fill checked against A's own motion, and each pixel of the generated frame is taken from A and B
// where both see it, from the one that does where only one does, and from the same place in both where the title's
// motion does not describe what is shown.
//
// It is given what FSR's generation is given (Frame) and keeps the rest itself: the frame before's picture, depth and
// motion vectors, copied at the end of each generation into textures of its own. The first frame after it is made, or
// after a reset, has no frame before: the generated frames are the title's picture.
//
// The passes are recorded on dlssfg's list, with a root signature, pipelines and a shader-visible heap of their own,
// made once per process (a failure is kept too); the shaders (mvfg.hlsl, the layer's own, embedded byte for byte by
// mvfg_hlsl.cpp) are compiled by D3DCompile (host::compile, cs_5_1) when the first context is made.
//
// interface_back() (mvfg.rs's interface; `interface` is a macro of the Windows headers) is a pass of the same shader
// for any generator given the title's picture without its interface (hudless): it puts the interface back, unmoved,
// over the frames generated from such pictures.
//
// Every D3D12 call and every outside call is an `MvfgCalls` entry (mvfg.cpp, Windows); install() (mvfg_win.cpp) sets
// the real ones.
#pragma once

#include <array>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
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
struct D3D12_RESOURCE_BARRIER;

namespace larp::gpu::mvfg {

// The most frames generated to one of the title's.
inline constexpr u32 kMost = 5;

struct MvfgCalls {
  // std::env::var(name) (nullopt: unset or not Unicode). Unset: the process's.
  std::optional<std::string> (*env)(const char* name) = nullptr;
  // The module's lines: level 0 debug, 1 info, 2 warn, 3 error. Unset: core log.
  void (*log)(int level, const std::string& text) = nullptr;
  // Milliseconds of a steady clock (Instant). Unset: std::chrono::steady_clock's.
  u64 (*clock_ms)() = nullptr;
  // ---- D3D12 and the host: unset entries do nothing (a failure where they answer one: Error::empty) ----
  // host::host()'s device (null: no host). Unset: no host.
  ID3D12Device* (*host_device)() = nullptr;
  // D3D12SerializeRootSignature(desc, version 1, &blob, None): the blob's bytes (no blob: nullopt).
  std::expected<std::optional<std::vector<u8>>, host::WinError> (*serialize_root_signature)(
      const D3D12_ROOT_SIGNATURE_DESC* desc) = nullptr;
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
  // device.CreateCommittedResource(heap, heap_flags, desc, state, clear, &made): the windows crate's Result<()>;
  // *made as the call left it (a reference of the caller's).
  std::expected<void, host::WinError> (*create_committed_resource)(ID3D12Device* device,
                                                                   const D3D12_HEAP_PROPERTIES* heap, u32 heap_flags,
                                                                   const D3D12_RESOURCE_DESC* desc, u32 state,
                                                                   const D3D12_CLEAR_VALUE* clear,
                                                                   ID3D12Resource** made) = nullptr;
  // hostmem::committed(Pool::FrameGen, heap, resource); residency::set_resource(device, resource, Critical).
  void (*hostmem_committed)(const D3D12_HEAP_PROPERTIES* heap, ID3D12Resource* resource) = nullptr;
  void (*set_residency)(ID3D12Device* device, ID3D12Resource* resource) = nullptr;
  // resource.GetDesc() into *out. Unset: *out left as it is.
  void (*resource_desc)(ID3D12Resource* resource, D3D12_RESOURCE_DESC* out) = nullptr;
  // device.CreateShaderResourceView(resource, desc, cpu); device.CreateUnorderedAccessView(resource, counter, desc,
  // cpu).
  void (*create_srv)(ID3D12Device* device, ID3D12Resource* resource, const D3D12_SHADER_RESOURCE_VIEW_DESC* desc,
                     usize cpu) = nullptr;
  void (*create_uav)(ID3D12Device* device, ID3D12Resource* resource, ID3D12Resource* counter,
                     const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc, usize cpu) = nullptr;
  // The command list's SetDescriptorHeaps, SetComputeRootSignature, SetPipelineState, SetComputeRoot32BitConstants,
  // SetComputeRootDescriptorTable, Dispatch, ResourceBarrier and CopyResource.
  void (*set_descriptor_heaps)(ID3D12GraphicsCommandList* list, u32 count, ID3D12DescriptorHeap* const* heaps) = nullptr;
  void (*set_compute_root_signature)(ID3D12GraphicsCommandList* list, ID3D12RootSignature* root) = nullptr;
  void (*set_pipeline_state)(ID3D12GraphicsCommandList* list, ID3D12PipelineState* pipeline) = nullptr;
  void (*set_compute_root_constants)(ID3D12GraphicsCommandList* list, u32 index, u32 count, const void* data,
                                     u32 offset) = nullptr;
  void (*set_compute_root_table)(ID3D12GraphicsCommandList* list, u32 index, u64 gpu) = nullptr;
  void (*dispatch)(ID3D12GraphicsCommandList* list, u32 x, u32 y, u32 z) = nullptr;
  void (*resource_barrier)(ID3D12GraphicsCommandList* list, u32 count, const D3D12_RESOURCE_BARRIER* barriers) = nullptr;
  void (*copy_resource)(ID3D12GraphicsCommandList* list, ID3D12Resource* to, ID3D12Resource* from) = nullptr;
  // IUnknown Release of a D3D12 object of ours (the windows crate's drop).
  void (*release)(void* object) = nullptr;
};
[[nodiscard]] const MvfgCalls& mvfg_calls() noexcept;
// Sets the table as given (unset entries as described above).
void set_mvfg_calls(const MvfgCalls& calls) noexcept;
// Sets every entry to the real one (mvfg_win.cpp). Nothing calls it at run time yet (host-21, with dlssfg's f7).
void install() noexcept;

// What one generation is given.
struct Frame {
  // Our copies of the frame's depth and motion vectors, in the state of a shader's read outside the pixel stage.
  ID3D12Resource* depth = nullptr;
  ID3D12Resource* vectors = nullptr;
  // The title's picture, in the same state; and the generated ones' textures, in the state of unordered access.
  // Each is left as it was.
  ID3D12Resource* picture = nullptr;
  std::span<ID3D12Resource* const> outputs;
  std::array<u32, 2> size{};
  i32 format = 0;
  // The part of the depth and motion vectors in use, and the vectors' scale to its pixels.
  std::array<u32, 2> render{};
  std::array<f32, 2> vectors_scale{};
  // The two plane distances, in the title's order.
  std::array<f32, 2> planes{};
  bool depth_inverted = false;
  bool reset = false;
};

// A frame generation context: for pictures of one size and DXGI format, and inputs of one render size at most. Copies
// share it; its textures are let go with the last one (the lists that used them must have run).
class Context {
 public:
  // A context for pictures of `size` and `format`, from inputs of `render` at most.
  [[nodiscard]] static std::expected<Context, std::string> make(std::array<u32, 2> size, i32 format,
                                                                std::array<u32, 2> render);
  // Records the generation of `f.outputs.size()` frames (kMost at most) between the frame before and `f`'s picture on
  // `list`, at even steps; the error: what failed.
  [[nodiscard]] std::expected<void, std::string> generate(ID3D12GraphicsCommandList* list, const Frame& f) const;

  // The card memory it took, in bytes.
  u64 memory = 0;

  // The frame before's state (for tests and the refdiff): whether a generation copied it, its render size and scale.
  struct HistoryState {
    bool valid = false;
    std::array<u32, 2> render{};
    std::array<f32, 2> vectors_scale{};
  };
  [[nodiscard]] HistoryState history() const;

 private:
  struct State;
  std::shared_ptr<State> state_;
};

// Whether interface_back() can run: its shader compiled (the first call compiles it).
[[nodiscard]] bool interface_ready();

// Records on `list` the title's interface put back over `outputs`, frames generated from its pictures without it:
// where `picture` (the title's) and `hudless` (the same before the interface was drawn) differ, `picture`'s, unmoved.
// `picture` and `hudless` of `size` and `format`, in the state of a shader's read outside the pixel stage; the outputs
// in that of unordered access; each left as it was. The error: what failed.
[[nodiscard]] std::expected<void, std::string> interface_back(ID3D12GraphicsCommandList* list, ID3D12Resource* picture,
                                                         ID3D12Resource* hudless,
                                                         std::span<ID3D12Resource* const> outputs,
                                                         std::array<u32, 2> size, i32 format);

namespace detail {
// mvfg.hlsl's bytes, as mvfg.rs's include_str! gives them.
[[nodiscard]] const std::string& source();
// A format a shader can read a texture of `format` through; one the generated pictures can be written through.
[[nodiscard]] i32 read_format(i32 format) noexcept;
[[nodiscard]] i32 write_format(i32 format) noexcept;
// The shared objects' state: nullopt not made, -1 could not be, else the next table.
[[nodiscard]] std::optional<i64> shared_state();
// For tests: the shared objects let go (released in the Rust's order) and LARP_MVFG_OFF read again.
void forget_shared_for_tests() noexcept;
void forget_switches_for_tests() noexcept;
}  // namespace detail

}  // namespace larp::gpu::mvfg
