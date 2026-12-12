// AMD FSR frame generation (port of larp-gpu fsrfg.rs): the second of dlssfg's generators, through AMD's runtime
// (gpu/ffx.h), which runs the newest version the card has (FSR 4's frame generation on the cards that have it, else
// FSR 3.1's frame interpolation). It generates one frame to each of the title's.
//
// It is driven by hand: AMD's replacement swap chain is not made, since dlssfg shows and paces the pictures itself.
// The configuration and the preparation name FFX_FRAMEGENERATION_FLAG_NO_SWAPCHAIN_CONTEXT_NOTIFY (the generation
// has no flags), which keeps the context off the swap chain.
//
// A frame of the title's is given to it by three calls, in the order FSR 4 requires, all recorded at the title's
// present on dlssfg's list, on the graphics queue: the configuration; the preparation, with the frame's depth, motion
// vectors, jitter and camera, as the title gives them to its own FidelityFX upscaler; and the generation, with the
// title's picture in and the frame before it out. The three name one frame number, one more than the last frame's.
//
// The context is not thread-safe: it is made, used and destroyed under dlssfg's lock of its presenting side.
//
// DittoSR's frame generation is the same three calls on its runtime (ffx::Library::Ditto), which takes FSR 3.1's
// preparation: the same description is passed with the first preparation's type (its fields are the start of the
// second's), and the camera's axes after them are not read.
//
// Only the descriptions passed to the runtime are declared here, as the Rust declares them (the SDK's interface, MIT).
// The runtime's calls go through ffx's own entry points unless `FsrfgCalls` sets them (tests, refdiff).
#pragma once

#include <array>
#include <atomic>
#include <expected>
#include <memory>
#include <optional>
#include <string>

#include "larp/core/base.h"
#include "larp/gpu/ffx.h"

struct ID3D12Resource;
struct ID3D12GraphicsCommandList;

namespace larp::gpu::fsrfg {

// FfxApiCreateContextFramegenerationFlags.
inline constexpr u32 kMotionVectorsAtOutput = 1u << 1;
inline constexpr u32 kMotionVectorsJittered = 1u << 2;
inline constexpr u32 kDepthInverted = 1u << 3;
inline constexpr u32 kHighDynamicRange = 1u << 5;
// FFX_FRAMEGENERATION_FLAG_NO_SWAPCHAIN_CONTEXT_NOTIFY.
inline constexpr u32 kNoSwapChain = 1u << 3;
// FFX_FRAMEGENERATION_VERSION: the headers these descriptions are from (4.0.2).
inline constexpr u32 kHeadersVersion = (4u << 22) | 2u;
// FfxApiBackbufferTransferFunction.
inline constexpr u32 kTransferSrgb = 0;
inline constexpr u32 kTransferScrgb = 2;

// The context's creation flags for these inputs and pictures (DXGI_FORMAT `picture`); a context is made again when
// they change.
[[nodiscard]] u32 flags(bool depth_inverted, bool vectors_jittered, bool vectors_at_output, i32 picture) noexcept;

// The outside calls: unset entries are ffx's own.
struct FsrfgCalls {
  // ffx::api, ffx::backend, ffx::provider, ffx::resource.
  const ffx::Api* (*api)(ffx::Library library) = nullptr;
  std::optional<ffx::BackendDx12> (*backend)() = nullptr;
  std::optional<std::string> (*provider)(ffx::Library library, ffx::Context* context) = nullptr;
  ffx::Resource (*resource)(ID3D12Resource* texture, u32 state) = nullptr;
  // The module's lines: level 0 debug, 1 info, 2 warn, 3 error. Unset: core log.
  void (*log)(int level, const std::string& text) = nullptr;
};
[[nodiscard]] const FsrfgCalls& fsrfg_calls() noexcept;
void set_fsrfg_calls(const FsrfgCalls& calls) noexcept;

// What one generation is given.
struct Frame {
  // The swap chain the pictures are shown on.
  void* swap_chain = nullptr;
  // Our copies of the frame's depth and motion vectors, in the state of a shader's read outside the pixel stage.
  ID3D12Resource* depth = nullptr;
  ID3D12Resource* vectors = nullptr;
  // The title's picture, in the same state; and the generated one's texture, in the state of unordered access.
  // Each is left as it was.
  ID3D12Resource* picture = nullptr;
  ID3D12Resource* output = nullptr;
  std::array<u32, 2> size{};
  i32 format = 0;
  std::array<u32, 2> render{};
  // As the title gives them to its upscaler: jitter in render pixels, the motion vectors' scale to pixels, the two
  // plane distances in its order and the vertical field of view in radians.
  std::array<f32, 2> jitter{};
  std::array<f32, 2> vectors_scale{};
  std::array<f32, 2> planes{};
  f32 fov = 0.0f;
  f32 frame_ms = 0.0f;
  bool reset = false;
  // The camera in the world: its position and its unit axes.
  std::array<f32, 3> position{};
  std::array<f32, 3> up{};
  std::array<f32, 3> right{};
  std::array<f32, 3> forward{};
  // The colour without the interface (hudless), read by the configuration; null: the input stays empty.
  ID3D12Resource* hudless = nullptr;
};

// A frame generation context of the runtime's. Copies share it; the last one let go destroys it (every list of ours
// that named it must have run).
class Context {
 public:
  // A context for pictures of `size` and DXGI_FORMAT `format`, from inputs of `render` at most, with creation
  // `flags` (flags()).
  [[nodiscard]] static std::expected<Context, std::string> make(ffx::Library library, std::array<u32, 2> size,
                                                                i32 format, std::array<u32, 2> render, u32 flags);
  // The runtime that made it.
  [[nodiscard]] ffx::Library library() const noexcept;
  // Records the generation of the frame before `f`'s picture on `list`; the error: the call that failed and its code.
  [[nodiscard]] std::expected<void, std::string> generate(ID3D12GraphicsCommandList* list, const Frame& f) const;
  // The number the next frame given to it gets.
  [[nodiscard]] u64 next_frame() const noexcept;

  // The version the runtime runs for it, as it names it.
  std::string provider;
  // The card memory it took, in bytes (0: not said).
  u64 memory = 0;

 private:
  struct Handle;
  std::shared_ptr<Handle> handle_;
};

namespace detail {

// The descriptions, as fsrfg.rs declares them (x64 layouts asserted).
// ffxCreateContextDescFrameGeneration.
struct CreateDesc {
  ffx::Header header;
  u32 flags = 0;
  std::array<u32, 2> display{};
  std::array<u32, 2> max_render{};
  u32 format = 0;
};
// ffxCreateContextDescFrameGenerationVersion.
struct CreateVersion {
  ffx::Header header;
  u32 version = 0;
};
// ffxConfigureDescFrameGeneration.
struct Configure {
  ffx::Header header;
  void* swap_chain = nullptr;
  const void* present_callback = nullptr;
  void* present_callback_context = nullptr;
  const void* generation_callback = nullptr;
  void* generation_callback_context = nullptr;
  bool enabled = false;
  bool allow_async = false;
  ffx::Resource hudless;
  u32 flags = 0;
  bool only_generated = false;
  std::array<i32, 4> rect{};
  u64 frame = 0;
};
// ffxDispatchDescFrameGenerationPrepareV2.
struct Prepare {
  ffx::Header header;
  u64 frame = 0;
  u32 flags = 0;
  void* list = nullptr;
  std::array<u32, 2> render{};
  std::array<f32, 2> jitter{};
  std::array<f32, 2> vectors_scale{};
  f32 frame_ms = 0.0f;
  bool reset = false;
  f32 near_plane = 0.0f;
  f32 far_plane = 0.0f;
  f32 fov = 0.0f;
  f32 meters = 0.0f;
  ffx::Resource depth;
  ffx::Resource vectors;
  std::array<f32, 3> position{};
  std::array<f32, 3> up{};
  std::array<f32, 3> right{};
  std::array<f32, 3> forward{};
};
// ffxDispatchDescFrameGeneration.
struct Generate {
  ffx::Header header;
  void* list = nullptr;
  ffx::Resource picture;
  std::array<ffx::Resource, 4> outputs{};
  u32 count = 0;
  bool reset = false;
  u32 transfer = 0;
  std::array<f32, 2> luminance{};
  std::array<i32, 4> rect{};
  u64 frame = 0;
};
// FfxApiEffectMemoryUsage and ffxQueryDescFrameGenerationGetGPUMemoryUsage.
struct MemoryUsage {
  u64 total = 0;
  u64 aliasable = 0;
};
struct MemoryQuery {
  ffx::Header header;
  MemoryUsage* usage = nullptr;
};
static_assert(sizeof(CreateDesc) == 40 && sizeof(CreateVersion) == 24 && sizeof(Configure) == 144 &&
              sizeof(Prepare) == 232 && sizeof(Generate) == 312 && sizeof(MemoryQuery) == 24);

}  // namespace detail

}  // namespace larp::gpu::fsrfg
