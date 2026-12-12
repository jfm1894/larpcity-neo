// fsr.rs (rel-src 06c7b857): AMD FSR in place of the title's FidelityFX upscaler, the second answer of `dlss`, whose
// four entry points pass a context made for FSR here. The title's descriptions are FidelityFX's public API, the same
// structures AMD's PC runtime takes (`ffx`), so FSR is the title's own calls passed on with what names the console
// replaced by the host's: the backend description, the command list and the resources. DittoSR is the same path on
// its own runtime (ffx::Library::Ditto): a context remembers the runtime that made it.
//
// Each resource is stated as the title states it where that holds the read or unordered access the runtime needs;
// one stated without is moved for the dispatch and back by a transition of the title's kind.
//
// Every outside call (the runtime's loader, the host list, the barriers, dlss's host copies, sharpen's strength,
// dlssfg) is an `FsrCalls` entry. The runtime's own entry points are its ffx::Api, as the loader gives them.
#pragma once

#include <cstddef>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/ffx.h"
#include "larp/gpu/object.h"

struct ID3D12Resource;

namespace larp::gpu::list {
struct HostList;
struct RecordState;
}  // namespace larp::gpu::list

namespace larp::gpu::fsr {

// The runtime's message callback (`ffxApiMessage`).
using Message = void(__cdecl*)(u32 kind, const char16_t* text);

// `ffxCreateContextDescUpscale`.
struct CreateUpscale {
  ffx::Header header;
  u32 flags = 0;
  u32 max_render[2] = {};
  u32 max_upscale[2] = {};
  Message message = nullptr;
};
// `ffxCreateContextDescUpscaleVersion`: the version of the headers the descriptions' layout is from.
struct UpscaleVersion {
  ffx::Header header;
  u32 version = 0;
};
// `ffxDispatchDescUpscale` (its booleans as bytes, as the title writes them).
struct DispatchUpscale {
  ffx::Header header;
  void* command_list = nullptr;
  // Colour, depth, motion vectors, exposure, reactive, transparency and composition, output.
  ffx::Resource resources[7];
  f32 jitter[2] = {};
  f32 vectors_scale[2] = {};
  u32 render[2] = {};
  u32 upscale[2] = {};
  u8 sharpen = 0;
  f32 sharpness = 0;
  f32 frame_ms = 0;
  f32 pre_exposure = 0;
  u8 reset = 0;
  f32 planes[2] = {};
  f32 fov = 0;
  f32 meters = 0;
  u32 flags = 0;
};
static_assert(sizeof(CreateUpscale) == 0x30 && sizeof(UpscaleVersion) == 0x18);
static_assert(offsetof(DispatchUpscale, jitter) == 0x168 && offsetof(DispatchUpscale, sharpness) == 0x18C);
static_assert(offsetof(DispatchUpscale, reset) == 0x198 && sizeof(DispatchUpscale) == 0x1B0);

// `FFX_UPSCALE_ENABLE_*` create flags the frame generation is told.
inline constexpr u32 kDisplayResolutionMv = 1u << 1;
inline constexpr u32 kMvJittered = 1u << 2;
inline constexpr u32 kDepthInverted = 1u << 3;
// FSR's optional automatic exposure adjustment.
inline constexpr u32 kAutoExposure = 1u << 5;

// dlssfg::Dispatched: the frame's depth, motion vectors and camera, for the frame generated at its present.
struct Dispatched {
  object::This depth = nullptr;
  object::This vectors = nullptr;
  u32 render[2] = {};
  u32 upscale[2] = {};
  f32 vectors_scale[2] = {};
  // As passed to the upscaler, in render pixels.
  f32 jitter[2] = {};
  bool reset = false;
  // The two plane distances of the description and its vertical field of view, radians.
  f32 planes[2] = {};
  f32 fov = 0;
  bool depth_inverted = false;
  bool vectors_jittered = false;
  bool vectors_at_output = false;
};

using StateBody = std::function<void(const list::HostList* list, list::RecordState* state)>;

struct FsrCalls {
  // std::env::var(name) (nullopt: unset). Unset: getenv.
  std::optional<std::string> (*env)(const char* name) = nullptr;
  // ffx::prepare, ffx::versions, ffx::api, ffx::backend, ffx::provider, ffx::resource. Unset: ffx's own.
  std::expected<std::string, std::string> (*prepare)(ffx::Library library) = nullptr;
  std::vector<std::pair<u64, std::string>> (*versions)(ffx::Library library, u64 create_desc_type) = nullptr;
  const ffx::Api* (*api)(ffx::Library library) = nullptr;
  std::optional<ffx::BackendDx12> (*backend)() = nullptr;
  std::optional<std::string> (*provider)(ffx::Library library, ffx::Context* context) = nullptr;
  ffx::Resource (*resource)(ID3D12Resource* texture, u32 state) = nullptr;
  // host::host()'s log_video_memory(when), if there is a host. Unset: nothing.
  void (*log_video_memory)(const char* when) = nullptr;
  // list::with_state(title_list, body): body run with the host list and draw state, if the title's list has a host
  // list. Unset: not run.
  void (*with_state)(object::This title_list, const StateBody& body) = nullptr;
  // cardzones::own(list, name). Unset: nothing.
  void (*cardzones_own)(const list::HostList* list, const char* name) = nullptr;
  // resource::host_side(resource).is_some(). Unset: false.
  bool (*host_side)(object::This resource) = nullptr;
  // barriers::title_transition(list, resource, subresource, before, after). Unset: nothing.
  void (*title_transition)(const list::HostList* list, usize resource, u32 subresource, u32 before, u32 after) = nullptr;
  // dlss::input_resource / dlss::output_resource (null: none). Unset: none.
  ID3D12Resource* (*input_resource)(const list::HostList* list, object::This resource) = nullptr;
  ID3D12Resource* (*output_resource)(const list::HostList* list, object::This resource) = nullptr;
  // The host list's command list (list.list.as_raw()). Unset: null.
  void* (*command_list)(const list::HostList* list) = nullptr;
  // sharpen::strength(). Unset: 0.
  f32 (*sharpen_strength)() = nullptr;
  // state.after_foreign(list). Unset: nothing.
  void (*after_foreign)(list::RecordState* state, const list::HostList* list) = nullptr;
  // list.hold(thing): kept until the list has run. Unset: let go at once.
  void (*hold)(const list::HostList* list, std::shared_ptr<void> thing) = nullptr;
  // dlssfg::dispatched(list, title_list, dispatched). Unset: nothing.
  void (*dlssfg_dispatched)(const list::HostList* list, object::This title_list, const Dispatched& dispatched) = nullptr;
  // The module's lines: level 0 debug, 1 info, 2 warn, 3 error. Unset: core log.
  void (*log)(int level, const std::string& text) = nullptr;
};
[[nodiscard]] const FsrCalls& fsr_calls() noexcept;
void set_fsr_calls(const FsrCalls& calls) noexcept;

// LARP_FSR_AUTO_EXPOSURE turns FSR's automatic exposure off: only 0/off/false/no (trimmed, any case).
[[nodiscard]] bool parse_without_auto_exposure(std::optional<std::string_view> value) noexcept;
// LARP_FSR_PRE_EXPOSURE: a positive finite f32 (trimmed), else none.
[[nodiscard]] std::optional<f32> parse_pre_exposure(std::optional<std::string_view> value) noexcept;

// Makes a runtime ready (ffx::prepare) and checks that it offers an upscaler on the host device, once per runtime.
// The line to print, or why it is not used.
[[nodiscard]] std::expected<std::string, std::string> prepare(ffx::Library library);
// The runtime can answer: prepare found it and an upscaler.
[[nodiscard]] bool ready(ffx::Library library);
// The version that answers: the one the last context made runs, else the newest the runtime offers.
[[nodiscard]] std::optional<std::string> version(ffx::Library library);

// The runtime's context, destroyed when its last share goes (the title's context's, and each host list's that
// recorded a dispatch of it).
struct Runtime;
// The FSR side of a context the title made: the runtime's, if it made one.
struct Context {
  std::shared_ptr<Runtime> runtime;
};

// The title's `ffxCreateContextDescUpscale` (at `desc`) made on the PC runtime: the context and the runtime's result;
// a refused context has no runtime, and its dispatches record nothing.
[[nodiscard]] std::pair<Context, u32> create(ffx::Library library, const u8* desc);
// `ffxQuery` on an FSR context: the jitter phase count, jitter offset and memory queries passed to the runtime.
// nullopt: not passed (no runtime context, or another query), for dlss::query to answer.
[[nodiscard]] std::optional<u32> query(const Context& ctx, u8* desc);
// What the card's time in a dispatch of `library`'s upscaler goes under (cardzones).
[[nodiscard]] const char* card_name(ffx::Library library) noexcept;
// `ffxDispatch` on an FSR context, recorded by the runtime into the title's host list where the dispatch stands.
[[nodiscard]] u32 dispatch(const Context& ctx, u32 ctx_flags, const u8* desc, object::This title_list);

namespace detail {
// Rust's Display of an f32 (finite): the shortest digits that read back, never an exponent (fsr.cpp's).
[[nodiscard]] std::string f32_text(f32 v);
// FfxApiResourceState bits as the legacy D3D12 states the runtime's barriers give them.
[[nodiscard]] u32 legacy_state(u32 state) noexcept;
// The version description in the chain of the title's creation, if it has one.
[[nodiscard]] std::optional<u32> title_version(const u8* desc) noexcept;
// The message callback given to the runtime (the first 50 messages are said).
void __cdecl message(u32 kind, const char16_t* text);
// Since the start: contexts made, destroyed, refused; dispatches recorded, failed, with nothing recorded.
struct Counts {
  u64 created, destroyed, refused, evaluated, failed, skipped;
};
[[nodiscard]] Counts counts() noexcept;
// The variables read, the runtimes prepared and running back to the start's (tests and the refdiff).
void reset_for_tests();
}  // namespace detail

}  // namespace larp::gpu::fsr
