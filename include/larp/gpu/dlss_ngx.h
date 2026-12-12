// dlss.rs (rel-src 06c7b857), part 2: NGX and the title's FidelityFX contexts answered by DLSS or FSR.
//
// NGX is called by function pointer from the driver's core library (`_nvngx.dll`), not linked: nothing of NVIDIA's is
// part of this program. Its parameter maps are a C++ interface called through its table of virtual functions, whose
// layout is found at start (Layout, probe). prepare() makes NGX ready; create_context/destroy_context/query/dispatch
// stand in the title's four FidelityFX imports: a context is made for DLSS or for FSR (fsr.h) as the upscaler taken
// when the title makes it. On a DLSS context the jitter queries are answered as FSR answers them and a dispatch is a
// DLSS evaluation recorded into the title's host list where the dispatch stands; on an FSR context both are the
// runtime's (fsr::query, fsr::dispatch).
//
// Every outside call (the core's loading, the host, the host list and its draw state, resources, cardzones, sharpen,
// dlssfg, fsr) is an `NgxCalls` entry; install() (dlss_install.cpp) sets the real ones and FsrCalls' host entries.
#pragma once

#include <array>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

#include "larp/core/base.h"
#include "larp/gpu/fsr.h"
#include "larp/gpu/object.h"

struct ID3D12Resource;

namespace larp::gpu::dlss {

// `NVSDK_NGX_Parameter`: a C++ object, its virtual function table first.
struct Params {
  const usize* vtable;
};
using GetParams = u32 (*)(Params** out);
using DestroyParams = u32 (*)(Params* params);
using CreateFeature = u32 (*)(void* list, i32 feature, Params* params, void** handle);
using EvaluateFeature = u32 (*)(void* list, const void* handle, const Params* params, const void* progress);
using ReleaseFeature = u32 (*)(void* handle);
using LogCallback = void (*)(const char* message, u32 level, i32 feature);

// `NVSDK_NGX_FeatureCommonInfo`.
struct CommonInfo {
  const char16_t* const* paths = nullptr;
  u32 path_count = 0;
  void* internal = nullptr;
  LogCallback log = nullptr;
  u32 log_level = 0;
  bool other_sinks_off = false;
};
using InitProjectId = u32 (*)(const char* project, i32 engine, const char* engine_version, const char16_t* data_path,
                              void* device, u32 version, const CommonInfo* info);

// Where each Set and Get overload of `NVSDK_NGX_Parameter` is in its table (MSVC places the overloads of one name in
// reverse order of declaration; which layout the core has is found at start).
struct Layout {
  usize set_u32, set_i32, set_f32, set_d3d12, set_pointer, get_u32, get_i32, get_f32;
  const char* name;
};
inline constexpr std::array<Layout, 2> kLayouts{{
    {4, 3, 6, 1, 0, 12, 11, 14, "overloads in reverse order"},
    {3, 4, 1, 6, 7, 11, 12, 9, "overloads in declared order"},
}};

// A parameter map of NGX's and the layout of its table.
struct Map {
  Params* params = nullptr;
  Layout layout{};
  void set_u32(const char* name, u32 value) const;
  void set_i32(const char* name, i32 value) const;
  void set_f32(const char* name, f32 value) const;
  void set_resource(const char* name, void* value) const;
  // A pointer the feature reads at its evaluation: it must stay valid until then.
  void set_pointer(const char* name, const void* value) const;
  // A Get overload into eight bytes (nullopt: the core refused).
  [[nodiscard]] std::optional<u64> get(usize index, const char* name) const;
  [[nodiscard]] std::optional<i32> get_i32(const char* name) const;
  [[nodiscard]] std::optional<u32> get_u32(const char* name) const;
};

// The core's functions and what init gave.
struct Ngx {
  GetParams capability = nullptr;
  GetParams allocate = nullptr;
  DestroyParams destroy = nullptr;
  CreateFeature create = nullptr;
  EvaluateFeature evaluate = nullptr;
  ReleaseFeature release = nullptr;
  Layout layout{};
  u32 preset = 0;
  bool negate_jitter = false;
};
// NGX, once prepare() made it ready (null: not ready).
[[nodiscard]] const Ngx* ngx() noexcept;
// NGX's calls are not thread-safe: every one goes under this.
[[nodiscard]] std::unique_lock<std::mutex> lock();

struct NgxCalls {
  // host::host()'s device (null: no host).
  void* (*host_device)() = nullptr;
  // A text value under HKEY_LOCAL_MACHINE (UTF-16 lossy). Unset: none.
  std::optional<std::string> (*registry_text)(const char* key, const char* value) = nullptr;
  // LoadLibraryW(path) (0: not loaded); GetProcAddress(module, name) (0: none). Unset: 0.
  usize (*load_library)(const std::string& path) = nullptr;
  usize (*get_proc)(usize module, const char* name) = nullptr;
  // The `dlss` folder beside larp.exe, if it is a folder. Unset: none.
  std::optional<std::string> (*beside_exe)() = nullptr;
  // std::env::temp_dir(), lossy. Unset: empty.
  std::string (*temp_dir)() = nullptr;
  // host::host()'s log_video_memory(when), if there is a host. Unset: nothing.
  void (*log_video_memory)(const char* when) = nullptr;
  // list::with_state(title_list, body). Unset: not run.
  void (*with_state)(object::This title_list, const fsr::StateBody& body) = nullptr;
  // resource::alias_of (null: none); texture::alias(list, resource, source). Unset: none, false.
  object::This (*alias_of)(object::This resource) = nullptr;
  bool (*texture_alias)(const list::HostList* list, object::This resource, object::This source) = nullptr;
  // list::uses(list, resource, state). Unset: nothing.
  void (*list_uses)(const list::HostList* list, object::This resource, u32 state) = nullptr;
  // resource::host_resource (null: none). Unset: none.
  ID3D12Resource* (*host_resource)(object::This resource) = nullptr;
  // cardzones::own(list, name). Unset: nothing.
  void (*cardzones_own)(const list::HostList* list, const char* name) = nullptr;
  // The host list's command list. Unset: null.
  void* (*command_list)(const list::HostList* list) = nullptr;
  // state.after_foreign(list). Unset: nothing.
  void (*after_foreign)(list::RecordState* state, const list::HostList* list) = nullptr;
  // list.hold(thing). Unset: let go at once.
  void (*hold)(const list::HostList* list, std::shared_ptr<void> thing) = nullptr;
  // sharpen::record(list, state, output, hdr). Unset: nothing.
  void (*sharpen_record)(const list::HostList* list, list::RecordState* state, ID3D12Resource* output, bool hdr) = nullptr;
  // dlssfg::dispatched(list, title_list, dispatched). Unset: nothing.
  void (*dlssfg_dispatched)(const list::HostList* list, object::This title_list, const fsr::Dispatched& d) = nullptr;
  // fsr::create, fsr::query, fsr::dispatch. Unset: fsr's own.
  std::pair<fsr::Context, u32> (*fsr_create)(ffx::Library library, const u8* desc) = nullptr;
  std::optional<u32> (*fsr_query)(const fsr::Context& ctx, u8* desc) = nullptr;
  u32 (*fsr_dispatch)(const fsr::Context& ctx, u32 ctx_flags, const u8* desc, object::This title_list) = nullptr;
};
[[nodiscard]] const NgxCalls& ngx_calls() noexcept;
void set_ngx_calls(const NgxCalls& calls) noexcept;

// The model folder (LARP_DLSS_PATH), or `dlss\` beside larp.exe if present.
[[nodiscard]] std::optional<std::string> model_folder();
// Which layout the core's parameter maps have (nullopt: neither reads back).
[[nodiscard]] std::optional<Layout> probe(GetParams allocate, DestroyParams destroy);
// Makes NGX ready on the host device: the line to print, or why DLSS is not used.
[[nodiscard]] std::expected<std::string, std::string> prepare();

// The title's FidelityFX imports (`ffxCreateContext`, `ffxDestroyContext`, `ffxQuery`, `ffxDispatch`).
u32 create_context(void** context, const u8* desc, const void* alloc);
u32 destroy_context(void** context, const void* alloc);
u32 query(void** context, u8* desc);
u32 dispatch(void** context, const u8* desc);

// A title resource's host copy made readable as a draw's shader view is; the output's in unordered access (null:
// none). For fsr's FsrCalls too.
ID3D12Resource* input_resource(const list::HostList* list, object::This resource);
ID3D12Resource* output_resource(const list::HostList* list, object::This resource);
// What the card's time in the feature's making and evaluation goes under (cardzones).
inline constexpr const char* kCardUpscaling = "layer: DLSS upscaling";

// The real NgxCalls, FsrCalls' host entries and DlssCalls' ngx/fsr/env entries (dlss_install.cpp).
void install();

namespace detail {
// NGX's own log lines (LARP_DLSS_LOG=1).
void ngx_log(const char* message, u32 level, i32 feature);
// Since the start: features made, released; evaluations, failures, resets, dispatches with nothing recorded, without
// an exposure texture; queries (phase count, jitter, memory, other).
struct Counts {
  u64 created, released, evaluated, failed, resets, skipped, no_exposure;
  std::array<u64, 4> queries;
};
[[nodiscard]] Counts counts() noexcept;
// NGX forgotten (tests and the refdiff; the core's functions are not called).
void forget_ngx_for_tests() noexcept;
}  // namespace detail

}  // namespace larp::gpu::dlss
