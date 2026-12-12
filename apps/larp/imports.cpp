#include "imports.h"

#include "menu_host.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <utility>

#include "larp/core/log.h"
#include "larp/hle/modules/apu.h"
#include "larp/hle/modules/xmem.h"
#include "larp/hle/settings.h"

#if defined(_WIN32)
#include <windows.h>
#endif

#if defined(LARP_GPU_LAYER)
#include "larp/ffi/gpu_rust.h"
#if defined(LARP_FLAVOR_AMD)
#include "larp/ffi/gpu_rust_amd.h"
#endif
#include "larp/ffi/gpu_rust_runtime.h"
#include "layer_cpp.h"
#endif
#if defined(LARP_GPU_LAYER) && !defined(LARP_RUST_GPU)
#include "native_runtime.h"
#endif

namespace larp::app::imports {

namespace {

// A line on stdout, written at once (as run.cpp's).
template <class... A>
void say(std::format_string<A...> fmt, A&&... a) {
  const std::string line = std::format(fmt, std::forward<A>(a)...);
  std::fwrite(line.data(), 1, line.size(), stdout);
  std::fputc('\n', stdout);
  std::fflush(stdout);
}

#if defined(LARP_GPU_LAYER)

// larp.exe's folder (run.rs's `current_exe().parent()`); empty if unknown.
std::filesystem::path exe_folder() {
#if defined(_WIN32)
  std::wstring exe(32768, L'\0');
  const DWORD n = GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size()));
  if (n == 0 || n >= exe.size()) return {};
  exe.resize(n);
  return std::filesystem::path(exe).parent_path();
#else
  return {};
#endif
}

// What to say where neither the `fsr` nor the `dlss` folder is in `exe_dir`
// (run.rs's `runtimes_hint`, #4191): then there is no upscaler or frame
// generation of the layer's. Neo has no UPDATE package (pack.py: FULL only),
// so its words are not upstream's: a folder missing is a zip half extracted.
const char* runtimes_hint(const std::filesystem::path& exe_dir) {
  if (exe_dir.empty()) return nullptr;
  std::error_code ec;
  if (std::filesystem::is_directory(exe_dir / "fsr", ec) || std::filesystem::is_directory(exe_dir / "dlss", ec)) {
    return nullptr;
  }
  return "neither an fsr nor a dlss folder is beside larp.exe: the Neo zip carries both in its bin folder; extract the "
         "whole zip again";
}

std::string why(const Error& e) {
  if (e.hr != 0) return std::format("{} ({:#x})", errc_text(e.code), static_cast<u32>(e.hr));
  return std::string(errc_text(e.code));
}

// A text the layer gives into the caller's buffer (gpu_rust.h's convention).
template <class F>
std::string text_from(F&& give) {
  std::string text(512, '\0');
  const usize len = give(reinterpret_cast<uint8_t*>(text.data()), text.size());
  if (len > text.size()) {
    text.resize(len);
    (void)give(reinterpret_cast<uint8_t*>(text.data()), text.size());
  }
  text.resize(len);
  return text;
}

#if defined(LARP_RUST_GPU)
void* opus_create(u32 channels) { return larp_rs_opus_new(channels); }
i32 opus_decode(void* decoder, const u8* packet, usize len, f32* pcm, usize max_frames) {
  return larp_rs_opus_decode(decoder, packet, len, pcm, max_frames);
}
void opus_destroy(void* decoder) { larp_rs_opus_free(decoder); }
bool opus_reset(void* decoder) { return larp_rs_opus_reset(decoder); }
void* heap_alloc(size_t size, size_t align) { return larp_rs_alloc(size, align); }
void heap_free(void* block, size_t size, size_t align) { larp_rs_free(block, size, align); }
u8 heap_kind() { return larp_rs_heap(); }
#else
// The C++-only build (no Rust library): libopus and mimalloc (native_runtime.h).
void* opus_create(u32 channels) { return native::opus_new(channels); }
i32 opus_decode(void* decoder, const u8* packet, usize len, f32* pcm, usize max_frames) {
  return native::opus_decode(decoder, packet, len, pcm, max_frames);
}
void opus_destroy(void* decoder) { native::opus_free(decoder); }
bool opus_reset(void* decoder) { return native::opus_reset(decoder); }
void* heap_alloc(size_t size, size_t align) { return native::alloc(size, align); }
void heap_free(void* block, size_t size, size_t align) { native::free(block, size, align); }
u8 heap_kind() { return native::heap(); }
#endif

constexpr std::string_view kBvhDll = "xboxbvhbuilder";
constexpr std::string_view kFfxDll = "amd_fidelityfx_loader_xbox";

void dlss_not_used(std::string_view reason) {
  say("dlss           not used: {}", reason);
  LARP_RS(dlss_not_used)(reinterpret_cast<const uint8_t*>(reason.data()), reason.size());
}

// dlss::DLSS, FSR, DITTO, and which `larp_rs_upscaler_prepare` readies each.
struct Upscaler {
  u32 id;
  u32 prepare;
  std::string_view name;
};
constexpr Upscaler kUpscalers[] = {{1, 0, "DLSS"}, {2, 1, "FSR"}, {3, 3, "DittoSR"}};

#endif  // LARP_RUST_GPU

}  // namespace

void install_runtime() {
  // The settings menu over the game: its panel, status lines and the first-person view.
  install_menu_host();
#if defined(LARP_GPU_LAYER)
  // XMemAllocDefault's blocks from the bridge's allocator, as the release's (std::alloc::alloc: mimalloc
  // unless LARP_SYSTEM_HEAP=1 or a build without it). LARP_XMEM_SYSTEM_HEAP=1 keeps the C runtime's heap
  // for these blocks alone. Before the title runs, so every block of a run comes from one heap.
  {
    const char* const asked = std::getenv("LARP_XMEM_SYSTEM_HEAP");
    const bool system_heap =
        hle::xmem::system_heap_asked(asked != nullptr ? std::optional<std::string_view>(asked) : std::nullopt);
    if (!system_heap) hle::xmem::set_default_heap(hle::xmem::DefaultHeap{&heap_alloc, &heap_free});
    log_text(Level::Info, "larp::run",
             std::format("XMemAllocDefault: blocks from {} (the bridge's allocator is {}; LARP_XMEM_SYSTEM_HEAP, "
                         "LARP_SYSTEM_HEAP)",
                         system_heap ? "the C runtime's heap" : "the bridge's allocator",
                         heap_kind() == 1 ? "mimalloc" : "the process heap"));
  }
  hle::apu::set_decoder(hle::apu::Decoder{
      .create = &opus_create,
      .destroy = &opus_destroy,
      .reset = &opus_reset,
      .decode = &opus_decode,
  });
  hle::settings::set_layer(hle::settings::Layer{
      .reflex_set = &LARP_RS(reflex_set),
#if defined(LARP_FLAVOR_AMD)
      .antilag_set = &larp_rs_antilag_set,
#endif
#if defined(LARP_RUST_GPU) && defined(LARP_CPP_GPU)
      // The Rust layer's clock only (patches/rust/upstream/0137): the C++ one has no such call yet.
      .frame_setting_rate =
          [](u32 rate) {
            if (!layer::cpp()) larp_rs_frame_setting_rate(rate);
          },
#elif defined(LARP_RUST_GPU)
      .frame_setting_rate = &larp_rs_frame_setting_rate,
#endif
      .dlssfg_ask = &LARP_RS(dlssfg_ask),
      .dlss_ask_upscaler = &LARP_RS(dlss_ask_upscaler),
      .dlss_ask_scale = &LARP_RS(dlss_ask_scale),
      .sharpen_ask = &LARP_RS(sharpen_ask),
      .dlssfg_ask_generator = &LARP_RS(dlssfg_ask_generator),
      .cardmem_ask_texture_drop = &LARP_RS(cardmem_ask_texture_drop),
#if defined(LARP_RUST_SRC_RELEASE)
      // Only the released layer has the part: without it the slot stays empty, and the settings say that
      // `exposure` has no effect.
      .exposure_ask = &LARP_RS(exposure_ask),
#endif
  });
#endif
}

std::optional<std::string> bvh_builder([[maybe_unused]] const loader::LoadedImage& image,
                                       [[maybe_unused]] std::string_view blake3_hex,
                                       [[maybe_unused]] BvhMemory bvh_memory) {
#if defined(LARP_GPU_LAYER)
  constexpr std::string_view kPrebuild = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@";
  // bvh::prebuild, build, rehydrate, copy.
  uintptr_t f[4] = {};
  LARP_RS(bvh_functions)(f);
  const std::array<std::pair<std::string_view, uptr>, 4> imports = {{
      {kPrebuild, f[0]},
      {"?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", f[1]},
      {"?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", f[2]},
      {"?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@", f[3]},
  }};
  // All four first: one missing, or bound to nothing (the prebuild's is
  // called without host ray tracing), leaves every slot as it was.
  for (const auto& import : imports) {
    const auto bound = image.bound_import(kBvhDll, import.first);
    if (!bound || bound->second == 0) {
      log_text(Level::Warn, "larp::run",
               std::format("hook: none for the ray-tracing structure builder: no bound import {}", import.first));
      return std::nullopt;
    }
  }
  if (bvh_memory == nullptr || !bvh_memory(blake3_hex, image.base())) {
    LARP_LOG(Warn, "larp::run",
             "hook: none for the ray-tracing structure builder: its structure memory's functions are not detoured");
    return std::nullopt;
  }
  uptr console_prebuild = 0;
  for (const auto& [symbol, entry] : imports) {
    const Result<std::optional<uptr>> original = image.hook_import(kBvhDll, symbol, entry);
    if (!original) return std::format("hooking the import {}: {}", symbol, why(original.error()));
    if (symbol == kPrebuild) console_prebuild = original->value_or(0);
    log_text(Level::Debug, "larp::run", std::format("hook: {} (host ray tracing)", symbol));
  }
  LARP_RS(bvh_now_hooked)(console_prebuild);
#else
  LARP_LOG(Warn, "larp::run",
           "hook: none for the ray-tracing structure builder: this build's GPU layer has no ray tracing (LARP_RUST_GPU)");
#endif
  return std::nullopt;
}

std::optional<std::string> dlss([[maybe_unused]] std::string_view blake3_hex,
                                [[maybe_unused]] const loader::LoadedImage& image,
                                [[maybe_unused]] UpscalerMode upscaler_mode,
                                [[maybe_unused]] CameraSource camera_source,
                                [[maybe_unused]] UpscalerMode pick_only) {
#if defined(LARP_GPU_LAYER)
  const game::hooks::Hooks* const build = game::hooks::hooks(blake3_hex);
  const bool has_mode = build != nullptr && build->upscaler_mode.has_value();
  // With no PC upscaler the pick alone is detoured.
  const auto fall_back = [&] {
    if (has_mode && pick_only != nullptr) (void)pick_only(image.base(), *build->upscaler_mode);
  };
  if (!LARP_RS(dlss_wanted)()) {
    fall_back();
    return std::nullopt;
  }
  const auto not_used = [&](std::string_view reason) {
    imports::dlss_not_used(reason);
    fall_back();
  };
  if (!has_mode) {
    imports::dlss_not_used("no hooks for this build (the upscaler's pick)");
    return std::nullopt;
  }
  // dlss::create_context, destroy_context, query, dispatch.
  uintptr_t f[4] = {};
  LARP_RS(dlss_ffx_functions)(f);
  const std::array<std::pair<std::string_view, uptr>, 4> imports = {{
      {"ffxCreateContext", f[0]},
      {"ffxDestroyContext", f[1]},
      {"ffxDispatch", f[3]},
      {"ffxQuery", f[2]},
  }};
  for (const auto& import : imports) {
    if (!image.bound_import(kFfxDll, import.first)) {
      not_used(std::format("no import {}", import.first));
      return std::nullopt;
    }
  }
  // Not in the Rust, whose detour is always there to try: without the
  // pick's detour the FidelityFX path is never taken, so nothing is readied.
  if (upscaler_mode == nullptr) {
    not_used("the upscaler pick's detour is not in this build");
    return std::nullopt;
  }
  // Each upscaler readied by itself: one missing leaves the others.
  bool ready = false;
  for (const auto& [upscaler, which, name] : kUpscalers) {
    bool ok = false;
    const std::string line =
        text_from([&](uint8_t* buf, usize cap) { return LARP_RS(upscaler_prepare)(which, &ok, buf, cap); });
    if (ok) {
      say("dlss           {}: {}", name, line);
      ready = true;
    } else {
      say("dlss           {} not there: {}", name, line);
      LARP_RS(dlss_missing)(upscaler, reinterpret_cast<const uint8_t*>(line.data()), line.size());
    }
  }
  if (!ready) {
    not_used("neither DLSS, FSR nor DittoSR is there");
    // #4191: frame generation goes by the layer's upscaler, and the menu
    // still takes it; said here, with which folders are missing.
    say("dlss           no frame generation in this run either: it goes by the layer's upscaler");
    if (const char* hint = runtimes_hint(exe_folder())) say("dlss           {}", hint);
    return std::nullopt;
  }
  // The imports first: only the FidelityFX path calls them, and it is not
  // taken until the pick is detoured. The console's FidelityFX code is never
  // called.
  for (const auto& [symbol, entry] : imports) {
    const Result<std::optional<uptr>> original = image.hook_import(kFfxDll, symbol, entry);
    if (!original) return std::format("hooking the import {}: {}", symbol, why(original.error()));
    log_text(Level::Debug, "larp::run", std::format("hook: {} (LARP_UPSCALER)", symbol));
  }
  if (upscaler_mode(image.base(), *build->upscaler_mode)) {
    // Frame generation goes by the upscaler dispatch's inputs.
    if (camera_source != nullptr) (void)camera_source(blake3_hex, image.base());
    // Each generator's answer: NGX's where DLSS's prepare made it ready,
    // AMD's where its runtime loads.
    const std::string lines = text_from([](uint8_t* buf, usize cap) { return LARP_RS(dlssfg_prepare)(buf, cap); });
    for (usize at = 0; at <= lines.size();) {
      const usize end = std::min(lines.find('\n', at), lines.size());
      if (end > at) say("dlss           {}", std::string_view(lines).substr(at, end - at));
      at = end + 1;
    }
  }
#endif
  return std::nullopt;
}

}  // namespace larp::app::imports
