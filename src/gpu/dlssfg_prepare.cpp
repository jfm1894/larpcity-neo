// dlssfg.rs (larp-gpu 06c7b857), part 3a: prepare, each generator asked whether it is there. See dlssfg.h.
#include <algorithm>
#include <format>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/dlss.h"
#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/dlssfg.h"

namespace larp::gpu::dlssfg {

namespace {

constexpr std::string_view kModule = "larp_gpu::dlssfg";

const DlssfgCalls& calls() { return dlssfg_calls(); }

void say(int level, const std::string& text) {
  if (calls().log) {
    calls().log(level, text);
    return;
  }
  const Level l = level >= 3 ? Level::Error : level == 2 ? Level::Warn : level == 1 ? Level::Info : Level::Debug;
  log_text(l, kModule, text);
}

bool model_folder_named() { return calls().model_folder_named ? calls().model_folder_named() : false; }

std::expected<std::string, std::string> ffx_prepare(ffx::Library library) {
  if (calls().ffx_prepare) return calls().ffx_prepare(library);
  return std::unexpected(std::string("not loaded"));
}

// Rust's `{:?}` of an Option of an integer.
template <class T>
std::string debug_option(const std::optional<T>& v) {
  return v ? std::format("Some({})", *v) : std::string("None");
}

// The most frames NGX's feature generates to one of the title's, or why it is not there.
std::expected<u32, std::string> available_dlss() {
  const dlss::Ngx* ngx = calls().ngx ? calls().ngx() : nullptr;
  if (ngx == nullptr) return std::unexpected(std::string("NGX is not ready (DLSS's line says why)"));
  if (camera_source() == nullptr) return std::unexpected(std::string(kNoCameraHook));
  const std::unique_lock<std::mutex> held = dlss::lock();
  dlss::Params* caps = nullptr;
  const u32 result = ngx->capability(&caps);
  if (!dlss::succeeded(result) || caps == nullptr) {
    return std::unexpected(std::format("NGX gave no capability parameters ({})", dlss::result_text(result)));
  }
  const dlss::Map map{caps, ngx->layout};
  const std::optional<i32> available = map.get_i32("FrameGeneration.Available");
  const std::optional<i32> old_driver = map.get_i32("FrameGeneration.NeedsUpdatedDriver");
  const std::optional<i32> init_result = map.get_i32("FrameGeneration.FeatureInitResult");
  const std::optional<u32> driver_major = map.get_u32("FrameGeneration.MinDriverVersionMajor");
  const std::optional<u32> driver_minor = map.get_u32("FrameGeneration.MinDriverVersionMinor");
  const std::optional<u32> most = map.get_u32("DLSSG.MultiFrameCountMax");
  (void)ngx->destroy(caps);
  if (old_driver && *old_driver != 0) {
    return std::unexpected(std::format("frame generation needs a newer driver (at least {}.{})",
                                       debug_option(driver_major), debug_option(driver_minor)));
  }
  if (available != std::optional<i32>(1)) {
    const std::string init_text = dlss::init_result_text(init_result);
    const bool named = model_folder_named();
    return std::unexpected(std::format(
        "frame generation is not available (FrameGeneration.Available {}, FeatureInitResult {}; the model "
        "nvngx_dlssg.dll is looked for in {})",
        debug_option(available), init_text, models_place(named)));
  }
  const bool named = model_folder_named();
  if (const std::optional<std::string> note = count_note(most, named, [] { return dlssg_version(); })) say(1, *note);
  if (calls().unlock_loaded_providers) calls().unlock_loaded_providers();
  return std::clamp(most.value_or(1), 1u, kMostGenerated);
}

// The layer's own generator needs only the frame's inputs, which come with the title's upscaler dispatch.
std::expected<u32, std::string> available_mvfg() {
  if (camera_source() == nullptr) return std::unexpected(std::string(kNoCameraHook));
  return kMvfgMost;
}

// The most frames FSR generates to one of the title's, or why it is not there: AMD's runtime, and a version of its
// frame generation for the card.
std::expected<u32, std::string> available_fsr() {
  const ffx::Library amd = ffx::Library::Amd;
  const std::expected<std::string, std::string> loaded = ffx_prepare(amd);
  if (!loaded) return std::unexpected(std::format("AMD's FidelityFX runtime is not there: {}", loaded.error()));
  if (camera_source() == nullptr) return std::unexpected(std::string(kNoCameraHook));
  std::vector<std::pair<u64, std::string>> listed;
  if (calls().ffx_versions) listed = calls().ffx_versions(amd, ffx::kCreateFramegeneration);
  std::vector<std::string> versions;
  versions.reserve(listed.size());
  for (std::pair<u64, std::string>& v : listed) versions.push_back(std::move(v.second));
  if (versions.empty()) {
    return std::unexpected(std::string("AMD's FidelityFX runtime offers no frame generation on this card"));
  }
  (void)detail::state().fsr_versions.set(std::move(versions));
  return kFsrMost;
}

// The most frames DittoSR generates to one of the title's, or why it is not there: its runtime. It lists no frame
// generation versions; whether it makes a context (its ini's `frame_gen=1`) is found when one is made.
std::expected<u32, std::string> available_ditto() {
  const std::expected<std::string, std::string> loaded = ffx_prepare(ffx::Library::Ditto);
  if (!loaded) return std::unexpected(std::format("DittoSR is not there: {}", loaded.error()));
  if (camera_source() == nullptr) return std::unexpected(std::string(kNoCameraHook));
  return kFsrMost;
}

std::string joined(const std::vector<std::string>& v) {
  std::string s;
  for (usize i = 0; i < v.size(); ++i) {
    if (i > 0) s += ", ";
    s += v[i];
  }
  return s;
}

}  // namespace

std::vector<std::string> prepare() {
  detail::State& s = detail::state();
  std::vector<std::string> lines;
  for (const Generator generator : kAllGenerators) {
    (void)s.offered[index(generator)].get_or_init([generator]() -> std::expected<u32, std::string> {
      switch (generator) {
        case Generator::Dlss: return available_dlss();
        case Generator::Fsr: return available_fsr();
        case Generator::Mvfg: return available_mvfg();
        case Generator::Ditto: return available_ditto();
      }
      return available_dlss();
    });
    const std::expected<u32, std::string> found = offered_by(generator);
    const std::string_view generator_name = name(generator);
    if (found) {
      const u32 most = *found;
      std::string versions;
      if (generator == Generator::Fsr) {
        const std::vector<std::string>* v = s.fsr_versions.get();
        versions = std::format("; versions {}", v != nullptr ? joined(*v) : std::string());
      }
      lines.push_back(std::format(
          "frame generation by {} available: at most {} generated to each frame of the title ({}x){}", generator_name,
          most, most + 1, versions));
    } else {
      lines.push_back(std::format("frame generation by {} not there: {}", generator_name, found.error()));
    }
  }
  const auto [generator, start] = wanted();
  const u32 asked_for = asked();
  const std::string_view generator_name = name(generator);
  std::string at_start;
  if (start == 0) {
    at_start = "off at the start";
  } else if (start < asked_for) {
    at_start = std::format("by {} at the start, {} generated to each frame ({}x; asked {}x)", generator_name, start,
                           start + 1, asked_for + 1);
  } else {
    at_start = std::format("by {} at the start, {} generated to each frame ({}x)", generator_name, start, start + 1);
  }
  lines.push_back(
      std::format("frame generation {}; changed in the layer's menu, made at the first present it is on for", at_start));
  return lines;
}

}  // namespace larp::gpu::dlssfg
