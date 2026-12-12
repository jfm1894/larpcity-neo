// sharpen.rs (rel-src 06c7b857), part 1: see gpu/sharpen.h.
#include "larp/gpu/sharpen.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <format>
#include <mutex>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/dlss.h"
#include "larp/gpu/fsr.h"

namespace larp::gpu::sharpen {

namespace {

constexpr std::string_view kModule = "larp_gpu::sharpen";

SharpenCalls g_calls;

// The strength asked for, 0 (off) to 1, as an f32's bits.
std::atomic<u32> g_asked{0};
// Why the pass was given up for the run (set once).
std::mutex g_given_lock;
std::optional<std::string> g_given_up;
// The frame of the last DLSS evaluation (record(); 0: none yet) and whether it was HDR.
std::atomic<u64> g_last_dlss{0};
std::atomic<bool> g_hdr{false};

void say(int level, const std::string& text) {
  if (g_calls.log) {
    g_calls.log(level, text);
    return;
  }
  const Level l = level >= 3 ? Level::Error : level == 2 ? Level::Warn : level == 1 ? Level::Info : Level::Debug;
  log_text(l, kModule, text);
}

std::string text(std::string_view key) { return g_calls.i18n_text ? g_calls.i18n_text(key) : std::string(key); }

std::string format(std::string_view key, std::vector<std::string> args) {
  return g_calls.i18n_format ? g_calls.i18n_format(key, args) : std::string(key);
}

u32 upscaler() { return g_calls.upscaler ? g_calls.upscaler() : dlss::upscaler(); }

// f32::clamp: NaN stays NaN.
f32 clamp01(f32 v) noexcept {
  if (v < 0.0f) return 0.0f;
  if (v > 1.0f) return 1.0f;
  return v;
}

}  // namespace

const SharpenCalls& sharpen_calls() noexcept { return g_calls; }
void set_sharpen_calls(const SharpenCalls& calls) noexcept { g_calls = calls; }

void ask(double strength) noexcept {
  f32 s = 0.0f;
  if (std::isfinite(strength)) {
    double c = strength;
    if (c < 0.0) c = 0.0;
    if (c > 1.0) c = 1.0;
    s = static_cast<f32>(c);
  }
  g_asked.store(std::bit_cast<u32>(s), std::memory_order_relaxed);
}

f32 strength() noexcept { return std::bit_cast<f32>(g_asked.load(std::memory_order_relaxed)); }

Config config(f32 sharpness, u32 width, u32 height, bool hdr) noexcept {
  const f32 slider = clamp01(sharpness) - 0.5f;
  // Different scales below and above the middle: 0 sharpens nothing, 1 not too much.
  const bool upper = slider >= 0.0f;
  const f32 max_scale = upper ? 1.25f : 1.75f;
  const f32 min_scale = upper ? 1.25f : 1.0f;
  const f32 limit_scale = upper ? 1.25f : 1.0f;
  const f32 detect_thres = hdr ? 32.0f / 1024.0f : 64.0f / 1024.0f;
  const f32 min_contrast = hdr ? 1.5f : 2.0f;
  const f32 max_contrast = hdr ? 5.0f : 10.0f;
  const f32 start_y = hdr ? 0.3f : 0.45f;
  const f32 end_y = hdr ? 0.5f : 0.9f;
  f32 strength_min = 0.0f;
  f32 strength_max = 0.0f;
  f32 limit_min = 0.0f;
  f32 limit_max = 0.0f;
  // f32::max: the other where one is NaN, as fmax.
  if (hdr) {
    strength_min = std::fmax(0.4f + slider * min_scale * 1.1f, 0.0f);
    strength_max = 2.2f + slider * max_scale * 1.8f;
    limit_min = std::fmax(0.10f + slider * limit_scale * 0.28f, 0.06f);
    limit_max = 0.6f + slider * limit_scale * 0.6f;
  } else {
    strength_min = std::fmax(0.4f + slider * min_scale * 1.2f, 0.0f);
    strength_max = 1.6f + slider * max_scale * 1.8f;
    limit_min = std::fmax(0.14f + slider * limit_scale * 0.32f, 0.1f);
    limit_max = 0.5f + slider * limit_scale * 0.6f;
  }
  const f32 norm_w = 1.0f / static_cast<f32>(width);
  const f32 norm_h = 1.0f / static_cast<f32>(height);
  Config c{};
  c.detect_ratio = 2.0f * 1127.0f / 1024.0f;
  c.detect_thres = detect_thres;
  c.min_contrast_ratio = min_contrast;
  c.ratio_norm = 1.0f / (max_contrast - min_contrast);
  c.contrast_boost = 1.0f;
  c.eps = 1.0f / 255.0f;
  c.sharp_start_y = start_y;
  c.sharp_scale_y = 1.0f / (end_y - start_y);
  c.sharp_strength_min = strength_min;
  c.sharp_strength_scale = strength_max - strength_min;
  c.sharp_limit_min = limit_min;
  c.sharp_limit_scale = limit_max - limit_min;
  c.scale[0] = 1.0f;
  c.scale[1] = 1.0f;
  c.dst_norm[0] = norm_w;
  c.dst_norm[1] = norm_h;
  c.src_norm[0] = norm_w;
  c.src_norm[1] = norm_h;
  c.input_viewport[0] = 0;
  c.input_viewport[1] = 0;
  c.input_viewport[2] = width;
  c.input_viewport[3] = height;
  c.output_viewport[0] = 0;
  c.output_viewport[1] = 0;
  c.output_viewport[2] = width;
  c.output_viewport[3] = height;
  c.reserved[0] = 0.0f;
  c.reserved[1] = 0.0f;
  return c;
}

std::string source(bool hdr) {
  std::string s = std::format(
      "#define NIS_SCALER 0\n#define NIS_HDR_MODE {}\n#define NIS_CLAMP_OUTPUT {}\n#define NIS_BLOCK_WIDTH {}\n"
      "#define NIS_BLOCK_HEIGHT {}\n#define NIS_THREAD_GROUP_SIZE {}\n",
      hdr ? 1 : 0, hdr ? 0 : 1, kBlock, kBlock, kThreads);
  // replacen(.., 1): the first include only.
  const std::string& main = detail::nis_main();
  constexpr std::string_view kInclude = "#include \"NIS_Scaler.h\"";
  const usize at = main.find(kInclude);
  if (at == std::string::npos) return s + main;
  s.append(main, 0, at);
  s += detail::nis_scaler();
  s.append(main, at + kInclude.size());
  return s;
}

void give_up(std::string why) {
  {
    std::lock_guard held(g_given_lock);
    if (g_given_up) return;
    g_given_up = why;
  }
  say(2, std::format("sharpening: NVIDIA Image Scaling given up for the run; DLSS's picture is not sharpened: {}", why));
}

std::optional<std::string> given_up() {
  std::lock_guard held(g_given_lock);
  return g_given_up;
}

std::string status() {
  if (strength() <= 0.0f) return text("status.sharpen_off");
  if (const std::optional<std::string> why = given_up()) return format("status.sharpen_nis_failed", {*why});
  switch (upscaler()) {
    case dlss::kDlss: {
      if (g_last_dlss.load(std::memory_order_relaxed) != 0) {
        std::string mode = g_hdr.load(std::memory_order_relaxed) ? text("status.sharpen_mode_hdr") : "SDR";
        return format("status.sharpen_nis_mode", {std::move(mode)});
      }
      return text("status.sharpen_nis");
    }
    case dlss::kFsr: return text("status.sharpen_fsr");
    default: return text("status.sharpen_title_unsupported");
  }
}

namespace detail {

void note_dlss(u64 frame, bool hdr) noexcept {
  g_last_dlss.store(frame, std::memory_order_relaxed);
  g_hdr.store(hdr, std::memory_order_relaxed);
}

std::pair<u64, bool> last_dlss() noexcept {
  return {g_last_dlss.load(std::memory_order_relaxed), g_hdr.load(std::memory_order_relaxed)};
}

void reset_for_tests() {
  g_asked.store(0, std::memory_order_relaxed);
  {
    std::lock_guard held(g_given_lock);
    g_given_up.reset();
  }
  g_last_dlss.store(0, std::memory_order_relaxed);
  g_hdr.store(false, std::memory_order_relaxed);
}

}  // namespace detail

}  // namespace larp::gpu::sharpen
