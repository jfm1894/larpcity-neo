// dlss.rs (rel-src 06c7b857), part 1: see gpu/dlss.h.
#include "larp/gpu/dlss.h"

#include <array>
#include <bit>
#include <cmath>
#include <format>
#include <mutex>
#include <vector>

#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/slotfree.h"

namespace larp::gpu::dlss {

namespace {

constexpr std::string_view kModule = "larp_gpu::dlss";

DlssCalls g_calls;

// Asked for: the default (ask_upscaler).
constexpr u32 kDefault = 0xFFFF'FFFFu;
// What the title is answered with: the scale's bits, the upscaler above them; nothing until the title first asks.
constexpr u64 kNotTaken = ~u64{0};
constexpr u32 kUpscalerShift = 32;
// Both sides of the title's render size are multiples of this.
constexpr i32 kGrid = 16;

std::atomic<u32> g_asked_upscaler{kDefault};
std::atomic<u32> g_asked_scale{0x3F00'0000u};
std::atomic<u64> g_taken{kNotTaken};
std::atomic<usize> g_reset_request{0};
std::atomic<bool> g_render_thread{false};
std::atomic<u64> g_forced{0};

// Why DLSS, FSR and DittoSR (by their number less one) cannot answer; why neither answers. Set once each.
std::mutex g_once_lock;
std::array<std::optional<std::string>, 3> g_missing;
std::optional<std::string> g_not_used;

std::optional<std::string> missing_of(usize i) {
  std::lock_guard held(g_once_lock);
  return g_missing[i];
}

std::optional<std::string> not_used_why() {
  std::lock_guard held(g_once_lock);
  return g_not_used;
}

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

bool fsr_ready(Library library) { return g_calls.fsr_ready && g_calls.fsr_ready(library); }

std::optional<std::string> fsr_version(Library library) {
  return g_calls.fsr_version ? g_calls.fsr_version(library) : std::nullopt;
}

// Whether `upscaler` can answer in this run.
bool ready(u32 upscaler) {
  switch (upscaler) {
    case kDlss: return g_calls.ngx_ready && g_calls.ngx_ready();
    case kFsr: return fsr_ready(Library::Amd);
    case kDitto: return fsr_ready(Library::Ditto);
    default: return true;
  }
}

std::string_view name(u32 upscaler) {
  switch (upscaler) {
    case kDlss: return "DLSS";
    case kFsr: return "FSR";
    case kDitto: return "DittoSR";
    default: return "the title's own";
  }
}

u32 upscaler_of(u64 taken) { return static_cast<u32>(taken >> kUpscalerShift); }

// The upscaler asked for, as it can answer: the default is DLSS where ready, else FSR where ready, else the title's
// own; one asked that is not ready leaves the title's own.
u32 asked_upscaler() {
  const u32 asked = g_asked_upscaler.load(std::memory_order_relaxed);
  if (asked == kDefault) {
    if (ready(kDlss)) return kDlss;
    if (ready(kFsr)) return kFsr;
    return kOwn;
  }
  return ready(asked) ? asked : kOwn;
}

u64 asked_for() {
  const u64 scale = g_asked_scale.load(std::memory_order_relaxed);
  return scale | (u64{asked_upscaler()} << kUpscalerShift);
}

// What the title is answered with: at its first question what is asked, from then on what its last reset took.
u64 taken() {
  const u64 asked = asked_for();
  u64 expected = kNotTaken;
  if (g_taken.compare_exchange_strong(expected, asked, std::memory_order_relaxed)) return asked;
  return expected;
}

std::string_view trimmed(std::string_view v) { return switches::detail::trimmed(v); }

bool ascii_ieq(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (usize i = 0; i < a.size(); ++i) {
    const auto lower = [](char c) { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c; };
    if (lower(a[i]) != lower(b[i])) return false;
  }
  return true;
}

}  // namespace

const DlssCalls& dlss_calls() noexcept { return g_calls; }
void set_dlss_calls(const DlssCalls& calls) noexcept { g_calls = calls; }

bool wanted() {
  static const bool on = [] {
    const std::optional<std::string> value = g_calls.env ? g_calls.env("LARP_UPSCALER") : std::nullopt;
    return wanted_for(value ? std::optional<std::string_view>(*value) : std::nullopt);
  }();
  return on;
}

bool wanted_for(std::optional<std::string_view> value) noexcept {
  if (!value) return true;
  const std::string_view v = trimmed(*value);
  return !(ascii_ieq(v, "off") || v == "0");
}

void ask_upscaler(std::optional<u32> which) noexcept {
  u32 w = kDefault;
  if (which && (*which == kOwn || *which == kDlss || *which == kFsr || *which == kDitto)) w = *which;
  g_asked_upscaler.store(w, std::memory_order_relaxed);
}

void missing(u32 upscaler, std::string_view why) {
  if (upscaler == 0 || upscaler - 1 >= g_missing.size()) return;
  std::lock_guard held(g_once_lock);
  auto& slot = g_missing[upscaler - 1];
  if (!slot) slot = std::string(why);
}

std::optional<std::string> why_missing(u32 upscaler) {
  if (upscaler == 0 || upscaler - 1 >= g_missing.size()) return std::nullopt;
  return missing_of(upscaler - 1);
}

void ask_scale(double scale) noexcept {
  g_asked_scale.store(std::bit_cast<u32>(static_cast<f32>(scale)), std::memory_order_relaxed);
}

void reset_hooked(usize request) noexcept { g_reset_request.store(request, std::memory_order_relaxed); }

void render_thread_hooked() noexcept { g_render_thread.store(true, std::memory_order_relaxed); }

void not_used(std::string_view why) {
  std::lock_guard held(g_once_lock);
  if (!g_not_used) g_not_used = std::string(why);
}

bool live() noexcept {
  bool none = false;
  {
    std::lock_guard held(g_once_lock);
    none = !g_not_used.has_value();
  }
  return none && g_reset_request.load(std::memory_order_relaxed) != 0 &&
         g_render_thread.load(std::memory_order_relaxed);
}

std::string status() {
  if (const auto why = not_used_why()) return format("status.not_there", {*why});
  std::vector<std::string> said;
  const u32 asked = g_asked_upscaler.load(std::memory_order_relaxed);
  if ((asked == kDlss || asked == kFsr || asked == kDitto) && !ready(asked)) {
    std::optional<std::string> why = missing_of(asked - 1);
    std::string because = why ? std::move(*why) : text("status.not_readied");
    said.push_back(format("status.upscaler_missing", {std::string(name(asked)), std::move(because)}));
  }
  const u64 taken_now = g_taken.load(std::memory_order_relaxed);
  if (taken_now != kNotTaken && taken_now != asked_for()) {
    said.push_back(text(live() ? "status.waits_frame_reset" : "status.taken_next_start"));
  } else {
    switch (upscaler_of(taken_now == kNotTaken ? asked_for() : taken_now)) {
      case kDlss: said.push_back(text("status.dlss_answers")); break;
      case kDitto: {
        const auto v = fsr_version(Library::Ditto);
        said.push_back(v ? format("status.ditto_version_answers", {*v}) : text("status.ditto_answers"));
        break;
      }
      case kFsr: {
        const auto v = fsr_version(Library::Amd);
        said.push_back(v ? format("status.fsr_version_answers", {*v}) : text("status.fsr_answers"));
        break;
      }
      default: break;
    }
  }
  std::string out;
  for (usize i = 0; i < said.size(); ++i) {
    if (i != 0) out += ' ';
    out += said[i];
  }
  return out;
}

void render_frame_begins() noexcept {
  const usize request = g_reset_request.load(std::memory_order_relaxed);
  const u64 taken_now = g_taken.load(std::memory_order_relaxed);
  if (request != 0 && taken_now != kNotTaken && taken_now != asked_for()) {
    // The title's global in its mapped image, a byte its own code sets to 1 and reads on two threads.
    *reinterpret_cast<volatile u8*>(request) = 1;
  }
}

u32 upscaler() {
  const u64 taken_now = g_taken.load(std::memory_order_relaxed);
  return upscaler_of(taken_now == kNotTaken ? asked_for() : taken_now);
}

bool on() { return upscaler() != kOwn; }

void resetting() {
  slotfree::frame_reset();
  const u64 asked = asked_for();
  const u64 was = g_taken.exchange(asked, std::memory_order_relaxed);
  if (was != asked) {
    say(1, std::format("upscaler: the settings' choice taken at the title's frame reset upscaler={} scale={}",
                       name(upscaler_of(asked)), std::bit_cast<f32>(static_cast<u32>(asked))));
  }
}

bool answers() {
  if (!wanted()) return false;
  if (not_used_why()) return false;
  return upscaler_of(taken()) != kOwn;
}

std::pair<i32, i32> render_size(i32 width, i32 height) {
  const double scale = static_cast<double>(std::bit_cast<f32>(static_cast<u32>(taken())));
  const auto side = [scale](i32 output) {
    const i32 lines = static_cast<i32>(std::floor(static_cast<double>(output) * scale / kGrid + 0.5));
    return std::max(std::min(lines, output / kGrid), 1) * kGrid;
  };
  return {side(width), side(height)};
}

std::optional<ResultName> result_name(u32 result) noexcept {
  // From include/nvsdk_ngx_defs.h of NVIDIA/DLSS (commit 9981c63), lines 96 to 178, as the Rust has them.
  switch (result) {
    case 0xBAD0'0000u: return ResultName{"Fail", "a failure of no named kind"};
    case 0xBAD0'0001u: return ResultName{"FeatureNotSupported", "not supported by this system, card or graphics API"};
    case 0xBAD0'0002u:
      return ResultName{"PlatformError",
                        "an error in the graphics API, the operating system or a library NGX uses, such as NvAPI"};
    case 0xBAD0'0003u: return ResultName{"FeatureAlreadyExists", "a feature with the same parameters exists already"};
    case 0xBAD0'0004u: return ResultName{"FeatureNotFound", "no feature of this handle was found"};
    case 0xBAD0'0005u:
      return ResultName{"InvalidParameter", "a parameter had the wrong value or type, or a required one was missing"};
    case 0xBAD0'0006u:
      return ResultName{"ScratchBufferTooSmall", "a scratch buffer was needed, and none or too small a one was given"};
    case 0xBAD0'0007u: return ResultName{"NotInitialized", "NGX was not initialised"};
    case 0xBAD0'0008u: return ResultName{"UnsupportedInputFormat", "an input buffer has a format that is not supported"};
    case 0xBAD0'0009u: return ResultName{"RWFlagMissing", "an output buffer does not allow unordered access"};
    case 0xBAD0'000Au: return ResultName{"MissingInput", "a required input was not given"};
    case 0xBAD0'000Bu:
      return ResultName{"UnableToInitializeFeature",
                        "the feature could not be initialised, likely because its library was not found"};
    case 0xBAD0'000Cu: return ResultName{"OutOfDate", "a newer driver or feature library is needed"};
    case 0xBAD0'000Du: return ResultName{"OutOfGPUMemory", "not enough GPU memory"};
    case 0xBAD0'000Eu: return ResultName{"UnsupportedFormat", "a buffer has a format that is not supported"};
    case 0xBAD0'000Fu:
      return ResultName{"UnableToWriteToAppDataPath", "NGX has no permission to write to its data folder"};
    case 0xBAD0'0010u:
      return ResultName{"UnsupportedParameter", "a parameter or its value is not supported by this version"};
    case 0xBAD0'0011u: return ResultName{"Denied", "NVIDIA has restricted the feature for this application"};
    case 0xBAD0'0012u:
      return ResultName{"NotImplemented", "not implemented in this version of NGX, the driver or the feature library"};
    default: return std::nullopt;
  }
}

std::string result_text(u32 result) {
  if (const auto n = result_name(result)) return std::format("{:#x} ({}: {})", result, n->name, n->meaning);
  return std::format("{:#x}", result);
}

std::string init_result_text(std::optional<i32> init_result) {
  return init_result ? result_text(static_cast<u32>(*init_result)) : std::string("not given");
}

std::optional<std::string> folder_of(std::optional<std::string> value) {
  if (!value || trimmed(*value).empty()) return std::nullopt;
  return value;
}

Preset parse_preset(std::optional<std::string_view> value) noexcept {
  const std::string_view v = trimmed(value.value_or(std::string_view{}));
  if (v.empty()) return Preset{true, kPresetM, {}};
  // str::parse::<u32>: an optional '+', then digits only, no overflow.
  std::string_view digits = v;
  if (!digits.empty() && digits.front() == '+') digits.remove_prefix(1);
  bool number = !digits.empty();
  u64 n = 0;
  for (const char c : digits) {
    if (c < '0' || c > '9') {
      number = false;
      break;
    }
    n = n * 10 + static_cast<u64>(c - '0');
    if (n > 0xFFFF'FFFFull) {
      number = false;
      break;
    }
  }
  if (number) return n <= 15 ? Preset{true, static_cast<u32>(n), {}} : Preset{false, 0, v};
  if (v.size() == 1) {
    char c = v[0];
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - ('a' - 'A'));
    if (c >= 'A' && c <= 'O') return Preset{true, static_cast<u32>(c - 'A') + 1, {}};
  }
  return Preset{false, 0, v};
}

u32 preset() {
  const std::optional<std::string> value = g_calls.env ? g_calls.env("LARP_DLSS_PRESET") : std::nullopt;
  const Preset p = parse_preset(value ? std::optional<std::string_view>(*value) : std::nullopt);
  if (p.ok) return p.preset;
  say(2, std::format("LARP_DLSS_PRESET=\"{}\" is no preset NGX has (A to O, or 0 to 15): preset M is asked",
                     p.refused));
  return kPresetM;
}

std::string preset_name(u32 preset) {
  if (preset >= 1 && preset <= 15) return std::string(1, static_cast<char>('A' + (preset - 1)));
  return std::to_string(preset);
}

bool parse_negate_jitter(std::optional<std::string_view> value) {
  static constexpr std::array<std::string_view, 1> kWords{"negate"};
  return switches::word_in("LARP_DLSS_JITTER", value, kWords).has_value();
}

void mode_picked(u32 picked, u32 answered) {
  static std::atomic<bool> said{false};
  if (picked != answered && !said.exchange(true, std::memory_order_relaxed)) {
    say(0, std::format("upscaler: the title's mode pick answered with FidelityFX in place of its own, run by DLSS or "
                       "FSR picked={} answered={}",
                       picked, answered));
  }
  g_forced.fetch_add(picked != answered ? 1 : 0, std::memory_order_relaxed);
}

bool History::needs_reset(u64 dispatch, bool title_reset) const noexcept {
  return title_reset || next_dispatch.load(std::memory_order_relaxed) != dispatch;
}

bool History::skipped(u64 dispatch) const noexcept {
  const u64 next = next_dispatch.load(std::memory_order_relaxed);
  return next != 0 && next != dispatch;
}

void History::evaluated(u64 dispatch, u32 result) noexcept {
  next_dispatch.store(succeeded(result) ? dispatch + 1 : 0, std::memory_order_relaxed);
}

f32 halton(i32 index, i32 base) noexcept {
  f32 f = 1.0f;
  f32 result = 0.0f;
  i32 current = index;
  while (current > 0) {
    f /= static_cast<f32>(base);
    const f32 digit = static_cast<f32>(current % base);
    const f32 part = f * digit;
    result += part;
    current = static_cast<i32>(std::floor(static_cast<f32>(current) / static_cast<f32>(base)));
  }
  return result;
}

i32 perf_quality(f32 ratio) noexcept {
  if (ratio >= 0.98f) return 5;  // DLAA
  if (ratio >= 0.65f) return 2;  // MaxQuality (0.667)
  if (ratio >= 0.57f) return 1;  // Balanced (0.58)
  if (ratio >= 0.49f) return 0;  // MaxPerf (0.5)
  return 3;                      // UltraPerformance (0.333)
}

namespace detail {

u32 taken_upscaler() { return upscaler_of(taken()); }
bool ready(u32 upscaler) { return dlss::ready(upscaler); }
std::string_view name(u32 upscaler) { return dlss::name(upscaler); }

u64 forced() noexcept { return g_forced.load(std::memory_order_relaxed); }

Raw raw() noexcept {
  return Raw{g_asked_upscaler.load(std::memory_order_relaxed), g_asked_scale.load(std::memory_order_relaxed),
             g_taken.load(std::memory_order_relaxed)};
}

void reset_for_tests() {
  g_asked_upscaler.store(kDefault, std::memory_order_relaxed);
  g_asked_scale.store(0x3F00'0000u, std::memory_order_relaxed);
  g_taken.store(kNotTaken, std::memory_order_relaxed);
  g_reset_request.store(0, std::memory_order_relaxed);
  g_render_thread.store(false, std::memory_order_relaxed);
  std::lock_guard held(g_once_lock);
  for (auto& m : g_missing) m.reset();
  g_not_used.reset();
}

}  // namespace detail

}  // namespace larp::gpu::dlss
