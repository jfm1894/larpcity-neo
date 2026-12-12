// dlss.rs (rel-src 06c7b857), part 1: which upscaler answers the title's FidelityFX upscaler and the texts around it.
//
// The title calls FidelityFX through four imports; the layer answers them with DLSS (through NGX) or FSR. What is
// asked (ask_upscaler, ask_scale: the settings) is taken at the title's frame reset (resetting), which the request
// raised on the render thread at its frame's begin brings about (render_frame_begins); outside a reset the title is
// answered as at the last (taken). status() is the settings menu's line. Also here: NGX's result codes as messages,
// the DLSS preset's variable, the jitter switch, a feature's history, FSR's Halton numbers and the perf-quality value.
//
// Part 2 (NGX, the contexts, query/dispatch) is not ported yet. Every outside call is a `DlssCalls` entry.
#pragma once

#include <atomic>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "larp/core/base.h"

namespace larp::gpu::dlss {

// The upscalers: the title's own (TAA2), DLSS, FSR, DittoSR (FSR's path with its own runtime).
inline constexpr u32 kOwn = 0;
inline constexpr u32 kDlss = 1;
inline constexpr u32 kFsr = 2;
inline constexpr u32 kDitto = 3;

// ffx::Library: AMD's runtime, DittoSR's.
enum class Library : u8 { Amd = 0, Ditto = 1 };

struct DlssCalls {
  // NGX is ready (prepare made it). Unset: false.
  bool (*ngx_ready)() = nullptr;
  // fsr::ready(library). Unset: false.
  bool (*fsr_ready)(Library library) = nullptr;
  // fsr::version(library) (nullopt: none). Unset: none.
  std::optional<std::string> (*fsr_version)(Library library) = nullptr;
  // std::env::var(name) (nullopt: unset). Unset: nullopt.
  std::optional<std::string> (*env)(const char* name) = nullptr;
  // larp_core::i18n::text(key). Unset: the key.
  std::string (*i18n_text)(std::string_view key) = nullptr;
  // larp_core::i18n::format(key, args). Unset: the key.
  std::string (*i18n_format)(std::string_view key, std::span<const std::string> args) = nullptr;
  // The module's lines: level 0 debug, 1 info, 2 warn, 3 error. Unset: core log.
  void (*log)(int level, const std::string& text) = nullptr;
};
[[nodiscard]] const DlssCalls& dlss_calls() noexcept;
void set_dlss_calls(const DlssCalls& calls) noexcept;

// LARP_UPSCALER is not off (read once).
[[nodiscard]] bool wanted();
// wanted() for the variable's value: every value but `off` or `0` (trimmed, any case).
[[nodiscard]] bool wanted_for(std::optional<std::string_view> value) noexcept;

// From any thread; taken at the title's frame reset. nullopt (or a number not an upscaler): the default.
void ask_upscaler(std::optional<u32> which) noexcept;
// `upscaler` (1..3) cannot answer in this run: why (the first said is kept).
void missing(u32 upscaler, std::string_view why);
// Why `upscaler` cannot answer in this run, where missing() was told (nullopt: not told, or not 1..3). Neo's
// patches/rust/common/0007 (#4191), for dlssfg's words when a generator was never prepared.
[[nodiscard]] std::optional<std::string> why_missing(u32 upscaler);
void ask_scale(double scale) noexcept;
// The title's frame reset is hooked and its request is the byte at `request`.
void reset_hooked(usize request) noexcept;
void render_thread_hooked() noexcept;
// Neither DLSS nor FSR can answer in this run (the first said is kept).
void not_used(std::string_view why);
[[nodiscard]] bool live() noexcept;
// The settings menu's line (empty: nothing to say).
[[nodiscard]] std::string status();
void render_frame_begins() noexcept;
// The upscaler that answers as the title was last told, or as asked before it was told anything.
[[nodiscard]] u32 upscaler();
[[nodiscard]] bool on();
// The title's frame reset is about to set its sizes: what is asked is taken from here on.
void resetting();
// DLSS or FSR answers in place of the title's own upscaler.
[[nodiscard]] bool answers();
// The render size for an output of width x height on the title's 16-pixel grid.
[[nodiscard]] std::pair<i32, i32> render_size(i32 width, i32 height);

// NGX's result codes.
[[nodiscard]] constexpr bool succeeded(u32 result) noexcept { return (result & 0xFFF0'0000u) != 0xBAD0'0000u; }
struct ResultName {
  std::string_view name;
  std::string_view meaning;
};
[[nodiscard]] std::optional<ResultName> result_name(u32 result) noexcept;
[[nodiscard]] std::string result_text(u32 result);
[[nodiscard]] std::string init_result_text(std::optional<i32> init_result);

// The folder a variable of the value names: none where it is unset, empty or blank.
[[nodiscard]] std::optional<std::string> folder_of(std::optional<std::string> value);

inline constexpr u32 kPresetM = 13;
// LARP_DLSS_PRESET (read through DlssCalls::env), else M; a value NGX does not have is said and M is asked.
[[nodiscard]] u32 preset();
// The value as NGX's preset number: A..O are 1..15, a number 0..15 as it is; unset or blank M; else the trimmed
// value, refused (as the error).
struct Preset {
  bool ok = false;
  u32 preset = 0;
  std::string_view refused;
};
[[nodiscard]] Preset parse_preset(std::optional<std::string_view> value) noexcept;
[[nodiscard]] std::string preset_name(u32 preset);
// LARP_DLSS_JITTER=negate (switch::word_in, any case, trimmed).
[[nodiscard]] bool parse_negate_jitter(std::optional<std::string_view> value);
// The title's mode pick went through the detour.
void mode_picked(u32 picked, u32 answered);

// Only the dispatch following a successful evaluation can reproject from a feature's history.
struct History {
  std::atomic<u64> next_dispatch{0};
  [[nodiscard]] bool needs_reset(u64 dispatch, bool title_reset) const noexcept;
  [[nodiscard]] bool skipped(u64 dispatch) const noexcept;
  void evaluated(u64 dispatch, u32 result) noexcept;
};

// FSR's Halton number.
[[nodiscard]] f32 halton(i32 index, i32 base) noexcept;
// The perf-quality value for a render-to-output ratio.
[[nodiscard]] i32 perf_quality(f32 ratio) noexcept;

namespace detail {
// The upscaler taken (upscaler_of(taken()): what the title is answered with), for part 2's create_context.
[[nodiscard]] u32 taken_upscaler();
// The upscaler can answer in this run; its name in lines.
[[nodiscard]] bool ready(u32 upscaler);
[[nodiscard]] std::string_view name(u32 upscaler);
// The detour's answers that were not the title's, since the start.
[[nodiscard]] u64 forced() noexcept;
// The state as asked/taken (for tests and the refdiff).
struct Raw {
  u32 asked_upscaler;
  u32 asked_scale;
  u64 taken;
};
[[nodiscard]] Raw raw() noexcept;
// Every asked, taken, missing and hooked state back to the start's (tests and the refdiff).
void reset_for_tests();
}  // namespace detail

}  // namespace larp::gpu::dlss
