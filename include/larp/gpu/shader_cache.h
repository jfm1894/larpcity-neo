// Translated shaders kept on disk (port of larp-gpu shader_cache.rs): under
// the configured cache folder, keyed by the container's content, by the
// translator that translated it, by the host's wave mode, and by the rules by
// hash that apply to the container's program, so a changed translator never
// serves an old translation. Entries go through larp-pipeline's
// content-addressed cache (pipeline/cache.h), which writes them atomically;
// an entry that does not read back is translated again.
//
// The entry is our own encoding of HostShader (`VSH1`), byte for byte the
// Rust's, under the Rust's converter names and version: a C++ and a Rust
// build that name the same translator share their entries.
//
// The translator itself (larp-shader's emit, whose lowering is not ported)
// is behind TranslatorHooks, with this cache's lookup in front of it: a
// front end fills the table from the Rust bridge, or later from the C++
// emitter. Its `build` is what identifies the translator in the key (the
// Rust's `shader_cache::build`: the BLAKE3 of the translator's sources, its
// version and the settings it runs with); with no `build` nothing is cached
// and every shader is translated afresh.
#pragma once

#include <array>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/platform.h"
#include "larp/gpu/host_shader.h"

namespace larp::gpu::shader_cache {

using Translation = std::expected<HostShader, std::string>;

// Each is named for the larp-shader function it stands for; null: the
// translator is not there.
struct TranslatorHooks {
  // emit::translate: the vertex, pixel, compute or mesh program of a console
  // shader container; the error's text if it does not translate.
  Translation (*translate)(std::span<const u8> container) = nullptr;
  // emit::translate_quad_masked: a pixel program's quad mask variant.
  Translation (*translate_quad_masked)(std::span<const u8> container) = nullptr;
  // shader_cache::build: what identifies the translator. False: not known.
  bool (*build)(std::array<u8, 32>* out) = nullptr;
  // emit::host_uses_wave32, emit::differs_by_diagnostics, emit::rules_for.
  bool (*host_uses_wave32)() = nullptr;
  bool (*differs_by_diagnostics)(std::span<const u8> container) = nullptr;
  std::array<u8, 32> (*rules_for)(std::span<const u8> container) = nullptr;
  // emit::live_quads_fell_back: the error of the attempt that had a pixel
  // program's killed lanes go on with their quad, taken once, if the last
  // translation on this thread fell back.
  std::optional<std::string> (*live_quads_fell_back)() = nullptr;
  // emit::quad_mask_ps: the pixel stage that kills by the quad mask, for the
  // translated first stage `first` (its DXIL).
  Translation (*quad_mask_ps)(std::span<const u8> first) = nullptr;
  // emit::rect_list_gs: the geometry stage that completes the console's
  // rectangles, for a translated vertex stage and (`ps` not null) pixel stage.
  std::expected<std::vector<u8>, std::string> (*rect_list_gs)(std::span<const u8> vs,
                                                             const std::span<const u8>* ps) = nullptr;
  // emit::sites::listed: whether the program with this hash has sites in the table.
  bool (*sites_listed)(u64 hash) = nullptr;
};
// Set at start-up, before any shader is translated.
void set_translator_hooks(const TranslatorHooks& hooks) noexcept;
[[nodiscard]] const TranslatorHooks& translator_hooks() noexcept;

// Keeps translated shaders in `dir` from now on (the first one set stays).
void use_shader_cache(Path dir);

// Shaders found in the cache and translated since the start.
[[nodiscard]] std::pair<u64, u64> counts() noexcept;

// The translation of a console shader container, from the cache when there
// is one.
[[nodiscard]] Translation host_shader(std::span<const u8> container);
// The quad mask variant of a pixel program's translation, from the cache
// when there is one: an entry of its own, beside the program's translation.
[[nodiscard]] Translation host_shader_quad_masked(std::span<const u8> container);

// The converters' names and version (version 1 did not distinguish
// translations made for 32-lane hosts).
inline constexpr std::string_view kConverter = "shader.dxil";
inline constexpr std::string_view kQuadConverter = "shader-quad-mask.dxil";
inline constexpr u32 kVersion = 3;
// The key's bytes before the container: the build, the host wave mode, the
// diagnostics mark and the rules.
inline constexpr usize kKeyed = 32 + 1 + 1 + 32;

namespace detail {
// Little-endian words and length-prefixed lists.
[[nodiscard]] std::vector<u8> encode(const HostShader& shader);
[[nodiscard]] std::optional<HostShader> decode(std::span<const u8> bytes);
// Tests: forgets the cache folder.
void reset();
}  // namespace detail

}  // namespace larp::gpu::shader_cache
