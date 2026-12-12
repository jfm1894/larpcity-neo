// Buffer views a translated program moves 16-bit halves through as unsigned integers (port of larp-gpu halves.rs at
// 06c7b857; the release patches leave the file as it was). The translation reads and writes such a view through an
// unsigned handle, which an unsigned 16-bit view (the title's R16G16B16A16_UINT and R16_UINT buffers) carries as it
// is. A 16-bit float or signed buffer view at such a place is shown to the program as the unsigned format of the same
// layout (twin, made in a single slot of the stage's list by draw_ready's half_twins and draw_entries' twin_entry);
// the title's own slot keeps the title's format for the programs that read it as floats.
//
// The release build's parts: twin, looked (with its warning, said once) and translated (a debug line per program).
// The counts and the report line are the diagnostics build's (add is a no-op there too: draw_tables/draw_entries'
// halves_add).
//
// fill_halves_hooks() sets DrawHooks::halves_looked and PipelineHooks::halves_translated (each table read first, its
// other entries kept). Nothing calls it until host-21's install.
#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "larp/core/base.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/host_shader.h"

namespace larp::gpu::halves {

struct HalvesCalls {
  // tracing::warn! / tracing::debug!: the message and its fields (" name=value"), as one line.
  void (*warn)(const std::string& text) = nullptr;
  void (*debug)(const std::string& text) = nullptr;
};
void set_halves_calls(const HalvesCalls& calls) noexcept;
[[nodiscard]] const HalvesCalls& halves_calls() noexcept;
[[nodiscard]] HalvesCalls real_halves_calls() noexcept;

// `view` as a program that moves halves through it is shown it: a buffer view in a 16-bit float or signed format, in
// the unsigned format of the same layout. None for every other view.
[[nodiscard]] std::optional<descriptor::View> twin(const descriptor::View& view);

// A half place's view (null: none): none if it is a 16-bit unsigned view (used as it is) or has no unsigned twin
// (said once: the integers move unconverted), else its twin.
[[nodiscard]] std::optional<descriptor::View> looked(const descriptor::View* view);

// A translation that moves halves through table places: said per program (debug).
void translated(std::string_view hash, std::string_view stage, const HostShader& host);

void fill_halves_hooks() noexcept;

namespace detail {
// The buffer format of a typed buffer view (0 and none: not one).
[[nodiscard]] std::optional<u32> buffer_format(const descriptor::View& view);
// The warning said once may be said again (tests).
void reset_once() noexcept;
}  // namespace detail

}  // namespace larp::gpu::halves
