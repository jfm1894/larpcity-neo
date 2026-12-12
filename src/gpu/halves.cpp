// Buffer views a program moves 16-bit halves through as unsigned integers (halves.rs 16-126, the release parts;
// gpu-host-g7). See halves.h.
#include "larp/gpu/halves.h"

#include <algorithm>
#include <atomic>
#include <format>
#include <variant>

#include "larp/core/log.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/pipeline.h"

namespace larp::gpu::halves {

namespace {

HalvesCalls g_calls = real_halves_calls();
std::atomic<bool> g_once{false};

// D3D12's buffer dimension, in a view description's second word (shader resource and unordered access alike) and in
// a resource description's first.
constexpr u32 kBuffer = 1;

// The unsigned integer format with the layout of a 16-bit float or signed integer format of one, two or four
// channels.
std::optional<u32> unsigned_twin(u32 format) {
  switch (format) {
    case 10:  // R16G16B16A16_FLOAT and _SINT: R16G16B16A16_UINT.
    case 14: return 12;
    case 34:  // R16G16_FLOAT and _SINT: R16G16_UINT.
    case 38: return 36;
    case 54:  // R16_FLOAT and _SINT: R16_UINT.
    case 59: return 57;
    default: return std::nullopt;
  }
}

// The 16-bit unsigned formats, which carry the integers as they are.
constexpr u32 kUnsigned[3] = {12, 36, 57};

// Said once: a program moves halves through a view the integers do not serve as the console's conversion would
// (`format` 0: not a typed buffer view).
void once(u32 format) {
  if (g_once.exchange(true)) return;
  if (g_calls.warn == nullptr) return;
  g_calls.warn(std::format(
      "16-bit halves: a program moves them as unsigned integers through a view that is no 16-bit float, signed or "
      "unsigned buffer view (format 0: not a typed buffer view): they are read and written unconverted, where the "
      "console converts them by the view's format format={}",
      format));
}

}  // namespace

void set_halves_calls(const HalvesCalls& calls) noexcept { g_calls = calls; }
const HalvesCalls& halves_calls() noexcept { return g_calls; }

HalvesCalls real_halves_calls() noexcept {
  HalvesCalls c;
  c.warn = [](const std::string& text) { log_text(Level::Warn, "larp_gpu::halves", text); };
  c.debug = [](const std::string& text) { log_text(Level::Debug, "larp_gpu::halves", text); };
  return c;
}

namespace detail {

std::optional<u32> buffer_format(const descriptor::View& view) {
  std::optional<u32> f;
  if (const auto* s = std::get_if<descriptor::Shader>(&view)) {
    if (s->desc && (*s->desc)[1] == kBuffer) f = (*s->desc)[0];
  } else if (const auto* u = std::get_if<descriptor::Unordered>(&view)) {
    if (u->desc && (*u->desc)[1] == kBuffer) f = (*u->desc)[0];
  } else if (const auto* p = std::get_if<descriptor::Placed>(&view)) {
    if (p->resource[0] == kBuffer && p->desc[1] == kBuffer) f = p->desc[0];
  }
  if (f && *f == 0) f.reset();
  return f;
}

void reset_once() noexcept { g_once.store(false); }

}  // namespace detail

std::optional<descriptor::View> twin(const descriptor::View& view) {
  const std::optional<u32> format = detail::buffer_format(view);
  if (!format) return std::nullopt;
  const std::optional<u32> unsigned_format = unsigned_twin(*format);
  if (!unsigned_format) return std::nullopt;
  descriptor::View out = view;
  if (auto* s = std::get_if<descriptor::Shader>(&out); s != nullptr && s->desc) {
    (*s->desc)[0] = *unsigned_format;
  } else if (auto* u = std::get_if<descriptor::Unordered>(&out); u != nullptr && u->desc) {
    (*u->desc)[0] = *unsigned_format;
  } else if (auto* p = std::get_if<descriptor::Placed>(&out)) {
    p->desc[0] = *unsigned_format;
  } else {
    return std::nullopt;
  }
  return out;
}

std::optional<descriptor::View> looked(const descriptor::View* view) {
  // add(N::Looked, 1) and the count by format: the diagnostics build's.
  const std::optional<u32> format = view != nullptr ? detail::buffer_format(*view) : std::nullopt;
  if (format) {
    if (std::ranges::find(kUnsigned, *format) != std::end(kUnsigned)) return std::nullopt;
    std::optional<descriptor::View> t = twin(*view);
    if (!t) once(*format);  // add(N::Unhandled, 1): diagnostics
    return t;
  }
  if (view != nullptr) once(0);  // add(N::Unhandled, 1): diagnostics
  return std::nullopt;
}

void translated(std::string_view hash, std::string_view stage, const HostShader& host) {
  if (host.half_views.empty()) return;
  // add(N::Programs/Places/Accesses): diagnostics.
  if (g_calls.debug == nullptr) return;
  // The places as the Rust's {:?} of a Vec<(u8, u32)> says them.
  std::string places = "[";
  for (usize i = 0; i < host.half_views.size(); ++i) {
    if (i != 0) places += ", ";
    places += std::format("({}, {})", host.half_views[i].first, host.half_views[i].second);
  }
  places += ']';
  g_calls.debug(std::format(
      "16-bit halves: the shader moves them through table views as unsigned integers (places: root parameter, dword) "
      "stage={} hash={} places={} accesses={}",
      stage, hash, places, host.half_accesses));
}

void fill_halves_hooks() noexcept {
  draw::DrawHooks d = draw::draw_hooks();
  d.halves_looked = [](const descriptor::View* view) { return looked(view); };
  draw::set_draw_hooks(d);

  pipeline::PipelineHooks p = pipeline::pipeline_hooks();
  p.halves_translated = [](std::string_view hash, std::string_view stage, const HostShader& host) {
    translated(hash, stage, host);
  };
  pipeline::set_pipeline_hooks(p);
}

}  // namespace larp::gpu::halves
