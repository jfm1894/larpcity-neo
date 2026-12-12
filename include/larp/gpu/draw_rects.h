// draw.rs's State::rectangles (gpu-draw-9b): the rectangles of vertices
// first..first + count of a draw the bound pipeline does not complete itself
// (a rectangle is three corners; the hardware makes the fourth) bound as
// triangles in vertex buffers of their own.
//
// For each vertex buffer slot the pipeline reads per vertex: the title's
// vertices of the draw, three per rectangle, are refused where the sizes
// overflow u64 or the scratch's does not fit in the view's u32, where they
// lie outside their buffer or no host copy answers for them, and where they
// lie in memory the GPU owns (regions::refused). The list's scratch takes six
// vertices per rectangle; the vertices are read at the list's submission
// (HostList::defer_host_read), with no change of mapping under the read
// (watch::title_memory_reading): a piece's address is read in its system
// copy, copied by a read that fails instead of faulting (gone: zeros,
// counted), and expanded (primitive::expand_rects). The scratch is bound at
// the slot. False: the draw is not recorded.
//
// The template runs over what it asks (`A`) and the state (`St`), so the
// refdiff runs the same code with stand-ins; draw_rects.cpp instantiates it
// with the layer's modules and the DrawHooks of the modules not ported yet
// (host.rs's defer_host_read, watch.rs, pieces.rs, safecopy.rs) and of the
// command IASetVertexBuffers at one slot. `a` is copied into the deferred
// read: its asks there must not lean on the caller's frame.
#pragma once

#include <algorithm>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/draw.h"
#include "larp/gpu/primitive.h"

namespace larp::gpu::draw {

// The four once lines of State::rectangles (one Once each, said with the slot).
enum class RectsOnce : u8 { Overflow, OverU32, Outside, NoPiece };
[[nodiscard]] constexpr std::string_view rects_once_text(RectsOnce k) noexcept {
  switch (k) {
    case RectsOnce::Overflow:
      return "rectangles: scratch size overflows, not drawn";
    case RectsOnce::OverU32:
      return "rectangles: scratch size exceeds u32, not drawn";
    case RectsOnce::Outside:
      return "rectangles: vertices outside their buffer, not drawn";
    case RectsOnce::NoPiece:
      return "rectangles: vertices at a piece's address with no piece, not drawn";
  }
  return {};
}

// The deferred read of State::rectangles: `n` rectangles of `stride`-byte
// vertices at `from` (title memory, or a piece's system copy) expanded into
// the scratch at `to`. `a`: title_memory_reading (a guard held to the end),
// copy_known, rects_gone.
template <class A>
void rects_read_by(const A& a, usize from, usize to, usize n, usize stride, bool system_copy,
                   std::span<const primitive::Element> elements) {
  [[maybe_unused]] const auto mapped = a.title_memory_reading(from, n * 3 * stride);
  const std::span<u8> dst(reinterpret_cast<u8*>(to), n * 6 * stride);
  if (system_copy) {
    std::vector<u8> src(n * 3 * stride, 0);
    if (a.copy_known(reinterpret_cast<const u8*>(from), src.data(), src.size())) {
      primitive::expand_rects(src, dst, stride, elements);
    } else {
      std::ranges::fill(dst, u8{0});
      a.rects_gone();
    }
    return;
  }
  const std::span<const u8> src(reinterpret_cast<const u8*>(from), n * 3 * stride);
  primitive::expand_rects(src, dst, stride, elements);
}

// State::rectangles. `a`: host_pipeline, once_rects, shadow_find,
// touches_owned, refused_rects, scratch, pieces_readable (Reader::Rects),
// pieces_holds, defer_host_read, vertex_buffer_at and rects_read_by's asks.
// `st`: pipeline, vertex.
template <class A, class St>
bool rectangles_by(const A& a, const St& st, const HostList* list, u32 count, u32 first) {
  const auto* p = a.host_pipeline(st.pipeline);
  if (p == nullptr) return false;
  const u64 rects = u64{count / 3};
  for (u32 slot = 0; slot < 32; ++slot) {
    std::vector<primitive::Element> elements;
    for (const auto& e : p->inputs) {
      if (e.slot == slot && !e.per_instance) elements.push_back(primitive::Element{e.offset, e.format});
    }
    if (elements.empty()) continue;
    const VertexView v = st.vertex[slot];
    const u64 stride = v.stride;
    const u64 from = v.address + u64{first} * stride;
    const std::optional<u64> vertex_len = rects_scratch_len(rects, 3, stride);
    const std::optional<u64> scratch_len = rects_scratch_len(rects, 6, stride);
    if (!vertex_len || !scratch_len) {
      a.once_rects(RectsOnce::Overflow, slot);
      return false;
    }
    if (*scratch_len > u64{0xFFFF'FFFFu}) {
      a.once_rects(RectsOnce::OverU32, slot);
      return false;
    }
    // first + count in u32, as the Rust's release build wraps it.
    const u32 end = first + count;
    if (v.address == 0 || stride == 0 || u64{end} * stride > u64{v.size} || !a.shadow_find(from, *vertex_len)) {
      a.once_rects(RectsOnce::Outside, slot);
      return false;
    }
    if (a.touches_owned(static_cast<usize>(from), static_cast<usize>(*vertex_len))) {
      a.refused_rects(static_cast<usize>(from), static_cast<usize>(*vertex_len));
      return false;
    }
    const std::optional<std::pair<u64, u8*>> scratch = a.scratch(list, *scratch_len);
    if (!scratch) return false;
    const u64 gpu = scratch->first;
    u8* const to = scratch->second;
    const u64 address = from;
    const u64 readable = a.pieces_readable(from, *vertex_len);
    if (a.pieces_holds(readable, 1)) {
      a.once_rects(RectsOnce::NoPiece, slot);
      return false;
    }
    const bool system_copy = readable != address;
    const usize at = static_cast<usize>(readable);
    const usize into = reinterpret_cast<usize>(to);
    const usize step = static_cast<usize>(stride);
    const usize n = static_cast<usize>(rects);
    a.defer_host_read(list, reinterpret_cast<const u8*>(at), n * 3 * step,
                      std::move_only_function<void()>(
                          [a, at, into, n, step, system_copy, elements = std::move(elements)] {
                            rects_read_by(a, at, into, n, step, system_copy, elements);
                          }));
    a.vertex_buffer_at(list, slot, VertexView{gpu, static_cast<u32>(*scratch_len), v.stride});
  }
  return true;
}

// The layer's State::rectangles (draw_rects.cpp): DrawHooks::rectangles.
[[nodiscard]] bool rectangles(const State& state, const HostList* list, u32 count, u32 first);

}  // namespace larp::gpu::draw
