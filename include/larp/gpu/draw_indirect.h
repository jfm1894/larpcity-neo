// draw.rs's State::execute_indirect (gpu-draw-9c): an indirect execution of
// a one-argument command signature recorded on a host list, the records read
// by the GPU from their title buffer's host copy.
//
// The kinds are the console's numbering: 0 a draw, 1 an indexed draw, 2 a
// dispatch, 10 a mesh dispatch. False where it cannot run on the host: the
// pipeline skipped, a stage of the console's structure builder, no host
// pipeline, a pipeline of another kind, the records or the count outside
// title buffers, no host command signature, not bounded, not prepared. True
// without recording where the quad mask leaves no pixel (not a dispatch).
//
// Rectangles drawn indirectly are completed by the pipeline's geometry
// stage; in a pipeline without it, rectangles with no per-vertex inputs are
// drawn as their first triangle (said once) and any others are refused. One
// dispatch record (no count) whose program takes its first group's number as
// a root constant goes out in indirect.rs's SPLIT parts of PART groups,
// clamped by indirect.rs's bound_split into a scratch buffer, unless
// indirect.rs's bounded exempts the program; the clamp binds a compute
// pipeline and root of its own, so the state's are forgotten. Any other runs
// as the title made it, from the host copy itself.
//
// The template runs over what it asks (`A`) and the state (`St`), so the
// refdiff runs the same code with stand-ins; draw_indirect.cpp instantiates
// it with the layer's modules. indirect.rs's bounded and bound_split and the
// command ExecuteIndirect are DrawHooks.
//
// Not ported: what only the Rust's `diagnostics` feature builds (note_drop,
// note_why, note_based, record_check, note_op, draw_bytes, cells_before/
// after, record_before, passrec::after, note_views).
#pragma once

#include <algorithm>
#include <optional>
#include <type_traits>
#include <utility>

#include "larp/gpu/draw.h"
#include "larp/gpu/draw_dispatch.h"

namespace larp::gpu::draw {

// The console's numbering of an indirect execution's kind.
inline constexpr u32 kIndirectDraw = 0;
inline constexpr u32 kIndirectIndexed = 1;
inline constexpr u32 kIndirectDispatch = 2;
inline constexpr u32 kIndirectMesh = 10;

// State::execute_indirect. `a`: is_skipped, is_builder, host_pipeline,
// once_made_rects, host_signature, group_base, bounded, refresh, bound_split,
// bind, note_program, compute_root_constant, execute_indirect, dispatched,
// drawn. `st`: pipeline, masked_out, topology, memo, host_pipeline,
// host_roots, prepare, prepare_for, sent.
template <class A, class St>
[[nodiscard]] bool execute_indirect_by(A& a, St& st, const HostList* list, u32 kind, u32 stride, u32 max,
                                       u64 arguments, std::optional<u64> count) {
  // Skipped before the argument clamp can change the indirect buffer.
  if (a.is_skipped(st.pipeline)) return false;
  if (a.is_builder(st.pipeline)) return false;
  if (kind != kIndirectDispatch && st.masked_out()) return true;
  const auto* p = a.host_pipeline(st.pipeline);
  if (p == nullptr) return false;
  bool vertex_inputs = false;
  for (const auto& e : p->inputs) {
    if (!e.per_instance) {
      vertex_inputs = true;
      break;
    }
  }
  const bool made_rects = !p->rects && kind == kIndirectDraw && st.topology == kRectangles && !vertex_inputs;
  if (made_rects) a.once_made_rects();
  bool matches_kind = false;
  switch (kind) {
    case kIndirectDraw:
    case kIndirectIndexed:
      matches_kind = (st.topology != kRectangles || made_rects || p->rects) && !p->compute && !p->mesh;
      break;
    case kIndirectMesh: matches_kind = !p->compute && p->mesh; break;
    case kIndirectDispatch: matches_kind = p->compute; break;
    default: break;
  }
  if (!matches_kind) return false;
  const u64 len = u64{stride} * u64{std::max(max, u32{1})};
  auto args = st.memo.find(arguments, len, Asker::Indirect);
  if (!args) return false;
  decltype(args) counter{};
  if (count) {
    counter = st.memo.find(*count, 4, Asker::Indirect);
    if (!counter) return false;
  }
  const bool four = kind == kIndirectDraw || kind == kIndirectIndexed || kind == kIndirectDispatch ||
                    kind == kIndirectMesh;
  auto signature = four ? a.host_signature(kind, stride) : decltype(a.host_signature(kind, stride)){};
  if (!signature) return false;
  const u64 offset = args->offset(arguments);
  // A dispatch by a program that takes the number of its first group: in
  // parts unless bounded exempts it.
  std::optional<std::pair<u32, u32>> based;
  if (kind == kIndirectDispatch && max == 1 && !count) based = a.group_base(*p);
  bool exempt = false;
  if (based && !p->stages.empty()) exempt = a.bounded(p->stages.front().shader->hash);
  // (Option::zip: the split signature is asked whatever `based` is.)
  auto split = a.host_signature(kIndirectDispatch, static_cast<u32>(kPartBytes));
  const bool parts = based && !exempt && split;
  a.refresh(args, list, arguments, len);
  if (counter) a.refresh(counter, list, *count, 4);
  using Buf = std::remove_cvref_t<decltype(args->buffer)>;
  std::optional<std::pair<Buf, u64>> bounded;
  if (parts) {
    bounded = a.bound_split(list, args->buffer, offset);
  } else {
    bounded.emplace(args->buffer, offset);
  }
  if (!bounded) return false;
  // (The clamp bound its own compute pipeline and root.)
  if (parts) {
    st.host_pipeline = 0;
    st.host_roots[1] = 0;
  }
  bool ran = false;
  switch (kind) {
    case kIndirectDraw:
    case kIndirectIndexed: ran = st.prepare(list, kind == kIndirectIndexed); break;
    case kIndirectMesh: ran = st.prepare_for(list, false, true); break;
    case kIndirectDispatch: ran = a.bind(st, list, *p, true); break;
    default: break;
  }
  if (!ran) return false;
  note_program_by(a, st, list, "indirect");
  if (parts) {
    const auto [param, dword] = *based;
    for (u32 part = 0; part < kSplit; ++part) {
      a.compute_root_constant(list, param, part * kPart, dword);
      const u64 at = bounded->second + u64{part} * kPartBytes;
      a.execute_indirect(list, *split, 1, bounded->first, at, static_cast<const Buf*>(nullptr), 0);
    }
    a.compute_root_constant(list, param, 0, dword);
    st.sent.forget(true, param);
  } else {
    const Buf* count_buffer = counter ? &counter->buffer : nullptr;
    const u64 count_offset = counter ? counter->offset(*count) : 0;
    a.execute_indirect(list, *signature, max, bounded->first, bounded->second, count_buffer, count_offset);
  }
  if (kind == kIndirectDispatch) {
    a.dispatched();
  } else {
    a.drawn();
  }
  return true;
}

// With the layer's modules (draw_indirect.cpp).
[[nodiscard]] bool execute_indirect(State& state, const HostList* list, u32 kind, u32 stride, u32 max, u64 arguments,
                                    std::optional<u64> count);

}  // namespace larp::gpu::draw
