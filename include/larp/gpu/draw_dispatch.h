// draw.rs's State::dispatch and State::dispatch_mesh (gpu-draw-8c): a
// dispatch of the bound compute pipeline and a mesh dispatch recorded on a
// host list, with State::program_text (what a draw or dispatch runs, for the
// device-removed report of a build without diagnostics) and State::queried
// (a draw counted by the title's open queries).
//
// A dispatch: dropped (counted) where its pipeline is skipped, is a stage of
// the console's ray-tracing structure builder (which never runs) or has no
// host pipeline; not recorded with a graphics pipeline; dropped where bind
// refuses it. Counted in threads (`threads`), it is turned into groups of
// the program's group size. Over indirect.rs's PART groups in x where the
// program takes its first group's number as a root constant, it goes out in
// parts of PART with the number set before each (and 0 after). A mesh
// dispatch: not recorded where the quad mask leaves no pixel; over 65,535
// groups cut to that (said once); prepared as a draw (prepare_for) and
// recorded on the list's ID3D12GraphicsCommandList6 (none: dropped).
//
// The templates run over what they ask (`A`) and the state (`St`), so the
// refdiff runs the same code with stand-ins; draw_dispatch.cpp instantiates
// them with the layer's modules. The commands SetComputeRoot32BitConstant,
// Dispatch and DispatchMesh, host.rs's HostList::note_program and
// queries().open() and query.rs's drawn are DrawHooks.
//
// Not ported: what only the Rust's `diagnostics` feature builds (note_drop,
// note_why_of, list_dropped_roots, note_dispatch_x, note_op, record_before,
// passrec::after, note_views, trace, draw_bytes, cells_before/after).
#pragma once

#include <algorithm>
#include <array>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "larp/gpu/draw.h"

namespace larp::gpu::draw {

// indirect.rs's PART: the most groups the host runs in one dimension.
inline constexpr u32 kPart = 65'535;
// indirect.rs's SPLIT and PART_BYTES: the parts a clamped dispatch record
// goes out in, and the bytes of one part's record.
inline constexpr u32 kSplit = 2;
inline constexpr u64 kPartBytes = 12;
// The most groups of a mesh dispatch (D3D12's limit).
inline constexpr u32 kMeshMost = 65'535;

// State::program_text: the kind and the bound pipeline's name (its
// programs'), or the kind alone with no host pipeline.
// `a`: host_pipeline. `st`: pipeline.
template <class A, class St>
[[nodiscard]] std::string program_text_by(A& a, const St& st, std::string_view kind) {
  if (const auto* p = a.host_pipeline(st.pipeline)) return std::format("{} {}", kind, p->name);
  return std::string(kind);
}

// HostList::note_program(|| self.program_text(kind)): the text is made only
// where the list asks for it.
template <class A, class St>
void note_program_by(A& a, const St& st, const HostList* list, std::string_view kind) {
  a.note_program(list, [&] { return program_text_by(a, st, kind); });
}

// State::queried: with the title's queries open on the list, the draw (run
// or not) counted by them. `a`: queries_open, query_drawn.
template <class A, class St>
void queried_by(A& a, [[maybe_unused]] const St& st, const HostList* list, bool ran) {
  if (!a.queries_open(list)) return;
  a.query_drawn(list, ran);
}

// State::dispatch. `a`: is_skipped, dropped, is_builder, once_builder,
// host_pipeline, once_no_pipeline, once_graphics, bind, groups_of,
// note_program, group_base, compute_root_constant, dispatch, dispatched.
// `st`: pipeline, sent.
template <class A, class St>
void dispatch_by(A& a, St& st, const HostList* list, u32 x, u32 y, u32 z, bool threads) {
  if (a.is_skipped(st.pipeline)) {
    a.dropped();
    return;
  }
  // The console's structure builder never runs: reached only with its calls
  // not hooked.
  if (a.is_builder(st.pipeline)) {
    a.dropped();
    a.once_builder();
    return;
  }
  const auto* p = a.host_pipeline(st.pipeline);
  if (p == nullptr) {
    a.once_no_pipeline(st.pipeline);
    a.dropped();
    return;
  }
  if (!p->compute) {
    a.once_graphics();
    return;
  }
  if (!a.bind(st, list, *p, true)) {
    a.dropped();
    return;
  }
  const std::array<u32, 3> asked{x, y, z};
  const std::array<u32, 3> groups = threads ? a.groups_of(*p, asked) : asked;
  x = groups[0];
  y = groups[1];
  z = groups[2];
  note_program_by(a, st, list, "dispatch");
  const std::optional<std::pair<u32, u32>> at = a.group_base(*p);
  if (at && x > kPart) {
    // More than the host runs in one dimension: in parts.
    const auto [param, dword] = *at;
    u32 base = 0;
    while (base < x) {
      a.compute_root_constant(list, param, base, dword);
      a.dispatch(list, std::min(x - base, kPart), y, z);
      base += kPart;
    }
    a.compute_root_constant(list, param, 0, dword);
    st.sent.forget(true, param);
  } else {
    a.dispatch(list, x, y, z);
  }
  a.dispatched();
}

// State::dispatch_mesh. `a`: once_mesh_cut, mesh_commands, note_program (and
// host_pipeline), dispatch_mesh, drawn, queries_open, query_drawn, dropped.
// `st`: masked_out, prepare_for, pipeline.
template <class A, class St>
void dispatch_mesh_by(A& a, St& st, const HostList* list, u32 x) {
  if (st.masked_out()) return;
  // More than 65,535 groups in a dimension is undefined on the host: cut to
  // that, said once.
  if (x > kMeshMost) {
    a.once_mesh_cut(x);
    x = kMeshMost;
  }
  bool ran = st.prepare_for(list, false, true);
  if (ran) {
    const auto l6 = a.mesh_commands(list);
    if (l6) {
      note_program_by(a, st, list, "mesh");
      a.dispatch_mesh(*l6, x, 1, 1);
      a.drawn();
    } else {
      ran = false;
    }
  }
  queried_by(a, st, list, ran);
  if (!ran) a.dropped();
}

// With the layer's modules (draw_dispatch.cpp).
void dispatch(State& state, const HostList* list, u32 x, u32 y, u32 z, bool threads);
void dispatch_mesh(State& state, const HostList* list, u32 x);
[[nodiscard]] std::string program_text(const State& state, std::string_view kind);
void queried(const State& state, const HostList* list, bool ran);

}  // namespace larp::gpu::draw
