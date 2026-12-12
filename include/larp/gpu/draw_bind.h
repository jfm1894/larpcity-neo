// draw.rs's State::bind (gpu-draw-8b): a draw's or dispatch's pipeline made
// ready and bound on a host list. The view heaps set (when the title's are
// not the host list's), the root signature and the pipeline set where they
// changed (the list keeps them); then for each stage: its ray-tracing
// structures asked for, its tables read through lists (table_lists) or its
// sampler tables (sampler_tables), title memory by address made ready, its
// user-data dwords sent as root constants, its root views bound (the host's
// own: the directory of title memory, the top levels of its structure views,
// the table lists' view, the heap's strides and shifts; the title's: a
// constant view in a block the list handed out or in a host copy, a root SRV
// at a host address or zeros), its root UAVs bound (the host's own: the
// positions' pool or a top level's instance array, the comparison counters,
// the fault notes; the title's: root_uav). False: the draw is dropped.
//
// bind_by is a template over what it asks (`A`), the state (`St`) and the
// pipeline (`P`), so the refdiff runs the same code with stand-ins;
// draw_bind.cpp instantiates it with the layer's modules, and `bind` is what
// DrawHooks::bind is filled with (draw_win.cpp's install_defaults).
//
// Not ported: what only the Rust's `diagnostics` feature builds (watch_picks,
// heapfeed::Binding, bvh::walker_bound, nullviews' begin/end/clear/root_made,
// drawstat, formatviews::both_ways).
#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "larp/gpu/draw.h"
#include "larp/gpu/host_shader.h"

namespace larp::gpu::draw {

// emit/shader.rs's root SRVs of the view heap's element strides and of its
// raw views' shifts.
inline constexpr u8 kSlotStrides = 255;
inline constexpr u8 kSlotShifts = 253;
// rt.rs: the root UAV of the positions' pool (a replacement that declares
// positions) and the first of the top levels' instance arrays, one beside
// each structure view.
inline constexpr u8 kSlotPool = 254;
inline constexpr u8 kSlotInstances = kSlotRtas;

// rt.rs's instances_view: the structure view whose instance array root UAV
// `slot` is.
[[nodiscard]] constexpr std::optional<usize> instances_view(u8 slot) noexcept {
  if (slot < kSlotInstances) return std::nullopt;
  const u8 k = static_cast<u8>(slot - kSlotInstances);
  if (k < kRtasViews) return usize{k};
  return std::nullopt;
}
// rt.rs's is_positions_slot: root UAV `slot` is one of the positions'.
[[nodiscard]] constexpr bool is_positions_slot(u8 slot) noexcept {
  return slot == kSlotPool || instances_view(slot).has_value();
}
// A user-data dword's root that is the host's own (the Rust's RootType::Other).
[[nodiscard]] constexpr bool root_other(shader::RootType root) noexcept {
  using shader::RootType;
  return root != RootType::Constants && root != RootType::Descriptor && root != RootType::Table &&
         root != RootType::ImmediateSampler && root != RootType::ResourceHeap && root != RootType::SamplerHeap;
}

struct TableRoot {
  u64 gpu = 0;
  u32 bias = 0;
};

// Direct only if every row the instruction can fetch is in this view
// and the 64 KiB CBV starting at the rounded-down address. A computed
// read may reach any row. Ignore low address bits only in whole rows.
[[nodiscard]] constexpr std::optional<TableRoot> direct_table_root(u64 gpu, u64 room, u32 size,
                                                                   const shader::resource::TableCbv& view) {
  const u32 early = static_cast<u32>(gpu & 255);
  const u32 bytes = view.computed ? shader::resource::kTableCbvBytes : view.end;
  if (gpu < 256 || early % 16 || !bytes || bytes > shader::resource::kTableCbvBytes - early ||
      size > room || ((bytes + 15) & ~15u) > size) return std::nullopt;
  return TableRoot{gpu - early, early / 16};
}

// root_view for a table: a bounded, padded copy of the actual list
// allocation when that allocation cannot be read directly.
[[nodiscard]] std::optional<TableRoot> root_view(const HostList* list, u32 word, const TableConstants& source,
                                                 const shader::resource::TableCbv& view);

// State::bind_root_if_changed's root and the pipeline by their host object.
// `a`: memo_scope, pass_state_left, draws_by_pipeline, mark, pipeline_name,
// id, cast_use_clear, heap_host, keep, descriptor_heaps, root_signature,
// pipeline_state, used_pipeline, walks_bound, heap_structures, walks_unbuilt,
// set_stores, table_lists, sampler_tables, once_lists, once_memory,
// view_bias, rt_structure, heap_buffers, once_strides, view_shifts,
// once_shifts, once_unset_read, root_srv_at, root_srv, root_view, rt_pool,
// once_positions, rt_counters, once_unset_write, root_uav. `st`: heaps,
// host_heaps, host_roots, host_pipeline, targets_key, scratch, sent,
// set_again, targets_name, bind_root_if_changed, memory_ready, host_word,
// user_value, structure_view_address, roots_ref, upload_view.
template <class A, class St, class P>
[[nodiscard]] bool bind_by(A& a, St& st, const HostList* list, const P& p, bool compute) {
  // Thread-local weak shadow lookups scoped to this list while it binds.
  [[maybe_unused]] auto memo = a.memo_scope(list);
  // The pass that gave a depth plane what shaders wrote to its twin left
  // the list with state of its own.
  if (a.pass_state_left(list)) st.set_again(list);
  if (compute || a.draws_by_pipeline()) {
    a.mark(list, static_cast<u64>(a.id(p.pso)), [&] { return a.pipeline_name(p); });
  } else {
    a.mark(list, st.targets_key | 2, [&] { return st.targets_name(); });
  }
  a.cast_use_clear();
  // Heaps first: a root signature with directly indexed heaps must be set
  // after them.
  if (st.host_heaps != st.heaps) {
    using Heap = typename A::Heap;
    std::array<Heap, 2> heaps{};
    usize n = 0;
    for (const usize h : st.heaps) {
      if (h == 0) continue;
      const std::optional<Heap> host = a.heap_host(h);
      if (!host) continue;
      a.keep(list, *host);
      if (n < heaps.size()) {
        heaps[n] = *host;
        ++n;
      }
    }
    a.descriptor_heaps(list, std::span<const Heap>(heaps.data(), n));
    st.host_heaps = st.heaps;
    st.host_roots = {};
  }
  const usize root = a.id(p.root);
  st.bind_root_if_changed(compute, root, [&] { a.root_signature(list, compute, p.root); });
  // By host object: a title pipeline released and another made at its
  // address is another host pipeline (the list keeps the old one).
  if (st.host_pipeline != a.id(p.pso)) {
    a.pipeline_state(list, p.pso);
    st.host_pipeline = a.id(p.pso);
    a.used_pipeline(list, p.name);
    // The title may release the pipeline before it submits the list.
    a.keep(list, p.pso);
    a.keep(list, p.root);
  }
  for (const auto& stage : p.stages) {
    const auto& t = stage.translated();
    const auto& plan = stage.plan;
    const std::string& hash = stage.shader->hash;
    if (stage.walks_listed) a.walks_bound(hash);
    // Structures it picks from the view heap: kept for the list, or the
    // dispatch is dropped before the host side is ready.
    if (stage.heap_structures && !a.heap_structures(list, hash)) return false;
    // A program that reads title memory by address and traces no host
    // structure walks the console's structures, which nothing builds.
    if (plan.memory && !plan.structures) a.walks_unbuilt(hash);
    a.set_stores(t.stores);
    // A stage that reads a view descriptor through a table reads its view
    // tables through lists (t<kSlotTables>).
    std::vector<std::pair<u8, u32>> made = std::move(st.scratch.made);
    st.scratch.made.clear();
    made.clear();
    std::optional<u64> list_view;
    if (plan.lists) {
      list_view = a.table_lists(st, list, t, plan, compute, made);
      if (!list_view) {
        made.clear();
        made.emplace_back(u8{0}, ~u32{0});
      }
    } else {
      a.sampler_tables(st, list, plan.table_used, compute);
    }
    a.set_stores(true);
    if (std::any_of(made.begin(), made.end(), [](const std::pair<u8, u32>& m) { return m.second == ~u32{0}; })) {
      a.once_lists();
      return false;
    }
    // What the shader stores through root views and raw addresses is copied
    // back into title memory afterwards.
    const bool writes = t.stores;
    // Title memory by address: what the shader finds it by.
    std::optional<MemoryReady> memory;
    if (plan.memory) {
      // A shader that stores only through its views declares no copy of
      // title memory by address written.
      const bool by_address = writes && t.stores_by_address;
      memory = st.memory_ready(list, compute, by_address);
      if (!memory) {
        a.once_memory();
        return false;
      }
    }
    if (stage.user_data) {
      const auto [param, dwords] = *stage.user_data;
      std::vector<u32> values = std::move(st.scratch.values);
      st.scratch.values.clear();
      values.clear();
      values.resize(dwords, 0);
      for (const auto& u : t.host.user_data) {
        if constexpr (requires { stage.table_cbvs; }) {
          const u32 k = static_cast<u32>(u.root) - shader::resource::kUserTableBias;
          if (k < stage.table_cbvs.size()) {
            const auto root_cbv = a.table_root(st, list, compute, t.host.table_cbvs.at(k), made);
            if (!root_cbv) return false;
            st.sent.set(list, compute, stage.table_cbvs[k], Arg::Cbv, root_cbv->gpu);
            values.at(u.index) = root_cbv->bias;
            continue;
          }
        }
        if (u.root == static_cast<shader::RootType>(kUserViewBias)) {
          values.at(u.index) = a.view_bias(st, compute, u.slot);
          continue;
        }
        if (root_other(u.root)) {
          values.at(u.index) =
              st.host_word(compute, static_cast<u32>(u.root), u.slot, u.dword, memory ? &*memory : nullptr);
          continue;
        }
        const auto listed = std::find_if(made.begin(), made.end(), [&](const std::pair<u8, u32>& m) {
          return m.first == u.slot && u.root == shader::RootType::Table;
        });
        u32 value = 0;
        if (listed != made.end()) {
          value = listed->second;
        } else {
          value = st.user_value(compute, u.slot, u.root, u.dword);
        }
        values.at(u.index) = value;
      }
      st.sent.constants(list, compute, param, values);
      st.scratch.values = std::move(values);
    }
    st.scratch.made = std::move(made);
    // The instance arrays of the top levels bound to the structure views.
    std::array<std::optional<u64>, kRtasViews> arrays{};
    for (const bool srv : {false, true}) {
      const auto& views = srv ? stage.root_srvs : stage.root_cbvs;
      for (const auto& [slot, param] : views) {
        if (srv && slot == kSlotMemory) {
          // Ours: the directory of title memory by address.
          if (memory) st.sent.set(list, compute, param, Arg::Srv, memory->directory);
          continue;
        }
        if (srv && is_rtas_slot(slot)) {
          // Ours: the host top level of the structure view the shader's
          // query traces.
          const u32 k = static_cast<u32>(slot - kSlotRtas);
          std::optional<u64> title;
          if (const auto& user = plan.structure_user[k]) {
            title = st.structure_view_address(compute, user->first, user->second);
          }
          const std::optional<std::pair<u64, u64>> top = a.rt_structure(list, title, hash, k);
          if (!top) return false;
          arrays[k] = top->second;
          st.sent.set(list, compute, param, Arg::Srv, top->first);
          continue;
        }
        if (srv && slot == kSlotTables) {
          // Ours: the stage's table lists, a one-view table of the scratch
          // chunk that holds them.
          if (list_view) st.sent.set(list, compute, param, Arg::Table, *list_view);
          continue;
        }
        if (srv && slot == kSlotStrides) {
          // Ours: the shader picks buffers from the view heap by an index
          // it computes.
          if (const std::optional<u64> gpu = a.heap_buffers(st, list)) {
            st.sent.set(list, compute, param, Arg::Srv, *gpu);
          } else {
            a.once_strides();
          }
          continue;
        }
        if (srv && slot == kSlotShifts) {
          // Ours: the bytes each raw buffer view of the bound view heap
          // begins before the title's view.
          if (const std::optional<u64> gpu = a.view_shifts(st, list)) {
            st.sent.set(list, compute, param, Arg::Srv, *gpu);
          } else {
            a.once_shifts();
          }
          continue;
        }
        const auto& roots = st.roots_ref(compute);
        const RootView* view = slot < roots.size() ? std::get_if<RootView>(&roots[slot]) : nullptr;
        if (view == nullptr) {
          a.once_unset_read(slot);
          // A root view left unset is undefined: zeros.
          if (srv && !a.root_srv_at(st, list, std::nullopt, param, compute)) return false;
          continue;
        }
        const u64 address = view->address;
        const u64 size = view->size;
        if (srv) {
          // The shader adds the bytes a raw view begins early by.
          const std::optional<u64> gpu = a.root_srv(st, list, address, size, plan.is_biased(slot));
          if (!a.root_srv_at(st, list, gpu, param, compute)) return false;
          continue;
        }
        // A constant buffer view inside a block the list handed out: the
        // block's bytes (on 256 bytes of it only).
        std::optional<u64> gpu;
        if (const auto block = st.upload_view(list, address)) {
          const u64 at = std::get<2>(*block);
          if (at % 256 == 0) gpu = at;
        }
        if (!gpu) gpu = a.root_view(st, list, address, size);
        if (!gpu) continue;
        st.sent.set(list, compute, param, Arg::Cbv, *gpu);
      }
    }
    for (const auto& [slot, param] : stage.root_uavs) {
      if (is_positions_slot(slot)) {
        // Ours: the positions' pool, or the instance array of the top level
        // bound to structure view k.
        std::optional<u64> gpu;
        if (const std::optional<usize> k = instances_view(slot)) {
          gpu = arrays[*k];
        } else {
          gpu = a.rt_pool();
        }
        if (!gpu) {
          a.once_positions(slot);
          return false;
        }
        st.sent.set(list, compute, param, Arg::Uav, *gpu);
        continue;
      }
      if (slot == kSlotRtCounts) {
        // Ours: comparison mode's counters.
        const std::optional<u64> gpu = a.rt_counters();
        if (!gpu) return false;
        st.sent.set(list, compute, param, Arg::Uav, *gpu);
        continue;
      }
      if (slot == kSlotFaults) {
        // Ours: where shaders note the pages they found empty.
        if (memory) st.sent.set(list, compute, param, Arg::Uav, memory->faults);
        continue;
      }
      std::optional<u64> address;
      const auto& roots = st.roots_ref(compute);
      if (slot < roots.size()) {
        if (const auto* view = std::get_if<RootView>(&roots[slot])) address = view->address;
      }
      if (!address) a.once_unset_write(slot);
      if (!a.root_uav(st, list, address, param, compute, writes)) return false;
    }
  }
  return true;
}

// With the layer's modules (draw_bind.cpp): what DrawHooks::bind is filled
// with.
[[nodiscard]] bool bind(State& state, const HostList* list, const pipeline::HostPipeline& p, bool compute);

}  // namespace larp::gpu::draw
