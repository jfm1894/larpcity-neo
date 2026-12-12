// draw.rs's place in the tables of the ported modules that ask it
// (gpu-draw-9d): list.rs's recording state (ListHooks' draw_* entries, a
// list's `State` as the opaque RecordState), queue.rs's count of draws run
// (QueueHooks::draw_drawn) and descriptor.rs's word that a host heap is gone
// (DescriptorHooks::draw_forget_heap). Each table is read first and only
// these entries are set, so what other modules filled stays.
//
// install() fills only these; DrawHooks' commands are install_defaults'
// (draw_win.cpp) and ListsHooks' entries install_entries'
// (draw_entries.cpp).
#include <span>

#include "larp/gpu/descriptor.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/draw_dispatch.h"
#include "larp/gpu/draw_draw.h"
#include "larp/gpu/draw_indirect.h"
#include "larp/gpu/list.h"
#include "larp/gpu/queue.h"

namespace larp::gpu::draw {

namespace {

using list::RecordState;

State& of(RecordState* s) noexcept { return *reinterpret_cast<State*>(s); }
const State& of_const(RecordState* s) noexcept { return *reinterpret_cast<const State*>(s); }
usize at(object::This p) noexcept { return reinterpret_cast<usize>(p); }

}  // namespace

void install() noexcept {
  list::ListHooks h = list::list_hooks();
  // State::default(), and its drop.
  h.draw_state_new = []() -> RecordState* { return reinterpret_cast<RecordState*>(new State()); };
  h.draw_state_drop = [](RecordState* s) { delete reinterpret_cast<State*>(s); };
  h.draw_set_pipeline = [](RecordState* s, object::This pipeline) { of(s).set_pipeline(at(pipeline)); };
  h.draw_tables_done = [](RecordState* s) { of(s).tables_done(); };
  h.draw_clear = [](RecordState* s) { of(s).clear(); };
  h.draw_replay = [](RecordState* s, const HostList* list) { of(s).replay(list); };
  h.draw_reset = [](RecordState* s, object::This pipeline) { of(s).reset(at(pipeline)); };
  h.draw_upload_block = [](RecordState* s, u64 from, u64 len) { of(s).upload_block(from, len); };
  h.draw_set_topology = [](RecordState* s, const HostList* list, u32 topology) { of(s).set_topology(list, topology); };
  h.draw_set_viewports = [](RecordState* s, const HostList* list, std::span<const Viewport> viewports) {
    of(s).set_viewports(list, viewports);
  };
  h.draw_set_scissors = [](RecordState* s, const HostList* list, std::span<const Rect> rects) {
    of(s).set_scissors(list, rects);
  };
  h.draw_set_blend_factor = [](RecordState* s, const HostList* list, const std::array<f32, 4>* factor) {
    of(s).set_blend_factor(list, factor);
  };
  h.draw_set_stencil_ref = [](RecordState* s, const HostList* list, u32 reference) {
    of(s).set_stencil_ref(list, reference);
  };
  h.draw_set_depth_bounds = [](RecordState* s, const HostList* list, f32 min, f32 max) {
    of(s).set_depth_bounds(list, min, max);
  };
  h.draw_set_quad_mask = [](RecordState* s, u64 mask) { of(s).set_quad_mask(mask); };
  h.draw_set_heaps = [](RecordState* s, std::span<const object::This> heaps) { of(s).set_heaps(heaps); };
  h.draw_set_table = [](RecordState* s, bool compute, u32 slot, u64 handle) { of(s).set_table(compute, slot, handle); };
  h.draw_set_constants = [](RecordState* s, bool compute, u32 slot, std::span<const u32> values, u32 offset) {
    of(s).set_constants(compute, slot, values, offset);
  };
  h.draw_set_view = [](RecordState* s, bool compute, u32 slot, u64 address, u64 size) {
    of(s).set_view(compute, slot, address, size);
  };
  h.draw_set_index_buffer = [](RecordState* s, const IndexView* view) { of(s).set_index_buffer(view); };
  h.draw_clear_vertex_buffers = [](RecordState* s, u32 start, u32 count) { of(s).clear_vertex_buffers(start, count); };
  h.draw_set_vertex_buffers = [](RecordState* s, u32 start, std::span<const VertexView> views) {
    of(s).set_vertex_buffers(start, views);
  };
  h.draw_set_targets = [](RecordState* s, const HostList* list, std::span<const u64> handles, u64 depth) {
    of(s).set_targets(list, handles, depth);
  };
  h.draw_draw = [](RecordState* s, const HostList* list, u32 vertices, u32 instances, u32 first, u32 first_instance) {
    draw::draw(of(s), list, vertices, instances, first, first_instance);
  };
  h.draw_draw_indexed = [](RecordState* s, const HostList* list, u32 indices, u32 instances, u32 first, i32 base,
                           u32 first_instance) {
    draw::draw_indexed(of(s), list, indices, instances, first, base, first_instance);
  };
  h.draw_dispatch = [](RecordState* s, const HostList* list, u32 x, u32 y, u32 z, bool threads) {
    draw::dispatch(of(s), list, x, y, z, threads);
  };
  h.draw_dispatch_mesh = [](RecordState* s, const HostList* list, u32 x) { draw::dispatch_mesh(of(s), list, x); };
  h.draw_execute_indirect = [](RecordState* s, const HostList* list, u32 kind, u32 stride, u32 max, u64 arguments,
                               std::optional<u64> count) {
    return draw::execute_indirect(of(s), list, kind, stride, max, arguments, count);
  };
  h.draw_queried = [](RecordState* s, const HostList* list, bool ran) { draw::queried(of_const(s), list, ran); };
  list::set_list_hooks(h);

  queue::QueueHooks q = queue::queue_hooks();
  q.draw_drawn = [] { return drawn(); };
  queue::set_queue_hooks(q);

  descriptor::DescriptorHooks d = descriptor::descriptor_hooks();
  d.draw_forget_heap = [](const descriptor::host::HostHeap* heap) { forget_heap(heap); };
  descriptor::set_descriptor_hooks(d);
}

}  // namespace larp::gpu::draw
