// draw.rs's place in the tables of the modules that ask it (gpu-draw-9d):
// draw::install fills ListHooks' 29 draw_* entries, QueueHooks::draw_drawn
// and DescriptorHooks::draw_forget_heap and keeps every other entry; a list's
// state made, set and dropped through the hooks. The tables are put back
// after.
#include "check.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/list.h"
#include "larp/gpu/queue.h"

using namespace larp;
namespace dr = larp::gpu::draw;
namespace gl = larp::gpu::list;
namespace gq = larp::gpu::queue;
namespace gd = larp::gpu::descriptor;

#define CK(...) CHECK((__VA_ARGS__))

TEST(draw_install_fills_its_entries_alone) {
  const gl::ListHooks lists = gl::list_hooks();
  const gq::QueueHooks queues = gq::queue_hooks();
  const gd::DescriptorHooks descriptors = gd::descriptor_hooks();
  gl::ListHooks l = lists;
  l.query_begin = [](const gl::HostList*, gl::This, u32, u32) {};
  l.draw_queried = nullptr;
  gl::set_list_hooks(l);
  gq::QueueHooks q = queues;
  q.stall_idle = [](bool) {};
  gq::set_queue_hooks(q);
  gd::DescriptorHooks d = descriptors;
  d.memory_forget_heap = [](const gd::host::HostHeap*) {};
  gd::set_descriptor_hooks(d);

  dr::install();
  const gl::ListHooks h = gl::list_hooks();
  CK(h.query_begin == l.query_begin);
  CK(gq::queue_hooks().stall_idle == q.stall_idle);
  CK(gd::descriptor_hooks().memory_forget_heap == d.memory_forget_heap);
  CK(h.draw_state_new != nullptr && h.draw_state_drop != nullptr && h.draw_set_pipeline != nullptr);
  CK(h.draw_tables_done != nullptr && h.draw_clear != nullptr && h.draw_replay != nullptr && h.draw_reset != nullptr);
  CK(h.draw_upload_block != nullptr && h.draw_set_topology != nullptr && h.draw_set_viewports != nullptr);
  CK(h.draw_set_scissors != nullptr && h.draw_set_blend_factor != nullptr && h.draw_set_stencil_ref != nullptr);
  CK(h.draw_set_depth_bounds != nullptr && h.draw_set_quad_mask != nullptr && h.draw_set_heaps != nullptr);
  CK(h.draw_set_table != nullptr && h.draw_set_constants != nullptr && h.draw_set_view != nullptr);
  CK(h.draw_set_index_buffer != nullptr && h.draw_clear_vertex_buffers != nullptr);
  CK(h.draw_set_vertex_buffers != nullptr && h.draw_set_targets != nullptr && h.draw_draw != nullptr);
  CK(h.draw_draw_indexed != nullptr && h.draw_dispatch != nullptr && h.draw_dispatch_mesh != nullptr);
  CK(h.draw_execute_indirect != nullptr && h.draw_queried != nullptr);
  REQUIRE(gq::queue_hooks().draw_drawn != nullptr);
  CK(gq::queue_hooks().draw_drawn() == dr::drawn());
  CK(gd::descriptor_hooks().draw_forget_heap != nullptr);

  // A list's state through the hooks: an upload block it was told of.
  gl::RecordState* s = h.draw_state_new();
  REQUIRE(s != nullptr);
  h.draw_upload_block(s, 0x1000, 0x100);
  CK(reinterpret_cast<const dr::State*>(s)->in_upload_block(0x1000));
  h.draw_set_quad_mask(s, 5);
  h.draw_clear(s);
  h.draw_state_drop(s);

  gl::set_list_hooks(lists);
  gq::set_queue_hooks(queues);
  gd::set_descriptor_hooks(descriptors);
}
