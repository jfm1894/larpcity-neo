// cardzones.rs in the tables that ask it (cardzones_install.cpp, gpu-mods-c-4): install() sets cardzones' entries
// of host_list's, draw's, list's, hudless's, descriptor stage's, framewaits' and heapfeed's tables and keeps their
// others. Wiring only (the module is refdiffed as gpu-cardzones-sums and gpu-cardzones-list). Every table is put
// back (framewaits' to none: it has no other entry and no getter).
#include "larp/gpu/cardzones.h"

#include "check.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/framewaits.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/hudless.h"
#include "larp/gpu/list.h"

using namespace larp;
namespace cz = larp::gpu::cardzones;
namespace ls = larp::gpu::list;

#define CK(...) CHECK((__VA_ARGS__))

TEST(gpu_cardzones_install_fills_its_entries) {
  const gpu::host::HostListCalls calls_saved = gpu::host::host_list_calls();
  const gpu::draw::DrawHooks draw_saved = gpu::draw::draw_hooks();
  const ls::ListHooks list_saved = ls::list_hooks();
  const gpu::hudless::HudlessHooks hudless_saved = gpu::hudless::hudless_hooks();
  const gpu::descriptor::stage::StageHooks stage_saved = gpu::descriptor::stage::stage_hooks();
  const gpu::heapfeed::HeapfeedHooks heapfeed_saved = gpu::heapfeed::heapfeed_hooks();
  {
    // Others' entries stay.
    gpu::draw::DrawHooks d = draw_saved;
    d.rt_pool = [] { return std::optional<u64>(7); };
    gpu::draw::set_draw_hooks(d);
  }
  cz::install();
  const gpu::host::HostListCalls& c = gpu::host::host_list_calls();
  CK(c.cardzones_own != nullptr && c.cardzones_close != nullptr && c.zones_reset != nullptr);
  CK(c.cardzones_layer != nullptr && c.cardzones_layer_close != nullptr);
  const gpu::draw::DrawHooks& d = gpu::draw::draw_hooks();
  CK(d.cardzones_own_start != nullptr && d.cardzones_mark != nullptr && d.cardzones_pipeline != nullptr);
  CK(d.cardzones_draws_by_pipeline != nullptr && d.cardzones_draws_by_pipeline() == cz::draws_by_pipeline());
  CK(d.rt_pool != nullptr && d.rt_pool() == std::optional<u64>(7));
  CK(ls::list_hooks().cardzones_own_start != nullptr);
  CK(gpu::hudless::hudless_hooks().cardzones_own != nullptr);
  const gpu::descriptor::stage::StageHooks& s = gpu::descriptor::stage::stage_hooks();
  CK(s.cardzones_times != nullptr && s.cardzones_times() == cz::times());
  const gpu::heapfeed::HeapfeedHooks h = gpu::heapfeed::heapfeed_hooks();
  CK(h.cardzones_times != nullptr && h.cardzones_times() == cz::times());
  {
    // A list's marks reset through the table (nothing to reset with the sums off).
    ls::HostList hl;
    c.zones_reset(hl);
    CK(hl.zones.key.load() == 0);
  }
  gpu::host::set_host_list_calls(calls_saved);
  gpu::draw::set_draw_hooks(draw_saved);
  ls::set_list_hooks(list_saved);
  gpu::hudless::set_hudless_hooks(hudless_saved);
  gpu::descriptor::stage::set_stage_hooks(stage_saved);
  gpu::heapfeed::set_heapfeed_hooks(heapfeed_saved);
  gpu::framewaits::set_framewaits_hooks(gpu::framewaits::FramewaitsHooks{});
}
