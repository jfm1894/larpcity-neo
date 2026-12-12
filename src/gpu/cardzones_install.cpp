// cardzones.rs in the tables that ask it (gpu-mods-c-4): install() sets cardzones' entries of host_list's
// HostListCalls, draw's, list's, hudless's, descriptor stage's, framewaits' and heapfeed's tables and keeps their
// others (each table read, its entries set, put back).
#include <string>

#include "larp/gpu/cardzones.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/framewaits.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/hudless.h"
#include "larp/gpu/list.h"
#include "larp/gpu/pipeline.h"

namespace larp::gpu::cardzones {

void install() noexcept {
  {
    host::HostListCalls c = host::host_list_calls();
    c.cardzones_own = [](const list::HostList& l, const char* what) { own(l, what); };
    c.cardzones_close = [](const list::HostList& l) { close(l); };
    c.zones_reset = [](const list::HostList& l) { l.zones.reset(); };
    c.cardzones_layer = [](ID3D12GraphicsCommandList* l, bool ahead, const char* name) { layer(l, ahead, name); };
    c.cardzones_layer_close = [](ID3D12GraphicsCommandList* l) { layer_close(l); };
    host::set_host_list_calls(c);
  }
  {
    draw::DrawHooks d = draw::draw_hooks();
    d.cardzones_own_start = [](const list::HostList* l) { own(*l, kStart); };
    d.cardzones_draws_by_pipeline = [] { return draws_by_pipeline(); };
    d.cardzones_mark = [](const list::HostList* l, u64 what, std::string (*name)(const void* context),
                          const void* context) { mark(*l, what, name, context); };
    d.cardzones_pipeline = [](const pipeline::HostPipeline& p) { return std::string(pipeline(p)); };
    draw::set_draw_hooks(d);
  }
  {
    list::ListHooks l = list::list_hooks();
    l.cardzones_own_start = [](const list::HostList* hl) { own(*hl, kStart); };
    list::set_list_hooks(l);
  }
  {
    hudless::HudlessHooks h = hudless::hudless_hooks();
    h.cardzones_own = [](const list::HostList* hl, const char* what) { own(*hl, what); };
    hudless::set_hudless_hooks(h);
  }
  {
    descriptor::stage::StageHooks s = descriptor::stage::stage_hooks();
    s.cardzones_times = [] { return times(); };
    descriptor::stage::set_stage_hooks(s);
  }
  {
    // framewaits' table is cardzones' entry alone.
    framewaits::FramewaitsHooks f;
    f.cardzones_times = [] { return times(); };
    framewaits::set_framewaits_hooks(f);
  }
  {
    heapfeed::HeapfeedHooks h = heapfeed::heapfeed_hooks();
    h.cardzones_times = [] { return times(); };
    heapfeed::set_heapfeed_hooks(h);
  }
}

}  // namespace larp::gpu::cardzones
