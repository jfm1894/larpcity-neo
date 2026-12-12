// tablefill.rs in the tables that ask it (Windows): see gpu/tablefill.h install().
#include <optional>
#include <vector>

#include "larp/gpu/cardzones.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/draw_lists.h"
#include "larp/gpu/tablefill.h"

namespace larp::gpu::tablefill {

void install() {
  draw::DrawHooks d = draw::draw_hooks();
  d.tablefill_add = [](u32 counter, u64 by) {
    if (counter < kCounts) add(static_cast<N>(counter), by);
  };
  d.tablefill_noted = [](u64 handle) { return noted(handle); };
  d.tablefill_unfilled = [](u64 handle) { return unfilled(handle); };
  draw::set_draw_hooks(d);

  draw::ListsHooks l = draw::lists_hooks();
  l.tablefill_writes = [](u32 i) { return writes(i); };
  l.tablefill_entries = [](const Described& described, std::vector<u32>& out) { return entries(described, out); };
  draw::set_lists_hooks(l);

  descriptor::DescriptorHooks h = descriptor::descriptor_hooks();
  h.tablefill_written = [](u64 dst, u64 len) { written(dst, len); };
  descriptor::set_descriptor_hooks(h);

  cardzones::CardzonesCalls c = cardzones::cardzones_calls();
  c.tablefill_report = [](f64 frames) { report(frames); };
  cardzones::set_cardzones_calls(c);
}

}  // namespace larp::gpu::tablefill
