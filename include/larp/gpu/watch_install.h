// watch.rs in the running program (watch-4, watch_win.cpp, Windows): WatchCalls' real entries, watch.rs's entries
// in the tables that ask it, and the runtime's (hle::GpuHooks) for the switch-on. watch::install() (gpu/watch.h)
// sets the first two.
#pragma once

#include "larp/gpu/watch.h"

namespace larp::hle {
struct GpuHooks;
}

namespace larp::gpu::watch {

// GetWriteWatch, VirtualQuery, VirtualProtect, the handlers registered ahead of the others, finals, texevents,
// bufobj, heapfeed, titleviews (aliases_of_block/_range, views_gone), on_wine, a steady clock, LARP_GUARD_HOT, the log.
[[nodiscard]] WatchCalls real_watch_calls();
// draw's title_memory_reading/_read_done, host_memory's watch_writing/_written, shadow's copy writes, asked,
// opening and our_write, safecopy's title_memory_reading_now/_read_done and read_only_why.
void fill_hooks();
// The runtime's: kernel_write_begins/kernel_wrote, title_memory_reading/_read_done, _remapping/_remapping_done,
// _remapped, _view_again, and titleviews.rs's title_memory_view.
void fill_gpu_hooks(hle::GpuHooks& hooks);

}  // namespace larp::gpu::watch
