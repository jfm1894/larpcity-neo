// host.rs's submission path put in its callers' tables (gpu-host-18c): the fills of gpu-host-17a, 17b, 17c, 18a and
// 18b, and the entries other steps left for those steps' functions. Called by gpu::switch_on() behind host.rs's other
// fills; each table is read first and its other entries kept.
#pragma once

namespace larp::gpu::host {

// fill_order_hooks, fill_execute_hooks, fill_pix_hooks, fill_removal_hooks, fill_submit_hooks; then
// SendCalls graphics_send/copies_behind_tiles (17a's); RelayCalls::own_pair (15a's); SparseCalls
// tiles_send/geometry_tiles_sent (17a's, on the host); rt's ReadyCalls new_list, list4, keep, close and execute
// (make_empty_tlas's list: Host::new_list, HostList::keep, close, Host::execute; the HostRef is the HostList); draw's
// DrawHooks host_rtv/host_dsv (18a's rtv and dsv, the six words being the D3D12 view description's).
void fill_submission_hooks() noexcept;

}  // namespace larp::gpu::host
