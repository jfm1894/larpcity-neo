// sparse.rs in the running program (sparse-2, sparse_win.cpp, Windows): SparseCalls' real entries and sparse.rs's
// entries in pieces.rs's table. Host::tiles_send and Host::geometry_tiles_sent (host.rs's submission) are not ported
// yet: their SparseCalls entries are left as they are, for the host's port to set (send() runs nothing without them).
#pragma once

#include "larp/gpu/sparse.h"

namespace larp::gpu::sparse {

// host::host, the host device's tier query and CreateReservedResource, std::env::var, host::on_wine,
// larp_core::switch::on, heaps::tiles (kind Card), host::now_us, host::retire, the queue's UpdateTileMappings.
[[nodiscard]] SparseCalls real_sparse_calls();
// Sets SparseCalls' real entries (keeping tiles_send, geometry_tiles_sent and log as they are) and fills PiecesCalls'
// sparse_new / sparse_whole / sparse_span / sparse_resource (the table read first). Not called at run time yet.
void install();

}  // namespace larp::gpu::sparse
