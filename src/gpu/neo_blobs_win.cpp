// neo/blobs.rs's SetThreadPriority on the writer's own thread.
#include <windows.h>

#include "larp/gpu/neo_blobs.h"

namespace larp::gpu::neo::blobs {
namespace {

void real_set_priority(bool normal) {
  (void)SetThreadPriority(GetCurrentThread(), normal ? THREAD_PRIORITY_NORMAL : THREAD_PRIORITY_BELOW_NORMAL);
}

}  // namespace

void install() {
  BlobsCalls c = blobs_calls();
  c.set_priority = &real_set_priority;
  set_blobs_calls(c);
}

}  // namespace larp::gpu::neo::blobs
