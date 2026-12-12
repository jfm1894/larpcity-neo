// rt.rs's map: the real MapCalls (gpu/rt_map.h): the host list's first/hold/defer_write, Ready, a span's chunks,
// host::retire.
#include "larp/gpu/rt_map.h"

#include <windows.h>
#include <d3d12.h>

#include <memory>
#include <utility>

#include "larp/gpu/host_list.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/sparse.h"

namespace larp::gpu::rt {

MapCalls real_map_calls() noexcept {
  MapCalls c;
  c.made = [] { return rt::made(); };
  c.first = [](const list::HostList* list, usize id) { return list->first(id); };
  c.hold = [](const list::HostList* list, std::shared_ptr<void> thing) { list->hold(std::move(thing)); };
  c.defer_write_mapped = [](const list::HostList* list, u8* to, usize at, usize bytes) {
    list->defer_write(to, queue::Written{queue::Written::Kind::Mapped, static_cast<u64>(at)}, bytes);
  };
  c.span_chunks = [](const Held& span) { return static_cast<const sparse::Span*>(span.get())->chunks(); };
  c.retire_shown = [](Shown shown) { host::retire(std::move(shown)); };
  return c;
}

}  // namespace larp::gpu::rt
