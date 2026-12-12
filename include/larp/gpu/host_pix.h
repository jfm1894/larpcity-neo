// host.rs's PIX events on the host queues (larp-gpu at 06c7b857, gpu-host-17c; host.rs 10241-10306):
// queue_pix_begin_event, queue_pix_end_event and queue_pix_drop_owner, each on the stack of open scopes of the host
// queue of the title queue's kind (pix_events.h), under that queue's lock (Host::pix_queue_events).
// fill_pix_hooks() points queue.h's QueueHooks host_queue_pix_set_marker (17a's), _begin_event, _end_event and
// _drop_owner at them; only host-21 calls it.
//
// Differences from the Rust: the stacks are not in the Host (host.h keeps only the locks): one per host queue in a
// static, there being one Host per process (the Rust's Mutex<QueueEventStack> per queue in the Host); BeginEvent and
// EndEvent are `PixQueueCalls` entries. The UTF-16 text is pix::with_utf16_nul's (as 17a's set_marker).
//
// Include it after shadow_copy.h and shadow_lookup.h: the <windows.h> host headers bring defines `small`.
#pragma once

#include <span>
#include <string_view>

#include "larp/core/base.h"
#include "larp/gpu/host.h"
#include "larp/gpu/pix.h"
#include "larp/gpu/pix_events.h"

namespace larp::gpu::host {

// What the functions here call outside host_pix.cpp. Unset: the real ones (host_pix_win.cpp).
struct PixQueueCalls {
  // queue.BeginEvent(pix METADATA_UNICODE, the UTF-16 name and its NUL) and queue.EndEvent().
  void (*begin_event)(void* queue, std::span<const char16_t> wide) = nullptr;
  void (*end_event)(void* queue) = nullptr;
};
[[nodiscard]] const PixQueueCalls& pix_queue_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_pix_queue_calls(const PixQueueCalls& calls) noexcept;
[[nodiscard]] PixQueueCalls real_pix_queue_calls() noexcept;

// Host::queue_pix_begin_event: a PIX BeginEvent `name` on the host queue of title queue kind `kind` for title queue
// `owner`, tracked on that queue's stack (or counted as an overflow, or dropped).
pix::BeginOutcome queue_pix_begin_event(Host& host, u32 kind, u64 owner, std::string_view name);
// Host::queue_pix_end_event: closes `owner`'s newest scope there (an overflow first).
void queue_pix_end_event(Host& host, u32 kind, u64 owner);
// Host::queue_pix_drop_owner: `owner`'s overflow forgotten and its scopes there closed, the others' kept.
void queue_pix_drop_owner(Host& host, u32 kind, u64 owner);

// The stack of host queue `queue` (take Host::pix_queue_events[queue] first).
[[nodiscard]] pix::QueueEventStack& queue_pix_events(usize queue) noexcept;

// Points QueueHooks host_queue_pix_set_marker (host_order.h's), host_queue_pix_begin_event, _end_event and
// _drop_owner (the last of the host if one has been made) at these, keeping every other entry. Only host-21 calls it.
void fill_pix_hooks() noexcept;

namespace detail {
// Tests, refdiff: both stacks emptied.
void reset_queue_pix_for_tests() noexcept;
}  // namespace detail

}  // namespace larp::gpu::host
