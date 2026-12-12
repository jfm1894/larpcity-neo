// host_pix.h's real calls (the host queues' BeginEvent/EndEvent) and fill_pix_hooks().
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_pix.h"

#include <d3d12.h>

#include "larp/gpu/host_order.h"
#include "larp/gpu/queue.h"

namespace larp::gpu::host {

namespace {
constexpr UINT kMetadataUnicode = 0;  // pix::METADATA_UNICODE
ID3D12CommandQueue* q(void* queue) { return static_cast<ID3D12CommandQueue*>(queue); }
}  // namespace

PixQueueCalls real_pix_queue_calls() noexcept {
  PixQueueCalls r;
  r.begin_event = [](void* queue, std::span<const char16_t> wide) {
    q(queue)->BeginEvent(kMetadataUnicode, wide.data(), static_cast<UINT>(wide.size() * 2));
  };
  r.end_event = [](void* queue) { q(queue)->EndEvent(); };
  return r;
}

void fill_pix_hooks() noexcept {
  queue::QueueHooks h = queue::queue_hooks();
  h.host_queue_pix_set_marker = [](u32 kind, std::string_view name) {
    if (Host* host_ = host()) queue_pix_set_marker(*host_, kind, name);
  };
  h.host_queue_pix_begin_event = [](u32 kind, u64 owner, std::string_view name) {
    Host* host_ = host();
    return host_ != nullptr ? queue_pix_begin_event(*host_, kind, owner, name) : pix::BeginOutcome::Dropped;
  };
  h.host_queue_pix_end_event = [](u32 kind, u64 owner) {
    if (Host* host_ = host()) queue_pix_end_event(*host_, kind, owner);
  };
  h.host_queue_pix_drop_owner = [](u32 kind, u64 owner) {
    if (Host* host_ = host_if_initialized()) queue_pix_drop_owner(*host_, kind, owner);
  };
  queue::set_queue_hooks(h);
}

}  // namespace larp::gpu::host
