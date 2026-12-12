// The real MemoryCalls (gpu-host-g6; memory.h): the Host's shared and card-mapped buffers (held as references given
// back through DeviceCalls::release), host_buffers.h's name, the log, frame::current, pieces::holds,
// texture::committed, shadow::find and the copies' refreshes and declared writes, the host list's first sights and
// holds, the host view heap's raw views, host::retire. fill_memory_hooks() puts memory.h's functions into draw's,
// shadow's and descriptor's tables.
#include "larp/gpu/memory.h"
// Before windows.h (its `near` macro).
#include "larp/gpu/shadow_lookup.h"

#include <windows.h>
#include <d3d12.h>

#include <string>
#include <utility>

#include "larp/core/log.h"
#include "larp/gpu/bufobj.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/pieces.h"
#include "larp/gpu/texture.h"

namespace larp::gpu::memory {

namespace {

// The caller's reference to a host buffer, given back through DeviceCalls::release with the last holder.
std::optional<Mapped> adopt(const std::optional<host::MappedBuffer>& made) {
  if (!made || made->buffer == nullptr) return std::nullopt;
  return Mapped{std::shared_ptr<void>(made->buffer, [](void* p) { host::device_calls().release(p); }), made->data};
}

}  // namespace

MemoryCalls real_memory_calls() noexcept {
  MemoryCalls c;
  c.has_host = [] { return host::host() != nullptr; };
  c.shared_buffer = [](u64 bytes) -> std::optional<Mapped> {
    host::Host* h = host::host();
    if (h == nullptr) return std::nullopt;
    return adopt(h->shared_buffer(hostmem::Pool::Bind, bytes));
  };
  c.card_mapped_buffer = [](u64 bytes) -> std::optional<Mapped> {
    host::Host* h = host::host();
    if (h == nullptr) return std::nullopt;
    return adopt(h->card_mapped_buffer(hostmem::Pool::Bind, bytes));
  };
  c.name = [](ID3D12Resource* buffer, const std::string& text) { host::name(buffer, [&text] { return text; }); };
  c.gpu_address = [](ID3D12Resource* buffer) -> u64 { return buffer->GetGPUVirtualAddress(); };
  c.say = [](Level level, const std::string& text) {
    log_text(level == Level::Warn ? larp::Level::Warn : larp::Level::Debug, "larp_gpu::memory", text);
  };
  c.frame = [] { return frame::current(); };
  c.pieces_holds = [](u64 at, u64 len) { return pieces::holds(at, len); };
  c.committed = [](u64 at, u64 len) {
    return texture::committed(reinterpret_cast<const u8*>(static_cast<usize>(at)), static_cast<usize>(len));
  };
  c.find = [](u64 address, u64 len) { return shadow::find(address, len); };
  c.writable = [](const ShadowRef& copy) {
    auto* const buffer = static_cast<ID3D12Resource*>(copy->buffer.get());
    if (buffer == nullptr) return false;
    const D3D12_RESOURCE_DESC desc = buffer->GetDesc();
    return (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
  };
  c.uploaded = [](const ShadowRef& copy) { return copy->is_uploaded(); };
  // Ask::sizeless(Who::RtWhole): askwhy is diagnostics only, the ask is 0 outside it.
  c.refresh = [](const ShadowRef& copy, const HostList* list, u64 address, u64 len) {
    Shadow::refresh(copy, const_cast<void*>(static_cast<const void*>(list)), address, len, 0);
  };
  c.gpu_writes = [](const ShadowRef& copy, const HostList* list, u64 address, u64 len) {
    Shadow::gpu_writes(copy, const_cast<void*>(static_cast<const void*>(list)), address, len);
  };
  c.directory_declared = [] { bufobj::directory_declared(); };
  c.retire = [](ShadowRef copy) { host::retire(std::move(copy)); };
  c.first_use = [](const HostList* list, usize key) { return list->first_use(key); };
  c.keep = [](const HostList* list, ID3D12Resource* object) { list->keep_resource(object); };
  c.dynamic = [](const HostHeap* heap, u32 n) { return heap->dynamic(n); };
  c.null_raw_uav_at = [](const HostHeap* heap, u32 index) { heap->null_raw_uav_at(index); };
  c.raw_uav_at = [](const HostHeap* heap, u32 index, ID3D12Resource* buffer, u64 offset, u64 len) {
    heap->raw_uav_at(index, buffer, offset, len);
  };
  return c;
}

void fill_memory_hooks() noexcept {
  // draw.rs's memory_ready: the host heap of the bound view heap (none where it has none), then memory::ready.
  draw::DrawHooks d = draw::draw_hooks();
  d.memory_ready = [](const HostList* list, usize heap, std::span<const u64> addresses, std::span<const u32> constants,
                      bool writes) -> std::optional<draw::MemoryReady> {
    const HostHeap* host_heap = descriptor::host_heap(descriptor::heap_of(reinterpret_cast<object::This>(heap)));
    if (host_heap == nullptr) return std::nullopt;
    const std::optional<Ready> r = ready(list, host_heap, addresses, constants, writes);
    if (!r) return std::nullopt;
    return draw::MemoryReady{r->directory, r->faults, r->base};
  };
  draw::set_draw_hooks(d);

  shadow::LookupHooks l = shadow::lookup_hooks();
  l.memory_held = [] { return held(); };
  shadow::set_lookup_hooks(l);

  descriptor::DescriptorHooks h = descriptor::descriptor_hooks();
  h.memory_forget_heap = [](const HostHeap* heap) { forget_heap(heap); };
  descriptor::set_descriptor_hooks(h);
}

}  // namespace larp::gpu::memory
