// The real RecordCalls (gpu-host-g3; query_record.h): the host list's OnList (HostList::queries), the chunks of
// host slots (query.rs 371-418's chunk(): a query heap and a mapped read-back buffer on the Host's device, counted
// in hostmem's ReadBack pool and named), the list's query commands and deferred writes, query.h's occlusion.
// fill_query_hooks() puts query_record.h's functions into list.rs's, draw.rs's and the host list's tables.
#include "larp/gpu/query_record.h"

#include <windows.h>
#include <d3d12.h>

#include <format>
#include <mutex>
#include <utility>

#include "larp/core/log.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/list.h"

namespace larp::gpu::query {

namespace {

std::shared_ptr<void> held(void* object) {
  return std::shared_ptr<void>(object, [](void* p) { host::device_calls().release(p); });
}

std::optional<Chunk> real_chunk() {
  host::Host* const h = host::host();
  if (h == nullptr || h->device == nullptr) return std::nullopt;
  ID3D12Device* const device = h->device;
  ID3D12QueryHeap* heap = nullptr;
  ID3D12Resource* back = nullptr;
  void* data = nullptr;
  D3D12_HEAP_PROPERTIES readback{};
  readback.Type = D3D12_HEAP_TYPE_READBACK;
  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = u64{kChunk} * 8;
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc = DXGI_SAMPLE_DESC{1, 0};
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  const D3D12_QUERY_HEAP_DESC heap_desc{D3D12_QUERY_HEAP_TYPE_OCCLUSION, kChunk, 0};
  // A read-back buffer stays mapped (it is read only after the lists that resolve into it have run).
  HRESULT hr = device->CreateQueryHeap(&heap_desc, __uuidof(ID3D12QueryHeap), reinterpret_cast<void**>(&heap));
  if (SUCCEEDED(hr)) {
    hr = device->CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST,
                                         nullptr, __uuidof(ID3D12Resource), reinterpret_cast<void**>(&back));
  }
  if (SUCCEEDED(hr)) hr = back->Map(0, nullptr, &data);
  if (FAILED(hr)) {
    if (back != nullptr) back->Release();
    if (heap != nullptr) heap->Release();
    static std::once_flag once;
    std::call_once(once, [hr] {
      log_text(Level::Warn, "larp_gpu::query",
               std::format("occlusion queries: no host query heap, the title's queries answer a million samples "
                           "error={:#010x}",
                           static_cast<u32>(hr)));
    });
    return std::nullopt;
  }
  hostmem::committed(hostmem::Pool::ReadBack, readback, back);
  host::name(back, [] { return std::string("host occlusion query results"); });
  return Chunk{held(heap), held(back), static_cast<const u64*>(data)};
}

ID3D12GraphicsCommandList* commands(const HostList* list) { return list->list; }

}  // namespace

RecordCalls real_record_calls() noexcept {
  RecordCalls c;
  c.on_list = [](const HostList* list) -> const OnList& { return list->queries; };
  c.make_chunk = real_chunk;
  c.begin_query = [](const HostList* list, void* heap, u32 slot) {
    commands(list)->BeginQuery(static_cast<ID3D12QueryHeap*>(heap), D3D12_QUERY_TYPE_OCCLUSION, slot);
  };
  c.end_query = [](const HostList* list, void* heap, u32 slot) {
    commands(list)->EndQuery(static_cast<ID3D12QueryHeap*>(heap), D3D12_QUERY_TYPE_OCCLUSION, slot);
  };
  c.resolve = [](const HostList* list, void* heap, u32 n, void* back) {
    commands(list)->ResolveQueryData(static_cast<ID3D12QueryHeap*>(heap), D3D12_QUERY_TYPE_OCCLUSION, 0, n,
                                     static_cast<ID3D12Resource*>(back), 0);
  };
  c.defer_write = [](const HostList* list, u8* dst, queue::Written what, usize bytes) {
    list->defer_write(dst, what, bytes);
  };
  c.occlusion = [](This heap, u32 index) { return occlusion(heap, index); };
  return c;
}

void fill_query_hooks() noexcept {
  list::ListHooks l = list::list_hooks();
  l.query_begin = [](const HostList* list, This heap, u32 kind, u32 index) { begin(list, heap, kind, index); };
  l.query_end = [](const HostList* list, This heap, u32 kind, u32 index) { end(list, heap, kind, index); };
  // The open queries boxed for the continuing list's take_over (null: none open).
  l.query_hand_over = [](const HostList* list) -> void* {
    std::vector<Open> open = hand_over(list);
    if (open.empty()) return nullptr;
    return new std::vector<Open>(std::move(open));
  };
  l.query_take_over = [](const HostList* list, void* open) {
    if (open == nullptr) return;
    std::unique_ptr<std::vector<Open>> boxed(static_cast<std::vector<Open>*>(open));
    take_over(list, std::move(*boxed));
  };
  l.host_list_hold_answers = [](const HostList* list, std::shared_ptr<Answers> answers) {
    list->queries.hold(std::move(answers));
  };
  list::set_list_hooks(l);

  draw::DrawHooks d = draw::draw_hooks();
  d.host_list_queries_open = [](const HostList* list) { return list->queries.open(); };
  d.query_drawn = [](const HostList* list, bool ran) { drawn(list, ran); };
  draw::set_draw_hooks(d);

  host::HostListCalls h = host::host_list_calls();
  h.queries_has_work = [](const HostList& list) { return list.queries.has_work(); };
  h.query_outside = [](const HostList& list, const std::function<void()>& work) { outside(&list, work); };
  h.query_close = [](const HostList& list) { close(&list); };
  h.query_reset = [](const HostList& list) { reset(&list); };
  host::set_host_list_calls(h);
}

}  // namespace larp::gpu::query
