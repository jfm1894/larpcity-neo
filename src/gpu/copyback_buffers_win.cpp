// copyback/buffers.rs's calls outside itself (copyback.h CopybackCalls): the real ones.
#include <windows.h>
#include <d3d12.h>

#include <cstring>

#include "larp/core/log.h"
#include "larp/gpu/copyback.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/list.h"
#include "larp/gpu/object.h"

namespace larp::gpu::copyback {

namespace {

resource::This as_this(usize resource) noexcept { return reinterpret_cast<resource::This>(resource); }

// A reference of a buffer, let go (Release) where host::retire drops it.
struct Held {
  ID3D12Resource* p = nullptr;
  explicit Held(ID3D12Resource* r) noexcept : p(r) {}
  Held(Held&& o) noexcept : p(std::exchange(o.p, nullptr)) {}
  Held& operator=(Held&&) = delete;
  Held(const Held&) = delete;
  ~Held() {
    if (p != nullptr) p->Release();
  }
};

D3D12_HEAP_PROPERTIES readback_heap() noexcept {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_READBACK;
  return heap;
}

}  // namespace

CopybackCalls real_copyback_calls() noexcept {
  CopybackCalls c;
  c.is_resource = [](usize r) { return resource::is_resource(as_this(r)); };
  c.texture = [](usize r) -> std::optional<TextureFacts> {
    const auto memory = resource::texture_memory(as_this(r));
    if (!memory) return std::nullopt;
    const resource::ResourceDesc& desc = memory->second;
    TextureFacts facts{desc.flags, desc.sample_count, std::nullopt};
    if (const auto texture = resource::texture_layout(desc);
        texture && !texture->planes.empty() && !texture->planes.front().layout.mips.empty()) {
      const auto& plane = texture->planes.front();
      facts.console = std::pair<bool, u64>(plane.layout.desc.swizzle.value == 0,
                                           u64{plane.layout.mips.front().pitch} * u64{plane.layout.desc.element_bytes});
    }
    return facts;
  };
  c.host_copy_made = [](usize r) { return resource::host_copy_made(as_this(r)); };
  c.host_copy = [](usize r) { return resource::host_copy(as_this(r)); };
  c.title_fills = [](usize r) { return resource::title_fills(as_this(r)); };
  c.host_wrote = [](usize r) { return resource::host_wrote(as_this(r)); };
  c.host_present = [] { return host::host() != nullptr; };
  c.shape = [](const resource::HostTexture& copy) {
    const D3D12_RESOURCE_DESC d = copy.texture->GetDesc();
    return CopyShape{d.MipLevels, d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D, d.DepthOrArraySize};
  };
  c.footprints = [](const resource::HostTexture& copy, u32 sub) {
    Footprints f;
    const host::Host* const h = host::host();
    if (h == nullptr || h->device == nullptr) return f;
    const D3D12_RESOURCE_DESC d = copy.texture->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    UINT rows = 0;
    UINT64 total = 0;
    h->device->GetCopyableFootprints(&d, sub, 1, 0, &fp, &rows, nullptr, &total);
    static_assert(sizeof(fp) == sizeof(resource::PlacedFootprint));
    std::memcpy(&f.footprint, &fp, sizeof(fp));
    f.rows = rows;
    f.total = total;
    return f;
  };
  c.create_readback = [](u64 size) -> ID3D12Resource* {
    const host::Host* const h = host::host();
    if (h == nullptr || h->device == nullptr) return nullptr;
    const D3D12_HEAP_PROPERTIES heap = readback_heap();
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size > 0 ? size : 1;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* buffer = nullptr;
    if (FAILED(h->device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST,
                                                  nullptr, IID_PPV_ARGS(&buffer))))
      return nullptr;
    return buffer;
  };
  c.map = [](ID3D12Resource* buffer) -> u8* {
    void* data = nullptr;
    if (FAILED(buffer->Map(0, nullptr, &data))) return nullptr;
    return static_cast<u8*>(data);
  };
  c.zero = [](u8* data, usize size) { std::memset(data, 0, size); };
  c.committed = [](ID3D12Resource* buffer) {
    hostmem::committed(hostmem::Pool::ReadBack, readback_heap(), buffer);
  };
  c.add_ref = [](ID3D12Resource* buffer) { buffer->AddRef(); };
  c.release = [](ID3D12Resource* buffer) { buffer->Release(); };
  c.retire = [](ID3D12Resource* buffer) { host::retire(Held(buffer)); };
  c.copy_region = [](ID3D12GraphicsCommandList* list, ID3D12Resource* buffer, const resource::PlacedFootprint& footprint,
                     ID3D12Resource* texture) {
    D3D12_TEXTURE_COPY_LOCATION dst{};
    dst.pResource = buffer;
    dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    std::memcpy(&dst.PlacedFootprint, &footprint, sizeof(footprint));
    D3D12_TEXTURE_COPY_LOCATION src{};
    src.pResource = texture;
    src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src.SubresourceIndex = 0;
    list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
  };
  c.frame_current = [] { return frame::current(); };
  c.copy_into_block = [](usize list, usize resource, u32 subresource, ID3D12Resource* buffer,
                         const resource::PlacedFootprint& footprint) {
    return list::copy_into_block(as_this(list), as_this(resource), subresource, buffer, footprint);
  };
  c.warn = [](std::string_view text) { log_text(Level::Warn, "larp_gpu::copyback::buffers", text); };
  c.debug = [](std::string_view text) { log_text(Level::Debug, "larp_gpu::copyback::buffers", text); };
  return c;
}

}  // namespace larp::gpu::copyback
