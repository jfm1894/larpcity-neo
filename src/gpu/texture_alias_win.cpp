// texture.rs's alias (gpu-mods-a-4): the real AliasCalls, over resource.rs, the host, its device and the list. See
// gpu/texture.h.
#include "larp/gpu/texture.h"

#include <cstring>
#include <format>
#include <string>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/list.h"

#include <windows.h>
#include <d3d12.h>

namespace larp::gpu::texture {

namespace {

constexpr const char* kModule = "larp_gpu::texture";

This as_this(usize resource) { return reinterpret_cast<This>(resource); }

static_assert(sizeof(resource::ResourceDesc) == sizeof(D3D12_RESOURCE_DESC));

D3D12_RESOURCE_DESC as_d3d(const resource::ResourceDesc& d) {
  D3D12_RESOURCE_DESC out;
  std::memcpy(&out, &d, sizeof out);
  return out;
}

D3D12_TEXTURE_COPY_LOCATION location(const CopyPlace& p) {
  D3D12_TEXTURE_COPY_LOCATION l{};
  l.pResource = p.resource;
  if (p.placed) {
    l.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    l.PlacedFootprint.Offset = p.at.offset;
    l.PlacedFootprint.Footprint.Format = static_cast<DXGI_FORMAT>(p.at.format);
    l.PlacedFootprint.Footprint.Width = p.at.width;
    l.PlacedFootprint.Footprint.Height = p.at.height;
    l.PlacedFootprint.Footprint.Depth = p.at.depth;
    l.PlacedFootprint.Footprint.RowPitch = p.at.row_pitch;
  } else {
    l.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    l.SubresourceIndex = p.index;
  }
  return l;
}

ID3D12Resource* real_host_resource(usize resource) { return resource::host_resource(as_this(resource)); }

bool real_host_present() { return host::host() != nullptr; }

resource::ResourceDesc real_desc(ID3D12Resource* resource) {
  const D3D12_RESOURCE_DESC d = resource->GetDesc();
  resource::ResourceDesc out;
  std::memcpy(&out, &d, sizeof out);
  return out;
}

void real_footprints(const resource::ResourceDesc& desc, u32 parts, Footprint* rows, u64* bytes) {
  host::Host* const h = host::host();
  if (h == nullptr || h->device == nullptr) return;
  const D3D12_RESOURCE_DESC d = as_d3d(desc);
  std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> layouts(parts);
  UINT64 total = 0;
  h->device->GetCopyableFootprints(&d, 0, parts, 0, layouts.data(), nullptr, nullptr, &total);
  for (u32 i = 0; i < parts; ++i) {
    const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& l = layouts[i];
    rows[i] = Footprint{l.Offset,           static_cast<u32>(l.Footprint.Format), l.Footprint.Width,
                        l.Footprint.Height, l.Footprint.Depth,                    l.Footprint.RowPitch};
  }
  *bytes = total;
}

ID3D12Resource* real_uav_buffer(u64 bytes) {
  host::Host* const h = host::host();
  return h != nullptr ? h->uav_buffer(hostmem::Pool::Textures, bytes) : nullptr;
}

void real_let_go(ID3D12Resource* buffer) { buffer->Release(); }

void real_name(ID3D12Resource* buffer, const std::string& text) {
  host::name(buffer, [&] { return text; });
}

void real_say(usize placed, usize source, const resource::ResourceDesc& from, u32 parts,
              const resource::ResourceDesc& to) {
  if (log_cap() < Level::Debug) return;
  log_text(Level::Debug, kModule,
           std::format("alias copies: a view placed in the memory of a texture the host writes, in another format, is "
                       "read from that texture by a copy on the host view={:#x} texture={:#x} width={} height={} "
                       "parts={} written_as={} read_as={}",
                       placed, source, from.width, from.height, parts, static_cast<i32>(from.format),
                       static_cast<i32>(to.format)));
}

bool real_first_use(const list::HostList* list, usize key) { return list->first_use(key); }

bool real_source_used(const list::HostList* list, usize source, u32 wanted) {
  const resource::Made side = resource::host_side(as_this(source));
  return side && list->uses(as_this(source), side.host, wanted);
}

void real_list_uses(const list::HostList* list, usize resource, u32 state) {
  list::uses(list, as_this(resource), state);
}

void real_barrier(const list::HostList* list, ID3D12Resource* buffer, u32 before, u32 after) {
  const D3D12_RESOURCE_BARRIER b = host::transition(host::Transition{buffer, before, after});
  list->list->ResourceBarrier(1, &b);
}

void real_copy(const list::HostList* list, const CopyPlace& dst, const CopyPlace& src) {
  const D3D12_TEXTURE_COPY_LOCATION to = location(dst);
  const D3D12_TEXTURE_COPY_LOCATION from = location(src);
  list->list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
}

void real_keep(const list::HostList* list, ID3D12Resource* buffer) { list->keep_resource(buffer); }

}  // namespace

AliasCalls real_alias_calls() noexcept {
  AliasCalls c;
  c.host_resource = &real_host_resource;
  c.host_present = &real_host_present;
  c.desc = &real_desc;
  c.footprints = &real_footprints;
  c.uav_buffer = &real_uav_buffer;
  c.let_go = &real_let_go;
  c.name = &real_name;
  c.say = &real_say;
  c.first_use = &real_first_use;
  c.source_used = &real_source_used;
  c.list_uses = &real_list_uses;
  c.barrier = &real_barrier;
  c.copy = &real_copy;
  c.keep = &real_keep;
  return c;
}

}  // namespace larp::gpu::texture
