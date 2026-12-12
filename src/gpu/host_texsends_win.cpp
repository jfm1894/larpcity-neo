// The real TexSendCalls (gpu-host-15b2; host_texsends.h): texevents', mips', descriptor's and slotfree's calls, a
// registry texture's and a texture object's host copy's, barriers' bracket and record, the D3D12 list commands,
// retire, and gpu-host-16a's make_card_work.
#include "larp/gpu/host_texsends.h"

#include <windows.h>
#include <d3d12.h>

#include <string>
#include <utility>
#include <vector>

#include "larp/gpu/descriptor.h"
#include "larp/gpu/host_relay.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/slotfree.h"

namespace larp::gpu::host {

namespace {

static_assert(sizeof(Footprint) == sizeof(D3D12_PLACED_SUBRESOURCE_FOOTPRINT));

D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint_of(const Footprint& f) noexcept {
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT d{};
  d.Offset = f.offset;
  d.Footprint.Format = static_cast<DXGI_FORMAT>(f.format);
  d.Footprint.Width = f.width;
  d.Footprint.Height = f.height;
  d.Footprint.Depth = f.depth;
  d.Footprint.RowPitch = f.row_pitch;
  return d;
}

}  // namespace

TexSendCalls real_texsend_calls() noexcept {
  TexSendCalls c;
  c.tex_take = [] { return texevents::take(); };
  c.tex_due = [] { return texevents::due(); };
  c.tex_tried = [](u64 handle) { texevents::tried(handle); };
  c.flips_took = [](u64 us) { texevents::flips_took(us); };
  c.lingered = [](u64 finished) { return texevents::lingered(finished); };
  c.linger = [](u64 handle, HostedRef hosted, u64 number) { texevents::linger(handle, std::move(hosted), number); };
  c.tex_nulled = [] { texevents::nulled(); };
  c.shader_read = []() -> u32 { return texevents::shader_read(); };
  c.take_objects = [] { return texevents::take_objects(); };
  c.handle_sent = [](u64 handle, const HostedRef& hosted) { texevents::handle_sent(handle, hosted); };
  c.slots_showing = [](u64 handle) { return texevents::slots_showing(handle); };
  c.hosted_texture = [](const HostedRef& h) { return h->texture(texevents::Maker::Drain); };
  c.hosted_made = [](const HostedRef& h) { return h->made(); };
  c.hosted_ready = [](const HostedRef& h) { return h->ready(); };
  c.hosted_rest = [](const HostedRef& h) { return h->rest(); };
  c.hosted_drained = [](const HostedRef& h) { h->drained(); };
  c.hosted_set_sent = [](const HostedRef& h, u64 number) { h->set_sent(number); };
  c.upload_copies = [](const texevents::Upload& upload) { return upload.copies(); };
  c.mips_submission = [] { mips::submission(); };
  c.mips_take = [] { return mips::take(); };
  c.mips_sent = [](u64 handle) { mips::sent(handle); };
  c.mips_remade = [](u64 n) { mips::remade(n); };
  c.mirror_now = [](u64 handle) { descriptor::mirror_now(handle); };
  c.unmake_shown = [](u64 handle, ID3D12Resource* texture) { return descriptor::unmake_shown(handle, texture); };
  c.remake = [](u64 slot) { descriptor::remake(slot, descriptor::host::By::Drain); };
  c.slot_nulled = [](u64 handle) {
    (void)slotfree::nulled(
        handle, false, [] { return std::string("a released texture of the registry"); },
        [] { return std::string("by the end of a linger"); });
  };
  c.host_texture = [](const resource::HostTexture& host) { return host.texture; };
  c.bracket = [](const resource::HostTexture& host) { return barriers::bracket(host, barriers::kAccessCopyDest); };
  c.record_textures = [](ID3D12GraphicsCommandList* list, std::span<const barriers::Texture> b) {
    barriers::record_textures(list, b);
  };
  c.transitions = [](ID3D12GraphicsCommandList* list, std::span<const Transition> barriers) {
    std::vector<D3D12_RESOURCE_BARRIER> b;
    b.reserve(barriers.size());
    for (const Transition& t : barriers) b.push_back(transition(t));
    list->ResourceBarrier(static_cast<UINT>(b.size()), b.data());
  };
  c.copy_from_buffer = [](ID3D12GraphicsCommandList* list, ID3D12Resource* texture, u32 sub, ID3D12Resource* buffer,
                          const Footprint& footprint) {
    D3D12_TEXTURE_COPY_LOCATION to{};
    to.pResource = texture;
    to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    to.SubresourceIndex = sub;
    D3D12_TEXTURE_COPY_LOCATION from{};
    from.pResource = buffer;
    from.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    from.PlacedFootprint = footprint_of(footprint);
    list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
  };
  c.copy_texture = [](ID3D12GraphicsCommandList* list, ID3D12Resource* to_texture, u32 to_sub,
                      ID3D12Resource* from_texture, u32 from_sub) {
    D3D12_TEXTURE_COPY_LOCATION to{};
    to.pResource = to_texture;
    to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    to.SubresourceIndex = to_sub;
    D3D12_TEXTURE_COPY_LOCATION from{};
    from.pResource = from_texture;
    from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    from.SubresourceIndex = from_sub;
    list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
  };
  c.retire_buffer = [](texevents::ResourceRef buffer) { retire(std::move(buffer)); };
  c.retire_host = [](std::shared_ptr<resource::HostTexture> host) { retire(std::move(host)); };
  c.make_card_work = [](Host& host) { return make_card_work(host); };
  return c;
}

}  // namespace larp::gpu::host
