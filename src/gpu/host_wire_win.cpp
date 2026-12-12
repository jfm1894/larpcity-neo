// host.rs's submission path put in its callers' tables (gpu/host_wire.h).
// shadow_copy.h first: <windows.h> defines `small`.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_wire.h"

#include <array>
#include <cstring>
#include <memory>
#include <utility>

#include <d3d12.h>

#include "larp/gpu/draw.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_execute.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_lists.h"
#include "larp/gpu/host_order.h"
#include "larp/gpu/host_pix.h"
#include "larp/gpu/host_relay.h"
#include "larp/gpu/host_removal.h"
#include "larp/gpu/host_sends.h"
#include "larp/gpu/host_submit.h"
#include "larp/gpu/rt_ready.h"
#include "larp/gpu/sparse.h"

namespace larp::gpu::host {

namespace {

using Ref = std::shared_ptr<void>;

const list::HostList* list_in(const Ref& r) { return static_cast<const list::HostList*>(r.get()); }

// draw's six words as the D3D12 view description they are laid out as.
template <class Desc>
Desc view_desc(const std::array<u32, 6>& words) {
  static_assert(sizeof(Desc) == sizeof(std::array<u32, 6>));
  Desc d;
  std::memcpy(&d, words.data(), sizeof d);
  return d;
}

}  // namespace

void fill_submission_hooks() noexcept {
  fill_order_hooks();
  fill_execute_hooks();
  fill_pix_hooks();
  fill_removal_hooks();
  fill_submit_hooks();

  SendCalls send = send_calls();
  send.graphics_send = [](Host& h, usize kind, const std::function<bool(const Touch&)>& touches) {
    graphics_send(h, kind, touches);
  };
  send.copies_behind_tiles = [](Host& h) { copies_behind_tiles(h); };
  set_send_calls(send);

  RelayCalls relay = relay_calls();
  relay.own_pair = [](Host& h) { return own_pair(h); };
  set_relay_calls(relay);

  sparse::SparseCalls sp = sparse::sparse_calls();
  sp.tiles_send = [](bool unmap, const std::function<void(void* queue)>& run) {
    if (Host* h = host()) tiles_send(*h, unmap, run);
  };
  sp.geometry_tiles_sent = [] {
    if (Host* h = host()) geometry_tiles_sent(*h);
  };
  sparse::set_sparse_calls(sp);

  rt::ReadyCalls ready = rt::ready_calls();
  ready.new_list = []() -> Ref {
    Host* h = host();
    if (h == nullptr) return nullptr;
    auto made = new_list(*h);
    if (!made) return nullptr;
    return Ref(std::shared_ptr<list::HostList>(std::move(*made)));
  };
  ready.list4 = [](const Ref& l) -> Ref {
    ID3D12GraphicsCommandList4* out = nullptr;
    if (FAILED(list_in(l)->list->QueryInterface(IID_PPV_ARGS(&out)))) return nullptr;
    return Ref(out, [](void* p) { static_cast<ID3D12GraphicsCommandList4*>(p)->Release(); });
  };
  ready.keep = [](const Ref& l, const Ref& object) { list_in(l)->keep(static_cast<IUnknown*>(object.get())); };
  ready.close = [](const Ref& l) { list_in(l)->close(); };
  ready.execute = [](const Ref& l) {
    Host* h = host();
    if (h == nullptr) return;
    const list::HostList* const one[] = {list_in(l)};
    execute(*h, one);
  };
  rt::set_ready_calls(ready);

  draw::DrawHooks d = draw::draw_hooks();
  d.host_rtv = [](u32 slot, ID3D12Resource* texture, const std::array<u32, 6>* words) -> usize {
    const Host* h = host_if_initialized();
    if (h == nullptr) return 0;
    if (words == nullptr) return rtv(*h, slot, texture, nullptr);
    const auto desc = view_desc<D3D12_RENDER_TARGET_VIEW_DESC>(*words);
    return rtv(*h, slot, texture, &desc);
  };
  d.host_dsv = [](ID3D12Resource* texture, const std::array<u32, 6>* words) -> usize {
    const Host* h = host_if_initialized();
    if (h == nullptr) return 0;
    if (words == nullptr) return dsv(*h, texture, nullptr);
    const auto desc = view_desc<D3D12_DEPTH_STENCIL_VIEW_DESC>(*words);
    return dsv(*h, texture, &desc);
  };
  draw::set_draw_hooks(d);
}

}  // namespace larp::gpu::host
