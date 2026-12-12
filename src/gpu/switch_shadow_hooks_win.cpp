// The C++ GPU layer's switch-on, part j items 27-28 (gpu/switch_hooks.h): the entries the modules leave for shadow.rs
// and regions.rs, each pointed at the function the Rust calls there (rs-patched larp-gpu).
// Before any header that brings in the Windows SDK's `small`/`interface` macros (as switch_on_win.cpp does).
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"
#include "larp/gpu/shadow_table.h"
#include "larp/gpu/switch_hooks.h"

#include <array>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/list.h"
#include "larp/gpu/poolheap.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/resource.h"

#include <d3d12.h>

namespace larp::gpu {
namespace {

using shadow::Shadow;

// The copy behind descriptor::host's and list's opaque Shadow (shadow::find's ShadowRef, shadow_lookup.cpp).
Shadow& copy_of(const void* shadow) { return *const_cast<Shadow*>(static_cast<const Shadow*>(shadow)); }
shadow::ShadowRef ref_of(const std::shared_ptr<const void>& shadow) {
  return std::static_pointer_cast<Shadow>(std::const_pointer_cast<void>(shadow));
}
void* as_list(const list::HostList* list) noexcept { return const_cast<void*>(static_cast<const void*>(list)); }
ID3D12Resource* buffer_of(const Shadow& copy) { return static_cast<ID3D12Resource*>(copy.buffer.get()); }

// An Ask (askwhy.rs): zero-sized outside diagnostics builds (Ask::sized(who, len) carries nothing there).
constexpr u32 kAsk = 0;

static_assert(static_cast<u8>(list::Refused::Copy) == static_cast<u8>(regions::Refused::Copy));
static_assert(static_cast<u8>(list::Refused::CopyPart) == static_cast<u8>(regions::Refused::CopyPart));
static_assert(static_cast<u8>(list::Refused::WindowBefore) == static_cast<u8>(regions::Refused::WindowBefore));

}  // namespace

void fill_switch_shadow_hooks() {
  // 27. descriptor/host.rs's asks of shadow.rs: shadow::found, Shadow::offset, gpu, buffer, host_shape,
  // on_element, has_grids, used_again; shadow::view_extent.
  descriptor::host::HostHooks dh = descriptor::host::host_hooks();
  dh.shadow_found = [](u64 address, u64 len) -> descriptor::host::Shadow { return shadow::found(address, len); };
  dh.shadow_offset = [](const void* s, u64 address) { return copy_of(s).offset(address); };
  dh.shadow_gpu = [](const void* s, u64 address) { return copy_of(s).gpu(address); };
  dh.shadow_buffer = [](const void* s) { return buffer_of(copy_of(s)); };
  dh.shadow_host_shape = [](const void* s, u64* width, u32* flags) {
    const std::pair<u64, u32> shape = copy_of(s).host_shape();
    if (width != nullptr) *width = shape.first;
    if (flags != nullptr) *flags = shape.second;
  };
  // The grid's buffer as the caller's reference (descriptor::host keeps it with Kept::adopt).
  dh.shadow_on_element = [](const void* s, u64 address, u64 element, ID3D12Resource** grid, u64* at, u64* bytes) {
    const std::optional<shadow::OnElement> on = copy_of(s).on_element(address, element);
    if (!on || on->buffer == nullptr) return false;
    auto* buffer = static_cast<ID3D12Resource*>(on->buffer.get());
    buffer->AddRef();
    *grid = buffer;
    *at = on->at;
    *bytes = on->bytes;
    return true;
  };
  dh.shadow_has_grids = [](const void* s) { return copy_of(s).has_grids(); };
  dh.shadow_view_extent = [](u64 base, u64 width, u64 read_end) { return shadow::view_extent(base, width, read_end); };
  dh.shadow_used_again = [](const void* s) { copy_of(s).used_again(); };
  descriptor::host::set_host_hooks(dh);

  // list.rs's: Shadow::left, offset, buffer (1311-1320, 1596-1605, 1665-1675), refresh with Ask::sized (1315, 1316,
  // 1600, 1670), gpu_writes.
  list::ListHooks li = list::list_hooks();
  li.shadow_left = [](const void* s, u64 address) { return copy_of(s).left(address); };
  li.shadow_offset = [](const void* s, u64 address) { return copy_of(s).offset(address); };
  li.shadow_buffer = [](const void* s) { return buffer_of(copy_of(s)); };
  li.shadow_refresh = [](const list::Shadow& s, const list::HostList* list, u64 address, u64 len, list::Who) {
    if (s != nullptr) Shadow::refresh(ref_of(s), as_list(list), address, len, kAsk);
  };
  li.shadow_gpu_writes = [](const list::Shadow& s, const list::HostList* list, u64 address, u64 len) {
    if (s != nullptr) Shadow::gpu_writes(ref_of(s), as_list(list), address, len);
  };
  // 28. list.rs's asks of regions.rs: owned (1283, 1284), touches_owned, touches_taken (1292), refused (1293, 1305,
  // 1312, 1334).
  li.regions_owned = [](usize at, usize len) { return regions::owned(at, len); };
  li.regions_touches_owned = [](usize at, usize len) { return regions::touches_owned(at, len); };
  li.regions_touches_taken = [](usize at, usize len) { return regions::touches_taken(at, len); };
  li.regions_refused = [](list::Refused kind, usize at, usize len) {
    regions::refused(static_cast<regions::Refused>(static_cast<u8>(kind)), at, len);
  };
  list::set_list_hooks(li);

  // resource.rs: shadow::register (2583), shadow::unregister (2693).
  resource::ResourceHooks res = resource::resource_hooks();
  res.shadow_register = [](usize resource, u64 start, u64 len) { shadow::register_buffer(resource, start, len); };
  res.shadow_unregister = [](usize resource, u64 start) { shadow::unregister(resource, start); };
  resource::set_resource_hooks(res);

  // shadow.rs's own asks: heapfeed::fill (4664), poolheap::hold (2024, 2037), resource::placed_textures (1698).
  shadow::LookupHooks lookup = shadow::lookup_hooks();
  lookup.feed_fill = [](const shadow::ShadowRef& fed) {
    if (fed == nullptr) return false;
    const auto [start, len] = fed->span();
    return heapfeed::fill(fed, start, len, buffer_of(*fed));
  };
  lookup.pool_hold = [](const shadow::HostRef& buffer, void* heap) {
    return buffer != nullptr &&
           poolheap::hold(static_cast<ID3D12Resource*>(buffer.get()), static_cast<ID3D12Heap*>(heap));
  };
  lookup.placed_textures = [] { return resource::placed_textures(); };
  shadow::set_lookup_hooks(lookup);

  // regions.rs 1853: shadow::owned_copies.
  regions::RegionsHooks rh = regions::regions_hooks();
  rh.owned_copies = [] { return shadow::owned_copies(); };
  regions::set_regions_hooks(rh);

  // descriptor/stage.rs: regions::told (1960), graphics_heap (1963).
  descriptor::stage::StageHooks stage = descriptor::stage::stage_hooks();
  stage.regions_told = [] { return regions::told(); };
  stage.regions_graphics_heap = [] { return regions::graphics_heap(); };
  descriptor::stage::set_stage_hooks(stage);

  // poolheap.rs: regions::pool_range_of (146, 229), pool_placements (233), pool_ranges (240), pool_pages (292).
  poolheap::PoolheapHooks ph = poolheap::poolheap_hooks();
  ph.regions_pool_range_of = [](usize address, usize* start, usize* end) {
    const std::optional<regions::Range> range = regions::pool_range_of(address);
    if (!range) return false;
    *start = range->first;
    *end = range->second;
    return true;
  };
  ph.regions_pool_placements = [] { return regions::pool_placements(); };
  ph.regions_pool_ranges = []() -> std::vector<std::pair<usize, usize>> { return regions::pool_ranges(); };
  ph.regions_pool_pages = [](usize from, usize to, std::vector<poolheap::Page>* out) {
    const std::optional<std::vector<regions::MappedPage>> pages = regions::pool_pages(from, to);
    if (!pages) return false;
    if (out != nullptr) {
      out->clear();
      out->reserve(pages->size());
      for (const regions::MappedPage& p : *pages) out->push_back(poolheap::Page{p.at, p.page});
    }
    return true;
  };
  poolheap::set_poolheap_hooks(ph);
}

}  // namespace larp::gpu
