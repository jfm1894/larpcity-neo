// The host's part of shadow's hook tables (host_hooks.cpp, fill_buffer_hooks), on stand-ins. The Rust has no tests
// here. Every test puts back the tables and the host cell it changed.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/hostmem.h"

#include <d3d12.h>

using namespace larp;
namespace ho = larp::gpu::host;
namespace sh = larp::gpu::shadow;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<uptr> g_released;
std::vector<gpu::hostmem::Pool> g_pools;
std::vector<std::u16string> g_names;
uptr g_next = 0x1000;
bool g_names_on = false;
u64 g_from = 0, g_size = 0;

ID3D12Device* fake_device() { return reinterpret_cast<ID3D12Device*>(uptr{0x100}); }

i32 next_out(ID3D12Resource** out) {
  g_next += 0x10;
  *out = reinterpret_cast<ID3D12Resource*>(g_next);
  return 0;
}

// The tables, the calls and the cell as they were.
struct Saved {
  sh::LookupHooks lookup = sh::lookup_hooks();
  sh::CopyHooks copy = sh::copy_hooks();
  ~Saved() {
    { auto old = ho::detail::reset_host_cell(); }
    sh::set_lookup_hooks(lookup);
    sh::set_copy_hooks(copy);
    ho::set_buffer_calls(ho::BufferCalls{});
    ho::set_device_calls(ho::DeviceCalls{});
    ho::set_create_calls(ho::CreateCalls{});
    ho::detail::reset_buffer_switches();
  }
};

void stand_in(bool with_host) {
  g_released.clear();
  g_pools.clear();
  g_names.clear();
  g_names_on = false;
  g_from = g_size = 0;
  ho::detail::reset_buffer_switches();
  ho::DeviceCalls d;
  d.release = [](void* object) { g_released.push_back(reinterpret_cast<uptr>(object)); };
  d.log = [](Level, std::string_view) {};
  d.device10 = [](ID3D12Device*, ID3D12Device10** out) -> i32 {
    *out = reinterpret_cast<ID3D12Device10*>(uptr{0xD10});
    return 0;
  };
  ho::set_device_calls(d);
  ho::CreateCalls cc;
  cc.dred_on = [] { return false; };
  ho::set_create_calls(cc);
  ho::BufferCalls b;
  b.note_env = []() -> std::optional<std::string> { return std::nullopt; };
  b.name_objects = [] { return g_names_on; };
  b.made_at = [](const char*, u64, const std::source_location&) {};
  b.gpu_address = [](ID3D12Resource* buffer) -> u64 { return reinterpret_cast<uptr>(buffer) + 0x10000; };
  b.texture_desc = [](ID3D12Resource*, D3D12_RESOURCE_DESC* out) {
    *out = D3D12_RESOURCE_DESC{};
    out->Width = 4096;
    out->Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  };
  b.as_object = [](void* object) -> void* { return object; };
  b.set_name = [](void*, std::u16string_view name) { g_names.emplace_back(name); };
  b.create_committed = [](ID3D12Device*, const D3D12_HEAP_PROPERTIES&, i32, const D3D12_RESOURCE_DESC&, u32,
                          ID3D12Resource** out) -> i32 { return next_out(out); };
  b.map = [](ID3D12Resource*, void** data) -> i32 {
    *data = reinterpret_cast<void*>(uptr{0xDA7A0});
    return 0;
  };
  b.committed = [](gpu::hostmem::Pool pool, const D3D12_HEAP_PROPERTIES&, ID3D12Resource*) { g_pools.push_back(pool); };
  b.set_resource = [](ID3D12Device*, ID3D12Resource*, gpu::residency::Priority) {};
  b.create_heap = [](ID3D12Device*, const D3D12_HEAP_DESC&, ID3D12Heap** out) -> i32 {
    *out = reinterpret_cast<ID3D12Heap*>(uptr{0x4EA0});
    return 0;
  };
  b.heap_counted = [](gpu::hostmem::Pool pool, ID3D12Heap*) { g_pools.push_back(pool); };
  b.set_heap = [](ID3D12Device*, ID3D12Heap*, gpu::residency::Priority) {};
  b.create_placed = [](ID3D12Device*, ID3D12Heap*, u64 offset, const D3D12_RESOURCE_DESC& desc, u32,
                       ID3D12Resource** out) -> i32 {
    g_from = offset;
    g_size = desc.Width;
    return next_out(out);
  };
  b.create_committed3 = [](ID3D12Device10*, const D3D12_HEAP_PROPERTIES&, i32, const D3D12_RESOURCE_DESC1&, i32,
                           ID3D12Resource** out) -> i32 { return next_out(out); };
  ho::set_buffer_calls(b);
  { auto old = ho::detail::reset_host_cell(); }
  ho::HostCell& cell = ho::host_cell();
  if (with_host) {
    auto made = std::make_unique<ho::Host>();
    made->device = fake_device();
    cell.host = std::move(made);
  }
  cell.done.store(true, std::memory_order_release);
}

bool released(uptr p) {
  for (const uptr r : g_released) {
    if (r == p) return true;
  }
  return false;
}

}  // namespace

TEST(gpu_host_buffer_hooks_keep_others) {
  Saved saved;
  sh::LookupHooks l = sh::lookup_hooks();
  l.card_ready = [] { return true; };
  l.shared_buffer = nullptr;
  sh::set_lookup_hooks(l);
  sh::CopyHooks c = sh::copy_hooks();
  c.moment = [] { return u64{77}; };
  sh::set_copy_hooks(c);
  stand_in(false);
  ho::fill_buffer_hooks();
  const sh::LookupHooks& now = sh::lookup_hooks();
  CK(now.card_ready != nullptr && now.card_ready());
  CK(now.shared_buffer && now.uav_buffer && now.uav_buffer_in_heap && now.owned_title_buffer &&
     now.card_mapped_buffer && now.name && now.gpu_address);
  CK(sh::copy_hooks().moment != nullptr && sh::copy_hooks().moment() == 77);
  CK(sh::copy_hooks().shape != nullptr && sh::copy_hooks().buffer_from != nullptr);
  // No host: no buffer (the Rust's host()?).
  CK(now.shared_buffer(1 << 16).buffer == nullptr);
  CK(now.uav_buffer(1 << 16) == nullptr);
  sh::HostRef heap;
  CK(now.uav_buffer_in_heap(1 << 16, 256, &heap) == nullptr && heap == nullptr);
  CK(now.owned_title_buffer(1 << 16, nullptr, 0) == nullptr);
  CK(now.card_mapped_buffer(1 << 16).buffer == nullptr);
  sh::HostRef some(reinterpret_cast<void*>(uptr{0x4EA0}), [](void*) {});
  CK(sh::copy_hooks().buffer_from(some, 0, 1 << 16, 4) == nullptr);
  CK(g_pools.empty());
}

TEST(gpu_host_buffer_hooks_made) {
  Saved saved;
  stand_in(true);
  ho::fill_buffer_hooks();
  const sh::LookupHooks& h = sh::lookup_hooks();
  // uav_buffer and shared_buffer in the copies' pool; the reference given back with the HostRef.
  sh::HostRef uav = h.uav_buffer(1 << 20);
  CK(uav != nullptr && g_pools.size() == 1 && g_pools[0] == gpu::hostmem::Pool::Copies);
  const uptr uav_at = reinterpret_cast<uptr>(uav.get());
  CK(h.gpu_address(uav) == uav_at + 0x10000);
  const std::pair<u64, u32> shape = sh::copy_hooks().shape(uav);
  CK(shape.first == 4096 && shape.second == static_cast<u32>(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
  uav.reset();
  CK(released(uav_at));
  sh::Made shared = h.shared_buffer(1 << 16);
  CK(shared.buffer != nullptr && shared.data == reinterpret_cast<u8*>(uptr{0xDA7A0}));
  CK(g_pools.size() == 2 && g_pools[1] == gpu::hostmem::Pool::Copies);
  // In a heap of its own in the fed heap's pool: the heap into `heap`, the buffer `lead` bytes up.
  sh::HostRef heap;
  sh::HostRef fed = h.uav_buffer_in_heap(u64{1} << 20, 256, &heap);
  CK(fed != nullptr && reinterpret_cast<uptr>(heap.get()) == 0x4EA0 && g_from == 256 && g_size == u64{1} << 20);
  CK(g_pools.size() == 3 && g_pools[2] == gpu::hostmem::Pool::FedHeap);
  // Another buffer placed in that heap from `from`.
  sh::HostRef from = sh::copy_hooks().buffer_from(heap, 0x30000, 0x50000, 16);
  CK(from != nullptr && g_from == 0x30000 && g_size == 0x50000);
  heap.reset();
  CK(released(0x4EA0));
  // Title memory the GPU owns, committed through ID3D12Device10.
  sh::HostRef owned = h.owned_title_buffer(1 << 16, nullptr, 0);
  CK(owned != nullptr && g_pools.size() == 4 && g_pools[3] == gpu::hostmem::Pool::Copies);
}

TEST(gpu_host_buffer_hooks_names) {
  Saved saved;
  stand_in(true);
  g_names_on = true;
  ho::fill_buffer_hooks();
  const sh::LookupHooks& h = sh::lookup_hooks();
  sh::HostRef b = h.uav_buffer(1 << 16);
  h.name(b, "title memory 0x10000+0x200, the GPU's");
  CK(g_names.size() == 1 && g_names[0] == u"title memory 0x10000+0x200, the GPU's");
  sh::HostRef heap(reinterpret_cast<void*>(uptr{0x4EA0}), [](void*) {});
  sh::HostRef from = sh::copy_hooks().buffer_from(heap, 0x30000, 0x50000, 16);
  CK(from != nullptr && g_names.size() == 2 &&
     g_names[1] == u"the title's graphics heap fed in the card's memory from 0x30000, for typed views on an element");
}
