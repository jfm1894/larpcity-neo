// host.rs's host buffers, part three (gpu/host.h, host_card.cpp): uav_buffer, owned_title_buffer,
// uav_buffer_in_heap and uav_buffer_from, on stand-ins. The Rust has no tests here. Every test puts back the tables
// it changed.
#include <d3d12.h>

#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "check.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_report.h"

using namespace larp;
namespace ho = larp::gpu::host;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

int g_committed = 0, g_placed = 0, g_placed2 = 0, g_committed3 = 0, g_heaps = 0, g_counted = 0, g_set_heap = 0;
int g_set_resource = 0;
bool g_device10 = true, g_heap_out = true;
i32 g_create_hr = 0, g_heap_hr = 0, g_layout = 0;
u64 g_heap_size = 0, g_offset = 0;
i32 g_heap_flags = 0, g_heap_type = 0;
gpu::hostmem::Pool g_pool = gpu::hostmem::Pool::Streamed;
std::vector<std::string> g_lines;
std::vector<uptr> g_released;
// What happened in order: 'R' a release, 'L' a line.
std::string g_order;

ID3D12Device* fake_device() { return reinterpret_cast<ID3D12Device*>(uptr{0x100}); }
ID3D12Resource* fake_res(uptr n) { return reinterpret_cast<ID3D12Resource*>(n); }
ID3D12Heap* fake_heap(uptr n) { return reinterpret_cast<ID3D12Heap*>(n); }

struct Saved {
  ~Saved() {
    ho::set_buffer_calls(ho::BufferCalls{});
    ho::set_device_calls(ho::DeviceCalls{});
    ho::detail::reset_buffer_switches();
  }
};

i32 made(ID3D12Resource** out, uptr n) {
  *out = fake_res(n);
  return g_create_hr;
}

void stand_in() {
  g_committed = g_placed = g_placed2 = g_committed3 = g_heaps = g_counted = g_set_heap = g_set_resource = 0;
  g_device10 = g_heap_out = true;
  g_create_hr = g_heap_hr = g_layout = 0;
  g_heap_size = g_offset = 0;
  g_heap_flags = g_heap_type = 0;
  g_pool = gpu::hostmem::Pool::Streamed;
  g_lines.clear();
  g_released.clear();
  g_order.clear();
  ho::detail::reset_buffer_switches();
  ho::DeviceCalls d;
  d.release = [](void* object) {
    g_released.push_back(reinterpret_cast<uptr>(object));
    g_order += 'R';
  };
  d.log = [](Level, std::string_view text) {
    g_lines.emplace_back(text);
    g_order += 'L';
  };
  d.device10 = [](ID3D12Device*, ID3D12Device10** out) -> i32 {
    if (!g_device10) return static_cast<i32>(0x8000'4002u);
    *out = reinterpret_cast<ID3D12Device10*>(uptr{0xD10});
    return 0;
  };
  ho::set_device_calls(d);
  ho::BufferCalls b;
  b.note_env = []() -> std::optional<std::string> { return std::nullopt; };
  b.create_committed = [](ID3D12Device*, const D3D12_HEAP_PROPERTIES& heap, i32, const D3D12_RESOURCE_DESC& desc,
                          u32 state, ID3D12Resource** out) -> i32 {
    ++g_committed;
    CK(heap.Type == D3D12_HEAP_TYPE_DEFAULT && desc.Flags == D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS && state == 0);
    return made(out, 0x600);
  };
  b.create_placed = [](ID3D12Device*, ID3D12Heap*, u64 offset, const D3D12_RESOURCE_DESC& desc, u32,
                       ID3D12Resource** out) -> i32 {
    ++g_placed;
    g_offset = offset;
    CK(desc.Width >= 1 && desc.Flags == D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    return made(out, 0x700);
  };
  b.create_placed2 = [](ID3D12Device10* device, ID3D12Heap*, u64 offset, const D3D12_RESOURCE_DESC1&, i32 layout,
                        ID3D12Resource** out) -> i32 {
    ++g_placed2;
    g_offset = offset;
    g_layout = layout;
    CK(device == reinterpret_cast<ID3D12Device10*>(uptr{0xD10}));
    return made(out, 0x800);
  };
  b.create_committed3 = [](ID3D12Device10*, const D3D12_HEAP_PROPERTIES& heap, i32, const D3D12_RESOURCE_DESC1& desc,
                           i32 layout, ID3D12Resource** out) -> i32 {
    ++g_committed3;
    g_layout = layout;
    CK(heap.Type == D3D12_HEAP_TYPE_DEFAULT && desc.Width == 1);
    return made(out, 0x900);
  };
  b.create_heap = [](ID3D12Device*, const D3D12_HEAP_DESC& desc, ID3D12Heap** out) -> i32 {
    ++g_heaps;
    g_heap_size = desc.SizeInBytes;
    g_heap_flags = static_cast<i32>(desc.Flags);
    g_heap_type = static_cast<i32>(desc.Properties.Type);
    if (g_heap_out) *out = fake_heap(0xA00);
    return g_heap_hr;
  };
  b.committed = [](gpu::hostmem::Pool pool, const D3D12_HEAP_PROPERTIES&, ID3D12Resource*) { g_pool = pool; };
  b.heap_counted = [](gpu::hostmem::Pool pool, ID3D12Heap*) {
    ++g_counted;
    g_pool = pool;
  };
  b.set_resource = [](ID3D12Device*, ID3D12Resource*, gpu::residency::Priority p) {
    ++g_set_resource;
    CK(p == gpu::residency::Priority::Elevated);
  };
  b.set_heap = [](ID3D12Device*, ID3D12Heap*, gpu::residency::Priority p) {
    ++g_set_heap;
    CK(p == gpu::residency::Priority::Elevated);
  };
  b.made_at = [](const char* what, u64, const std::source_location&) { CK(std::string_view(what) == "card buffer"); };
  ho::set_buffer_calls(b);
}

}  // namespace

TEST(gpu_host_uav_buffer) {
  const Saved saved;
  stand_in();
  ho::Host host;
  host.device = fake_device();
  const u64 count = ho::report_counters().made[4].load();
  const u64 bytes = ho::report_counters().made[5].load();
  CK(host.uav_buffer(gpu::hostmem::Pool::Bind, 4096) == fake_res(0x600));
  CK(g_pool == gpu::hostmem::Pool::Bind && g_set_resource == 1 && g_lines.empty());
  CK(ho::report_counters().made[4].load() == count + 1 && ho::report_counters().made[5].load() == bytes + 4096);
  // A failure: said, and a buffer put out with it let go after the line.
  g_create_hr = static_cast<i32>(0x8007'000E);
  CK(host.uav_buffer(gpu::hostmem::Pool::Bind, 4096) == nullptr);
  CK(g_lines.size() == 1 && g_lines[0].starts_with("host buffers: no unordered-access buffer error="));
  CK(g_lines[0].ends_with(" size=4096") && g_order == "LR" && g_released[0] == 0x600);
  host.device = nullptr;
}

TEST(gpu_host_owned_title_buffer) {
  const Saved saved;
  stand_in();
  ho::Host host;
  host.device = fake_device();
  // No ID3D12Device10: none, nothing made, unsaid.
  g_device10 = false;
  CK(host.owned_title_buffer(64, nullptr, 0) == nullptr);
  CK(g_committed3 == 0 && g_placed2 == 0 && g_lines.empty());
  // Placed: no count, no residency; the cast let go.
  g_device10 = true;
  const u64 count = ho::report_counters().made[4].load();
  CK(host.owned_title_buffer(64, fake_heap(0xA00), 65536) == fake_res(0x800));
  CK(g_placed2 == 1 && g_offset == 65536 && g_layout == -1 && g_set_resource == 0);
  CK(ho::report_counters().made[4].load() == count && g_released.size() == 1 && g_released[0] == 0xD10);
  // Committed: counted, in the copies' pool.
  CK(host.owned_title_buffer(0, nullptr, 0) == fake_res(0x900));
  CK(g_committed3 == 1 && g_pool == gpu::hostmem::Pool::Copies && g_set_resource == 1);
  CK(ho::report_counters().made[4].load() == count + 1);
  // Failed: said with placed=; the buffer, then the cast.
  g_create_hr = static_cast<i32>(0x8000'4005);
  g_released.clear();
  CK(host.owned_title_buffer(64, fake_heap(0xA00), 0) == nullptr);
  CK(g_lines.size() == 1 && g_lines[0].ends_with(" size=64 placed=true"));
  CK(g_released.size() == 2 && g_released[0] == 0x800 && g_released[1] == 0xD10);
  host.device = nullptr;
}

TEST(gpu_host_uav_buffer_in_heap) {
  const Saved saved;
  stand_in();
  ho::Host host;
  host.device = fake_device();
  const std::optional<ho::HeapBuffer> made = host.uav_buffer_in_heap(gpu::hostmem::Pool::FedHeap, 1 << 16, 1 << 17);
  CK(made && made->buffer == fake_res(0x700) && made->heap == fake_heap(0xA00));
  CK(g_heap_size == (3u << 16) && g_heap_flags == 0xC0 && g_heap_type == 1 && g_offset == (1u << 17));
  CK(g_counted == 1 && g_pool == gpu::hostmem::Pool::FedHeap && g_set_heap == 1 && g_released.empty());
  // lead + size saturates; size 0 and lead 0 make a heap of 1 byte.
  (void)host.uav_buffer_in_heap(gpu::hostmem::Pool::FedHeap, 16, std::numeric_limits<u64>::max() - 1);
  CK(g_heap_size == std::numeric_limits<u64>::max());
  (void)host.uav_buffer_in_heap(gpu::hostmem::Pool::FedHeap, 0, 0);
  CK(g_heap_size == 1);
  // The heap failing with one put out: it goes before the line.
  g_heap_hr = static_cast<i32>(0x8007'000E);
  g_order.clear();
  g_released.clear();
  CK(!host.uav_buffer_in_heap(gpu::hostmem::Pool::FedHeap, 64, 0).has_value());
  CK(g_order == "RL" && g_released[0] == 0xA00);
  CK(g_lines.back() == "host buffers: no heap in the card's memory for an unordered-access buffer size=64");
  // The placed buffer failing: said, the buffer and then the heap let go.
  g_heap_hr = 0;
  g_create_hr = static_cast<i32>(0x8007'0057);
  g_order.clear();
  g_released.clear();
  CK(!host.uav_buffer_in_heap(gpu::hostmem::Pool::FedHeap, 64, 0).has_value());
  CK(g_order == "LRR" && g_released[0] == 0x700 && g_released[1] == 0xA00);
  CK(g_lines.back().starts_with("host buffers: no unordered-access buffer placed in its heap error="));
  CK(g_lines.back().ends_with(" from=0 size=64"));
  host.device = nullptr;
}
