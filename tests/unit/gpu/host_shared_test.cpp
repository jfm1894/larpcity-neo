// host.rs's host buffers, part two (gpu/host.h, host_shared.cpp): shared_scratch, shared_buffer and
// card_mapped_buffer(_as), on stand-ins. The Rust has no tests here. Every test puts back the tables it changed.
#include <d3d12.h>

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

int g_checks = 0, g_heap_asks = 0, g_placed = 0, g_kept = 0, g_set_heap = 0, g_set_resource = 0, g_created = 0;
bool g_supported = false, g_discrete = false, g_heap_piece = false;
std::optional<u64> g_cvv;
i32 g_map_hr = 0, g_create_hr = 0, g_private_hr = 0;
u32 g_flags = 0;
std::vector<std::string> g_lines, g_status;
std::vector<uptr> g_released;

ID3D12Device* fake_device() { return reinterpret_cast<ID3D12Device*>(uptr{0x100}); }
ID3D12Resource* fake_res(uptr n) { return reinterpret_cast<ID3D12Resource*>(n); }

struct Saved {
  ~Saved() {
    ho::set_buffer_calls(ho::BufferCalls{});
    ho::set_device_calls(ho::DeviceCalls{});
    ho::detail::reset_buffer_switches();
  }
};

void stand_in() {
  g_checks = g_heap_asks = g_placed = g_kept = g_set_heap = g_set_resource = g_created = 0;
  g_supported = g_discrete = g_heap_piece = false;
  g_cvv.reset();
  g_map_hr = g_create_hr = g_private_hr = 0;
  g_flags = 0;
  g_lines.clear();
  g_status.clear();
  g_released.clear();
  ho::detail::reset_buffer_switches();
  ho::DeviceCalls d;
  d.release = [](void* object) { g_released.push_back(reinterpret_cast<uptr>(object)); };
  d.log = [](Level, std::string_view text) { g_lines.emplace_back(text); };
  ho::set_device_calls(d);
  ho::BufferCalls b;
  b.note_env = []() -> std::optional<std::string> { return std::nullopt; };
  b.heaps_buffer = [](ID3D12Device*, gpu::heaps::Kind kind, gpu::hostmem::Pool, u64, u32 state, u32 flags,
                      const std::source_location&) -> ID3D12Resource* {
    CK(kind == gpu::heaps::Kind::Shared && state == 0 && flags == 4);
    return g_heap_piece ? fake_res(0x500) : nullptr;
  };
  b.map = [](ID3D12Resource*, void** data) -> i32 {
    if (g_map_hr >= 0) *data = reinterpret_cast<void*>(uptr{0x7000});
    return g_map_hr;
  };
  b.create_committed = [](ID3D12Device*, const D3D12_HEAP_PROPERTIES& heap, i32, const D3D12_RESOURCE_DESC& desc,
                          u32, ID3D12Resource** out) -> i32 {
    ++g_created;
    g_flags = static_cast<u32>(desc.Flags);
    CK(heap.Type == D3D12_HEAP_TYPE_CUSTOM || static_cast<i32>(heap.Type) == 5);
    if (g_create_hr >= 0) *out = fake_res(0x600);
    return g_create_hr;
  };
  b.committed = [](gpu::hostmem::Pool, const D3D12_HEAP_PROPERTIES&, ID3D12Resource*) {};
  b.set_resource = [](ID3D12Device*, ID3D12Resource*, gpu::residency::Priority) { ++g_set_resource; };
  b.made_at = [](const char*, u64, const std::source_location&) {};
  b.check_feature = [](ID3D12Device*, i32 feature, void* data, u32 size) -> i32 {
    ++g_checks;
    CK(feature == 45 && size == 8);
    static_cast<i32*>(data)[1] = g_supported ? 1 : 0;
    return 0;
  };
  b.discrete_nvidia = [](void*) { return g_discrete; };
  b.note_status = [](std::string text) { g_status.push_back(std::move(text)); };
  b.cpu_visible_vidmem = [](ID3D12Device*) { return g_cvv; };
  b.has_expanded_bar = [](u64 total) { return total > (u64{256} << 20); };
  b.create_cpu_visible_heap = [](ID3D12Device*, u64, ID3D12Heap** heap) -> i32 {
    ++g_heap_asks;
    *heap = reinterpret_cast<ID3D12Heap*>(uptr{0x900});
    return 0;
  };
  b.create_placed = [](ID3D12Device*, ID3D12Heap* heap, u64 offset, const D3D12_RESOURCE_DESC&, u32,
                       ID3D12Resource** out) -> i32 {
    ++g_placed;
    CK(heap == reinterpret_cast<ID3D12Heap*>(uptr{0x900}) && offset == 0);
    *out = fake_res(0x700);
    return 0;
  };
  b.set_private_interface = [](ID3D12Resource*, const GUID& key, ID3D12Heap*) -> i32 {
    ++g_kept;
    CK(key.Data1 == 0x4f78'1c83 && key.Data4[7] == 0x11);
    return g_private_hr;
  };
  b.set_heap = [](ID3D12Device*, ID3D12Heap*, gpu::residency::Priority p) {
    ++g_set_heap;
    CK(p == gpu::residency::Priority::Elevated);
  };
  ho::set_buffer_calls(b);
}

}  // namespace

TEST(gpu_host_shared_scratch_and_buffer) {
  const Saved saved;
  stand_in();
  ho::Host host;
  host.device = fake_device();
  g_heap_piece = true;
  const u64 made = ho::report_counters().made[2].load();
  const std::optional<ho::MappedBuffer> piece = host.shared_scratch(gpu::hostmem::Pool::Upload, 64);
  CK(piece && piece->buffer == fake_res(0x500) && g_created == 0);
  // The piece's map failing lets it go: a committed, counted one.
  g_map_hr = static_cast<i32>(0x8007'0057);
  CK(!host.shared_scratch(gpu::hostmem::Pool::Upload, 64).has_value());
  CK(g_released.size() == 2 && g_released[0] == 0x500 && g_released[1] == 0x600);
  CK(g_lines.size() == 1 && g_lines[0].starts_with("host buffers: no shared buffer error="));
  g_map_hr = 0;
  const std::optional<ho::MappedBuffer> shared = host.shared_buffer(gpu::hostmem::Pool::Upload, 0);
  CK(shared && shared->buffer == fake_res(0x600) && g_flags == 4 && g_set_resource == 1);
  CK(ho::report_counters().made[2].load() == made + 2);
  host.device = nullptr;
}

TEST(gpu_host_card_mapped_asked_once) {
  const Saved saved;
  stand_in();
  ho::Host host;
  host.device = fake_device();
  // Neither way: none, and the question is not asked again.
  CK(!host.card_mapped_buffer(gpu::hostmem::Pool::Upload, 64).has_value());
  g_supported = true;
  CK(!host.card_mapped_buffer_as(gpu::hostmem::Pool::Upload, 64, true).has_value());
  CK(g_checks == 1 && g_created == 0);
  CK(g_status.size() == 1 && g_status[0] == "off or unavailable");
  // GPU_UPLOAD.
  ho::detail::reset_buffer_switches();
  const std::optional<ho::MappedBuffer> up = host.card_mapped_buffer_as(gpu::hostmem::Pool::Upload, 64, true);
  CK(up && up->buffer == fake_res(0x600) && g_flags == 4 && g_set_resource == 1);
  CK(g_status.back() == "D3D12 GPU_UPLOAD already active (CVV not needed)");
  CK(host.card_mapped_buffer(gpu::hostmem::Pool::Upload, 64).has_value() && g_flags == 0 && g_checks == 2);
  // 256 MiB of CVV is not enough.
  ho::detail::reset_buffer_switches();
  g_supported = false;
  g_discrete = true;
  g_cvv = u64{256} << 20;
  CK(!host.card_mapped_buffer(gpu::hostmem::Pool::Upload, 64).has_value());
  CK(g_status.back() == "inactive: BAR1 only 256 MiB (needs > 256 MiB)");
  host.device = nullptr;
}

TEST(gpu_host_card_mapped_by_nvapi_cvv) {
  const Saved saved;
  stand_in();
  ho::Host host;
  host.device = fake_device();
  g_discrete = true;
  g_cvv = u64{512} << 20;
  const std::optional<ho::MappedBuffer> cvv = host.card_mapped_buffer(gpu::hostmem::Pool::Upload, 64);
  CK(cvv && cvv->buffer == fake_res(0x700));
  CK(g_status.size() == 1 && g_status[0] == "active: NVAPI CVV (512 MiB BAR1)");
  CK(g_heap_asks == 1 && g_placed == 1 && g_kept == 1 && g_set_heap == 1 && g_set_resource == 0);
  // Our reference to the heap goes at the end.
  CK(g_released.size() == 1 && g_released[0] == 0x900);
  // The private data failing: the buffer goes, then the heap.
  g_private_hr = static_cast<i32>(0x8000'4005);
  g_released.clear();
  CK(!host.card_mapped_buffer(gpu::hostmem::Pool::Upload, 64).has_value());
  CK(g_released.size() == 2 && g_released[0] == 0x700 && g_released[1] == 0x900);
  CK(g_lines.back().starts_with("host buffers: no buffer in the card's memory that the CPU maps error="));
  host.device = nullptr;
}
