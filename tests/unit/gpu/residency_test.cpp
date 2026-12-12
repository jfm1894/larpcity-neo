// Residency priorities: the switch's values, the tiers, and the calls on a
// real device through the host d3d12.dll (residency.rs's tests).
#include <windows.h>
#include <d3d12.h>

#include <cstdio>

#include <algorithm>
#include <initializer_list>

#include "check.h"
#include "larp/gpu/residency.h"

using namespace larp;
namespace rs = larp::gpu::residency;

TEST(gpu_residency_flag_defaults_on_and_respects_disable_values) {
  CHECK(rs::flag_on(std::nullopt));
  for (const char* on : {"", "1", "on", "true"}) CHECK(rs::flag_on(on));
  for (const char* off : {"0", "off", "OFF", "false", "FALSE", "no", "NO", " 0 ", "off\r\n", "\tfalse "})
    CHECK(!rs::flag_on(off));
}

TEST(gpu_residency_priorities_stay_within_the_guaranteed_range) {
  const u32 min = static_cast<u32>(D3D12_RESIDENCY_PRIORITY_MINIMUM);
  const u32 low = rs::raw(rs::Priority::Low);
  const u32 normal = static_cast<u32>(D3D12_RESIDENCY_PRIORITY_NORMAL);
  const u32 elevated = rs::raw(rs::Priority::Elevated);
  const u32 critical = rs::raw(rs::Priority::Critical);
  const u32 max = static_cast<u32>(D3D12_RESIDENCY_PRIORITY_MAXIMUM);
  const auto same = [](u32 a, u32 b) { return a == b; };
  const auto rising = [](std::initializer_list<u32> values) { return std::is_sorted(values.begin(), values.end()); };
  CHECK(same(low, static_cast<u32>(D3D12_RESIDENCY_PRIORITY_LOW)));
  CHECK(same(critical, static_cast<u32>(D3D12_RESIDENCY_PRIORITY_HIGH)));
  CHECK(rising({min, low, normal, elevated, critical, max}) && !same(normal, elevated) && !same(min, low));
}

TEST(gpu_residency_texture_flags_classify_targets_uavs_and_read_only_textures) {
  // A read-only or streamed texture, also one no shader reads: left at NORMAL.
  CHECK(!rs::for_texture_flags(0) && !rs::for_texture_flags(0x8));
  // A render target or a depth buffer, also with unordered access: Critical.
  for (const u32 flags : {0x1u, 0x2u, 0x1u | 0x4u, 0x2u | 0x4u})
    CHECK(rs::for_texture_flags(flags) == rs::Priority::Critical);
  CHECK(rs::for_texture_flags(0x4) == rs::Priority::Elevated);
}

// residency.rs's set_residency_priority_succeeds_for_all_tiers_on_hardware
// (ignored there for want of a device; here it runs where the host has one).
TEST(gpu_residency_set_for_all_tiers_by_the_host) {
  const HMODULE d3d12 = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  REQUIRE(d3d12 != nullptr);
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(d3d12, "D3D12CreateDevice")));
  REQUIRE(create != nullptr);
  ID3D12Device* device = nullptr;
  if (FAILED(create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&device))) ||
      device == nullptr) {
    std::printf("  (no host D3D12 device: residency priorities not tested)\n");
    return;
  }
  if (!rs::enabled()) {
    std::printf("  (LARP_RESIDENCY_PRIORITY turns residency priorities off: not tested)\n");
    device->Release();
    return;
  }
  const auto before = rs::counts();
  // A committed card buffer shaders write: Elevated.
  D3D12_HEAP_PROPERTIES card{};
  card.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = 65536;
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  ID3D12Resource* written = nullptr;
  REQUIRE(SUCCEEDED(device->CreateCommittedResource(&card, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON,
                                                    nullptr, __uuidof(ID3D12Resource),
                                                    reinterpret_cast<void**>(&written))));
  rs::set_resource(device, written, rs::Priority::Elevated);
  // A committed upload buffer: Low.
  D3D12_HEAP_PROPERTIES upload{};
  upload.Type = D3D12_HEAP_TYPE_UPLOAD;
  desc.Flags = D3D12_RESOURCE_FLAG_NONE;
  ID3D12Resource* staged = nullptr;
  REQUIRE(SUCCEEDED(device->CreateCommittedResource(&upload, D3D12_HEAP_FLAG_NONE, &desc,
                                                    D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                    __uuidof(ID3D12Resource), reinterpret_cast<void**>(&staged))));
  rs::set_resource(device, staged, rs::Priority::Low);
  // A heap of card buffers: Critical.
  D3D12_HEAP_DESC heap_desc{};
  heap_desc.SizeInBytes = 65536;
  heap_desc.Properties = card;
  heap_desc.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
  ID3D12Heap* heap = nullptr;
  REQUIRE(SUCCEEDED(device->CreateHeap(&heap_desc, __uuidof(ID3D12Heap), reinterpret_cast<void**>(&heap))));
  rs::set_heap(device, heap, rs::Priority::Critical);
  // Nothing to set a priority of: nothing counted.
  rs::set_heap(device, nullptr, rs::Priority::Critical);
  rs::set_resource(nullptr, staged, rs::Priority::Low);

  const auto after = rs::counts();
  CHECK(after[0] - before[0] == 1);  // the heap
  CHECK(after[1] - before[1] == 1);  // the written buffer
  CHECK(after[2] - before[2] == 1);  // the upload buffer
  CHECK(after[3] - before[3] == 0);  // no failures
  heap->Release();
  staged->Release();
  written->Release();
  device->Release();
}

// perf_flags.rs's tests: unset or any other value leaves an optimization on;
// 0 or off turns it off, blanks around it or not.
#include "larp/gpu/perf_flags.h"

TEST(gpu_perf_flags_values) {
  namespace pf = larp::gpu::perf_flags;
  CHECK(pf::flag_on(std::nullopt));
  CHECK(!pf::opted_in(std::nullopt));
  for (const char* on : {"1", "on", " On ", "1\t"}) CHECK(pf::opted_in(on));
  for (const char* off : {"0", "off", "OFF", "", "unknown"}) CHECK(!pf::opted_in(off));
  for (const char* on : {"1", "on", "", "offs", "00"}) CHECK(pf::flag_on(on));
  for (const char* off : {"0", "off", "OFF", "Off", "0 ", " 0", "off ", "\t0\r\n"}) CHECK(!pf::flag_on(off));
  // A test's own answer, and the environment's back.
  const bool was = pf::opt_release_held();
  pf::detail::force(pf::Flag::OptReleaseHeld, !was);
  CHECK(pf::opt_release_held() == !was);
  pf::detail::force(pf::Flag::OptReleaseHeld, std::nullopt);
  CHECK(pf::opt_release_held() == was);
}
