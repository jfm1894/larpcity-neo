// indirect.rs's clamp (gpu/indirect.h) run on the host's card: one dispatch's groups in parts, each group in one part
// once, at every render size the layer gives (upstream larp #716).
#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <format>
#include <optional>
#include <string_view>

#include "check.h"
#include "larp/gpu/indirect.h"
#include "larp/gpu/rt_ready.h"

using namespace larp;
namespace rt = larp::gpu::rt;
namespace in = larp::gpu::indirect;

#define CK(...) CHECK((__VA_ARGS__))
#define RQ(...) REQUIRE((__VA_ARGS__))

namespace {

using Records = std::array<std::array<u32, 3>, in::kSplit>;

// The records the clamp makes of a dispatch of `given` groups in x, one in y and z: whole while the parts hold it,
// its first kPart groups over that.
Records parts(u32 given) {
  const u32 x = given <= in::kSplit * in::kPart ? given : std::min(given, in::kPart);
  Records r{};
  for (u32 part = 0; part < in::kSplit; ++part) {
    const u32 before = part * in::kPart;
    r[part] = {x > before ? std::min(x - before, in::kPart) : 0, 1, 1};
  }
  return r;
}

// One COM reference.
template <class T>
struct Com {
  T* p = nullptr;
  Com() = default;
  Com(const Com&) = delete;
  Com& operator=(const Com&) = delete;
  ~Com() {
    if (p != nullptr) p->Release();
  }
  T* operator->() const { return p; }
  IID iid() const { return __uuidof(T); }
  void** out() { return reinterpret_cast<void**>(&p); }
};

ID3D12Device* host_device() {
  static ID3D12Device* const device = []() -> ID3D12Device* {
    const HMODULE module = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (module == nullptr) return nullptr;
    using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
    const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(module, "D3D12CreateDevice")));
    ID3D12Device* made = nullptr;
    if (create == nullptr ||
        FAILED(create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&made))))
      return nullptr;
    return made;
  }();
  return device;
}

bool make_buffer(ID3D12Device* device, D3D12_HEAP_TYPE heap, u64 bytes, D3D12_RESOURCE_STATES state,
                 Com<ID3D12Resource>& out) {
  const D3D12_HEAP_PROPERTIES props{heap, D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_MEMORY_POOL_UNKNOWN, 1, 1};
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  d.Width = bytes;
  d.Height = d.DepthOrArraySize = d.MipLevels = 1;
  d.SampleDesc.Count = 1;
  d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  if (heap == D3D12_HEAP_TYPE_DEFAULT) d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  return SUCCEEDED(device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, out.iid(), out.out()));
}

// The real calls while it lives.
struct RealCalls {
  const rt::ReadyCalls saved = rt::ready_calls();
  RealCalls() { rt::set_ready_calls(rt::real_ready_calls()); }
  ~RealCalls() { rt::set_ready_calls(saved); }
  RealCalls(const RealCalls&) = delete;
  RealCalls& operator=(const RealCalls&) = delete;
};

// The records the card writes for a dispatch of `given` groups (none: something failed).
std::optional<Records> on_the_card(const rt::Pass& clamp, u32 given) {
  ID3D12Device* const device = host_device();
  constexpr u64 kBytes = sizeof(Records);
  Com<ID3D12Resource> src, dst, budget, back;
  if (!make_buffer(device, D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_STATE_GENERIC_READ, src) ||
      !make_buffer(device, D3D12_HEAP_TYPE_DEFAULT, kBytes, D3D12_RESOURCE_STATE_COMMON, dst) ||
      !make_buffer(device, D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_STATE_COMMON, budget) ||
      !make_buffer(device, D3D12_HEAP_TYPE_READBACK, kBytes, D3D12_RESOURCE_STATE_COPY_DEST, back))
    return std::nullopt;
  void* data = nullptr;
  if (FAILED(src->Map(0, nullptr, &data))) return std::nullopt;
  const std::array<u32, 3> record{given, 1, 1};
  std::memcpy(data, record.data(), sizeof record);
  src->Unmap(0, nullptr);
  Com<ID3D12CommandQueue> queue;
  Com<ID3D12CommandAllocator> allocator;
  Com<ID3D12GraphicsCommandList> list;
  Com<ID3D12Fence> fence;
  D3D12_COMMAND_QUEUE_DESC q{};
  q.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  if (FAILED(device->CreateCommandQueue(&q, queue.iid(), queue.out())) ||
      FAILED(device->CreateCommandAllocator(q.Type, allocator.iid(), allocator.out())) ||
      FAILED(device->CreateCommandList(0, q.Type, allocator.p, nullptr, list.iid(), list.out())) ||
      FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, fence.iid(), fence.out())))
    return std::nullopt;
  rt::bind(clamp, list.p);
  // As bound_split's: one dispatch record of 12 bytes, in parts. (The budget is a new buffer's zeros.)
  const in::Constants constants{2, 12, 1, 0, in::kInParts, 0};
  list->SetComputeRoot32BitConstants(0, static_cast<UINT>(constants.size()), constants.data(), 0);
  list->SetComputeRootShaderResourceView(1, src->GetGPUVirtualAddress());
  list->SetComputeRootShaderResourceView(2, src->GetGPUVirtualAddress());
  list->SetComputeRootUnorderedAccessView(3, dst->GetGPUVirtualAddress());
  list->SetComputeRootUnorderedAccessView(4, budget->GetGPUVirtualAddress());
  list->Dispatch(1, 1, 1);
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b.Transition = {dst.p, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE};
  list->ResourceBarrier(1, &b);
  list->CopyBufferRegion(back.p, 0, dst.p, 0, kBytes);
  if (FAILED(list->Close())) return std::nullopt;
  ID3D12CommandList* const lists[] = {list.p};
  queue->ExecuteCommandLists(1, lists);
  // (A null event: returns once the fence is there.)
  if (FAILED(queue->Signal(fence.p, 1)) || FAILED(fence->SetEventOnCompletion(1, nullptr)) ||
      FAILED(device->GetDeviceRemovedReason()) || FAILED(back->Map(0, nullptr, &data)))
    return std::nullopt;
  Records got{};
  std::memcpy(got.data(), data, kBytes);
  back->Unmap(0, nullptr);
  return got;
}

}  // namespace

TEST(indirect_parts_hold_the_final_gather_at_every_render_size) {
  // The shader has the count of parts as its own text.
  CK(in::kSource.find(std::format("static const uint SPLIT = {};", in::kSplit)) != std::string_view::npos);
  // 8 groups for each 16x16 tile.
  struct Size {
    u32 width, height;
  };
  for (const Size s : {Size{2560, 1440}, Size{2960, 1664}, Size{3840, 2160}, Size{3440, 1440}, Size{5120, 1440}})
    CK((s.width / 16) * (s.height / 16) * 8 <= in::kSplit * in::kPart);
}

TEST(indirect_the_card_gives_every_group_one_part) {
  ID3D12Device* const device = host_device();
  if (device == nullptr) {
    std::printf("  (no host D3D12 device: the clamp not run)\n");
    return;
  }
  const RealCalls real;
  device->AddRef();
  const rt::HostRef held(device, [](void* p) { static_cast<ID3D12Device*>(p)->Release(); });
  // The clamp's root signature has this shape (indirect_win.cpp).
  const auto clamp = rt::pass(held, "argument clamp", in::kSource, rt::RootShape{6, 2, 2});
  RQ(clamp.has_value());
  // Around what two parts held, the final gather at 2960x1664 and 3840x2160, what the parts hold, and one over it.
  for (const u32 given : {0u, 1u, 65'535u, 65'536u, 131'070u, 131'071u, 153'920u, 259'200u, 262'140u, 262'141u}) {
    const std::optional<Records> got = on_the_card(*clamp, given);
    RQ(got.has_value());
    CK(*got == parts(given));
    u32 groups = 0;
    for (const auto& r : *got) groups += r[0];
    CK(groups == (given <= 262'140u ? given : 65'535u));
  }
}
