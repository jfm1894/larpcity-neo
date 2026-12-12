// host.rs's lists' scratch and budget (gpu-host-9a): the real D3D12 calls of ScratchCalls.
#include "larp/gpu/host_scratch.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d12.h>

#include <vector>

namespace larp::gpu::host {

u64 real_scratch_gpu_address(ID3D12Resource* buffer) { return buffer->GetGPUVirtualAddress(); }

void real_scratch_add_ref(ID3D12Resource* buffer) { buffer->AddRef(); }

void real_scratch_release(ID3D12Resource* buffer) { buffer->Release(); }

bool real_has_list2(ID3D12GraphicsCommandList* list) {
  ID3D12GraphicsCommandList2* list2 = nullptr;
  if (FAILED(list->QueryInterface(IID_PPV_ARGS(&list2))) || list2 == nullptr) return false;
  list2->Release();
  return true;
}

void real_write_buffer_immediate(ID3D12GraphicsCommandList* list, std::span<const std::pair<u64, u32>> writes) {
  ID3D12GraphicsCommandList2* list2 = nullptr;
  if (FAILED(list->QueryInterface(IID_PPV_ARGS(&list2))) || list2 == nullptr) return;
  std::vector<D3D12_WRITEBUFFERIMMEDIATE_PARAMETER> made;
  made.reserve(writes.size());
  for (const auto& [dest, value] : writes) made.push_back({dest, value});
  list2->WriteBufferImmediate(static_cast<UINT>(made.size()), made.data(), nullptr);
  list2->Release();
}

}  // namespace larp::gpu::host
