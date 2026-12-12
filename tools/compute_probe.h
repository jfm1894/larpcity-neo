#pragma once
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>

using Microsoft::WRL::ComPtr;

static void check(HRESULT hr) {
  if (FAILED(hr)) throw hr;
}

static std::string read_file(const char* name) {
  std::ifstream f(name, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), {}};
}

template<class Record, class Compare>
static int probe(const char* file, UINT64 bytes, bool require_half, Record record, Compare compare) try {
  ComPtr<IDXGIFactory1> factory;
  check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
  ComPtr<ID3D12Device> dev;
  for (UINT i = 0;; ++i) {
    ComPtr<IDXGIAdapter1> adapter;
    const HRESULT hr = factory->EnumAdapters1(i, &adapter);
    if (hr == DXGI_ERROR_NOT_FOUND) return 77;
    check(hr);
    DXGI_ADAPTER_DESC1 desc{};
    check(adapter->GetDesc1(&desc));
    if (desc.VendorId != 0x10de) continue;
    check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)));
    std::printf("%ls %hs\n", desc.Description, file);
    break;
  }

  if (require_half) {
    D3D12_FEATURE_DATA_D3D12_OPTIONS4 caps{};
    if (FAILED(dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &caps, sizeof(caps))) ||
        !caps.Native16BitShaderOpsSupported) return 77;
  }
  D3D12_ROOT_PARAMETER args[2]{};
  args[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  args[0].Constants = {0, 0, 5};
  args[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
  D3D12_ROOT_SIGNATURE_DESC signature{};
  signature.NumParameters = 2;
  signature.pParameters = args;
  ComPtr<ID3DBlob> blob;
  check(D3D12SerializeRootSignature(&signature, D3D_ROOT_SIGNATURE_VERSION_1, &blob, nullptr));
  ComPtr<ID3D12RootSignature> root;
  check(dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root)));
  const auto dxil = read_file(file);
  D3D12_COMPUTE_PIPELINE_STATE_DESC pipeline{};
  pipeline.pRootSignature = root.Get();
  pipeline.CS = {dxil.data(), dxil.size()};
  ComPtr<ID3D12PipelineState> state;
  check(dev->CreateComputePipelineState(&pipeline, IID_PPV_ARGS(&state)));

  auto buffer = [&](bool readback) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = readback ? D3D12_HEAP_TYPE_READBACK : D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = desc.SampleDesc.Count = 1;
    desc.DepthOrArraySize = desc.MipLevels = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (!readback) desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ComPtr<ID3D12Resource> res;
    check(dev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                      readback ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                      nullptr, IID_PPV_ARGS(&res)));
    return res;
  };
  auto output = buffer(false), staging = buffer(true);
  ComPtr<ID3D12CommandQueue> queue;
  D3D12_COMMAND_QUEUE_DESC q{};
  check(dev->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)));
  ComPtr<ID3D12CommandAllocator> alloc;
  check(dev->CreateCommandAllocator(q.Type, IID_PPV_ARGS(&alloc)));
  ComPtr<ID3D12GraphicsCommandList> list;
  check(dev->CreateCommandList(0, q.Type, alloc.Get(), state.Get(), IID_PPV_ARGS(&list)));
  list->SetComputeRootSignature(root.Get());
  list->SetComputeRootUnorderedAccessView(1, output->GetGPUVirtualAddress());
  record(list.Get());
  D3D12_RESOURCE_BARRIER barrier{};
  barrier.Transition = {output.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE};
  list->ResourceBarrier(1, &barrier);
  list->CopyResource(staging.Get(), output.Get());
  check(list->Close());
  ID3D12CommandList* lists[] = {list.Get()};
  queue->ExecuteCommandLists(1, lists);
  ComPtr<ID3D12Fence> fence;
  check(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
  check(queue->Signal(fence.Get(), 1));
  check(fence->SetEventOnCompletion(1, nullptr));
  check(dev->GetDeviceRemovedReason());
  void* data{};
  check(staging->Map(0, nullptr, &data));
  auto r = static_cast<const UINT*>(data);
  const int status = compare(r);
  staging->Unmap(0, nullptr);
  return status;
} catch (HRESULT hr) {
  std::printf("D3D12 failure %08lx\n", static_cast<unsigned long>(hr));
  return 1;
}
