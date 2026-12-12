// host.rs's root signatures of the card's own work: the real CardCalls (the host's D3D12SerializeRootSignature
// through root.h, the device's CreateRootSignature).
#include "larp/gpu/host_cardwork.h"

#include <d3dcommon.h>

#include <cstring>

#include "larp/gpu/root.h"

namespace larp::gpu::host {

namespace {

std::expected<std::vector<u8>, WinError> real_serialize(const D3D12_ROOT_SIGNATURE_DESC& desc,
                                                        D3D_ROOT_SIGNATURE_VERSION version) {
  ID3DBlob* blob = nullptr;
  const HRESULT hr = root::serialize(reinterpret_cast<const root::Desc*>(&desc), version,
                                     reinterpret_cast<void**>(&blob), nullptr);
  if (FAILED(hr)) {
    if (blob != nullptr) blob->Release();
    return std::unexpected(error_from_thread(hr));
  }
  if (blob == nullptr) return std::unexpected(error_empty());
  std::vector<u8> bytes(blob->GetBufferSize());
  if (!bytes.empty()) std::memcpy(bytes.data(), blob->GetBufferPointer(), bytes.size());
  blob->Release();
  return bytes;
}

std::expected<ID3D12RootSignature*, WinError> real_create_root_signature(ID3D12Device* device,
                                                                         std::span<const u8> bytes) {
  if (device == nullptr) return std::unexpected(error_empty());
  ID3D12RootSignature* root = nullptr;
  const HRESULT hr = device->CreateRootSignature(0, bytes.data(), bytes.size(), IID_PPV_ARGS(&root));
  if (FAILED(hr)) return std::unexpected(error_from_thread(hr));
  if (root == nullptr) return std::unexpected(error_empty());
  return root;
}

}  // namespace

CardCalls real_card_calls() noexcept {
  CardCalls r;
  r.serialize = real_serialize;
  r.create_root_signature = real_create_root_signature;
  return r;
}

}  // namespace larp::gpu::host
