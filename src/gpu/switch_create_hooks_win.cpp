// The C++ GPU layer's switch-on, part j items 22-23 (gpu/switch_hooks.h): what host.rs's device creation tells the
// translator and the native pipelines' blobs about the adapter, and the adapter neo/card.rs reserves with.
// Before any header that brings in the Windows SDK's `small`/`interface` macros (as switch_on_win.cpp does).
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"
#include "larp/gpu/switch_hooks.h"

#include <array>
#include <format>
#include <optional>
#include <span>

#include <windows.h>

#include <d3d12.h>
#include <dxgi1_6.h>

#include "larp/core/log.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_pure.h"
#include "larp/gpu/neo_card.h"
#include "larp/gpu/pipeline_parts.h"
#include "larp/shader/emit/emit.h"

namespace larp::gpu {
namespace {

namespace blobs = pipeline::blobs;

// NVIDIA's PCI vendor.
constexpr u32 kNvidia = 0x10de;

// host.rs's create: NVIDIA's graphics stages read user data at rows the driver cannot know (emit's USER_ZERO),
// whichever way the device was chosen. Before the first shader is looked up (the cache's identity holds it).
void adapter_found(void* adapter) {
  DXGI_ADAPTER_DESC1 desc{};
  const bool nvidia = adapter != nullptr && SUCCEEDED(static_cast<IDXGIAdapter3*>(adapter)->GetDesc1(&desc)) &&
                      desc.VendorId == kNvidia;
  shader::emit::set_host_nvidia(nvidia);
}

// host.rs windows_pipeline_identity: native driver blob compatibility for the adapter the device was made on.
std::optional<blobs::WindowsIdentity> windows_pipeline_identity(IDXGIAdapter3* adapter, bool pix) {
  DXGI_ADAPTER_DESC1 d{};
  if (FAILED(adapter->GetDesc1(&d))) return std::nullopt;
  // The LUID addresses this adapter in the current boot. Windows returns a device interface path, which identifies
  // the instance across boots.
  DISPLAYCONFIG_ADAPTER_NAME name{};
  name.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_ADAPTER_NAME;
  name.header.size = sizeof name;
  name.header.adapterId = d.AdapterLuid;
  name.header.id = 0;
  const LONG status = DisplayConfigGetDeviceInfo(&name.header);
  std::array<u16, std::size(decltype(name.adapterDevicePath){})> path{};
  for (usize i = 0; i < path.size(); ++i) path[i] = static_cast<u16>(name.adapterDevicePath[i]);
  host::AdapterDesc desc;
  for (usize i = 0; i < desc.description.size(); ++i) desc.description[i] = static_cast<u16>(d.Description[i]);
  desc.vendor = d.VendorId;
  desc.device = d.DeviceId;
  desc.subsys = d.SubSysId;
  desc.revision = d.Revision;
  desc.flags = d.Flags;
  const auto [identity_name, used_description] = host::adapter_identity_name(
      desc, status == 0 ? std::optional<std::span<const u16>>(std::span<const u16>(path)) : std::nullopt);
  if (used_description) {
    LARP_LOG(Debug, "larp_gpu::host", "host adapter: using DXGI description for native pipeline identity",
             log_arg("status", status));
  }
  // The adapter's driver package version, shared by its D3D9, D3D11 and D3D12 UMDs since WDDM 2.3.
  LARGE_INTEGER driver{};
  if (const HRESULT hr = adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &driver); FAILED(hr)) {
    LARP_LOG(Debug, "larp_gpu::host", "host adapter: no driver package version",
             log_arg("error", static_cast<u32>(hr)));
    return std::nullopt;
  }
  return host::adapter_identity(desc, identity_name, static_cast<u64>(driver.QuadPart), pix);
}

// The identity between the two entries of one host::create, which runs once and on one thread (host.h's
// WindowsIdentity is the blobs' one, unnamed there).
std::optional<blobs::WindowsIdentity>& identity() {
  static std::optional<blobs::WindowsIdentity> kept;
  return kept;
}

}  // namespace

void fill_switch_create_hooks() {
  host::CreateCalls create = host::create_calls();
  create.adapter_found = &adapter_found;
  create.pipeline_identity = [](void* adapter, bool pix) -> host::WindowsIdentity* {
    identity() = windows_pipeline_identity(static_cast<IDXGIAdapter3*>(adapter), pix);
    return identity() ? reinterpret_cast<host::WindowsIdentity*>(&*identity()) : nullptr;
  };
  create.set_windows_identity = [](host::WindowsIdentity* given) {
    blobs::set_windows_identity(
        given != nullptr ? std::optional(*reinterpret_cast<const blobs::WindowsIdentity*>(given)) : std::nullopt);
  };
  host::set_create_calls(create);

  // neo/card.rs's adapter: its caller's host's, whose device is made by then.
  neo::card::CardCalls card = neo::card::card_calls();
  card.host_adapter_luid = [](u64* out) {
    const host::Host* const h = host::host_if_initialized();
    if (h == nullptr) return false;
    const LUID luid = h->device->GetAdapterLuid();
    *out = (u64{static_cast<u32>(luid.HighPart)} << 32) | luid.LowPart;
    return true;
  };
  neo::card::set_card_calls(card);
}

}  // namespace larp::gpu
