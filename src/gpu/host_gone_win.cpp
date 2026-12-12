// host_gone.h's real calls: SetPrivateDataInterface, the COM count (host.rs references), GetDesc, host::name,
// frame::current and the log. shows::gone stays null (shows.rs, diagnostics, not ported).
#include <d3d12.h>
#include <windows.h>

#include <cstddef>

#include "larp/gpu/frame.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_gone.h"

namespace larp::gpu::host {

// Gone is handed to the host as an IUnknown*: its methods' plain calling convention is COM's only on x64.
static_assert(sizeof(void*) == 8);
static_assert(sizeof(Guid) == sizeof(GUID) && offsetof(Guid, data1) == offsetof(GUID, Data1) &&
              offsetof(Guid, data2) == offsetof(GUID, Data2) && offsetof(Guid, data3) == offsetof(GUID, Data3) &&
              offsetof(Guid, data4) == offsetof(GUID, Data4));

namespace {

std::expected<void, WinError> real_set_private(ID3D12Resource* object, const Guid& key, void* unknown) {
  const HRESULT hr =
      object->SetPrivateDataInterface(reinterpret_cast<const GUID&>(key), static_cast<IUnknown*>(unknown));
  if (FAILED(hr)) return std::unexpected(error_from_thread(hr));
  return {};
}

// host.rs's references: an AddRef and a Release leave the count as it was, and the Release returns it.
u32 real_references(ID3D12Resource* object) {
  object->AddRef();
  return object->Release();
}

GoneShape real_desc(ID3D12Resource* object) {
  const D3D12_RESOURCE_DESC d = object->GetDesc();
  return GoneShape{d.Width,
                   d.Height,
                   d.DepthOrArraySize,
                   d.MipLevels,
                   static_cast<i32>(d.Format),
                   static_cast<i32>(d.Flags)};
}

void real_name(ID3D12Resource* object, const std::function<std::string()>& text) { name(object, text); }

u64 real_frame() { return frame::current(); }

void real_log(Level level, std::string_view text) { log_text(level, "larp_gpu::host", text); }

}  // namespace

GoneCalls detail::real_gone_calls() {
  GoneCalls c;
  c.set_private_data_interface = &real_set_private;
  c.references = &real_references;
  c.desc = &real_desc;
  c.name = &real_name;
  c.frame = &real_frame;
  c.log = &real_log;
  return c;
}

}  // namespace larp::gpu::host
