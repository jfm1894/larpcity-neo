// rt.rs's binding side: the real ShowCalls (gpu/rt_show.h): the site table's lookup, the host list's keep and
// deferred work, the structure view made on the host device, descriptor's structure_view_at and remake,
// host::retire, the reference a slot adopts and the warn lines.
#include "larp/gpu/rt_show.h"

#include <windows.h>
#include <d3d12.h>

#include <memory>
#include <string>
#include <utility>

#include "larp/core/log.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_retire.h"
#include "larp/shader/emit/sites.h"

namespace larp::gpu::rt {

ShowCalls real_show_calls() noexcept {
  ShowCalls c;
  c.program = [](u64 hash) { return shader::emit::sites::program(hash); };
  c.keep = [](const list::HostList* list, const HostRef& r) {
    list->keep_resource(static_cast<ID3D12Resource*>(r.get()));
  };
  c.defer_host = [](const list::HostList* list, std::move_only_function<void()> work) {
    list->defer_host(std::move(work));
  };
  c.make_view = [](u64 gpu, usize at) {
    host::Host* h = host::host_if_initialized();
    if (h == nullptr || h->device == nullptr) return false;
    D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
    desc.Format = DXGI_FORMAT_UNKNOWN;
    desc.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    desc.RaytracingAccelerationStructure.Location = gpu;
    // A slot of our heap; a structure view names no resource.
    h->device->CreateShaderResourceView(nullptr, &desc, D3D12_CPU_DESCRIPTOR_HANDLE{at});
    return true;
  };
  c.structure_view_at = [](u64 handle) { return descriptor::structure_view_at(handle); };
  c.remake = [](u64 handle) { descriptor::remake(handle, descriptor::host::By::Write); };
  c.retire_holds = [](std::shared_ptr<Holds> holds) { host::retire(std::move(holds)); };
  c.retire_span = [](Held span) { host::retire(std::move(span)); };
  c.retire_remake = [](Remake remake) { host::retire(std::move(remake)); };
  c.adopt = [](const HostRef& r) -> ID3D12Resource* {
    auto* resource = static_cast<ID3D12Resource*>(r.get());
    if (resource != nullptr) resource->AddRef();
    return resource;
  };
  c.said_dropped = [] {
    LARP_LOG(Warn, "gpu",
             "host ray tracing: a program translated with ray queries is dispatched before the host side is ready "
             "(no builder call yet, the builder not hooked, or the tier refused): its dispatches are dropped until it "
             "is");
  };
  c.said_none_shown = [](std::string_view hash) {
    LARP_LOG(Warn, "gpu",
             "host ray tracing: a program that picks structures from the view heap is dispatched while no heap slot "
             "shows a structure: a slot its records name holds no structure view of the layer's",
             log_arg("hash", std::string(hash)));
  };
  c.said_walks = [](std::string_view hash) {
    LARP_LOG(Warn, "gpu", "host ray tracing: a program with query sites runs with its walks (its translation says why)",
             log_arg("hash", std::string(hash)));
  };
  c.said_unbuilt = [](std::string_view hash) {
    LARP_LOG(Warn, "gpu",
             "host ray tracing: a program runs with its walks of the console's structures, which nothing builds",
             log_arg("hash", std::string(hash)));
  };
  return c;
}

}  // namespace larp::gpu::rt
