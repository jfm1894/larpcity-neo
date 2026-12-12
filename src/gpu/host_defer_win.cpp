// host.rs's Deferred (gpu-host-9b1): the real AddRef/Release of DeferCalls and HostList::keep of a resource.
#include "larp/gpu/host_defer.h"
#include "larp/gpu/host_list.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d12.h>

namespace larp::gpu::host {

void real_add_ref_unknown(IUnknown* object) { object->AddRef(); }

void real_release_unknown(IUnknown* object) { object->Release(); }

}  // namespace larp::gpu::host

namespace larp::gpu::list {

void HostList::keep_resource(ID3D12Resource* object) const { keep(static_cast<IUnknown*>(object)); }

}  // namespace larp::gpu::list
