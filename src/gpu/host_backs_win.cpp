// host.rs's HostList card constants and defer_fill (gpu-host-9b2): the real BacksCalls.
#include "larp/gpu/host_backs.h"

#include <string>

#include "larp/gpu/host.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/pieces.h"
#include "larp/gpu/shadow_copy.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d12.h>

namespace larp::gpu::host {

BacksCalls real_backs_calls_win() noexcept {
  BacksCalls c;
  c.pieces_readable = [](u64 at, u64 len) { return pieces::readable(at, len, pieces::Reader::Fill); };
  c.host = []() -> Host* { return host::host(); };
  c.constants_buffer = [](Host* h, u64 size) -> ID3D12Resource* {
    ID3D12Resource* const buffer = h->uav_buffer(hostmem::Pool::Bind, size);
    if (buffer != nullptr) name(buffer, [] { return std::string("list constants on the card"); });
    return buffer;
  };
  c.offset_in = [](const shadow::Shadow& copy, u64 address) { return copy.offset_in(address); };
  c.left = [](const shadow::Shadow& copy, u64 address) { return copy.left(address); };
  c.shadow_buffer = [](const shadow::Shadow& copy) { return static_cast<ID3D12Resource*>(copy.buffer.get()); };
  c.gpu_address = [](ID3D12Resource* buffer) -> u64 { return buffer->GetGPUVirtualAddress(); };
  return c;
}

}  // namespace larp::gpu::host
