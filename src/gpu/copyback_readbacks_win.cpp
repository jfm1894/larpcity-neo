// copyback/readbacks.rs's calls outside itself (copyback.h ReadbacksCalls): the real ones. The host list's two
// (readback_writes, defer_backs) are host's to set (gpu-host-9b2).
//
// shadow_copy.h before windows.h: rpcndr.h's `small` macro would hit a member of its.
#include "larp/gpu/shadow_copy.h"

#include <windows.h>
#include <d3d12.h>

#include <string>
#include <string_view>

#include "larp/core/log.h"
#include "larp/gpu/copyback.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/shadow_table.h"
#include "larp/gpu/watch.h"

namespace larp::gpu::copyback::readbacks {

ReadbacksCalls real_readbacks_calls() noexcept {
  ReadbacksCalls c;
  c.finished = [] { return host::finished(); };
  c.read_back_buffer = [](u64 size) -> ID3D12Resource* {
    host::Host* const h = host::host();
    if (h == nullptr) return nullptr;
    return h->read_back_buffer(hostmem::Pool::ReadBack, size);
  };
  c.name = [](ID3D12Resource* buffer, std::string_view text) {
    host::name(buffer, [&] { return std::string(text); });
  };
  c.add_ref = [](ID3D12Resource* buffer) { buffer->AddRef(); };
  c.release = [](ID3D12Resource* buffer) { buffer->Release(); };
  c.read_title = [](usize start, std::span<u8> into) {
    return host::read_title(reinterpret_cast<const u8*>(start), into);
  };
  c.frame_current = [] { return frame::current(); };
  c.uav_barrier = [](ID3D12GraphicsCommandList* list) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    list->ResourceBarrier(1, &barrier);
  };
  c.copy_buffer = [](ID3D12GraphicsCommandList* list, ID3D12Resource* dst, u64 dst_offset, const shadow::Shadow& src,
                     u64 src_offset, u64 bytes) {
    list->CopyBufferRegion(dst, dst_offset, static_cast<ID3D12Resource*>(src.buffer.get()), src_offset, bytes);
  };
  c.map = [](ID3D12Resource* buffer, usize begin, usize end) -> u8* {
    void* data = nullptr;
    const D3D12_RANGE read{begin, end};
    if (FAILED(buffer->Map(0, &read, &data))) return nullptr;
    return static_cast<u8*>(data);
  };
  c.unmap = [](ID3D12Resource* buffer) {
    const D3D12_RANGE none{0, 0};
    buffer->Unmap(0, &none);
  };
  c.our_write = [](usize at, usize len, const u8* from) {
    watch::our_write(at, len, [&] { host::write_mapped(reinterpret_cast<u8*>(at), from, len); });
  };
  c.readback_written = [](u64 start) { return shadow::readback_written(start); };
  c.warn = [](std::string_view text) { log_text(Level::Warn, "larp_gpu::copyback::readbacks", text); };
  c.debug = [](std::string_view text) { log_text(Level::Debug, "larp_gpu::copyback::readbacks", text); };
  return c;
}

}  // namespace larp::gpu::copyback::readbacks
