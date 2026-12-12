// host.rs's host buffers, part three (gpu-host-6c): Host::uav_buffer, owned_title_buffer, uav_buffer_in_heap and
// uav_buffer_from (host.rs 17933-18111), buffers in the card's own memory that shaders may write. Every D3D12 call
// and every call into hostmem, residency and made goes through host_buffers.h's `BufferCalls`; the cast to
// ID3D12Device10 is host_device.h's device10_of (DeviceCalls::device10).
#include "larp/gpu/host_buffers.h"

#include <d3d12.h>

#include <format>
#include <limits>

#include "larp/gpu/host.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_report.h"

namespace larp::gpu::host {

namespace {

void say(Level level, std::string_view text) {
  if (auto log = device_calls().log) {
    log(level, text);
  } else {
    log_text(level, "larp_gpu::host", text);
  }
}

void release(void* object) {
  if (object != nullptr && device_calls().release != nullptr) device_calls().release(object);
}

// D3D12 values (the SDK's names; numbers so that an older SDK builds too).
constexpr u32 kStateCommon = 0;
constexpr u32 kFlagUnorderedAccess = 4;
constexpr i32 kHeapTypeDefault = 1;
constexpr i32 kHeapFlagAllowOnlyBuffers = 0xC0;
constexpr i32 kLayoutUndefined = -1;

// A buffer's D3D12_RESOURCE_DESC as the Rust writes it here: unordered access.
D3D12_RESOURCE_DESC uav_desc(u64 size) {
  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = size > 1 ? size : 1;
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.SampleDesc.Quality = 0;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  desc.Flags = static_cast<D3D12_RESOURCE_FLAGS>(kFlagUnorderedAccess);
  return desc;
}

// The same as a D3D12_RESOURCE_DESC1 (no sampler feedback region).
D3D12_RESOURCE_DESC1 uav_desc1(u64 size) {
  D3D12_RESOURCE_DESC1 desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = size > 1 ? size : 1;
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.SampleDesc.Quality = 0;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  desc.Flags = static_cast<D3D12_RESOURCE_FLAGS>(kFlagUnorderedAccess);
  return desc;
}

D3D12_HEAP_PROPERTIES default_heap() {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = static_cast<D3D12_HEAP_TYPE>(kHeapTypeDefault);
  return heap;
}

// made::at("card buffer") for `caller` and MADE[4..5].
void count_card_buffer(u64 size, const std::source_location& caller) {
  const BufferCalls& calls = buffer_calls();
  if (calls.made_at != nullptr) calls.made_at("card buffer", size, caller);
  report_counters().made[4].fetch_add(1, std::memory_order_relaxed);
  report_counters().made[5].fetch_add(size, std::memory_order_relaxed);
}

}  // namespace

ID3D12Resource* Host::uav_buffer(hostmem::Pool pool, u64 size, const std::source_location& caller) {
  const BufferCalls& calls = buffer_calls();
  count_card_buffer(size, caller);
  const D3D12_HEAP_PROPERTIES heap = default_heap();
  const D3D12_RESOURCE_DESC desc = uav_desc(size);
  ID3D12Resource* buffer = nullptr;
  const i32 made = calls.create_committed(device, heap, D3D12_HEAP_FLAG_NONE, desc, kStateCommon, &buffer);
  if (made >= 0) {
    // A success without a buffer is none, unsaid (the Rust's Ok(()) with None).
    if (buffer != nullptr) {
      calls.committed(pool, heap, buffer);
      calls.set_resource(device, buffer, residency::Priority::Elevated);
      note_buffer("unordered access", buffer, size);
    }
    return buffer;
  }
  const WinError error = error_from_thread(made);
  say(Level::Warn, std::format("host buffers: no unordered-access buffer error={} size={}", error_text(error), size));
  release(buffer);
  return nullptr;
}

ID3D12Resource* Host::owned_title_buffer(u64 size, ID3D12Heap* heap, u64 offset) {
  ID3D12Device10* d10 = device10_of(device);
  if (d10 == nullptr) return nullptr;
  const BufferCalls& calls = buffer_calls();
  const D3D12_RESOURCE_DESC1 desc = uav_desc1(size);
  ID3D12Resource* buffer = nullptr;
  i32 made = 0;
  if (heap != nullptr) {
    made = calls.create_placed2(d10, heap, offset, desc, kLayoutUndefined, &buffer);
  } else {
    // The Rust's made::at has no #[track_caller] here: the place is this function's.
    count_card_buffer(size, std::source_location::current());
    const D3D12_HEAP_PROPERTIES props = default_heap();
    made = calls.create_committed3(d10, props, D3D12_HEAP_FLAG_NONE, desc, kLayoutUndefined, &buffer);
    if (made >= 0 && buffer != nullptr) {
      calls.committed(hostmem::Pool::Copies, props, buffer);
      calls.set_resource(device, buffer, residency::Priority::Elevated);
      note_buffer("unordered access", buffer, size);
    }
  }
  if (made >= 0) {
    release(d10);
    return buffer;
  }
  const WinError error = error_from_thread(made);
  say(Level::Warn, std::format("host buffers: no GPU-owned title buffer error={} size={} placed={}",
                               error_text(error), size, heap != nullptr));
  // The Rust's drop order: the buffer, then the device's cast.
  release(buffer);
  release(d10);
  return nullptr;
}

std::optional<HeapBuffer> Host::uav_buffer_in_heap(hostmem::Pool pool, u64 size, u64 lead,
                                                   const std::source_location& caller) {
  const BufferCalls& calls = buffer_calls();
  count_card_buffer(size, caller);
  D3D12_HEAP_DESC desc{};
  const u64 whole = lead > std::numeric_limits<u64>::max() - size ? std::numeric_limits<u64>::max() : lead + size;
  desc.SizeInBytes = whole > 1 ? whole : 1;
  desc.Properties = default_heap();
  desc.Alignment = 0;
  desc.Flags = static_cast<D3D12_HEAP_FLAGS>(kHeapFlagAllowOnlyBuffers);
  ID3D12Heap* heap = nullptr;
  const i32 made = calls.create_heap(device, desc, &heap);
  if (made < 0 || heap == nullptr) {
    if (made < 0) (void)error_from_thread(made);
    // The Rust's made.ok().and(heap) lets go of a heap put out with a failure before the line.
    release(heap);
    say(Level::Warn,
        std::format("host buffers: no heap in the card's memory for an unordered-access buffer size={}", size));
    return std::nullopt;
  }
  calls.heap_counted(pool, heap);
  calls.set_heap(device, heap, residency::Priority::Elevated);
  ID3D12Resource* buffer = uav_buffer_from(heap, lead, size);
  if (buffer == nullptr) {
    release(heap);
    return std::nullopt;
  }
  note_buffer("unordered access, over a heap of its own", buffer, size);
  return HeapBuffer{buffer, heap};
}

ID3D12Resource* Host::uav_buffer_from(ID3D12Heap* heap, u64 from, u64 size) {
  const D3D12_RESOURCE_DESC desc = uav_desc(size);
  ID3D12Resource* buffer = nullptr;
  const i32 made = buffer_calls().create_placed(device, heap, from, desc, kStateCommon, &buffer);
  if (made >= 0) return buffer;
  const WinError error = error_from_thread(made);
  say(Level::Warn, std::format("host buffers: no unordered-access buffer placed in its heap error={} from={} size={}",
                               error_text(error), from, size));
  release(buffer);
  return nullptr;
}

}  // namespace larp::gpu::host
