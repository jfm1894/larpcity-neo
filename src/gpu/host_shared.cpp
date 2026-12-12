// host.rs's host buffers, part two (gpu-host-6b): Host::shared_scratch, shared_buffer, card_mapped_buffer and
// card_mapped_buffer_as (host.rs 17701-17931). Every D3D12 call and every call into nvapi, residency, hostmem, heaps
// and the adapter goes through host_buffers.h's `BufferCalls`. The Rust's static KIND (OnceLock<Option<Kind>>) is
// one std::call_once here, forgotten by detail::reset_buffer_switches.
#include "larp/gpu/host_buffers.h"

#include <d3d12.h>

#include <format>
#include <memory>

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
constexpr i32 kFeatureOptions16 = 45;
constexpr i32 kHeapTypeCustom = 4;
constexpr i32 kHeapTypeGpuUpload = 5;
constexpr i32 kPageWriteBack = 3;
constexpr i32 kPoolL0 = 1;
constexpr u32 kStateCommon = 0;
constexpr u32 kFlagUnorderedAccess = 4;
// D3D12_FEATURE_DATA_D3D12_OPTIONS16.
struct Options16 {
  i32 dynamic_depth_bias = 0;
  i32 gpu_upload_heap = 0;
};
static_assert(sizeof(Options16) == 8);
// The key the NVAPI CVV heap is kept alive under on its placed buffer (GUID::from_u128(0x4f78_1c83_9b0a_4d62_a3f1_
// 28e9_6c0d_5a11)).
constexpr GUID kCvvHeapKey = {0x4f78'1c83, 0x9b0a, 0x4d62, {0xa3, 0xf1, 0x28, 0xe9, 0x6c, 0x0d, 0x5a, 0x11}};

// How card memory the CPU maps is made: D3D12_HEAP_TYPE_GPU_UPLOAD, or a heap of NVAPI CPU-visible video memory.
enum class Mapped { GpuUpload, Cvv };
// card_mapped_buffer_as's KIND.
struct MappedKind {
  std::once_flag asked;
  std::optional<Mapped> kind;
};
std::atomic<MappedKind*> g_kind{nullptr};

MappedKind& mapped_kind() {
  MappedKind* k = g_kind.load(std::memory_order_acquire);
  if (k != nullptr) return *k;
  auto made = std::make_unique<MappedKind>();
  if (g_kind.compare_exchange_strong(k, made.get(), std::memory_order_acq_rel)) return *made.release();
  return *k;
}

// A buffer's D3D12_RESOURCE_DESC as the Rust writes it here.
D3D12_RESOURCE_DESC buffer_desc(u64 size, u32 flags) {
  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = size > 1 ? size : 1;
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.SampleDesc.Quality = 0;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  desc.Flags = static_cast<D3D12_RESOURCE_FLAGS>(flags);
  return desc;
}

// KIND's one question: GPU_UPLOAD where the device has it; else NVAPI CVV on a discrete NVIDIA card whose
// CPU-visible video memory is over 256 MiB; else none. Each answer said and noted for the F10 menu.
std::optional<Mapped> ask_kind(ID3D12Device* device, void* adapter) {
  const BufferCalls& calls = buffer_calls();
  Options16 options{};
  const i32 asked = calls.check_feature(device, kFeatureOptions16, &options, static_cast<u32>(sizeof options));
  if (asked >= 0 && options.gpu_upload_heap != 0) {
    say(Level::Info, "card memory the CPU maps supported=true way=\"GPU_UPLOAD\"");
    calls.note_status("D3D12 GPU_UPLOAD already active (CVV not needed)");
    return Mapped::GpuUpload;
  }
  if (calls.discrete_nvidia(adapter)) {
    if (const std::optional<u64> total = calls.cpu_visible_vidmem(device)) {
      if (calls.has_expanded_bar(*total)) {
        const u64 mib = *total >> 20;
        say(Level::Info,
            std::format("card memory the CPU maps supported=true way=\"NVAPI CVV\" cvv_mib={}", mib));
        calls.note_status(std::format("active: NVAPI CVV ({} MiB BAR1)", mib));
        return Mapped::Cvv;
      }
      const u64 mib = *total >> 20;
      say(Level::Info, std::format("card memory the CPU maps (NVAPI CVV is not larger than 256 MiB) supported=false "
                                   "cvv_mib={}",
                                   mib));
      calls.note_status(std::format("inactive: BAR1 only {} MiB (needs > 256 MiB)", mib));
      return std::nullopt;
    }
  }
  say(Level::Info, "card memory the CPU maps supported=false");
  calls.note_status("off or unavailable");
  return std::nullopt;
}

}  // namespace

namespace detail {
void reset_mapped_kind() noexcept {
  // The old answer is leaked: a thread may still read it.
  g_kind.store(nullptr, std::memory_order_release);
}
}  // namespace detail

std::optional<MappedBuffer> Host::shared_scratch(hostmem::Pool pool, u64 size, const std::source_location& caller) {
  const BufferCalls& calls = buffer_calls();
  // A piece of a heap of ours (heaps.h), not zeroed: the taker writes every byte it later reads.
  if (ID3D12Resource* buffer = calls.heaps_buffer(device, heaps::Kind::Shared, pool, size, kStateCommon,
                                                  kFlagUnorderedAccess, caller)) {
    void* data = nullptr;
    if (calls.map(buffer, &data) >= 0) return MappedBuffer{buffer, static_cast<u8*>(data)};
    release(buffer);
  }
  return shared_buffer(pool, size, caller);
}

std::optional<MappedBuffer> Host::shared_buffer(hostmem::Pool pool, u64 size, const std::source_location& caller) {
  const BufferCalls& calls = buffer_calls();
  if (calls.made_at != nullptr) calls.made_at("shared buffer", size, caller);
  report_counters().made[2].fetch_add(1, std::memory_order_relaxed);
  report_counters().made[3].fetch_add(size, std::memory_order_relaxed);
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = static_cast<D3D12_HEAP_TYPE>(kHeapTypeCustom);
  heap.CPUPageProperty = static_cast<D3D12_CPU_PAGE_PROPERTY>(kPageWriteBack);
  heap.MemoryPoolPreference = static_cast<D3D12_MEMORY_POOL>(kPoolL0);
  const D3D12_RESOURCE_DESC desc = buffer_desc(size, kFlagUnorderedAccess);
  ID3D12Resource* buffer = nullptr;
  void* data = nullptr;
  std::optional<WinError> failed;
  if (const i32 made = calls.create_committed(device, heap, D3D12_HEAP_FLAG_NONE, desc, kStateCommon, &buffer);
      made < 0) {
    failed = error_from_thread(made);
  } else if (buffer == nullptr) {
    failed = error_empty();
  } else if (const i32 mapped = calls.map(buffer, &data); mapped < 0) {
    failed = error_from_thread(mapped);
  }
  if (!failed) {
    calls.committed(pool, heap, buffer);
    calls.set_resource(device, buffer, residency::Priority::Low);
    note_buffer("shared", buffer, size);
    return MappedBuffer{buffer, static_cast<u8*>(data)};
  }
  say(Level::Warn, std::format("host buffers: no shared buffer error={} size={}", error_text(*failed), size));
  release(buffer);
  return std::nullopt;
}

std::optional<MappedBuffer> Host::card_mapped_buffer(hostmem::Pool pool, u64 size) {
  return card_mapped_buffer_as(pool, size, false);
}

std::optional<MappedBuffer> Host::card_mapped_buffer_as(hostmem::Pool pool, u64 size, bool uav) {
  MappedKind& k = mapped_kind();
  std::call_once(k.asked, [&k, this] { k.kind = ask_kind(device, adapter); });
  if (!k.kind) return std::nullopt;
  const Mapped kind = *k.kind;
  const BufferCalls& calls = buffer_calls();
  D3D12_HEAP_PROPERTIES reported{};
  reported.Type = static_cast<D3D12_HEAP_TYPE>(kHeapTypeGpuUpload);
  const D3D12_RESOURCE_DESC desc = buffer_desc(size, uav ? kFlagUnorderedAccess : 0u);
  // The CVV heap (ours until the end; the buffer keeps it alive), the buffer, its mapping.
  ID3D12Heap* placed = nullptr;
  ID3D12Resource* buffer = nullptr;
  void* data = nullptr;
  std::optional<WinError> failed;
  i32 created = 0;
  if (kind == Mapped::GpuUpload) {
    created = calls.create_committed(device, reported, D3D12_HEAP_FLAG_NONE, desc, kStateCommon, &buffer);
  } else {
    ID3D12Heap* heap = nullptr;
    created = calls.create_cpu_visible_heap(device, size, &heap);
    if (created >= 0 && heap == nullptr) {
      // Not in the Rust (its Ok holds a heap): a success without one is Error::empty.
      failed = error_empty();
    } else if (created >= 0) {
      created = calls.create_placed(device, heap, 0, desc, kStateCommon, &buffer);
      placed = heap;
    }
  }
  if (failed) {
    // The heap's empty success above.
  } else if (created < 0) {
    failed = error_from_thread(created);
  } else if (buffer == nullptr) {
    failed = error_empty();
  } else if (const i32 kept = placed != nullptr ? calls.set_private_interface(buffer, kCvvHeapKey, placed) : 0;
             kept < 0) {
    failed = error_from_thread(kept);
  } else if (const i32 mapped = calls.map(buffer, &data); mapped < 0) {
    failed = error_from_thread(mapped);
  }
  if (!failed) {
    calls.committed(pool, reported, buffer);
    if (placed != nullptr) {
      calls.set_heap(device, placed, residency::Priority::Elevated);
    } else {
      calls.set_resource(device, buffer, residency::Priority::Elevated);
    }
    note_buffer("mapped in the card's memory", buffer, size);
    release(placed);
    return MappedBuffer{buffer, static_cast<u8*>(data)};
  }
  say(Level::Warn, std::format("host buffers: no buffer in the card's memory that the CPU maps error={} size={}",
                               error_text(*failed), size));
  // The Rust's drop order: the buffer, then the heap.
  release(buffer);
  release(placed);
  return std::nullopt;
}

}  // namespace larp::gpu::host
