// host.rs's host buffers, part one (gpu-host-6a): notes, names, Counted, Host::read_back_buffer and upload_buffer.
#include "larp/gpu/host_buffers.h"

#include <d3d12.h>

#include <format>
#include <memory>

#include "larp/gpu/host.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"

namespace larp::gpu::host {

namespace {

std::atomic<const BufferCalls*> g_calls{nullptr};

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

// notes_on's and names_on's OnceLocks.
struct Switches {
  std::once_flag notes_asked, names_asked;
  bool notes = false;
  bool names = false;
};
std::atomic<Switches*> g_switches{nullptr};

Switches& switches() {
  Switches* s = g_switches.load(std::memory_order_acquire);
  if (s != nullptr) return *s;
  auto made = std::make_unique<Switches>();
  if (g_switches.compare_exchange_strong(s, made.get(), std::memory_order_acq_rel)) return *made.release();
  return *s;
}

// crate::aftermath::wanted, in a build with the `aftermath` feature: no build has it.
constexpr bool aftermath_wanted() noexcept { return false; }

// String's encode_utf16 (the text is UTF-8).
std::u16string utf16_of(std::string_view text) {
  std::u16string out;
  out.reserve(text.size());
  for (usize i = 0; i < text.size();) {
    const u8 b = static_cast<u8>(text[i]);
    u32 c = 0;
    usize n = 1;
    if (b < 0x80) {
      c = b;
    } else if (b < 0xE0) {
      c = b & 0x1Fu;
      n = 2;
    } else if (b < 0xF0) {
      c = b & 0x0Fu;
      n = 3;
    } else {
      c = b & 0x07u;
      n = 4;
    }
    for (usize k = 1; k < n && i + k < text.size(); ++k) c = (c << 6) | (static_cast<u8>(text[i + k]) & 0x3Fu);
    i += n;
    if (c >= 0x10000) {
      c -= 0x10000;
      out.push_back(static_cast<char16_t>(0xD800 + (c >> 10)));
      out.push_back(static_cast<char16_t>(0xDC00 + (c & 0x3FF)));
    } else {
      out.push_back(static_cast<char16_t>(c));
    }
  }
  return out;
}

// A buffer's D3D12_RESOURCE_DESC as the Rust writes it for a committed host buffer.
D3D12_RESOURCE_DESC buffer_desc(u64 size) {
  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = size > 1 ? size : 1;
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.SampleDesc.Quality = 0;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  return desc;
}

void gone_attach(ID3D12Resource* object, const char* what, std::string shape) {
  if (auto attach = gone_hooks().attach) attach(object, what, std::move(shape));
}

}  // namespace

const BufferCalls& buffer_calls() noexcept {
  const BufferCalls* calls = g_calls.load(std::memory_order_acquire);
  if (calls != nullptr) return *calls;
  static const BufferCalls real = real_buffer_calls();
  return real;
}

void set_buffer_calls(const BufferCalls& calls) noexcept {
  BufferCalls merged = real_buffer_calls();
  const auto take = [](auto& into, auto from) {
    if (from != nullptr) into = from;
  };
  take(merged.note_env, calls.note_env);
  take(merged.name_objects, calls.name_objects);
  take(merged.host_device, calls.host_device);
  take(merged.gpu_address, calls.gpu_address);
  take(merged.texture_desc, calls.texture_desc);
  take(merged.allocation_size, calls.allocation_size);
  take(merged.as_object, calls.as_object);
  take(merged.set_name, calls.set_name);
  take(merged.heaps_buffer, calls.heaps_buffer);
  take(merged.map, calls.map);
  take(merged.create_committed, calls.create_committed);
  take(merged.committed, calls.committed);
  take(merged.set_resource, calls.set_resource);
  take(merged.made_at, calls.made_at);
  take(merged.check_feature, calls.check_feature);
  take(merged.discrete_nvidia, calls.discrete_nvidia);
  take(merged.note_status, calls.note_status);
  take(merged.cpu_visible_vidmem, calls.cpu_visible_vidmem);
  take(merged.has_expanded_bar, calls.has_expanded_bar);
  take(merged.create_cpu_visible_heap, calls.create_cpu_visible_heap);
  take(merged.create_placed, calls.create_placed);
  take(merged.set_private_interface, calls.set_private_interface);
  take(merged.set_heap, calls.set_heap);
  take(merged.create_heap, calls.create_heap);
  take(merged.heap_counted, calls.heap_counted);
  take(merged.create_placed2, calls.create_placed2);
  take(merged.create_committed3, calls.create_committed3);
  // The tables set stay for the process (a few per test run).
  g_calls.store(new BufferCalls(merged), std::memory_order_release);
}

// ---- notes ----

bool notes_on() {
  Switches& s = switches();
  std::call_once(s.notes_asked, [&s] {
    const std::optional<std::string> value = buffer_calls().note_env();
    s.notes = value.has_value() && *value == "1";
  });
  return s.notes;
}

void note_buffer(const char* what, ID3D12Resource* buffer, u64 size) {
  if (size < kNoteFloor || !notes_on()) return;
  const u64 at = buffer_calls().gpu_address(buffer);
  say(Level::Debug, std::format("noted host objects: a buffer made what=\"{}\" size={} at={:#x}", what, size, at));
  gone_attach(buffer, what, std::format("size={} at={:#x}", size, at));
}

void note_texture(const char* what, ID3D12Resource* texture) {
  if (!notes_on()) return;
  ID3D12Device* device = buffer_calls().host_device();
  if (device == nullptr) return;
  D3D12_RESOURCE_DESC desc{};
  buffer_calls().texture_desc(texture, &desc);
  const u64 size = buffer_calls().allocation_size(device, desc);
  if (size < kNoteFloor) return;
  std::string shape = std::format("size={} {}x{}x{} levels={} format={} flags={:#x}", size, desc.Width, desc.Height,
                                  desc.DepthOrArraySize, desc.MipLevels, static_cast<i32>(desc.Format),
                                  static_cast<u32>(static_cast<i32>(desc.Flags)));
  say(Level::Debug, std::format("noted host objects: a texture made, {} what=\"{}\"", shape, what));
  gone_attach(texture, what, std::move(shape));
}

// ---- names ----

bool names_on() {
  Switches& s = switches();
  std::call_once(s.names_asked, [&s] {
    s.names = create_calls().dred_on() || aftermath_wanted() || buffer_calls().name_objects();
  });
  return s.names;
}

namespace detail {

void* nameable(void* object) {
  if (!names_on()) return nullptr;
  return buffer_calls().as_object(object);
}

void set_name(void* object, std::string_view text) {
  buffer_calls().set_name(object, utf16_of(text));
  release(object);
}

void reset_buffer_switches() noexcept {
  // The old answers are leaked: a thread may still read them.
  g_switches.store(nullptr, std::memory_order_release);
  reset_mapped_kind();
}

}  // namespace detail

// ---- Counted ----

Counted::Counted() noexcept {
  report_counters().alive[0].fetch_add(1, std::memory_order_relaxed);
  report_counters().lists[3].fetch_add(1, std::memory_order_relaxed);
}

Counted::Counted(Counted&& other) noexcept
    : fresh_(other.fresh_.load(std::memory_order_relaxed)), live_(std::exchange(other.live_, false)) {}

Counted::~Counted() {
  if (!live_) return;
  report_counters().alive[0].fetch_sub(1, std::memory_order_relaxed);
  used();
}

void Counted::used() noexcept {
  if (fresh_.exchange(false, std::memory_order_relaxed)) {
    report_counters().lists[3].fetch_sub(1, std::memory_order_relaxed);
  }
}

// ---- Host's buffers ----

ID3D12Resource* Host::read_back_buffer(hostmem::Pool pool, u64 size, const std::source_location& caller) {
  const BufferCalls& calls = buffer_calls();
  // A piece of a heap of ours (heaps.h): a copy fills what is read from it.
  if (ID3D12Resource* buffer = calls.heaps_buffer(device, heaps::Kind::ReadBack, pool, size, kStateCopyDest,
                                                  D3D12_RESOURCE_FLAG_NONE, caller)) {
    note_buffer("read-back", buffer, size);
    return buffer;
  }
  if (calls.made_at != nullptr) calls.made_at("read-back buffer", size, caller);
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_READBACK;
  const D3D12_RESOURCE_DESC desc = buffer_desc(size);
  ID3D12Resource* buffer = nullptr;
  const i32 made = calls.create_committed(device, heap, D3D12_HEAP_FLAG_NONE, desc, kStateCopyDest, &buffer);
  if (made >= 0) {
    if (buffer != nullptr) {
      calls.committed(pool, heap, buffer);
      calls.set_resource(device, buffer, residency::Priority::Low);
      note_buffer("read-back", buffer, size);
    }
    return buffer;
  }
  const WinError e = error_from_thread(made);
  say(Level::Warn, std::format("host buffers: no read-back buffer error={} size={}", error_text(e), size));
  release(buffer);
  return nullptr;
}

std::optional<UploadBuffer> Host::upload_buffer(hostmem::Pool pool, u64 size, const std::source_location& caller) {
  const BufferCalls& calls = buffer_calls();
  report_counters().made[0].fetch_add(1, std::memory_order_relaxed);
  report_counters().made[1].fetch_add(size, std::memory_order_relaxed);
  // A piece of a heap of ours (heaps.h): the CPU fills what it sends, so what the piece held before does not matter.
  if (ID3D12Resource* buffer = calls.heaps_buffer(device, heaps::Kind::Upload, pool, size, kStateGenericRead,
                                                  D3D12_RESOURCE_FLAG_NONE, caller)) {
    void* data = nullptr;
    if (calls.map(buffer, &data) >= 0) {
      note_buffer("upload", buffer, size);
      return UploadBuffer{buffer, static_cast<u8*>(data)};
    }
    release(buffer);
  }
  if (calls.made_at != nullptr) calls.made_at("upload buffer", size, caller);
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_UPLOAD;
  const D3D12_RESOURCE_DESC desc = buffer_desc(size);
  ID3D12Resource* buffer = nullptr;
  void* data = nullptr;
  std::optional<WinError> failed;
  if (const i32 made = calls.create_committed(device, heap, D3D12_HEAP_FLAG_NONE, desc, kStateGenericRead, &buffer);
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
    note_buffer("upload", buffer, size);
    return UploadBuffer{buffer, static_cast<u8*>(data)};
  }
  say(Level::Warn, std::format("host buffers: no upload buffer error={} size={}", error_text(*failed), size));
  release(buffer);
  return std::nullopt;
}

}  // namespace larp::gpu::host
