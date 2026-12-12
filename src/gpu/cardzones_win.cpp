// cardzones.rs's calls outside the module (gpu-mods-c-2, the list side's D3D12 calls gpu-mods-c-3): the real
// CardzonesCalls.
#include <windows.h>
#include <d3d12.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include "larp/core/log.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/framewaits.h"
#include "larp/gpu/host.h"
#include "larp/gpu/hostmem.h"

namespace larp::gpu::cardzones {
namespace {

// UTF-16 to UTF-8; nullopt where it is not Unicode (an unpaired surrogate).
std::optional<std::string> narrow(const wchar_t* wide) {
  const int len = static_cast<int>(std::wcslen(wide));
  if (len == 0) return std::string();
  const int bytes = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide, len, nullptr, 0, nullptr, nullptr);
  if (bytes <= 0) return std::nullopt;
  std::string out(static_cast<usize>(bytes), '\0');
  WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide, len, out.data(), bytes, nullptr, nullptr);
  return out;
}

std::wstring widen(const std::string& text) {
  const int len = static_cast<int>(text.size());
  if (len == 0) return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, text.data(), len, nullptr, 0);
  std::wstring out(static_cast<usize>(n > 0 ? n : 0), L'\0');
  if (n > 0) MultiByteToWideChar(CP_UTF8, 0, text.data(), len, out.data(), n);
  return out;
}

}  // namespace

CardzonesCalls real_cardzones_calls() noexcept {
  CardzonesCalls c;
  c.env = [](const char* name) -> std::optional<std::string> {
    const std::wstring wide = widen(name);
    const wchar_t* value = _wgetenv(wide.c_str());
    if (value == nullptr) return std::nullopt;
    return narrow(value);
  };
  c.read_file = [](const std::string& path) -> std::optional<std::string> {
    std::FILE* f = _wfopen(widen(path).c_str(), L"rb");
    if (f == nullptr) return std::nullopt;
    std::string out;
    char buf[1 << 14];
    usize got = 0;
    while ((got = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, got);
    const bool failed = std::ferror(f) != 0;
    std::fclose(f);
    if (failed) return std::nullopt;
    return out;
  };
  c.queue_clock = [](usize queue) -> std::optional<std::pair<u64, u64>> {
    host::Host* h = host::host_if_initialized();
    if (h == nullptr || h->queues[queue] == nullptr) return std::nullopt;
    auto* q = static_cast<ID3D12CommandQueue*>(h->queues[queue]);
    UINT64 card = 0, ours = 0, hz = 0;
    if (FAILED(q->GetClockCalibration(&card, &ours))) return std::nullopt;
    if (FAILED(q->GetTimestampFrequency(&hz))) return std::nullopt;
    return std::pair<u64, u64>{card, hz};
  };
  c.info = [](std::string_view text) { log_text(Level::Info, "larp_gpu::cardzones", text); };
  c.framewaits_report = [](f64 frames) { framewaits::report(frames); };
  // tablefill.rs is not ported yet: its report line comes with it.
  c.ways_report = [](f64 frames) { descriptor::stage::ways::report(frames); };
  c.device = []() -> void* {
    host::Host* h = host::host();
    return h != nullptr ? h->device : nullptr;
  };
  c.host_present = []() { return host::host() != nullptr; };
  c.create_query_heap = [](void* device, u32 count) -> void* {
    D3D12_QUERY_HEAP_DESC desc{};
    desc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    desc.Count = count;
    desc.NodeMask = 0;
    ID3D12QueryHeap* heap = nullptr;
    if (FAILED(static_cast<ID3D12Device*>(device)->CreateQueryHeap(&desc, IID_PPV_ARGS(&heap)))) return nullptr;
    return heap;
  };
  c.create_readback = [](void* device, u64 bytes) -> void* {
    D3D12_HEAP_PROPERTIES readback{};
    readback.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc = DXGI_SAMPLE_DESC{1, 0};
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* back = nullptr;
    if (FAILED(static_cast<ID3D12Device*>(device)->CreateCommittedResource(
            &readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&back)))) {
      return nullptr;
    }
    return back;
  };
  c.map = [](void* resource) -> void* {
    void* at = nullptr;
    if (FAILED(static_cast<ID3D12Resource*>(resource)->Map(0, nullptr, &at))) return nullptr;
    return at;
  };
  c.committed = [](void* resource) {
    D3D12_HEAP_PROPERTIES readback{};
    readback.Type = D3D12_HEAP_TYPE_READBACK;
    hostmem::committed(hostmem::Pool::Diagnostics, readback, static_cast<ID3D12Resource*>(resource));
  };
  c.release = [](void* object) { static_cast<IUnknown*>(object)->Release(); };
  c.end_query = [](ID3D12GraphicsCommandList* list, void* heap, u32 index) {
    list->EndQuery(static_cast<ID3D12QueryHeap*>(heap), D3D12_QUERY_TYPE_TIMESTAMP, index);
  };
  c.resolve = [](ID3D12GraphicsCommandList* list, void* heap, u32 start, u32 count, void* back, u64 offset) {
    list->ResolveQueryData(static_cast<ID3D12QueryHeap*>(heap), D3D12_QUERY_TYPE_TIMESTAMP, start, count,
                           static_cast<ID3D12Resource*>(back), offset);
  };
  // The C++ build is no profiler client yet (larp_tracy's card rows): not connected, no rows.
  c.tracy_connected = []() { return false; };
  c.row = [](usize) -> void* { return nullptr; };
  c.row_begin = [](void*, std::string_view, i64) {};
  c.row_end = [](void*, i64) {};
  return c;
}

}  // namespace larp::gpu::cardzones
