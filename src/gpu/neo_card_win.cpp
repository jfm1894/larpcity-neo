// neo/card.rs's adapter: the host's, found once by its LUID (as texheap
// finds its own), and its video memory calls.
#include <windows.h>
#include <dxgi1_6.h>

#include <format>
#include <mutex>

#include "larp/core/log.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/neo_card.h"

namespace larp::gpu::neo::card {
namespace {

std::mutex g_adapter_lock;
bool g_adapter_asked = false;
IDXGIAdapter3* g_adapter = nullptr;  // held for the run

// The host's adapter, asked for once the host gives its LUID.
IDXGIAdapter3* adapter() {
  const std::lock_guard lock(g_adapter_lock);
  if (g_adapter_asked) return g_adapter;
  u64 luid = 0;
  const auto host_luid = card_calls().host_adapter_luid;
  if (host_luid == nullptr || !host_luid(&luid)) return nullptr;  // no host yet: asked again later
  g_adapter_asked = true;
  using Create = HRESULT(WINAPI*)(UINT, REFIID, void**);
  const HMODULE dxgi = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  const auto create =
      dxgi == nullptr ? nullptr
                      : reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory2")));
  IDXGIFactory4* factory = nullptr;
  HRESULT hr = create == nullptr ? HRESULT_FROM_WIN32(ERROR_PROC_NOT_FOUND)
                                 : create(0, __uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory));
  if (SUCCEEDED(hr)) {
    LUID l{};
    l.LowPart = static_cast<DWORD>(luid);
    l.HighPart = static_cast<LONG>(luid >> 32);
    hr = factory->EnumAdapterByLuid(l, __uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&g_adapter));
    factory->Release();
  }
  if (FAILED(hr)) {
    g_adapter = nullptr;
    say(Level::Warn, "larp_gpu::neo::card",
        std::format("neo card memory: no adapter to reserve with error={:#010x}", static_cast<u32>(hr)));
  }
  return g_adapter;
}

bool real_query(VideoMemoryInfo* out) {
  IDXGIAdapter3* const a = adapter();
  if (a == nullptr) return false;
  DXGI_QUERY_VIDEO_MEMORY_INFO info{};
  if (FAILED(a->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) return false;
  *out = VideoMemoryInfo{info.Budget, info.CurrentUsage, info.AvailableForReservation, info.CurrentReservation};
  return true;
}

bool real_set_reservation(u64 bytes) {
  IDXGIAdapter3* const a = adapter();
  return a != nullptr && SUCCEEDED(a->SetVideoMemoryReservation(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, bytes));
}

}  // namespace

void install() {
  CardCalls c = card_calls();
  c.query = &real_query;
  c.set_reservation = &real_set_reservation;
  set_card_calls(c);
}

}  // namespace larp::gpu::neo::card
