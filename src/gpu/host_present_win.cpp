// host.rs's swap chain and shown window: the real PresentCalls (Win32, DXGI, hdr, overlay, the host's adapter).
// Entries of modules not ported (slfg) and of host steps still to come (Host::new_list: host-15a; window: host-20c)
// stay unset until host-21's install fills them.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dxgi1_6.h>

#include "larp/gpu/hdr.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_adapter.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_present.h"
#include "larp/gpu/overlay_perf.h"

namespace larp::gpu::host {

namespace {

HWND hwnd_of(void* h) { return static_cast<HWND>(h); }

std::expected<void*, WinError> made(HRESULT hr, void* out) {
  if (FAILED(hr)) return std::unexpected(error_from_thread(hr));
  return out;
}

std::expected<void, WinError> done(HRESULT hr) {
  if (FAILED(hr)) return std::unexpected(error_from_thread(hr));
  return {};
}

bool real_is_window(void* hwnd) { return IsWindow(hwnd_of(hwnd)) != FALSE; }

struct Visit {
  bool (*visit)(void*, void*);
  void* context;
};

BOOL CALLBACK enum_thunk(HWND hwnd, LPARAM l) {
  const auto* v = reinterpret_cast<const Visit*>(l);
  return v->visit(hwnd, v->context) ? TRUE : FALSE;
}

void real_enum_windows(bool (*visit)(void*, void*), void* context) {
  Visit v{visit, context};
  (void)EnumWindows(&enum_thunk, reinterpret_cast<LPARAM>(&v));
}

u32 real_window_process(void* hwnd) {
  DWORD process = 0;
  (void)GetWindowThreadProcessId(hwnd_of(hwnd), &process);
  return process;
}

u32 real_current_process() { return GetCurrentProcessId(); }

bool real_is_window_visible(void* hwnd) { return IsWindowVisible(hwnd_of(hwnd)) != FALSE; }

iptr real_set_dpi_context(iptr context) {
  return reinterpret_cast<iptr>(SetThreadDpiAwarenessContext(reinterpret_cast<DPI_AWARENESS_CONTEXT>(context)));
}

void* real_monitor_from_window(void* hwnd) { return MonitorFromWindow(hwnd_of(hwnd), MONITOR_DEFAULTTONEAREST); }

std::optional<Rect> real_monitor_rect(void* monitor) {
  MONITORINFO mi{};
  mi.cbSize = sizeof(mi);
  if (!GetMonitorInfoW(static_cast<HMONITOR>(monitor), &mi)) return std::nullopt;
  return Rect{mi.rcMonitor.left, mi.rcMonitor.top, mi.rcMonitor.right, mi.rcMonitor.bottom};
}

i32 real_dpi_for_monitor(void* monitor, u32 kind, u32* x, u32* y) {
  // shcore's GetDpiForMonitor (the Rust links it; here loaded once).
  using Get = HRESULT(WINAPI*)(HMONITOR, int, UINT*, UINT*);
  static const Get get = [] {
    HMODULE shcore = LoadLibraryExW(L"shcore.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    return shcore == nullptr ? nullptr : reinterpret_cast<Get>(reinterpret_cast<void*>(GetProcAddress(shcore, "GetDpiForMonitor")));
  }();
  if (get == nullptr) return HRESULT_FROM_WIN32(ERROR_PROC_NOT_FOUND);
  UINT dx = *x;
  UINT dy = *y;
  const HRESULT hr = get(static_cast<HMONITOR>(monitor), static_cast<int>(kind), &dx, &dy);
  *x = dx;
  *y = dy;
  return hr;
}

std::optional<Rect> real_client_rect(void* hwnd) {
  RECT rc{};
  if (!GetClientRect(hwnd_of(hwnd), &rc)) return std::nullopt;
  return Rect{rc.left, rc.top, rc.right, rc.bottom};
}

bool real_post_message(void* hwnd, u32 message) { return PostMessageW(hwnd_of(hwnd), message, 0, 0) != FALSE; }

std::optional<std::string> real_env(const char* name) {
  std::wstring wide(name, name + std::char_traits<char>::length(name));
  const DWORD need = GetEnvironmentVariableW(wide.c_str(), nullptr, 0);
  if (need == 0) return std::nullopt;
  std::wstring value(need, L'\0');
  const DWORD got = GetEnvironmentVariableW(wide.c_str(), value.data(), need);
  value.resize(got);
  // std::env::var: not Unicode (an unpaired surrogate) reads as unset.
  const int bytes = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value.data(), static_cast<int>(value.size()),
                                        nullptr, 0, nullptr, nullptr);
  if (bytes <= 0 && !value.empty()) return std::nullopt;
  std::string out(static_cast<usize>(bytes), '\0');
  if (bytes > 0) {
    WideCharToMultiByte(CP_UTF8, 0, value.data(), static_cast<int>(value.size()), out.data(), bytes, nullptr, nullptr);
  }
  return out;
}

std::expected<void*, WinError> real_create_factory() {
  using Create = HRESULT(WINAPI*)(UINT, REFIID, void**);
  static const Create create = [] {
    HMODULE dxgi = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    return dxgi == nullptr ? nullptr
                           : reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory2")));
  }();
  void* out = nullptr;
  if (create == nullptr) return std::unexpected(error_from_hresult(HRESULT_FROM_WIN32(ERROR_PROC_NOT_FOUND)));
  // The call first, then `out`: as arguments of one call their order is unspecified, and `out` read before the call
  // filled it is null (the first C++-layer game run crashed on that factory).
  const HRESULT hr = create(0, __uuidof(IDXGIFactory2), &out);
  return made(hr, out);
}

std::expected<void*, WinError> real_cast(void* object, Iface to) {
  void* out = nullptr;
  const IID& iid = to == Iface::Factory5 ? __uuidof(IDXGIFactory5) : __uuidof(IDXGISwapChain3);
  const HRESULT hr = static_cast<IUnknown*>(object)->QueryInterface(iid, &out);  // before `out` is read
  return made(hr, out);
}

std::expected<void, WinError> real_check_tearing(void* factory5, i32* allowed) {
  BOOL b = *allowed;
  const HRESULT hr =
      static_cast<IDXGIFactory5*>(factory5)->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &b, sizeof(b));
  *allowed = b;
  return done(hr);
}

std::expected<void*, WinError> real_create_swap_chain(void* factory, void* queue, void* hwnd, const SwapDesc& d) {
  DXGI_SWAP_CHAIN_DESC1 desc{};
  desc.Width = d.width;
  desc.Height = d.height;
  desc.Format = static_cast<DXGI_FORMAT>(d.format);
  desc.SampleDesc = {1, 0};
  desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
  desc.BufferCount = d.buffers;
  desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
  desc.Flags = d.flags;
  IDXGISwapChain1* out = nullptr;
  const HRESULT hr = static_cast<IDXGIFactory2*>(factory)->CreateSwapChainForHwnd(
      static_cast<IUnknown*>(queue), hwnd_of(hwnd), &desc, nullptr, nullptr, &out);
  return made(hr, out);
}

std::expected<void*, WinError> real_parent_factory(void* swap_chain) {
  void* out = nullptr;
  const HRESULT hr = static_cast<IDXGISwapChain1*>(swap_chain)->GetParent(__uuidof(IDXGIFactory1), &out);  // first
  return made(hr, out);
}

std::expected<void, WinError> real_associate(void* factory1, void* hwnd, u32 flags) {
  return done(static_cast<IDXGIFactory1*>(factory1)->MakeWindowAssociation(hwnd_of(hwnd), flags));
}

void real_release(void* object) { static_cast<IUnknown*>(object)->Release(); }

void real_hdr_apply(void* swap_chain, i32 format) {
  hdr::apply_swap_chain(static_cast<IDXGISwapChain3*>(swap_chain), static_cast<u32>(format));
}

void real_overlay_presented() { overlay::perf::presented(); }

void real_list_close(list::HostList* list) { list->close(); }

void real_drop_list(list::HostList* list) { delete list; }

void real_log_video_memory(const Host& host, std::string_view when) { log_video_memory(host.adapter, when); }

void real_log(Level level, std::string_view text) { log_text(level, "larp_gpu::host", text); }

}  // namespace

PresentCalls detail::real_present_calls() {
  PresentCalls c;
  c.is_window = &real_is_window;
  c.enum_windows = &real_enum_windows;
  c.window_process = &real_window_process;
  c.current_process = &real_current_process;
  c.is_window_visible = &real_is_window_visible;
  c.set_dpi_context = &real_set_dpi_context;
  c.monitor_from_window = &real_monitor_from_window;
  c.monitor_rect = &real_monitor_rect;
  c.dpi_for_monitor = &real_dpi_for_monitor;
  c.client_rect = &real_client_rect;
  c.post_message = &real_post_message;
  c.env = &real_env;
  c.create_factory = &real_create_factory;
  c.cast = &real_cast;
  c.check_tearing = &real_check_tearing;
  c.create_swap_chain = &real_create_swap_chain;
  c.parent_factory = &real_parent_factory;
  c.associate = &real_associate;
  c.release = &real_release;
  c.hdr_apply_swap_chain = &real_hdr_apply;
  c.overlay_presented = &real_overlay_presented;
  c.list_close = &real_list_close;
  c.drop_list = &real_drop_list;
  c.log_video_memory = &real_log_video_memory;
  c.log = &real_log;
  return c;
}

}  // namespace larp::gpu::host
