// host.rs's swap chain and the window it shows in (larp-gpu at 06c7b857): the swap chain's statics and flags
// (TEARING, OVERSIZED_SWAPCHAIN, PRESENT_WINDOW, OUTPUT_SIZE, swap_chain_flags, present_flags, buffers; host.rs
// 14408-14548), the client size and the oversized frame generation warning (client_size, frames_generated), the
// Presenter, present_back_end_transitions (15811-15834), Host::presenter (17226-17390), window_alive, title_window,
// SHOWN_IN, shown_client_size, shown_dpi and presented (17393-17499). swap_format, BUFFERS' arithmetic, downscaled,
// oversized_generation_warning, use_class and legal_for are host_pure.h's.
//
// Every window, DXGI and outside call is a `PresentCalls` entry (host_present_win.cpp fills the real ones), so the
// refdiff and the unit tests run on stand-ins. Objects are opaque pointers holding one reference each (given back
// through `release`); a Presenter's lists are host lists the Presenter owns (given back through `drop_list`).
#pragma once

#include <array>
#include <atomic>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/log.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_meter.h"

namespace larp::gpu::list {
struct HostList;
}  // namespace larp::gpu::list

namespace larp::gpu::host {

struct Host;

// D3D12 resource states the present's back buffer goes through.
inline constexpr i32 kBackPresent = 0;
inline constexpr i32 kBackRenderTarget = 0x4;
inline constexpr i32 kBackCopyDest = 0x400;
inline constexpr i32 kBackCopySource = 0x800;
// DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING, DXGI_PRESENT_ALLOW_TEARING, DXGI_MWA_NO_ALT_ENTER.
inline constexpr u32 kSwapChainAllowTearing = 2048;
inline constexpr u32 kPresentAllowTearing = 0x200;
inline constexpr u32 kNoAltEnter = 2;
// host.rs's WM_APP_BORDERLESS (posted to the shown window to make it borderless on its own thread; host-20c's
// alt_enter takes it).
inline constexpr u32 kWmAppBorderless = 0x8000 + 0x4C;
// DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2; MDT_EFFECTIVE_DPI.
inline constexpr iptr kPerMonitor = -4;
inline constexpr u32 kEffectiveDpi = 0;

struct Rect {
  i32 left = 0;
  i32 top = 0;
  i32 right = 0;
  i32 bottom = 0;
};

// What DXGI_SWAP_CHAIN_DESC1 is given beyond its constants (no stereo, one sample of quality 0, render target
// output, stretched, FLIP_DISCARD, unspecified alpha).
struct SwapDesc {
  u32 width = 0;
  u32 height = 0;
  i32 format = 0;
  u32 buffers = 0;
  u32 flags = 0;
};

// The interfaces the presenter casts to.
enum class Iface : u8 { Factory5, SwapChain3 };

// Every call of the presenter and the shown window's helpers outside host_present.cpp. HRESULTs as windows' errors.
struct PresentCalls {
  // --- the process's windows ---
  bool (*is_window)(void* hwnd) = nullptr;  // IsWindow
  // EnumWindows: `visit` for each top-level window until it answers false.
  void (*enum_windows)(bool (*visit)(void* hwnd, void* context), void* context) = nullptr;
  u32 (*window_process)(void* hwnd) = nullptr;  // GetWindowThreadProcessId's process
  u32 (*current_process)() = nullptr;           // GetCurrentProcessId
  bool (*is_window_visible)(void* hwnd) = nullptr;
  // host.rs's window: a window of this client size on a thread of its own (host-20c; unset: Error::empty).
  std::expected<void*, WinError> (*window)(u32 width, u32 height) = nullptr;
  iptr (*set_dpi_context)(iptr context) = nullptr;  // SetThreadDpiAwarenessContext
  void* (*monitor_from_window)(void* hwnd) = nullptr;  // MonitorFromWindow(MONITOR_DEFAULTTONEAREST)
  // GetMonitorInfoW's rcMonitor (none: not known).
  std::optional<Rect> (*monitor_rect)(void* monitor) = nullptr;
  i32 (*dpi_for_monitor)(void* monitor, u32 kind, u32* x, u32* y) = nullptr;  // shcore's GetDpiForMonitor
  // GetClientRect (none: it failed).
  std::optional<Rect> (*client_rect)(void* hwnd) = nullptr;
  bool (*post_message)(void* hwnd, u32 message) = nullptr;  // PostMessageW(hwnd, message, 0, 0).is_ok()
  // std::env::var: the value where set and Unicode.
  std::optional<std::string> (*env)(const char* name) = nullptr;
  // --- DXGI ---
  std::expected<void*, WinError> (*create_factory)() = nullptr;  // CreateDXGIFactory2(0) as IDXGIFactory2
  std::expected<void*, WinError> (*cast)(void* object, Iface to) = nullptr;
  // IDXGIFactory5::CheckFeatureSupport(PRESENT_ALLOW_TEARING) into `allowed` (a BOOL).
  std::expected<void, WinError> (*check_tearing)(void* factory5, i32* allowed) = nullptr;
  // IDXGIFactory2::CreateSwapChainForHwnd(queue, hwnd, desc, None, None): an IDXGISwapChain1.
  std::expected<void*, WinError> (*create_swap_chain)(void* factory, void* queue, void* hwnd, const SwapDesc& desc) =
      nullptr;
  std::expected<void*, WinError> (*parent_factory)(void* swap_chain) = nullptr;  // GetParent::<IDXGIFactory1>
  std::expected<void, WinError> (*associate)(void* factory1, void* hwnd, u32 flags) = nullptr;  // MakeWindowAssociation
  void (*release)(void* object) = nullptr;
  // --- slfg.rs (not ported; unset: false, BUFFERS' 2, none, nothing) ---
  bool (*slfg_ready)() = nullptr;
  u32 (*slfg_buffers)() = nullptr;
  // swap_chain_factory: Streamline's factory proxy and its queue proxy (references), where it owns the swap chain.
  std::optional<std::pair<void*, void*>> (*slfg_swap_chain_factory)(void* factory) = nullptr;
  void (*slfg_swap_chain_made)(bool made, const WinError* error) = nullptr;
  // --- others ---
  void (*hdr_apply_swap_chain)(void* swap_chain, i32 format) = nullptr;  // hdr::apply_swap_chain
  void (*overlay_presented)() = nullptr;                                 // overlay::perf::presented
  // Host::new_list (host-15a; unset: Error::empty), HostList::close, the list's drop.
  std::expected<list::HostList*, WinError> (*new_list)(const Host& host) = nullptr;
  void (*list_close)(list::HostList* list) = nullptr;
  void (*drop_list)(list::HostList* list) = nullptr;
  // Host::log_video_memory(when) (host_adapter.h's on the host's adapter).
  void (*log_video_memory)(const Host& host, std::string_view when) = nullptr;
  // tracing's lines (target larp_gpu::host).
  void (*log)(Level level, std::string_view text) = nullptr;
};
// Unset entries of `calls` keep the real ones.
void set_present_calls(const PresentCalls& calls);
[[nodiscard]] const PresentCalls& present_calls();

// ---- the swap chain's statics (host.rs's TEARING, OVERSIZED_SWAPCHAIN, PRESENT_WINDOW, OUTPUT_SIZE, SHOWN_IN) ----
// Whether the swap chain presents without waiting for the screen's refresh, tearing allowed (set where it is made).
inline std::atomic<bool> g_tearing{false};
// Whether the swap chain is larger than its monitor (set where it is made).
inline std::atomic<bool> g_oversized_swapchain{false};
// The swap chain's window (its HWND), 0 before it is made.
inline std::atomic<iptr> g_present_window{0};
// The swap chain's size, w << 32 | h: set where it is made and at every resize.
inline std::atomic<u64> g_output_size{0};
// The window the swap chain shows the picture in; 0 before there is one.
inline std::atomic<usize> g_shown_in{0};

// The swap chain's back buffers: Streamline's count where it is ready, else BUFFERS.
[[nodiscard]] u32 buffers();
// The swap chain's flags at its making and every resize; a present's at interval 0.
[[nodiscard]] u32 swap_chain_flags() noexcept;
[[nodiscard]] u32 present_flags() noexcept;
// The client area of window `hwnd` in its own pixels, if it can be read.
[[nodiscard]] std::optional<std::pair<u32, u32>> client_size(iptr hwnd);
// Called when frame generation made a frame: once a run, the oversized warning, the window read every 256th call.
void frames_generated();

// The back buffer's end-of-present transitions around overlay::record: (to_overlay, to_present), each (before,
// after).
using StateMove = std::pair<i32, i32>;
[[nodiscard]] std::pair<std::optional<StateMove>, std::optional<StateMove>> present_back_end_transitions(
    i32 state, bool overlay_shown) noexcept;

// host.rs's Presenter: the swap chain (IDXGISwapChain3, one reference), its size and format, the list the present's
// copy is recorded on, with presents sent ahead a list for each present in the air and the submission it last flew
// as, the window and the frame meter. Its drop gives back the swap chain, then the lists (the Rust's field order).
struct Presenter {
  void* swap_chain = nullptr;
  u32 width = 0;
  u32 height = 0;
  i32 format = 0;
  list::HostList* copy = nullptr;
  std::vector<std::pair<list::HostList*, u64>> ahead;
  void* hwnd = nullptr;
  Meter meter;

  Presenter() = default;
  Presenter(const Presenter&) = delete;
  Presenter& operator=(const Presenter&) = delete;
  ~Presenter();
};

// Host::presenter: a swap chain for the title's window (or a window of ours of this size) on the host's graphics
// queue, with the list for the present's copy.
[[nodiscard]] std::expected<std::unique_ptr<Presenter>, WinError> make_presenter(const Host& host, u32 width,
                                                                                 u32 height, i32 format);

// Whether `hwnd` still names a window.
[[nodiscard]] bool window_alive(void* hwnd);
// A visible top-level window of this process: the one the title made, if it made one.
[[nodiscard]] std::optional<void*> title_window();
// The client size of the window the swap chain presents into.
[[nodiscard]] std::optional<std::array<u32, 2>> shown_client_size();
// The DPI of the monitor the picture's window is on and the window's client height in that monitor's pixels.
[[nodiscard]] std::optional<std::pair<u32, u32>> shown_dpi();
// The result of a swap chain's Present: one other than plain success said once for each result.
void presented(i32 result);

// Sets PresentHooks' host_shown_client_size and host_shown_dpi from the functions above; every other entry is kept.
// Nothing of the running program calls it yet (host-21's install will).
void fill_present_hooks();

namespace detail {
// The real PresentCalls (host_present_win.cpp).
[[nodiscard]] PresentCalls real_present_calls();
// Rust's `v.trim().to_ascii_lowercase()` in {"1", "on", "true"} of a variable read (none: false).
[[nodiscard]] bool switch_on(const std::optional<std::string>& value);
}  // namespace detail

}  // namespace larp::gpu::host
