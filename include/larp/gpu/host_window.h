// host.rs's presenter window and the shown window's switches (larp-gpu at 06c7b857): last_notes (18117-18126),
// window, the presenter message handler (WindowMessageHandler, on_presenter_message, dispatch_presenter_message),
// handle_presenter_window_proc, window_proc, WM_APP_BORDERLESS/WM_APP_WINDOWED, on_alt_enter, set_borderless,
// alt_enter, report_key_switch, Windowed/WINDOWED, Borderless, switch_borderless (18204-18541), make_window and pump
// (18731-18778). sign_extended_fault, in_flight and is_nvidia_blackwell_description are host_pure.h's, transition
// host_list.h's; SHOWN_IN and OVERSIZED_SWAPCHAIN host_present.h's.
//
// Every Win32 call (and the layer's env and on_wine) is a `WindowCalls` entry (host_window_win.cpp fills the real
// ones), so the refdiff and the unit tests run on stand-ins and never make or show a window.
#pragma once

#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "larp/core/base.h"
#include "larp/core/log.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_present.h"

namespace larp::gpu::list {
struct HostList;
}  // namespace larp::gpu::list

namespace larp::gpu::host {

// The messages and codes the window's procedure looks at.
inline constexpr u32 kWmActivate = 0x0006;
inline constexpr u32 kWmSysKeyDown = 0x0104;
inline constexpr u32 kWmSysChar = 0x0106;
inline constexpr u32 kWmSysCommand = 0x0112;
inline constexpr u32 kWmMouseMove = 0x0200;
inline constexpr u32 kWmLButtonDown = 0x0201;
inline constexpr u32 kScKeyMenu = 0xF100;
inline constexpr u32 kScRestore = 0xF120;
inline constexpr u32 kWaInactive = 0;
// host.rs's WM_APP_WINDOWED: the shown window back as it was, if it is borderless (WM_APP_BORDERLESS is
// host_present.h's kWmAppBorderless).
inline constexpr u32 kWmAppWindowed = 0x8000 + 0x4D;
// SetWindowPos's z-order: HWND_TOP, HWND_TOPMOST, HWND_NOTOPMOST.
inline constexpr iptr kHwndTop = 0;
inline constexpr iptr kHwndTopmost = -1;
inline constexpr iptr kHwndNoTopmost = -2;
// SWP_*.
inline constexpr u32 kSwpNoSize = 0x1;
inline constexpr u32 kSwpNoMove = 0x2;
inline constexpr u32 kSwpNoZOrder = 0x4;
inline constexpr u32 kSwpNoActivate = 0x10;
inline constexpr u32 kSwpFrameChanged = 0x20;
inline constexpr u32 kSwpNoOwnerZOrder = 0x200;
// GWL_STYLE, GWL_EXSTYLE.
inline constexpr i32 kGwlStyle = -16;
inline constexpr i32 kGwlExStyle = -20;
// WS_OVERLAPPEDWINDOW, WS_VISIBLE; WS_EX_DLGMODALFRAME, WS_EX_WINDOWEDGE, WS_EX_CLIENTEDGE, WS_EX_STATICEDGE.
inline constexpr u32 kWsOverlappedWindow = 0x00CF'0000;
inline constexpr u32 kWsVisible = 0x1000'0000;
inline constexpr u32 kWsExDlgModalFrame = 0x1;
inline constexpr u32 kWsExWindowEdge = 0x100;
inline constexpr u32 kWsExClientEdge = 0x200;
inline constexpr u32 kWsExStaticEdge = 0x2'0000;
inline constexpr i32 kCwUseDefault = static_cast<i32>(0x8000'0000u);
// MONITOR_DEFAULTTONEAREST; IDC_ARROW.
inline constexpr u32 kMonitorNearest = 2;
inline constexpr usize kIdcArrow = 32512;
// sizeof WINDOWPLACEMENT, MONITORINFO, WNDCLASSEXW (x64).
inline constexpr u32 kPlacementSize = 44;
inline constexpr u32 kMonitorInfoSize = 40;
inline constexpr u32 kClassSize = 80;

struct Point {
  i32 x = 0;
  i32 y = 0;
};

// WINDOWPLACEMENT.
struct Placement {
  u32 length = 0;
  u32 flags = 0;
  u32 show_cmd = 0;
  Point min_position;
  Point max_position;
  Rect normal;
};

// MONITORINFO.
struct MonitorInfo {
  u32 size = 0;
  Rect monitor;
  Rect work;
  u32 flags = 0;
};

// A window's procedure as the layer's window_proc is.
using WindowProc = iptr (*)(void* hwnd, u32 message, usize wparam, iptr lparam);

// WNDCLASSEXW (handles as numbers).
struct ClassDesc {
  u32 size = 0;
  u32 style = 0;
  WindowProc proc = nullptr;
  i32 class_extra = 0;
  i32 window_extra = 0;
  usize instance = 0;
  usize icon = 0;
  usize cursor = 0;
  usize brush = 0;
  const wchar_t* menu = nullptr;
  const wchar_t* class_name = nullptr;
  usize small_icon = 0;
};

// CreateWindowExW's arguments (parent, menu, param: whether given; none are).
struct CreateDesc {
  u32 ex_style = 0;
  const wchar_t* class_name = nullptr;
  const wchar_t* title = nullptr;
  u32 style = 0;
  i32 x = 0;
  i32 y = 0;
  i32 width = 0;
  i32 height = 0;
  bool parent = false;
  bool menu = false;
  std::optional<usize> instance;
  bool param = false;
};

// MSG (the parts pump passes on).
struct Msg {
  usize hwnd = 0;
  u32 message = 0;
  usize wparam = 0;
  iptr lparam = 0;
};

// Every call of the window's code outside host_window.cpp. HRESULTs as windows' errors.
struct WindowCalls {
  // PostMessageW(hwnd, message, wparam, lparam).
  std::expected<void, WinError> (*post_message)(void* hwnd, u32 message, usize wparam, iptr lparam) = nullptr;
  // SetWindowPos (after: none, or HWND_TOP/TOPMOST/NOTOPMOST as numbers).
  std::expected<void, WinError> (*set_window_pos)(void* hwnd, std::optional<iptr> after, i32 x, i32 y, i32 cx, i32 cy,
                                                  u32 flags) = nullptr;
  iptr (*set_long)(void* hwnd, i32 index, iptr value) = nullptr;  // SetWindowLongPtrW
  iptr (*get_long)(void* hwnd, i32 index) = nullptr;              // GetWindowLongPtrW
  std::expected<void, WinError> (*set_placement)(void* hwnd, const Placement& placement) = nullptr;
  std::expected<void, WinError> (*get_placement)(void* hwnd, Placement* placement) = nullptr;
  void* (*monitor_from_window)(void* hwnd, u32 flags) = nullptr;   // MonitorFromWindow
  bool (*monitor_info)(void* monitor, MonitorInfo* info) = nullptr;  // GetMonitorInfoW
  iptr (*def_window_proc)(void* hwnd, u32 message, usize wparam, iptr lparam) = nullptr;
  // std::env::var, as a string where it is set.
  std::optional<std::string> (*env)(const char* name) = nullptr;
  // host.rs's on_wine (unset: CreateCalls' on_wine).
  bool (*on_wine)() = nullptr;
  // --- make_window and pump ---
  std::expected<usize, WinError> (*module_handle)() = nullptr;  // GetModuleHandleW(None)
  std::expected<usize, WinError> (*load_cursor)(usize name) = nullptr;  // LoadCursorW(None, name)
  u16 (*register_class)(const ClassDesc& desc) = nullptr;
  std::expected<void, WinError> (*adjust_window_rect)(Rect* rect, u32 style, bool menu) = nullptr;
  std::expected<void*, WinError> (*create_window)(const CreateDesc& desc) = nullptr;
  i32 (*get_message)(Msg* msg, bool hwnd, u32 from, u32 to) = nullptr;  // GetMessageW: >0, 0 at WM_QUIT, -1
  void (*translate_message)(const Msg& msg) = nullptr;
  void (*dispatch_message)(const Msg& msg) = nullptr;
  // tracing's lines (target larp_gpu::host).
  void (*log)(Level level, std::string_view text) = nullptr;
};
// Unset entries of `calls` keep the real ones.
void set_window_calls(const WindowCalls& calls);
[[nodiscard]] const WindowCalls& window_calls();

// The last six notes of each list of `runs`, as a device removal's report gives them.
[[nodiscard]] std::string last_notes(std::span<const list::HostList* const> runs);

// A window of the given client size, owned by its own message thread.
[[nodiscard]] std::expected<void*, WinError> window(u32 width, u32 height);

// Called by the runtime (larp-hle) to observe and optionally consume Win32 messages delivered to the host presenter
// window: true where it consumed the message.
using WindowMessageHandler = bool (*)(void* hwnd, u32 message, usize wparam, iptr lparam);
// Installs (or clears) the presenter window's message handler, giving back the one installed before.
WindowMessageHandler on_presenter_message(WindowMessageHandler handler);
// Gives a presenter window message to the installed handler: true where it consumed it.
[[nodiscard]] bool dispatch_presenter_message(void* hwnd, u32 message, usize wparam, iptr lparam);
// What the presenter window does with a message before the default procedure: the keyboard menu's activation
// swallowed, Alt+Enter, then the handler.
[[nodiscard]] bool handle_presenter_window_proc(void* hwnd, u32 message, usize wparam, iptr lparam);
// The presenter window's procedure: 0 for a message handled, else the default procedure's.
iptr window_proc(void* hwnd, u32 message, usize wparam, iptr lparam);

// Sets what Alt+Enter's switch is followed by (the first one set holds).
void on_alt_enter(void (*switched)(bool borderless));
// Makes the shown window borderless over its monitor (`on`) or puts it back as it was, on the window's own thread.
// False if no window is shown yet.
bool set_borderless(bool on);
// For the procedure of a window, before anything else sees `message`: true if it is Alt+Enter in the window the
// picture is shown in (or the layer's own switch messages), which then goes no further.
[[nodiscard]] bool alt_enter(void* hwnd, u32 message, usize wparam, iptr lparam);
// Gives `switched` (if any) what the window is after the key's switch: borderless while WINDOWED keeps how it was.
void report_key_switch(void (*switched)(bool borderless));

// How a window was before switch_borderless made it cover its monitor.
struct Windowed {
  usize hwnd = 0;
  iptr style = 0;
  iptr ex_style = 0;
  Placement placement;
  bool topmost = false;
};

// What decides whether a borderless window stays a pixel short of its monitor.
struct Borderless {
  bool exact = false;     // LARP_BORDERLESS_EXACT
  bool composed = false;  // a swap chain bigger than the monitor, or LARP_NO_TEARING / LARP_BORDERLESS_COMPOSED
  bool wine = false;      // on_wine
  // Whether the window stays a pixel short of its monitor (and topmost), so DWM keeps it in composed flip.
  [[nodiscard]] constexpr bool stays_short() const noexcept { return !exact && !wine && composed; }
};

// Makes `hwnd` a borderless window over the monitor it is on, or, if it is one, puts back its frame, place and size.
// On the window's thread.
void switch_borderless(void* hwnd);

// The window of the given client size (host.rs's make_window): its class registered, the window made.
[[nodiscard]] std::expected<void*, WinError> make_window(u32 width, u32 height);
// The message loop of this thread's window, until WM_QUIT or an error.
void pump();

// Sets gpu_hooks().alt_enter to alt_enter and PresentCalls' window to window; every other entry is kept. Nothing of
// the running program calls it yet (host-21's install will).
void fill_window_hooks();

namespace detail {
// The real WindowCalls (host_window_win.cpp).
[[nodiscard]] WindowCalls real_window_calls();
// WINDOWED, read and set (the refdiff and the tests).
[[nodiscard]] std::optional<Windowed> windowed();
void set_windowed(std::optional<Windowed> was);
}  // namespace detail

}  // namespace larp::gpu::host
