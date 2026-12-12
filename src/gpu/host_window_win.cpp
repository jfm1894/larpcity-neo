// host.rs's presenter window and the shown window's switches: the real WindowCalls (Win32; the switches through
// PresentCalls' env, on_wine through CreateCalls').
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "larp/gpu/host.h"
#include "larp/gpu/host_window.h"

namespace larp::gpu::host {

namespace {

HWND hwnd_of(void* h) { return static_cast<HWND>(h); }

// windows' Error::from_win32: the thread's last error as an HRESULT.
WinError last_error() { return error_from_thread(HRESULT_FROM_WIN32(GetLastError())); }

std::expected<void, WinError> done(BOOL ok) {
  if (!ok) return std::unexpected(last_error());
  return {};
}

std::expected<void, WinError> real_post_message(void* hwnd, u32 message, usize wparam, iptr lparam) {
  return done(PostMessageW(hwnd_of(hwnd), message, wparam, lparam));
}

std::expected<void, WinError> real_set_window_pos(void* hwnd, std::optional<iptr> after, i32 x, i32 y, i32 cx, i32 cy,
                                                  u32 flags) {
  const HWND z = after ? reinterpret_cast<HWND>(*after) : nullptr;
  return done(SetWindowPos(hwnd_of(hwnd), z, x, y, cx, cy, flags));
}

iptr real_set_long(void* hwnd, i32 index, iptr value) { return SetWindowLongPtrW(hwnd_of(hwnd), index, value); }

iptr real_get_long(void* hwnd, i32 index) { return GetWindowLongPtrW(hwnd_of(hwnd), index); }

WINDOWPLACEMENT to_win(const Placement& p) {
  WINDOWPLACEMENT w{};
  w.length = p.length;
  w.flags = p.flags;
  w.showCmd = p.show_cmd;
  w.ptMinPosition = {p.min_position.x, p.min_position.y};
  w.ptMaxPosition = {p.max_position.x, p.max_position.y};
  w.rcNormalPosition = {p.normal.left, p.normal.top, p.normal.right, p.normal.bottom};
  return w;
}

std::expected<void, WinError> real_set_placement(void* hwnd, const Placement& p) {
  const WINDOWPLACEMENT w = to_win(p);
  return done(SetWindowPlacement(hwnd_of(hwnd), &w));
}

std::expected<void, WinError> real_get_placement(void* hwnd, Placement* p) {
  WINDOWPLACEMENT w = to_win(*p);
  if (!GetWindowPlacement(hwnd_of(hwnd), &w)) return std::unexpected(last_error());
  p->length = w.length;
  p->flags = w.flags;
  p->show_cmd = w.showCmd;
  p->min_position = {w.ptMinPosition.x, w.ptMinPosition.y};
  p->max_position = {w.ptMaxPosition.x, w.ptMaxPosition.y};
  p->normal = {w.rcNormalPosition.left, w.rcNormalPosition.top, w.rcNormalPosition.right, w.rcNormalPosition.bottom};
  return {};
}

void* real_monitor_from_window(void* hwnd, u32 flags) { return MonitorFromWindow(hwnd_of(hwnd), flags); }

bool real_monitor_info(void* monitor, MonitorInfo* info) {
  MONITORINFO m{};
  m.cbSize = info->size;
  if (!GetMonitorInfoW(static_cast<HMONITOR>(monitor), &m)) return false;
  info->monitor = {m.rcMonitor.left, m.rcMonitor.top, m.rcMonitor.right, m.rcMonitor.bottom};
  info->work = {m.rcWork.left, m.rcWork.top, m.rcWork.right, m.rcWork.bottom};
  info->flags = m.dwFlags;
  return true;
}

iptr real_def_window_proc(void* hwnd, u32 message, usize wparam, iptr lparam) {
  return DefWindowProcW(hwnd_of(hwnd), message, wparam, lparam);
}

std::optional<std::string> real_env(const char* name) { return present_calls().env(name); }

bool real_on_wine() {
  const auto f = create_calls().on_wine;
  return f != nullptr && f();
}

std::expected<usize, WinError> real_module_handle() {
  const HMODULE m = GetModuleHandleW(nullptr);
  if (m == nullptr) return std::unexpected(last_error());
  return reinterpret_cast<usize>(m);
}

std::expected<usize, WinError> real_load_cursor(usize name) {
  const HCURSOR c = LoadCursorW(nullptr, MAKEINTRESOURCEW(name));
  if (c == nullptr) return std::unexpected(last_error());
  return reinterpret_cast<usize>(c);
}

// The class's procedure: the layer's window_proc.
LRESULT CALLBACK class_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam) {
  return window_proc(hwnd, message, wparam, lparam);
}

u16 real_register_class(const ClassDesc& d) {
  WNDCLASSEXW c{};
  c.cbSize = d.size;
  c.style = d.style;
  c.lpfnWndProc = d.proc != nullptr ? &class_proc : nullptr;
  c.cbClsExtra = d.class_extra;
  c.cbWndExtra = d.window_extra;
  c.hInstance = reinterpret_cast<HINSTANCE>(d.instance);
  c.hIcon = reinterpret_cast<HICON>(d.icon);
  c.hCursor = reinterpret_cast<HCURSOR>(d.cursor);
  c.hbrBackground = reinterpret_cast<HBRUSH>(d.brush);
  c.lpszMenuName = d.menu;
  c.lpszClassName = d.class_name;
  c.hIconSm = reinterpret_cast<HICON>(d.small_icon);
  return RegisterClassExW(&c);
}

std::expected<void, WinError> real_adjust_window_rect(Rect* rect, u32 style, bool menu) {
  RECT r{rect->left, rect->top, rect->right, rect->bottom};
  if (!AdjustWindowRect(&r, style, menu ? TRUE : FALSE)) return std::unexpected(last_error());
  *rect = {r.left, r.top, r.right, r.bottom};
  return {};
}

std::expected<void*, WinError> real_create_window(const CreateDesc& d) {
  const HWND h = CreateWindowExW(d.ex_style, d.class_name, d.title, d.style, d.x, d.y, d.width, d.height, nullptr,
                                 nullptr, d.instance ? reinterpret_cast<HINSTANCE>(*d.instance) : nullptr, nullptr);
  if (h == nullptr) return std::unexpected(last_error());
  return h;
}

// The thread's message as GetMessageW left it is what TranslateMessage and DispatchMessageW are given (its time and
// point kept), so these take the one last read on this thread.
thread_local MSG t_last{};

i32 real_get_message_kept(Msg* msg, bool hwnd, u32 from, u32 to) {
  const BOOL r = GetMessageW(&t_last, nullptr, from, to);
  (void)hwnd;
  msg->hwnd = reinterpret_cast<usize>(t_last.hwnd);
  msg->message = t_last.message;
  msg->wparam = t_last.wParam;
  msg->lparam = t_last.lParam;
  return r;
}

void real_translate_message(const Msg&) { (void)TranslateMessage(&t_last); }

void real_dispatch_message(const Msg&) { (void)DispatchMessageW(&t_last); }

void real_log(Level level, std::string_view text) { log_text(level, "larp_gpu::host", text); }

}  // namespace

WindowCalls detail::real_window_calls() {
  WindowCalls c;
  c.post_message = &real_post_message;
  c.set_window_pos = &real_set_window_pos;
  c.set_long = &real_set_long;
  c.get_long = &real_get_long;
  c.set_placement = &real_set_placement;
  c.get_placement = &real_get_placement;
  c.monitor_from_window = &real_monitor_from_window;
  c.monitor_info = &real_monitor_info;
  c.def_window_proc = &real_def_window_proc;
  c.env = &real_env;
  c.on_wine = &real_on_wine;
  c.module_handle = &real_module_handle;
  c.load_cursor = &real_load_cursor;
  c.register_class = &real_register_class;
  c.adjust_window_rect = &real_adjust_window_rect;
  c.create_window = &real_create_window;
  c.get_message = &real_get_message_kept;
  c.translate_message = &real_translate_message;
  c.dispatch_message = &real_dispatch_message;
  c.log = &real_log;
  return c;
}

}  // namespace larp::gpu::host
