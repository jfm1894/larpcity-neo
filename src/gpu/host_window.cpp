// host.rs's presenter window and the shown window's switches (host.rs 18117-18126, 18204-18541, 18731-18778 at
// 06c7b857): see gpu/host_window.h. Every Win32 call goes through WindowCalls.
#include "larp/gpu/host_window.h"

#include <atomic>
#include <format>
#include <future>
#include <limits>
#include <mutex>
#include <thread>
#include <utility>

#include "larp/gpu/host_list.h"
#include "larp/hle/gpu_hooks.h"

namespace larp::gpu::host {

namespace {

WindowCalls& table() {
  static WindowCalls calls = detail::real_window_calls();
  return calls;
}

template <class F>
void keep(F& to, F from) {
  if (from) to = from;
}

const WindowCalls& calls() { return table(); }

void say(Level level, std::string_view text) {
  if (calls().log) calls().log(level, text);
}

bool env_on(const char* name) { return detail::switch_on(calls().env ? calls().env(name) : std::nullopt); }

bool wine() { return calls().on_wine ? calls().on_wine() : false; }

// ON_PRESENTER_MESSAGE, ON_ALT_ENTER.
std::atomic<WindowMessageHandler> g_on_presenter_message{nullptr};
std::atomic<void (*)(bool)> g_on_alt_enter{nullptr};

// WINDOWED.
std::mutex g_windowed_mu;
std::optional<Windowed> g_windowed;

usize shown_in() { return g_shown_in.load(std::memory_order_acquire); }

i32 saturating_sub_one(i32 v) { return v == std::numeric_limits<i32>::min() ? v : v - 1; }

}  // namespace

void set_window_calls(const WindowCalls& c) {
  WindowCalls& t = table();
  t = detail::real_window_calls();
  keep(t.post_message, c.post_message);
  keep(t.set_window_pos, c.set_window_pos);
  keep(t.set_long, c.set_long);
  keep(t.get_long, c.get_long);
  keep(t.set_placement, c.set_placement);
  keep(t.get_placement, c.get_placement);
  keep(t.monitor_from_window, c.monitor_from_window);
  keep(t.monitor_info, c.monitor_info);
  keep(t.def_window_proc, c.def_window_proc);
  keep(t.env, c.env);
  keep(t.on_wine, c.on_wine);
  keep(t.module_handle, c.module_handle);
  keep(t.load_cursor, c.load_cursor);
  keep(t.register_class, c.register_class);
  keep(t.adjust_window_rect, c.adjust_window_rect);
  keep(t.create_window, c.create_window);
  keep(t.get_message, c.get_message);
  keep(t.translate_message, c.translate_message);
  keep(t.dispatch_message, c.dispatch_message);
  keep(t.log, c.log);
}

const WindowCalls& window_calls() { return table(); }

std::optional<Windowed> detail::windowed() {
  const std::lock_guard lock(g_windowed_mu);
  return g_windowed;
}

void detail::set_windowed(std::optional<Windowed> was) {
  const std::lock_guard lock(g_windowed_mu);
  g_windowed = std::move(was);
}

// ---- last_notes (host.rs 18117-18126) ----

std::string last_notes(std::span<const list::HostList* const> runs) {
  std::string text;
  for (usize i = 0; i < runs.size(); ++i) {
    const std::lock_guard lock(runs[i]->notes_mu);
    const auto& notes = runs[i]->notes;
    const usize from = notes.size() > 6 ? notes.size() - 6 : 0;
    for (usize k = from; k < notes.size(); ++k) {
      text += std::format("; list {} of {}, of its {}: {}", i, runs.size(), notes.size(), notes[k].first);
    }
  }
  return text;
}

// ---- the presenter window and its messages (host.rs 18204-18541) ----

std::expected<void*, WinError> window(u32 width, u32 height) {
  std::promise<std::expected<usize, WinError>> sender;
  std::future<std::expected<usize, WinError>> receiver = sender.get_future();
  try {
    std::thread([width, height, sender = std::move(sender)]() mutable {
      const std::expected<void*, WinError> made = make_window(width, height);
      const bool ok = made.has_value();
      if (ok) {
        sender.set_value(reinterpret_cast<usize>(*made));
        pump();
      } else {
        sender.set_value(std::unexpected(made.error()));
      }
    }).detach();
  } catch (...) {
    return std::unexpected(error_empty());
  }
  const std::expected<usize, WinError> hwnd = receiver.get();
  if (!hwnd) return std::unexpected(hwnd.error());
  return reinterpret_cast<void*>(*hwnd);
}

WindowMessageHandler on_presenter_message(WindowMessageHandler handler) {
  return g_on_presenter_message.exchange(handler, std::memory_order_acq_rel);
}

bool dispatch_presenter_message(void* hwnd, u32 message, usize wparam, iptr lparam) {
  const WindowMessageHandler handler = g_on_presenter_message.load(std::memory_order_acquire);
  return handler != nullptr && handler(hwnd, message, wparam, lparam);
}

bool handle_presenter_window_proc(void* hwnd, u32 message, usize wparam, iptr lparam) {
  // The keyboard menu's activation (Alt / F10) swallowed, so the window's thread never stalls in a modal menu loop.
  if (message == kWmSysCommand && (wparam & 0xFFF0) == kScKeyMenu) return true;
  if (alt_enter(hwnd, message, wparam, lparam)) return true;
  return dispatch_presenter_message(hwnd, message, wparam, lparam);
}

iptr window_proc(void* hwnd, u32 message, usize wparam, iptr lparam) {
  if (handle_presenter_window_proc(hwnd, message, wparam, lparam)) return 0;
  return calls().def_window_proc ? calls().def_window_proc(hwnd, message, wparam, lparam) : 0;
}

void on_alt_enter(void (*switched)(bool)) {
  void (*none)(bool) = nullptr;
  (void)g_on_alt_enter.compare_exchange_strong(none, switched, std::memory_order_acq_rel);
}

bool set_borderless(bool on) {
  const usize hwnd = shown_in();
  if (hwnd == 0) return false;
  const u32 message = on ? kWmAppBorderless : kWmAppWindowed;
  return calls().post_message && calls().post_message(reinterpret_cast<void*>(hwnd), message, 0, 0).has_value();
}

bool alt_enter(void* hwnd, u32 message, usize wparam, iptr lparam) {
  if (message == kWmAppBorderless) {
    if (!detail::windowed().has_value()) switch_borderless(hwnd);
    return true;
  }
  if (message == kWmAppWindowed) {
    if (detail::windowed().has_value()) switch_borderless(hwnd);
    return true;
  }
  if (message == kWmActivate && reinterpret_cast<usize>(hwnd) == shown_in()) {
    bool topmost = false;
    {
      const std::lock_guard lock(g_windowed_mu);
      topmost = g_windowed.has_value() && g_windowed->hwnd == reinterpret_cast<usize>(hwnd) && g_windowed->topmost;
    }
    if (topmost) {
      const bool active = (wparam & 0xFFFF) != kWaInactive;
      const iptr z_after = active ? kHwndTopmost : kHwndNoTopmost;
      if (calls().set_window_pos) {
        (void)calls().set_window_pos(hwnd, z_after, 0, 0, 0, 0,
                                     kSwpNoMove | kSwpNoSize | kSwpNoActivate | kSwpNoOwnerZOrder);
      }
    }
    return false;
  }
  // Alt held: bit 29 of the key's flags; the key already down: a repeat.
  constexpr iptr kAlt = iptr{1} << 29;
  constexpr iptr kRepeat = iptr{1} << 30;
  constexpr usize kVkReturn = 0x0D;
  bool enter = false;
  if (message == kWmSysKeyDown) enter = wparam == kVkReturn;
  if (message == kWmSysChar) enter = wparam == usize{'\r'};
  if (!enter || (lparam & kAlt) == 0 || reinterpret_cast<usize>(hwnd) != shown_in()) return false;
  if (message == kWmSysKeyDown && (lparam & kRepeat) == 0) {
    // On the window's own thread and synchronous: the style and place changed and WINDOWED updated before it returns.
    switch_borderless(hwnd);
    report_key_switch(g_on_alt_enter.load(std::memory_order_acquire));
  }
  return true;
}

void report_key_switch(void (*switched)(bool)) {
  const bool borderless = detail::windowed().has_value();
  if (switched != nullptr) switched(borderless);
}

void switch_borderless(void* hwnd) {
  const WindowCalls& c = calls();
  // Not held while the window is moved: that sends it messages.
  std::optional<Windowed> was;
  {
    const std::lock_guard lock(g_windowed_mu);
    was = std::exchange(g_windowed, std::nullopt);
  }
  if (was && was->hwnd == reinterpret_cast<usize>(hwnd)) {
    c.set_long(hwnd, kGwlStyle, was->style);
    c.set_long(hwnd, kGwlExStyle, was->ex_style);
    (void)c.set_placement(hwnd, was->placement);
    // The frame put back is drawn; also HWND_TOPMOST dropped where composed borderless set it.
    std::optional<iptr> after;
    u32 flags = kSwpNoMove | kSwpNoSize | kSwpNoZOrder | kSwpNoOwnerZOrder | kSwpFrameChanged;
    if (was->topmost) {
      after = kHwndNoTopmost;
      flags = kSwpNoMove | kSwpNoSize | kSwpNoOwnerZOrder | kSwpFrameChanged;
    }
    (void)c.set_window_pos(hwnd, after, 0, 0, 0, 0, flags);
    say(Level::Debug, "Alt+Enter: the window is back as it was");
    return;
  }
  Placement placement;
  placement.length = kPlacementSize;
  MonitorInfo monitor;
  monitor.size = kMonitorInfoSize;
  if (!c.get_placement(hwnd, &placement).has_value() ||
      !c.monitor_info(c.monitor_from_window(hwnd, kMonitorNearest), &monitor)) {
    say(Level::Warn, "Alt+Enter: the window's place or its monitor is not known; the window stays as it is");
    return;
  }
  const iptr style = c.get_long(hwnd, kGwlStyle);
  const iptr ex_style = c.get_long(hwnd, kGwlExStyle);
  const iptr frame = static_cast<iptr>(kWsOverlappedWindow);
  const iptr edges = static_cast<iptr>(kWsExDlgModalFrame | kWsExWindowEdge | kWsExClientEdge | kWsExStaticEdge);
  c.set_long(hwnd, kGwlStyle, style & ~frame);
  c.set_long(hwnd, kGwlExStyle, ex_style & ~edges);
  const Rect m = monitor.monitor;
  // A pixel off the height only where the swap chain is larger than the monitor (or LARP_NO_TEARING /
  // LARP_BORDERLESS_COMPOSED), never with LARP_BORDERLESS_EXACT, never under Wine (Borderless::stays_short).
  const bool composed =
      g_oversized_swapchain.load(std::memory_order_relaxed) || env_on("LARP_NO_TEARING") ||
      env_on("LARP_BORDERLESS_COMPOSED");
  Borderless b;
  b.exact = env_on("LARP_BORDERLESS_EXACT");
  b.composed = composed;
  b.wine = wine();
  const bool short_ = b.stays_short();
  const i32 borderless_h = short_ ? saturating_sub_one(m.bottom - m.top) : m.bottom - m.top;
  // A window a pixel short is not taken as full screen by the shell, so it is topmost while active.
  const iptr z_after = short_ ? kHwndTopmost : kHwndTop;
  (void)c.set_window_pos(hwnd, z_after, m.left, m.top, m.right - m.left, borderless_h,
                         kSwpNoOwnerZOrder | kSwpFrameChanged);
  {
    const std::lock_guard lock(g_windowed_mu);
    g_windowed = Windowed{reinterpret_cast<usize>(hwnd), style, ex_style, placement, short_};
  }
  say(Level::Debug, std::format("Alt+Enter: the window covers its monitor, without a frame left={} top={} width={} "
                                "height={}",
                                m.left, m.top, m.right - m.left, m.bottom - m.top));
}

// ---- make_window and pump (host.rs 18731-18778) ----

std::expected<void*, WinError> make_window(u32 width, u32 height) {
  static constexpr const wchar_t* kClass = L"larp";
  const WindowCalls& c = calls();
  const std::expected<usize, WinError> instance = c.module_handle();
  if (!instance) return std::unexpected(instance.error());
  ClassDesc desc;
  desc.size = kClassSize;
  desc.proc = &window_proc;
  desc.instance = *instance;
  desc.class_name = kClass;
  const std::expected<usize, WinError> cursor = c.load_cursor(kIdcArrow);
  if (!cursor) return std::unexpected(cursor.error());
  desc.cursor = *cursor;
  (void)c.register_class(desc);
  Rect rect{0, 0, static_cast<i32>(width), static_cast<i32>(height)};
  if (auto r = c.adjust_window_rect(&rect, kWsOverlappedWindow, false); !r) return std::unexpected(r.error());
  CreateDesc made;
  made.ex_style = 0;
  made.class_name = kClass;
  made.title = L"larp";
  made.style = kWsOverlappedWindow | kWsVisible;
  made.x = kCwUseDefault;
  made.y = kCwUseDefault;
  made.width = rect.right - rect.left;
  made.height = rect.bottom - rect.top;
  made.instance = *instance;
  return c.create_window(made);
}

void pump() {
  const WindowCalls& c = calls();
  Msg message;
  while (c.get_message(&message, false, 0, 0) != 0) {
    c.translate_message(message);
    c.dispatch_message(message);
  }
}

// ---- the hooks ----

namespace {

std::expected<void*, WinError> hook_window(u32 width, u32 height) { return window(width, height); }

bool hook_alt_enter(void* hwnd, u32 message, uptr wparam, iptr lparam) {
  return alt_enter(hwnd, message, static_cast<usize>(wparam), lparam);
}

}  // namespace

void fill_window_hooks() {
  hle::GpuHooks h = hle::gpu_hooks();
  h.alt_enter = &hook_alt_enter;
  hle::set_gpu_hooks(h);
  PresentCalls p = present_calls();
  p.window = &hook_window;
  set_present_calls(p);
}

}  // namespace larp::gpu::host
