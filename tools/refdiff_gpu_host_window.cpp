// `refdiff gpu-host-window <n>` (the Rust side: host.rs 18117-18126, 18204-18541 and 18731-18778 verbatim, with
// the same driver on the same stand-ins): host_window.cpp's last_notes, window, the presenter message handler,
// window_proc, alt_enter, set_borderless, report_key_switch, switch_borderless, make_window and pump. Per case: a
// script of HRESULTs and values the stand-ins answer from in order (0 once empty), the switches, whether on Wine, how
// many messages GetMessageW gives; then 1-4 operations. Every call outside host_window.cpp is a stand-in that says
// it; no window is made. WINDOWED, SHOWN_IN, OVERSIZED_SWAPCHAIN, the handler and the Alt+Enter callback hold across
// cases on both sides. window() makes its window on a thread of its own, whose pump the stand-ins answer with no
// message and nothing said. Never two draws of the Mix in one expression.
#include "larp/gpu/host_window.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "larp/gpu/host_list.h"
#include "larp/gpu/host_present.h"

using namespace larp;

namespace {

namespace ho = larp::gpu::host;
using larp::gpu::host::WinError;

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

// The log and the script behind one lock: the window's own thread makes its window through them.
std::mutex g_mu;
std::string g_out;
void say(std::string s) {
  const std::lock_guard lock(g_mu);
  g_out += s;
  g_out += '\n';
}
std::string hx(usize v) { return std::format("{:#x}", v); }
std::string hx(const void* p) { return hx(reinterpret_cast<usize>(p)); }
std::string sx(iptr v) { return std::format("{:#x}", static_cast<u64>(v)); }

struct Case {
  std::deque<i32> hrs;
  std::deque<i32> vals;
  std::vector<std::pair<std::string, std::string>> env;
  bool wine = false;
  u32 messages = 0;
  u32 next_object = 0;
};
Case g;
std::thread::id g_main;

i32 hr() {
  const std::lock_guard lock(g_mu);
  if (g.hrs.empty()) return 0;
  const i32 h = g.hrs.front();
  g.hrs.pop_front();
  return h;
}
i32 val() {
  const std::lock_guard lock(g_mu);
  if (g.vals.empty()) return 0;
  const i32 v = g.vals.front();
  g.vals.pop_front();
  return v;
}
u32 object() {
  const std::lock_guard lock(g_mu);
  return ++g.next_object;
}

std::string err_text(const WinError& e) {
  return std::format("err {:#010x} {}", static_cast<u32>(e.code()), ho::error_text(e));
}
std::expected<void, WinError> hr_of(const std::string& what) {
  const i32 h = hr();
  if (h == 0) {
    say(what + " -> ok");
    return {};
  }
  const WinError e = ho::error_from_hresult(h);
  say(std::format("{} -> {}", what, err_text(e)));
  return std::unexpected(e);
}
std::string text(const wchar_t* w) {
  std::string out;
  for (; w != nullptr && *w != 0; ++w) out += static_cast<char>(*w);
  return out;
}
std::string placement_text(const ho::Placement& p) {
  return std::format("{} {} {} {},{} {},{} {} {} {} {}", p.length, p.flags, p.show_cmd, p.min_position.x,
                     p.min_position.y, p.max_position.x, p.max_position.y, p.normal.left, p.normal.top,
                     p.normal.right, p.normal.bottom);
}

ho::WindowCalls stand_ins() {
  ho::WindowCalls c;
  c.post_message = [](void* hwnd, u32 message, usize w, iptr l) {
    return hr_of(std::format("PostMessageW {} {:#x} {} {}", hx(hwnd), message, w, l));
  };
  c.set_window_pos = [](void* hwnd, std::optional<iptr> after, i32 x, i32 y, i32 cx, i32 cy, u32 flags) {
    return hr_of(std::format("SetWindowPos {} {} {} {} {} {} {:#x}", hx(hwnd),
                             after ? std::format("{}", *after) : std::string("none"), x, y, cx, cy, flags));
  };
  c.set_long = [](void* hwnd, i32 index, iptr value) {
    const iptr was = val();
    say(std::format("SetWindowLongPtrW {} {} {} -> {}", hx(hwnd), index, sx(value), sx(was)));
    return was;
  };
  c.get_long = [](void* hwnd, i32 index) {
    const iptr v = (iptr{val()} << 12) | 0x0CF0'0301;
    say(std::format("GetWindowLongPtrW {} {} -> {}", hx(hwnd), index, sx(v)));
    return v;
  };
  c.set_placement = [](void* hwnd, const ho::Placement& p) {
    return hr_of(std::format("SetWindowPlacement {} {}", hx(hwnd), placement_text(p)));
  };
  c.get_placement = [](void* hwnd, ho::Placement* p) {
    auto r = hr_of(std::format("GetWindowPlacement {} {}", hx(hwnd), p->length));
    if (r) {
      p->flags = static_cast<u32>(val());
      p->show_cmd = static_cast<u32>(val());
      const i32 min_x = val();
      p->min_position = {min_x, -1};
      const i32 max_y = val();
      p->max_position = {-1, max_y};
      const i32 left = val();
      const i32 top = val();
      const i32 right = val();
      p->normal = {left, top, right, 0};
      say(std::format("  placement {}", placement_text(*p)));
    }
    return r;
  };
  c.monitor_from_window = [](void* hwnd, u32 flags) {
    say(std::format("MonitorFromWindow {} {}", hx(hwnd), flags));
    return reinterpret_cast<void*>(reinterpret_cast<usize>(hwnd) + 0x1000);
  };
  c.monitor_info = [](void* monitor, ho::MonitorInfo* mi) {
    const u32 size = mi->size;
    const bool known = val() % 5 != 0;
    if (known) {
      const i32 left = val();
      const i32 top = val();
      const i32 right = val();
      const i32 bottom = val();
      mi->monitor = {left, top, right, bottom};
    }
    const ho::Rect r = mi->monitor;
    say(std::format("GetMonitorInfoW {} {} -> {} {} {} {} {}", hx(monitor), size, known, r.left, r.top, r.right,
                    r.bottom));
    return known;
  };
  c.def_window_proc = [](void* hwnd, u32 message, usize w, iptr l) {
    const iptr r = val();
    say(std::format("DefWindowProcW {} {:#x} {:#x} {} -> {}", hx(hwnd), message, w, sx(l), r));
    return r;
  };
  c.env = [](const char* name) -> std::optional<std::string> {
    std::optional<std::string> v;
    {
      const std::lock_guard lock(g_mu);
      for (const auto& [k, value] : g.env) {
        if (k == name) {
          v = value;
          break;
        }
      }
    }
    say(std::format("env {} -> {}", name, v ? "[" + *v + "]" : std::string("none")));
    return v;
  };
  c.on_wine = [] {
    bool w = false;
    {
      const std::lock_guard lock(g_mu);
      w = g.wine;
    }
    say(std::format("on_wine -> {}", w));
    return w;
  };
  c.module_handle = []() -> std::expected<usize, WinError> {
    if (auto r = hr_of("GetModuleHandleW false"); !r) return std::unexpected(r.error());
    return usize{0x40'0000};
  };
  c.load_cursor = [](usize name) -> std::expected<usize, WinError> {
    if (auto r = hr_of(std::format("LoadCursorW false {}", name)); !r) return std::unexpected(r.error());
    return usize{0x10003};
  };
  c.register_class = [](const ho::ClassDesc& d) {
    const u16 atom = static_cast<u16>(val() & 0xffff);
    say(std::format("RegisterClassExW {} style {} proc {} extra {} {} instance {:#x} icon {} cursor {:#x} brush {} "
                    "menu {} class {} small {} -> {}",
                    d.size, d.style, d.proc != nullptr, d.class_extra, d.window_extra, d.instance, d.icon, d.cursor,
                    d.brush, d.menu != nullptr, text(d.class_name), d.small_icon, atom));
    return atom;
  };
  c.adjust_window_rect = [](ho::Rect* rect, u32 style, bool menu) {
    auto r = hr_of(std::format("AdjustWindowRect {} {} {} {} {:#x} {}", rect->left, rect->top, rect->right,
                               rect->bottom, style, menu));
    if (r) {
      const i32 edge = val();
      rect->left -= edge;
      rect->top -= edge + 23;
      rect->right += edge;
      rect->bottom += edge;
    }
    return r;
  };
  c.create_window = [](const ho::CreateDesc& d) -> std::expected<void*, WinError> {
    auto r = hr_of(std::format("CreateWindowExW {:#x} {} {} {:#x} {} {} {} {} {} {} {:#x} {}", d.ex_style,
                               text(d.class_name), text(d.title), d.style, d.x, d.y, d.width, d.height, d.parent,
                               d.menu, d.instance.value_or(0), d.param));
    if (!r) return std::unexpected(r.error());
    const usize h = 0x50000 + usize{object()} * 0x10;
    say(std::format("  hwnd {}", hx(h)));
    return reinterpret_cast<void*>(h);
  };
  c.get_message = [](ho::Msg* m, bool hwnd, u32 from, u32 to) {
    if (std::this_thread::get_id() != g_main) return 0;
    u32 left = 0;
    {
      const std::lock_guard lock(g_mu);
      left = g.messages;
      g.messages = left == 0 ? 0 : left - 1;
    }
    i32 r = 0;
    if (left == 0) {
      r = 0;
    } else if (hr() != 0) {
      r = -1;
    } else {
      *m = ho::Msg{0x5050, 0x100 + left, usize{left}, -static_cast<iptr>(left)};
      r = 1;
    }
    say(std::format("GetMessageW {} {} {} -> {} {:#x}", hwnd, from, to, r, m->message));
    return r;
  };
  c.translate_message = [](const ho::Msg& m) { say(std::format("TranslateMessage {:#x}", m.message)); };
  c.dispatch_message = [](const ho::Msg& m) {
    say(std::format("DispatchMessageW {:#x} {} {} {}", m.hwnd, m.message, m.wparam, m.lparam));
  };
  c.log = [](Level level, std::string_view t) {
    say(std::format("{} {}", level == Level::Warn ? "WARN" : level == Level::Debug ? "DEBUG" : "INFO", t));
  };
  return c;
}

constexpr std::array<u32, 5> kHrs{0x8000'4005, 0x8007'000E, 0x8007'0057, 0x887A'0001, 0x887A'0005};
constexpr std::array<usize, 3> kHwnds{0, 0x5050, 0x6060};
constexpr std::array<const char*, 3> kSwitches{"LARP_NO_TEARING", "LARP_BORDERLESS_COMPOSED", "LARP_BORDERLESS_EXACT"};
constexpr std::array<std::string_view, 6> kOns{"1", " On ", "TRUE", "0", "yes", ""};
constexpr std::array<u32, 10> kMessages{ho::kWmSysCommand, ho::kWmSysKeyDown, ho::kWmSysChar,    ho::kWmActivate,
                                        ho::kWmAppBorderless, ho::kWmAppWindowed, ho::kWmLButtonDown,
                                        ho::kWmMouseMove,  ho::kWmSysKeyDown, ho::kWmSysChar};
constexpr std::array<iptr, 5> kLparams{0, iptr{1} << 29, (iptr{1} << 29) | (iptr{1} << 30), iptr{1} << 30, 7};

bool handler(void* hwnd, u32 message, usize wparam, iptr lparam) {
  const bool consumed = message == ho::kWmLButtonDown || val() % 4 == 1;
  say(std::format("handler {} {:#x} {:#x} {} -> {}", hx(hwnd), message, wparam, sx(lparam), consumed));
  return consumed;
}
void switched(bool borderless) { say(std::format("on_alt_enter {}", borderless)); }
void other_switched(bool borderless) { say(std::format("other switched {}", borderless)); }

usize wparam_for(Mix& m, u32 message) {
  const u32 r = m.below(4);
  switch (message) {
    case ho::kWmSysCommand: return r == 0 ? usize{ho::kScRestore} : usize{ho::kScKeyMenu} | r;
    case ho::kWmSysKeyDown: return std::array<usize, 4>{0x0D, 0x79, 0x0D, 0x12}[r];
    case ho::kWmSysChar: return std::array<usize, 4>{0x0D, 0x61, 0x0D, 0x0A}[r];
    case ho::kWmActivate: return std::array<usize, 4>{0, 1, 2, 0x1'0000}[r];
    default: return usize{r} * 0x11;
  }
}

std::string windowed_text() {
  const std::optional<ho::Windowed> w = ho::detail::windowed();
  if (!w) return "none";
  return std::format("{} {} {} [{}] {}", hx(w->hwnd), sx(w->style), sx(w->ex_style), placement_text(w->placement),
                     w->topmost);
}

}  // namespace

int gpu_host_window_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-window") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  g_main = std::this_thread::get_id();
  const ho::WindowCalls saved = ho::window_calls();
  ho::set_window_calls(stand_ins());
  ho::on_alt_enter(&switched);
  Mix m{0x3c5a'9e17};
  std::string all;
  for (u64 kase = 0; kase < n; ++kase) {
    say(std::format("case {}", kase));
    Case c;
    u32 k = m.below(16);
    for (u32 i = 0; i < k; ++i) {
      const bool bad = m.below(4) == 0;
      const i32 h = bad ? static_cast<i32>(kHrs[m.below(5)]) : 0;
      c.hrs.push_back(h);
    }
    k = 10 + m.below(40);
    for (u32 i = 0; i < k; ++i) {
      const u32 r = m.below(6);
      i32 v = 0;
      switch (r) {
        case 0: v = 0; break;
        case 1: v = static_cast<i32>(m.below(4000)); break;
        case 2: v = -static_cast<i32>(m.below(3000)); break;
        case 3: v = std::array<i32, 6>{1920, 2560, 3840, 1080, 1440, 2160}[m.below(6)]; break;
        case 4: v = static_cast<i32>(m.below(100)); break;
        default: v = static_cast<i32>(m.below(12)); break;
      }
      c.vals.push_back(v);
    }
    for (const char* s : kSwitches) {
      if (m.below(3) == 0) c.env.emplace_back(s, std::string(kOns[m.below(6)]));
    }
    c.wine = m.below(4) == 0;
    c.messages = m.below(4);
    {
      const std::lock_guard lock(g_mu);
      g = std::move(c);
    }
    const u32 ops = 1 + m.below(4);
    for (u32 o = 0; o < ops; ++o) {
      const u32 op = m.below(14);
      switch (op) {
        case 0: {
          const usize h = kHwnds[m.below(3)];
          say(std::format("op shown_in {}", hx(h)));
          ho::g_shown_in.store(h, std::memory_order_release);
          break;
        }
        case 1: {
          const bool over = m.below(2) == 0;
          say(std::format("op oversized {}", over));
          ho::g_oversized_swapchain.store(over, std::memory_order_relaxed);
          break;
        }
        case 2: {
          const bool on = m.below(2) == 0;
          const ho::WindowMessageHandler was = ho::on_presenter_message(on ? &handler : nullptr);
          say(std::format("op handler {} -> was {}", on, was != nullptr));
          break;
        }
        case 3:
        case 4:
        case 5: {
          const usize h = kHwnds[1 + m.below(2)];
          const u32 message = kMessages[m.below(10)];
          const usize w = wparam_for(m, message);
          const iptr l = kLparams[m.below(5)];
          const u32 how = op - 3;
          say(std::format("op message {} {} {:#x} {:#x} {:#x}", how, hx(h), message, w, l));
          void* hwnd = reinterpret_cast<void*>(h);
          std::string r;
          if (how == 0) {
            r = std::format("{}", ho::window_proc(hwnd, message, w, l));
          } else if (how == 1) {
            r = std::format("{}", ho::alt_enter(hwnd, message, w, l));
          } else {
            r = std::format("{}", ho::dispatch_presenter_message(hwnd, message, w, l));
          }
          say(std::format("-> {}", r));
          break;
        }
        case 6: {
          const bool on = m.below(2) == 0;
          say(std::format("op set_borderless {}", on));
          const bool r = ho::set_borderless(on);
          say(std::format("-> {}", r));
          break;
        }
        case 7: {
          const usize h = kHwnds[1 + m.below(2)];
          say(std::format("op switch_borderless {}", hx(h)));
          ho::switch_borderless(reinterpret_cast<void*>(h));
          break;
        }
        case 8: {
          const u32 r = m.below(3);
          say(std::format("op report_key_switch {}", r));
          ho::report_key_switch(r == 0 ? nullptr : &other_switched);
          break;
        }
        case 9:
        case 10: {
          const u32 w = 1 + m.below(4000);
          const u32 h = 1 + m.below(3000);
          say(std::format("op window {} {}x{}", op - 9, w, h));
          const std::expected<void*, WinError> r = op == 9 ? ho::window(w, h) : ho::make_window(w, h);
          say(r ? std::format("-> {}", hx(*r)) : std::format("-> {}", err_text(r.error())));
          break;
        }
        case 11:
          say("op pump");
          ho::pump();
          break;
        case 12: {
          const u32 lists_n = m.below(4);
          std::vector<std::unique_ptr<gpu::list::HostList>> lists;
          for (u32 i = 0; i < lists_n; ++i) {
            const u32 notes = m.below(9);
            auto list = std::make_unique<gpu::list::HostList>();
            for (u32 j = 0; j < notes; ++j) {
              const bool span = m.below(3) == 0;
              list->notes.emplace_back(std::format("n{}.{}", i, j),
                                       span ? std::optional<std::pair<u64, u64>>(std::pair<u64, u64>{j, 7})
                                            : std::nullopt);
            }
            lists.push_back(std::move(list));
          }
          std::vector<const gpu::list::HostList*> runs;
          for (const auto& l : lists) runs.push_back(l.get());
          say(std::format("op last_notes {} -> [{}]", lists_n, ho::last_notes(runs)));
          break;
        }
        default: {
          const bool exact = m.below(2) == 0;
          const bool composed = m.below(2) == 0;
          const bool wine = m.below(2) == 0;
          const bool s = ho::Borderless{exact, composed, wine}.stays_short();
          say(std::format("op stays_short {} {} {} -> {}", exact, composed, wine, s));
          break;
        }
      }
    }
    say(std::format("end {} {} {}", hx(ho::g_shown_in.load(std::memory_order_acquire)),
                    ho::g_oversized_swapchain.load(std::memory_order_relaxed), windowed_text()));
    {
      const std::lock_guard lock(g_mu);
      all += g_out;
      g_out.clear();
    }
    if (all.size() > (usize{1} << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::fwrite(all.data(), 1, all.size(), stdout);
  ho::set_window_calls(saved);
  (void)ho::on_presenter_message(nullptr);
  ho::detail::set_windowed(std::nullopt);
  return 0;
}
