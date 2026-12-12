// `refdiff gpu-host-present <n>` (the Rust side: host.rs 14408-14548, 15811-15834, 17226-17390 and 17393-17499
// verbatim, with the same driver on the same stand-ins): host_present.cpp's swap chain statics and flags, client
// size and frames_generated, present_back_end_transitions, the presenter (Host::presenter), title_window,
// shown_client_size, shown_dpi and presented. Per case: a script of HRESULTs and values the stand-ins answer from in
// order (0 once empty), the process's windows, the switches, whether Streamline's factory proxy is there; then 1-6
// operations. Every call outside host_present.cpp is a stand-in that says it. The statics hold across cases on both
// sides. Never two draws of the Mix in one expression.
#include "larp/gpu/host_present.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/host.h"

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

std::string g_out;
void say(std::string s) {
  g_out += s;
  g_out += '\n';
}
std::string hx(usize v) { return std::format("{:#x}", v); }
std::string hx(void* p) { return hx(reinterpret_cast<usize>(p)); }

struct Window {
  usize hwnd;
  u32 process;
  bool visible;
};

struct Case {
  std::deque<i32> hrs;
  std::deque<i32> vals;
  std::vector<Window> windows;
  u32 pid = 0;
  std::vector<std::pair<std::string, std::string>> env;
  bool proxy = false;
  bool slfg_ready = false;
  u32 slfg_buffers = 0;
  u32 next_object = 0;
};
Case g;

i32 hr() {
  if (g.hrs.empty()) return 0;
  const i32 h = g.hrs.front();
  g.hrs.pop_front();
  return h;
}
i32 val() {
  if (g.vals.empty()) return 0;
  const i32 v = g.vals.front();
  g.vals.pop_front();
  return v;
}
u32 object() { return ++g.next_object; }
// Objects are their numbers.
void* obj(u32 id) { return reinterpret_cast<void*>(usize{id}); }
u32 id_of(void* o) { return static_cast<u32>(reinterpret_cast<usize>(o)); }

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
std::expected<void*, WinError> fresh(const std::string& what) {
  const i32 h = hr();
  if (h == 0) {
    const u32 id = object();
    say(std::format("{} -> o{}", what, id));
    return obj(id);
  }
  const WinError e = ho::error_from_hresult(h);
  say(std::format("{} -> {}", what, err_text(e)));
  return std::unexpected(e);
}

const Window* window_of(void* hwnd) {
  for (const Window& w : g.windows) {
    if (w.hwnd == reinterpret_cast<usize>(hwnd)) return &w;
  }
  return nullptr;
}

ho::PresentCalls stand_ins() {
  ho::PresentCalls c;
  c.is_window = [](void* hwnd) {
    const bool alive = val() % 4 != 0;
    say(std::format("IsWindow {} -> {}", hx(hwnd), alive));
    return alive;
  };
  c.enum_windows = [](bool (*visit)(void*, void*), void* context) {
    const std::vector<Window> list = g.windows;
    say(std::format("EnumWindows {}", list.size()));
    for (const Window& w : list) {
      if (!visit(reinterpret_cast<void*>(w.hwnd), context)) {
        (void)hr_of("EnumWindows stopped");
        return;
      }
    }
  };
  c.window_process = [](void* hwnd) {
    const Window* w = window_of(hwnd);
    const u32 p = w != nullptr ? w->process : 0;
    say(std::format("GetWindowThreadProcessId {} -> {}", hx(hwnd), p));
    return p;
  };
  c.current_process = [] { return g.pid; };
  c.is_window_visible = [](void* hwnd) {
    const Window* w = window_of(hwnd);
    const bool v = w != nullptr && w->visible;
    say(std::format("IsWindowVisible {} -> {}", hx(hwnd), v));
    return v;
  };
  c.window = [](u32 width, u32 height) -> std::expected<void*, WinError> {
    auto r = hr_of(std::format("window {}x{}", width, height));
    if (!r) return std::unexpected(r.error());
    const usize h = 0x10000 + usize{object()} * 0x10;
    say(std::format("  hwnd {}", hx(h)));
    return reinterpret_cast<void*>(h);
  };
  c.set_dpi_context = [](iptr context) {
    const iptr was = val();
    say(std::format("SetThreadDpiAwarenessContext {} -> {}", context, was));
    return was;
  };
  c.monitor_from_window = [](void* hwnd) {
    say(std::format("MonitorFromWindow {} {}", hx(hwnd), 2));
    return reinterpret_cast<void*>(reinterpret_cast<usize>(hwnd) + 0x1000);
  };
  c.monitor_rect = [](void* monitor) -> std::optional<ho::Rect> {
    const bool known = val() % 5 != 0;
    ho::Rect r;
    if (known) {
      r.left = val();
      r.top = val();
      r.right = val();
      r.bottom = val();
    }
    say(std::format("GetMonitorInfoW {} {} -> {} {} {} {} {}", hx(monitor), 40, known, r.left, r.top, r.right,
                    r.bottom));
    if (!known) return std::nullopt;
    return r;
  };
  c.dpi_for_monitor = [](void* monitor, u32 kind, u32* x, u32* y) {
    const i32 h = hr();
    if (h >= 0) {
      *x = static_cast<u32>(val());
      *y = static_cast<u32>(val());
    }
    say(std::format("GetDpiForMonitor {} {} -> {:#x} {} {}", hx(monitor), kind, static_cast<u32>(h), *x, *y));
    return h;
  };
  c.client_rect = [](void* hwnd) -> std::optional<ho::Rect> {
    if (!hr_of(std::format("GetClientRect {}", hx(hwnd)))) return std::nullopt;
    ho::Rect r;
    r.left = val();
    r.top = val();
    r.right = val();
    r.bottom = val();
    say(std::format("  rect {} {} {} {}", r.left, r.top, r.right, r.bottom));
    return r;
  };
  c.post_message = [](void* hwnd, u32 message) {
    return hr_of(std::format("PostMessageW {} {:#x} 0 0", hx(hwnd), message)).has_value();
  };
  c.env = [](const char* name) -> std::optional<std::string> {
    std::optional<std::string> v;
    for (const auto& [k, value] : g.env) {
      if (k == name) {
        v = value;
        break;
      }
    }
    say(std::format("env {} -> {}", name, v ? "[" + *v + "]" : std::string("none")));
    return v;
  };
  c.create_factory = [] { return fresh("CreateDXGIFactory2 0"); };
  c.cast = [](void* object, ho::Iface) { return fresh(std::format("cast o{}", id_of(object))); };
  c.check_tearing = [](void* factory5, i32* allowed) -> std::expected<void, WinError> {
    auto r = hr_of(std::format("CheckFeatureSupport o{} 0 4", id_of(factory5)));
    if (r) {
      const i32 v = val() % 3;
      say(std::format("  allowed {}", v));
      *allowed = v;
    }
    return r;
  };
  c.create_swap_chain = [](void* factory, void* queue, void* hwnd, const ho::SwapDesc& d) {
    return fresh(std::format(
        "CreateSwapChainForHwnd o{} q o{} {} {}x{} f{} stereo 0 sample 1/0 usage 0x20 buffers {} scaling 0 effect 4 "
        "alpha 0 flags {:#x}",
        id_of(factory), id_of(queue), hx(hwnd), d.width, d.height, d.format, d.buffers, d.flags));
  };
  c.parent_factory = [](void* swap_chain) { return fresh(std::format("GetParent o{}", id_of(swap_chain))); };
  c.associate = [](void* factory1, void* hwnd, u32 flags) {
    return hr_of(std::format("MakeWindowAssociation o{} {} {}", id_of(factory1), hx(hwnd), flags));
  };
  c.release = [](void*) {};
  c.slfg_ready = [] {
    say(std::format("slfg::ready -> {}", g.slfg_ready));
    return g.slfg_ready;
  };
  c.slfg_buffers = [] {
    say(std::format("slfg::buffers -> {}", g.slfg_buffers));
    return g.slfg_buffers;
  };
  c.slfg_swap_chain_factory = [](void* factory) -> std::optional<std::pair<void*, void*>> {
    std::optional<std::pair<void*, void*>> got;
    if (g.proxy) {
      const u32 a = object();
      const u32 b = object();
      got = std::pair{obj(a), obj(b)};
    }
    say(std::format("slfg::swap_chain_factory o{} -> {}", id_of(factory),
                    got ? std::format("o{} o{}", id_of(got->first), id_of(got->second)) : std::string("none")));
    return got;
  };
  c.slfg_swap_chain_made = [](bool made, const WinError* e) {
    say(std::format("slfg::swap_chain_made {} {}", made, e != nullptr ? err_text(*e) : std::string("none")));
  };
  c.hdr_apply_swap_chain = [](void* swap_chain, i32 format) {
    say(std::format("hdr::apply_swap_chain o{} {}", id_of(swap_chain), format));
  };
  c.overlay_presented = [] { say("overlay::perf::presented"); };
  c.new_list = [](const ho::Host&) -> std::expected<gpu::list::HostList*, WinError> {
    auto r = hr_of("new_list");
    if (!r) return std::unexpected(r.error());
    const u32 id = object();
    say(std::format("  l{}", id));
    return reinterpret_cast<gpu::list::HostList*>(usize{id});
  };
  c.list_close = [](gpu::list::HostList* list) { say(std::format("close l{}", id_of(list))); };
  c.drop_list = [](gpu::list::HostList*) {};
  c.log_video_memory = [](const ho::Host&, std::string_view when) { say(std::format("log_video_memory {}", when)); };
  c.log = [](Level level, std::string_view text) {
    const char* lv = level == Level::Warn ? "WARN" : level == Level::Info ? "INFO" : level == Level::Debug ? "DEBUG" : "?";
    say(std::format("{} {}", lv, text));
  };
  return c;
}

constexpr std::array<u32, 5> kHrs{0x8000'4005, 0x8007'000E, 0x8007'0057, 0x887A'0001, 0x887A'0005};
constexpr std::array<u32, 7> kPresents{0, 0, 0x087A'0001, 0x887A'0005, 0x887A'0007, 0x8007'000E, 0x1234'5678};
constexpr std::array<i32, 5> kFormats{28, 87, 24, 10, 2};
constexpr std::array<i32, 5> kStates{0, 4, 0x400, 0x800, 0xC0};
constexpr std::array<std::string_view, 8> kTears{"1", " On ", "TRUE", "0", "yes", "\xE3\x80\x80true\t", "", "off"};
constexpr std::array<std::string_view, 9> kModes{
    "borderless", " Fullscreen ", "EXCLUSIVE", "windowed", "borderless_fullscreen", "borderless-fullscreen", "",
    "\xC2\xA0" "exclusive", "Borderless Fullscreen"};

std::string opt(const std::optional<ho::StateMove>& o) {
  return o ? std::format("{:#x}>{:#x}", o->first, o->second) : std::string("none");
}

}  // namespace

int gpu_host_present_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-present") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  const ho::PresentCalls saved = ho::present_calls();
  ho::set_present_calls(stand_ins());
  // The stand-in host: its graphics queue o900 (never released; the Rust's static).
  auto* host = new ho::Host();
  host->queues = {obj(900), obj(901)};
  Mix m{0x5e1f'3a77};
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
    k = m.below(40);
    for (u32 i = 0; i < k; ++i) {
      const u32 r = m.below(6);
      i32 v = 0;
      switch (r) {
        case 0: v = 0; break;
        case 1: v = static_cast<i32>(m.below(5000)); break;
        case 2: v = -static_cast<i32>(m.below(3000)); break;
        case 3: v = std::array<i32, 4>{96, 120, 144, 192}[m.below(4)]; break;
        case 4: v = static_cast<i32>(m.below(100)); break;
        default: v = static_cast<i32>(m.below(4000)) + 100; break;
      }
      c.vals.push_back(v);
    }
    c.pid = 100 + m.below(50);
    k = m.below(4);
    for (u32 i = 0; i < k; ++i) {
      const bool other = m.below(2) == 0;
      const bool visible = m.below(3) != 0;
      c.windows.push_back(Window{0x20000 + usize{i} * 0x100, other ? c.pid + 1 : c.pid, visible});
    }
    if (m.below(3) == 0) c.env.emplace_back("LARP_NO_TEARING", std::string(kTears[m.below(8)]));
    if (m.below(3) == 0) c.env.emplace_back("LARP_DISPLAY_MODE", std::string(kModes[m.below(9)]));
    if (m.below(4) == 0) c.env.emplace_back("DARNER_DISPLAY_MODE", std::string(kModes[m.below(9)]));
    c.proxy = m.below(3) == 0;
    c.slfg_ready = m.below(4) == 0;
    c.slfg_buffers = 2 + m.below(3);
    g = std::move(c);
    const u32 ops = 1 + m.below(6);
    for (u32 o = 0; o < ops; ++o) {
      const u32 op = m.below(9);
      switch (op) {
        case 0: {
          const u32 w = m.below(5000);
          const u32 h = m.below(5000);
          const i32 f = kFormats[m.below(5)];
          say(std::format("op presenter {}x{} f{}", w, h, f));
          auto p = ho::make_presenter(*host, w, h, f);
          if (p) {
            say(std::format("presenter ok o{} {}x{} f{} l{} {} ahead {}", id_of((*p)->swap_chain), (*p)->width,
                            (*p)->height, (*p)->format, id_of((*p)->copy), hx((*p)->hwnd), (*p)->ahead.size()));
          } else {
            say(std::format("presenter {}", err_text(p.error())));
          }
          break;
        }
        case 1: {
          say("op shown_client_size");
          const auto s = ho::shown_client_size();
          say(s ? std::format("size {} {}", (*s)[0], (*s)[1]) : std::string("size none"));
          break;
        }
        case 2: {
          say("op shown_dpi");
          const auto s = ho::shown_dpi();
          say(s ? std::format("dpi {} {}", s->first, s->second) : std::string("dpi none"));
          break;
        }
        case 3: {
          const i32 r = static_cast<i32>(kPresents[m.below(7)]);
          say(std::format("op presented {:#x}", static_cast<u32>(r)));
          ho::presented(r);
          break;
        }
        case 4: {
          const i32 s = kStates[m.below(5)];
          const bool shown = m.below(2) == 0;
          const auto [a, b] = ho::present_back_end_transitions(s, shown);
          say(std::format("op transitions {:#x} {} -> {} {}", s, shown, opt(a), opt(b)));
          break;
        }
        case 5: {
          const u32 s = ho::swap_chain_flags();
          const u32 p = ho::present_flags();
          const u32 b = ho::buffers();
          say(std::format("op flags {:#x} {:#x} {}", s, p, b));
          break;
        }
        case 6: {
          const u32 times = 1 + m.below(600);
          say(std::format("op frames_generated {}", times));
          for (u32 i = 0; i < times; ++i) ho::frames_generated();
          break;
        }
        case 7: {
          const bool zero = m.below(3) == 0;
          const usize h = zero ? 0 : 0x30000 + usize{m.below(16)} * 0x10;
          say(std::format("op shown_in {}", hx(h)));
          ho::g_shown_in.store(h, std::memory_order_release);
          break;
        }
        default: {
          const bool zero = m.below(4) == 0;
          const iptr h = zero ? 0 : 0x40000 + static_cast<iptr>(m.below(16)) * 0x10;
          const u64 w = m.below(5000);
          const u64 hh = m.below(5000);
          say(std::format("op output {} {}x{}", hx(static_cast<usize>(h)), w, hh));
          ho::g_present_window.store(h, std::memory_order_relaxed);
          ho::g_output_size.store(w << 32 | hh, std::memory_order_relaxed);
          break;
        }
      }
    }
    say(std::format("end {} {} {} {:#x} {}", ho::g_tearing.load(), ho::g_oversized_swapchain.load(),
                    hx(static_cast<usize>(ho::g_present_window.load())), ho::g_output_size.load(),
                    hx(ho::g_shown_in.load())));
    all += g_out;
    g_out.clear();
    if (all.size() > (usize{1} << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::fwrite(all.data(), 1, all.size(), stdout);
  ho::set_present_calls(saved);
  return 0;
}
