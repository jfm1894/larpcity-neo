// host.rs's swap chain and the window it shows in (host.rs 14408-14548, 15811-15834, 17226-17499): the logic, on
// PresentCalls.
#include "larp/gpu/host_present.h"

#include <algorithm>
#include <format>
#include <mutex>

#include "larp/core/switch.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_pure.h"
#include "larp/gpu/present_hooks.h"

namespace larp::gpu::host {

namespace {

PresentCalls& table() {
  static PresentCalls calls = detail::real_present_calls();
  return calls;
}

template <class F>
void keep(F& to, F from) {
  if (from) to = from;
}

const PresentCalls& calls() { return table(); }

void say(Level level, std::string_view text) {
  if (calls().log) calls().log(level, text);
}

void release(void* object) {
  if (object != nullptr && calls().release) calls().release(object);
}

// An object reference given back at the end of its scope.
struct Held {
  void* p = nullptr;
  Held() = default;
  explicit Held(void* object) : p(object) {}
  Held(const Held&) = delete;
  Held& operator=(const Held&) = delete;
  ~Held() { release(p); }
  void* take() { return std::exchange(p, nullptr); }
};

// i32 subtraction as Rust's release build does it (wrapping).
i32 minus(i32 a, i32 b) noexcept { return static_cast<i32>(static_cast<u32>(a) - static_cast<u32>(b)); }
u32 extent(i32 a, i32 b) noexcept { return static_cast<u32>(std::max(minus(a, b), 0)); }

std::string lower_ascii(std::string_view s) {
  std::string out(s);
  for (char& ch : out) {
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
  }
  return out;
}

std::optional<std::string> env(const char* name) { return calls().env ? calls().env(name) : std::nullopt; }

bool slfg_ready() { return calls().slfg_ready && calls().slfg_ready(); }

std::expected<void*, WinError> cast(void* object, Iface to) {
  if (!calls().cast) return std::unexpected(error_empty());
  return calls().cast(object, to);
}

bool visit(void* hwnd, void* found) {
  const PresentCalls& c = calls();
  const u32 process = c.window_process(hwnd);
  if (process == c.current_process() && c.is_window_visible(hwnd)) {
    *static_cast<std::optional<void*>*>(found) = hwnd;
    return false;
  }
  return true;
}

}  // namespace

void set_present_calls(const PresentCalls& c) {
  PresentCalls& t = table();
  t = detail::real_present_calls();
  keep(t.is_window, c.is_window);
  keep(t.enum_windows, c.enum_windows);
  keep(t.window_process, c.window_process);
  keep(t.current_process, c.current_process);
  keep(t.is_window_visible, c.is_window_visible);
  keep(t.window, c.window);
  keep(t.set_dpi_context, c.set_dpi_context);
  keep(t.monitor_from_window, c.monitor_from_window);
  keep(t.monitor_rect, c.monitor_rect);
  keep(t.dpi_for_monitor, c.dpi_for_monitor);
  keep(t.client_rect, c.client_rect);
  keep(t.post_message, c.post_message);
  keep(t.env, c.env);
  keep(t.create_factory, c.create_factory);
  keep(t.cast, c.cast);
  keep(t.check_tearing, c.check_tearing);
  keep(t.create_swap_chain, c.create_swap_chain);
  keep(t.parent_factory, c.parent_factory);
  keep(t.associate, c.associate);
  keep(t.release, c.release);
  keep(t.slfg_ready, c.slfg_ready);
  keep(t.slfg_buffers, c.slfg_buffers);
  keep(t.slfg_swap_chain_factory, c.slfg_swap_chain_factory);
  keep(t.slfg_swap_chain_made, c.slfg_swap_chain_made);
  keep(t.hdr_apply_swap_chain, c.hdr_apply_swap_chain);
  keep(t.overlay_presented, c.overlay_presented);
  keep(t.new_list, c.new_list);
  keep(t.list_close, c.list_close);
  keep(t.drop_list, c.drop_list);
  keep(t.log_video_memory, c.log_video_memory);
  keep(t.log, c.log);
}
const PresentCalls& present_calls() { return table(); }

bool detail::switch_on(const std::optional<std::string>& value) {
  if (!value) return false;
  const std::string v = lower_ascii(switches::detail::trimmed(*value));
  return v == "1" || v == "on" || v == "true";
}

// ---- the swap chain's statics and flags (host.rs 14408-14535) ----

u32 buffers() {
  if (slfg_ready()) return calls().slfg_buffers ? calls().slfg_buffers() : BUFFERS;
  return BUFFERS;
}

u32 swap_chain_flags() noexcept { return g_tearing.load(std::memory_order_relaxed) ? kSwapChainAllowTearing : 0; }

u32 present_flags() noexcept { return g_tearing.load(std::memory_order_relaxed) ? kPresentAllowTearing : 0; }

std::optional<std::pair<u32, u32>> client_size(iptr hwnd) {
  const PresentCalls& c = calls();
  const iptr was = c.set_dpi_context(kPerMonitor);
  const std::optional<Rect> rect = c.client_rect(reinterpret_cast<void*>(hwnd));
  if (was != 0) c.set_dpi_context(was);
  if (!rect) return std::nullopt;
  return std::pair{extent(rect->right, rect->left), extent(rect->bottom, rect->top)};
}

void frames_generated() {
  static std::atomic<bool> said{false};
  static std::atomic<u64> called{0};
  if (said.load(std::memory_order_relaxed) || called.fetch_add(1, std::memory_order_relaxed) % 256 != 0) return;
  const iptr hwnd = g_present_window.load(std::memory_order_relaxed);
  const u64 size = g_output_size.load(std::memory_order_relaxed);
  if (hwnd == 0 || size == 0) return;
  const std::pair<u32, u32> output{static_cast<u32>(size >> 32), static_cast<u32>(size)};
  const std::optional<std::pair<u32, u32>> client = client_size(hwnd);
  if (!client) return;
  const std::optional<std::string> warning = oversized_generation_warning(output, *client);
  if (warning && !said.exchange(true, std::memory_order_relaxed)) say(Level::Warn, *warning);
}

std::pair<std::optional<StateMove>, std::optional<StateMove>> present_back_end_transitions(
    i32 state, bool overlay_shown) noexcept {
  if (overlay_shown) {
    std::optional<StateMove> to_overlay;
    if (state != kBackCopyDest) to_overlay = StateMove{state, kBackCopyDest};
    // overlay::record expects the back buffer in COPY_DEST and leaves it there.
    return {to_overlay, StateMove{kBackCopyDest, kBackPresent}};
  }
  std::optional<StateMove> to_present;
  if (state != kBackPresent) to_present = StateMove{state, kBackPresent};
  return {std::nullopt, to_present};
}

Presenter::~Presenter() {
  release(swap_chain);
  const PresentCalls& c = calls();
  if (copy != nullptr && c.drop_list) c.drop_list(copy);
  for (const auto& [list, flown] : ahead) {
    if (list != nullptr && c.drop_list) c.drop_list(list);
  }
}

// ---- Host::presenter (host.rs 17226-17390) ----

std::expected<std::unique_ptr<Presenter>, WinError> make_presenter(const Host& host, u32 width, u32 height,
                                                                   i32 format) {
  const PresentCalls& c = calls();
  void* hwnd = nullptr;
  if (const std::optional<void*> title = title_window()) {
    hwnd = *title;
  } else {
    auto made = c.window ? c.window(width, height) : std::unexpected(error_empty());
    if (!made) return std::unexpected(made.error());
    hwnd = *made;
  }
  c.log_video_memory(host, "right before the swap chain is made");
  auto made_factory = c.create_factory();
  if (!made_factory) return std::unexpected(made_factory.error());
  const Held factory(*made_factory);
  // Presents that the screen's refresh does not hold, where the system has them.
  i32 tearing = 0;
  bool asked = false;
  {
    auto f5 = cast(factory.p, Iface::Factory5);
    if (f5) {
      const Held five(*f5);
      asked = c.check_tearing(five.p, &tearing).has_value();
    }
  }
  const bool no_tearing = detail::switch_on(env("LARP_NO_TEARING"));
  // Also no tearing where the swap chain exceeds the monitor (a 3840x2160 chain on a 2560x1440 DSC display shows
  // no signal at Alt+Enter otherwise). The monitor in its own pixels, as the swap chain's are.
  bool oversized = false;
  {
    const iptr was = c.set_dpi_context(kPerMonitor);
    const std::optional<Rect> monitor = c.monitor_rect(c.monitor_from_window(hwnd));
    if (was != 0) c.set_dpi_context(was);
    if (monitor) {
      const u32 mw = extent(monitor->right, monitor->left);
      const u32 mh = extent(monitor->bottom, monitor->top);
      oversized = width > mw || height > mh;
      say(Level::Info, std::format("swap chain {}x{} on a {}x{} monitor{}", width, height, mw, mh,
                                   oversized ? " (larger than the monitor: scaled down to show)" : ""));
    }
  }
  g_oversized_swapchain.store(oversized, std::memory_order_relaxed);
  g_present_window.store(reinterpret_cast<iptr>(hwnd), std::memory_order_relaxed);
  g_output_size.store(u64{width} << 32 | height, std::memory_order_relaxed);
  g_tearing.store(!no_tearing && !oversized && asked && tearing != 0, std::memory_order_relaxed);
  SwapDesc desc;
  desc.width = width;
  desc.height = height;
  desc.format = format;
  desc.buffers = buffers();
  desc.flags = swap_chain_flags();
  // With Streamline's frame generation: through its factory proxy and on its queue proxy.
  std::optional<std::expected<void*, WinError>> proxied;
  if (c.slfg_swap_chain_factory) {
    if (const auto proxy = c.slfg_swap_chain_factory(factory.p)) {
      const Held factory_proxy(proxy->first);
      const Held queue_proxy(proxy->second);
      auto one = c.create_swap_chain(factory_proxy.p, queue_proxy.p, hwnd, desc);
      if (one) {
        const Held first(*one);
        proxied = cast(first.p, Iface::SwapChain3);
      } else {
        proxied = std::unexpected(one.error());
      }
    }
  }
  const auto plain = [&]() -> std::expected<void*, WinError> {
    auto one = c.create_swap_chain(factory.p, host.queues[0], hwnd, desc);
    if (!one) return std::unexpected(one.error());
    const Held first(*one);
    return cast(first.p, Iface::SwapChain3);
  };
  Held swap_chain;
  if (proxied && proxied->has_value()) {
    if (c.slfg_swap_chain_made) c.slfg_swap_chain_made(true, nullptr);
    swap_chain.p = **proxied;
  } else {
    if (proxied && c.slfg_swap_chain_made) c.slfg_swap_chain_made(false, &proxied->error());
    auto made = plain();
    if (!made) return std::unexpected(made.error());
    swap_chain.p = *made;
  }
  c.hdr_apply_swap_chain(swap_chain.p, format);
  // DXGI's own Alt+Enter puts a flip-model swap chain where it presents nothing; the layer takes the key itself.
  // On the factory the swap chain names as its parent, whose association counts.
  std::expected<void, WinError> associated = std::unexpected(error_empty());
  {
    auto parent = c.parent_factory(swap_chain.p);
    if (parent) {
      const Held factory1(*parent);
      associated = c.associate(factory1.p, hwnd, kNoAltEnter);
    } else {
      associated = std::unexpected(parent.error());
    }
  }
  if (!associated) {
    say(Level::Warn, std::format("window: DXGI still handles Alt+Enter (its full-screen state shows nothing) error={}",
                                 error_text(associated.error())));
  }
  g_shown_in.store(reinterpret_cast<usize>(hwnd), std::memory_order_release);
  // The start's display mode (LARP_DISPLAY_MODE), posted to the window's thread, never made from this one.
  std::optional<std::string> mode = env("LARP_DISPLAY_MODE");
  if (!mode) mode = env("DARNER_DISPLAY_MODE");
  const std::string display_mode = lower_ascii(switches::detail::trimmed(mode.value_or(std::string())));
  if (display_mode == "borderless" || display_mode == "borderless-fullscreen" ||
      display_mode == "borderless_fullscreen" || display_mode == "fullscreen" || display_mode == "exclusive") {
    (void)c.post_message(hwnd, kWmAppBorderless);
    say(Level::Info, std::format("display mode: borderless fullscreen queued on window thread mode={}", display_mode));
  }
  auto list = c.new_list ? c.new_list(host) : std::unexpected(error_empty());
  if (!list) return std::unexpected(list.error());
  c.list_close(*list);
  say(Level::Info, std::format("swap chain: presenting to a window width={} height={} format={} tearing={}", width,
                               height, format, g_tearing.load(std::memory_order_relaxed)));
  c.log_video_memory(host, "right after the swap chain is made");
  auto p = std::make_unique<Presenter>();
  p->swap_chain = swap_chain.take();
  p->width = width;
  p->height = height;
  p->format = format;
  p->copy = *list;
  p->hwnd = hwnd;
  p->meter = Meter::make();
  return p;
}

// ---- the shown window (host.rs 17393-17499) ----

bool window_alive(void* hwnd) { return calls().is_window(hwnd); }

std::optional<void*> title_window() {
  std::optional<void*> found;
  calls().enum_windows(&visit, &found);
  return found;
}

std::optional<std::array<u32, 2>> shown_client_size() {
  void* const hwnd = reinterpret_cast<void*>(g_shown_in.load(std::memory_order_acquire));
  if (hwnd == nullptr) return std::nullopt;
  const std::optional<Rect> rc = calls().client_rect(hwnd);
  if (!rc) return std::nullopt;
  const u32 w = extent(rc->right, rc->left);
  const u32 h = extent(rc->bottom, rc->top);
  if (w > 0 && h > 0) return std::array<u32, 2>{w, h};
  return std::nullopt;
}

std::optional<std::pair<u32, u32>> shown_dpi() {
  void* const hwnd = reinterpret_cast<void*>(g_shown_in.load(std::memory_order_acquire));
  if (hwnd == nullptr) return std::nullopt;
  const PresentCalls& c = calls();
  const iptr was = c.set_dpi_context(kPerMonitor);
  u32 x = 0;
  u32 y = 0;
  const i32 asked = c.dpi_for_monitor(c.monitor_from_window(hwnd), kEffectiveDpi, &x, &y);
  const std::optional<Rect> client = c.client_rect(hwnd);
  if (was != 0) c.set_dpi_context(was);
  if (asked >= 0 && y > 0 && client && client->bottom > client->top) {
    return std::pair{y, static_cast<u32>(minus(client->bottom, client->top))};
  }
  return std::nullopt;
}

void presented(i32 result) {
  if (calls().overlay_presented) calls().overlay_presented();
  if (result == 0) return;
  static std::mutex lock;
  static std::vector<i32> said;
  const std::lock_guard held(lock);
  if (std::ranges::find(said, result) == said.end()) {
    said.push_back(result);
    say(Level::Warn,
        std::format("swap chain: Present did not plainly succeed (said once per result) result={:#010x} message={}",
                    static_cast<u32>(result), system_message(result)));
  }
}

// ---- hooks for host-21 ----

namespace {
std::optional<std::array<u32, 2>> hook_shown_client_size() { return shown_client_size(); }
std::optional<std::pair<u32, u32>> hook_shown_dpi() { return shown_dpi(); }
}  // namespace

void fill_present_hooks() {
  present::PresentHooks h = present::present_hooks();
  h.host_shown_client_size = &hook_shown_client_size;
  h.host_shown_dpi = &hook_shown_dpi;
  present::set_present_hooks(h);
}

}  // namespace larp::gpu::host
