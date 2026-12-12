// host.rs's swap chain and shown window (gpu/host_present.h) on stand-in calls: no window is made or shown. Each test
// saves the tables and statics it changes and puts them back.
#include "larp/gpu/host_present.h"

#include <array>
#include <format>
#include <utility>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/host.h"
#include "larp/gpu/present_hooks.h"

namespace {

namespace ho = larp::gpu::host;
using larp::iptr;
using larp::u32;
using larp::u64;
using larp::usize;

std::vector<std::string> g_said;

struct Saved {
  ho::PresentCalls calls = ho::present_calls();
  usize shown = ho::g_shown_in.load();
  bool tearing = ho::g_tearing.load();
  bool oversized = ho::g_oversized_swapchain.load();
  iptr window = ho::g_present_window.load();
  u64 size = ho::g_output_size.load();
  Saved() { g_said.clear(); }
  ~Saved() {
    ho::set_present_calls(calls);
    ho::g_shown_in.store(shown);
    ho::g_tearing.store(tearing);
    ho::g_oversized_swapchain.store(oversized);
    ho::g_present_window.store(window);
    ho::g_output_size.store(size);
  }
};

void* at(usize v) { return reinterpret_cast<void*>(v); }

// Stand-ins for everything the presenter calls: windows 0x100 (another process) and 0x200 (ours, visible), a monitor
// of 2560x1440, tearing allowed, every object made.
ho::PresentCalls quiet() {
  ho::PresentCalls c;
  c.enum_windows = [](bool (*visit)(void*, void*), void* context) {
    for (const usize h : {usize{0x100}, usize{0x200}}) {
      if (!visit(at(h), context)) return;
    }
  };
  c.window_process = [](void* hwnd) { return hwnd == at(0x200) ? u32{7} : u32{8}; };
  c.current_process = [] { return u32{7}; };
  c.is_window_visible = [](void*) { return true; };
  c.window = [](u32, u32) -> std::expected<void*, larp::gpu::host::WinError> {
    g_said.emplace_back("window");
    return at(0x900);
  };
  c.set_dpi_context = [](iptr) { return iptr{0}; };
  c.monitor_from_window = [](void* hwnd) { return hwnd; };
  c.monitor_rect = [](void*) -> std::optional<ho::Rect> { return ho::Rect{0, 0, 2560, 1440}; };
  c.client_rect = [](void*) -> std::optional<ho::Rect> { return ho::Rect{0, 0, 1280, 720}; };
  c.dpi_for_monitor = [](void*, u32, u32* x, u32* y) {
    *x = 144;
    *y = 144;
    return 0;
  };
  c.post_message = [](void*, u32 message) {
    g_said.push_back(std::format("post {:#x}", message));
    return true;
  };
  c.env = [](const char* name) -> std::optional<std::string> {
    if (std::string_view(name) == "LARP_DISPLAY_MODE") return std::string(" Borderless\t");
    return std::nullopt;
  };
  c.create_factory = []() -> std::expected<void*, larp::gpu::host::WinError> { return at(1); };
  c.cast = [](void* o, ho::Iface) -> std::expected<void*, larp::gpu::host::WinError> { return at(reinterpret_cast<usize>(o) + 10); };
  c.check_tearing = [](void*, larp::i32* allowed) -> std::expected<void, larp::gpu::host::WinError> {
    *allowed = 1;
    return {};
  };
  c.create_swap_chain = [](void*, void* queue, void*, const ho::SwapDesc& d) -> std::expected<void*, larp::gpu::host::WinError> {
    g_said.push_back(std::format("swap chain q{} {}x{} f{} b{} flags {:#x}", reinterpret_cast<usize>(queue), d.width,
                                 d.height, d.format, d.buffers, d.flags));
    return at(2);
  };
  c.parent_factory = [](void*) -> std::expected<void*, larp::gpu::host::WinError> { return at(3); };
  c.associate = [](void*, void*, u32 flags) -> std::expected<void, larp::gpu::host::WinError> {
    g_said.push_back(std::format("associate {}", flags));
    return {};
  };
  c.release = [](void*) {};
  c.hdr_apply_swap_chain = [](void*, larp::i32) {};
  c.overlay_presented = [] {};
  c.new_list = [](const ho::Host&) -> std::expected<larp::gpu::list::HostList*, larp::gpu::host::WinError> {
    return static_cast<larp::gpu::list::HostList*>(at(0x40));
  };
  c.list_close = [](larp::gpu::list::HostList*) { g_said.emplace_back("close"); };
  c.drop_list = [](larp::gpu::list::HostList*) { g_said.emplace_back("drop"); };
  c.log_video_memory = [](const ho::Host&, std::string_view) {};
  c.log = [](larp::Level, std::string_view text) { g_said.emplace_back(text); };
  return c;
}

}  // namespace

// The back buffer's end transitions, with and without the overlay.
TEST(gpu_host_present_back_end_transitions) {
  const auto move = [](larp::i32 a, larp::i32 b) { return std::optional<ho::StateMove>(ho::StateMove(a, b)); };
  auto r = ho::present_back_end_transitions(ho::kBackRenderTarget, true);
  CHECK(r.first == move(ho::kBackRenderTarget, ho::kBackCopyDest) && r.second == move(ho::kBackCopyDest, ho::kBackPresent));
  r = ho::present_back_end_transitions(ho::kBackCopyDest, true);
  CHECK(!r.first && r.second == move(ho::kBackCopyDest, ho::kBackPresent));
  r = ho::present_back_end_transitions(ho::kBackPresent, false);
  CHECK(!r.first && !r.second);
  r = ho::present_back_end_transitions(ho::kBackCopySource, false);
  CHECK(!r.first && r.second == move(ho::kBackCopySource, ho::kBackPresent));
}

TEST(gpu_host_present_switch_on) {
  CHECK(ho::detail::switch_on(std::string(" On ")) && ho::detail::switch_on(std::string("TRUE")));
  CHECK(ho::detail::switch_on(std::string("\xE3\x80\x80" "1\t")));
  CHECK(!ho::detail::switch_on(std::string("yes")) && !ho::detail::switch_on(std::nullopt));
}

// The title's visible window of this process is taken; the swap chain is made on the graphics queue, Alt+Enter is
// taken from DXGI, the display mode is posted, the copy's list closed; the Presenter's drop gives the list back.
TEST(gpu_host_present_presenter_on_title_window) {
  const Saved saved;
  ho::set_present_calls(quiet());
  ho::Host host;
  host.queues = {at(0x77), at(0x78)};
  {
    auto p = ho::make_presenter(host, 3840, 2160, 28);
    CHECK(p.has_value());
    CHECK((*p)->hwnd == at(0x200) && (*p)->swap_chain == at(12) && (*p)->copy == at(0x40));
    CHECK(ho::g_shown_in.load() == 0x200 && ho::g_present_window.load() == 0x200);
    CHECK(ho::g_output_size.load() == (u64{3840} << 32 | 2160));
    // Larger than the 2560x1440 monitor: no tearing.
    CHECK(ho::g_oversized_swapchain.load() && !ho::g_tearing.load());
  }
  const std::vector<std::string> want{
      "swap chain 3840x2160 on a 2560x1440 monitor (larger than the monitor: scaled down to show)",
      "swap chain q119 3840x2160 f28 b2 flags 0x0",
      "associate 2",
      "post 0x804c",
      "display mode: borderless fullscreen queued on window thread mode=borderless",
      "close",
      "swap chain: presenting to a window width=3840 height=2160 format=28 tearing=false",
      "drop"};
  CHECK(g_said == want);
  host.queues = {};
}

// Tearing where allowed and the chain fits; no window of the title's: one of ours is made.
TEST(gpu_host_present_presenter_own_window_tearing) {
  const Saved saved;
  ho::PresentCalls c = quiet();
  c.window_process = [](void*) { return u32{8}; };
  ho::set_present_calls(c);
  ho::Host host;
  auto p = ho::make_presenter(host, 1920, 1080, 87);
  CHECK(p.has_value() && (*p)->hwnd == at(0x900));
  CHECK(ho::g_tearing.load() && ho::swap_chain_flags() == ho::kSwapChainAllowTearing);
  CHECK(ho::present_flags() == ho::kPresentAllowTearing && g_said.front() == "window");
  p->reset();
}

// shown_client_size and shown_dpi: none before a window, the client's size and the monitor's DPI after.
TEST(gpu_host_present_shown_size_and_dpi) {
  const Saved saved;
  ho::set_present_calls(quiet());
  ho::g_shown_in.store(0);
  CHECK(!ho::shown_client_size() && !ho::shown_dpi());
  ho::g_shown_in.store(0x200);
  CHECK((ho::shown_client_size() == std::array<u32, 2>{1280, 720}));
  CHECK((ho::shown_dpi() == std::pair<u32, u32>{144, 720}));
}

// A Present result other than success is said once per result.
TEST(gpu_host_present_presented_said_once) {
  const Saved saved;
  ho::set_present_calls(quiet());
  ho::presented(0);
  ho::presented(static_cast<larp::i32>(0x887A'0022));
  ho::presented(static_cast<larp::i32>(0x887A'0022));
  CHECK(g_said.size() == 1 && g_said[0].find("result=0x887a0022") != std::string::npos);
}

// fill_present_hooks sets the two shown-window entries and keeps the rest.
TEST(gpu_host_present_fill_hooks) {
  const larp::gpu::present::PresentHooks hooks = larp::gpu::present::present_hooks();
  ho::fill_present_hooks();
  const larp::gpu::present::PresentHooks after = larp::gpu::present::present_hooks();
  CHECK(after.host_shown_client_size != nullptr && after.host_shown_dpi != nullptr);
  CHECK(after.host_compile == hooks.host_compile && after.shows_wrote == hooks.shows_wrote);
  larp::gpu::present::set_present_hooks(hooks);
}

// The real table's factory and cast give the objects they made (an argument read before the call that fills it gave
// null: the first game run on the C++ layer crashed casting that factory).
TEST(gpu_host_present_real_factory_and_cast) {
  const ho::PresentCalls c = ho::detail::real_present_calls();
  auto factory = c.create_factory();
  CHECK(factory.has_value());
  if (!factory) return;
  CHECK(*factory != nullptr);
  if (*factory == nullptr) return;
  auto five = c.cast(*factory, ho::Iface::Factory5);
  CHECK(five.has_value() && *five != nullptr);
  if (five && *five != nullptr) c.release(*five);
  c.release(*factory);
}
