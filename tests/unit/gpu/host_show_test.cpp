// host.rs's Host::present (gpu/host_show.h) on stand-in calls: no window is made or shown and no device is used. Each
// test saves the tables and statics it changes and puts them back, and drops the presenter it made.
#include "larp/gpu/host_show.h"

#include <format>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_present.h"

namespace {

namespace ho = larp::gpu::host;
namespace rs = larp::gpu::resource;
using larp::i32;
using larp::iptr;
using larp::u32;
using larp::u64;
using larp::usize;

std::vector<std::string> g_said;
u32 g_desc_format = 28;
bool g_alive = true;

void* at(usize v) { return reinterpret_cast<void*>(v); }

struct Saved {
  ho::PresentCalls present = ho::present_calls();
  ho::ShowCalls show = ho::show_calls();
  usize shown = ho::g_shown_in.load();
  bool tearing = ho::g_tearing.load();
  bool oversized = ho::g_oversized_swapchain.load();
  iptr window = ho::g_present_window.load();
  u64 size = ho::g_output_size.load();
  Saved() {
    g_said.clear();
    g_desc_format = 28;
    g_alive = true;
  }
  ~Saved() {
    ho::set_show_calls(show);
    ho::set_present_calls(present);
    ho::g_shown_in.store(shown);
    ho::g_tearing.store(tearing);
    ho::g_oversized_swapchain.store(oversized);
    ho::g_present_window.store(window);
    ho::g_output_size.store(size);
  }
};

// The presenter's calls: the title's window 0x200, a 2560x1440 monitor, every object made.
ho::PresentCalls presenting() {
  ho::PresentCalls c;
  c.is_window = [](void*) { return g_alive; };
  c.enum_windows = [](bool (*visit)(void*, void*), void* context) { (void)visit(at(0x200), context); };
  c.window_process = [](void*) { return u32{7}; };
  c.current_process = [] { return u32{7}; };
  c.is_window_visible = [](void*) { return true; };
  c.set_dpi_context = [](iptr) { return iptr{0}; };
  c.monitor_from_window = [](void* hwnd) { return hwnd; };
  c.monitor_rect = [](void*) -> std::optional<ho::Rect> { return ho::Rect{0, 0, 2560, 1440}; };
  c.post_message = [](void*, u32) { return true; };
  c.env = [](const char*) -> std::optional<std::string> { return std::nullopt; };
  c.create_factory = []() -> std::expected<void*, ho::WinError> { return at(1); };
  c.cast = [](void* o, ho::Iface) -> std::expected<void*, ho::WinError> { return at(reinterpret_cast<usize>(o) + 10); };
  c.check_tearing = [](void*, i32* allowed) -> std::expected<void, ho::WinError> {
    *allowed = 0;
    return {};
  };
  c.create_swap_chain = [](void*, void*, void*, const ho::SwapDesc&) -> std::expected<void*, ho::WinError> {
    g_said.emplace_back("swap chain");
    return at(2);
  };
  c.parent_factory = [](void*) -> std::expected<void*, ho::WinError> { return at(3); };
  c.associate = [](void*, void*, u32) -> std::expected<void, ho::WinError> { return {}; };
  c.release = [](void*) {};
  c.hdr_apply_swap_chain = [](void*, i32) {};
  c.overlay_presented = [] {};
  c.new_list = [](const ho::Host&) -> std::expected<larp::gpu::list::HostList*, ho::WinError> {
    return static_cast<larp::gpu::list::HostList*>(at(0x40));
  };
  c.list_close = [](larp::gpu::list::HostList*) { g_said.emplace_back("close"); };
  c.drop_list = [](larp::gpu::list::HostList*) {};
  c.log_video_memory = [](const ho::Host&, std::string_view) {};
  c.log = [](larp::Level, std::string_view text) { g_said.emplace_back(text); };
  return c;
}

// Host::present's calls: textures of 1920x1080 in g_desc_format, nothing generated, not sent ahead.
ho::ShowCalls showing() {
  ho::ShowCalls c;
  c.desc = [](ID3D12Resource*) { return ho::ShownDesc{static_cast<i32>(g_desc_format), 1920, 1080}; };
  c.for_planes = [](std::pair<u32, u32> own, std::span<const std::pair<u32, u32>>) { return own; };
  c.exposure_active = [] { return false; };
  c.aspect_viewport = [](std::array<u32, 2>) { return false; };
  c.settle_now = [](usize) { g_said.emplace_back("settle"); };
  c.resize_buffers = [](void*, u32, u32 w, u32 h, i32, u32) -> std::expected<void, ho::WinError> {
    g_said.push_back(std::format("resize {}x{}", w, h));
    return {};
  };
  c.back_index = [](void*) { return u32{0}; };
  c.back_buffer = [](void*, u32) -> std::expected<ID3D12Resource*, ho::WinError> {
    return static_cast<ID3D12Resource*>(at(0x77));
  };
  c.present = [](void*, u32, u32) {
    g_said.emplace_back("Present");
    return 0;
  };
  c.late = [] { return false; };
  c.finished = [] { return u64{0}; };
  c.list_reset = [](larp::gpu::list::HostList*) { g_said.emplace_back("reset"); };
  c.command_list = [](larp::gpu::list::HostList* l) { return reinterpret_cast<ID3D12GraphicsCommandList*>(l); };
  c.cardzones_layer = [](ID3D12GraphicsCommandList*, bool, const char*) {};
  c.cardzones_layer_close = [](ID3D12GraphicsCommandList*) {};
  c.bracket = [](const rs::HostTexture&, u32) {
    return std::pair{std::vector<larp::gpu::barriers::Texture>{}, std::vector<larp::gpu::barriers::Texture>{}};
  };
  c.record_textures = [](ID3D12GraphicsCommandList*, std::span<const larp::gpu::barriers::Texture>) {};
  c.barrier = [](ID3D12GraphicsCommandList*, const ho::Transition& t) {
    g_said.push_back(std::format("barrier {:#x}>{:#x}", t.before, t.after));
  };
  c.copy_resource = [](ID3D12GraphicsCommandList*, ID3D12Resource*, ID3D12Resource*) { g_said.emplace_back("copy"); };
  c.planes_record = [](const ho::Host&, ID3D12GraphicsCommandList*, ID3D12Resource*, std::array<u32, 2>, i32,
                       ID3D12Resource*, i32, bool) { return true; };
  c.overlay_shown = [] { return false; };
  c.execute = [](const ho::Host&, larp::gpu::list::HostList*) { g_said.emplace_back("execute"); };
  c.now_ns = [] { return larp::i64{0}; };
  c.present_ahead = [](u64, u64, larp::i64) {};
  c.meter_frame = [](ho::Meter&, void*) { g_said.emplace_back("meter"); };
  return c;
}

// A texture whose resource is never touched: the stand-ins answer for it.
class Plain final : public ID3D12Resource {
 public:
  HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void** out) override {
    *out = nullptr;
    return E_NOINTERFACE;
  }
  ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
  ULONG STDMETHODCALLTYPE Release() override {
    const ULONG left = --refs_;
    if (left == 0) delete this;
    return left;
  }
  HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID, UINT*, void*) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID, UINT, const void*) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE SetPrivateDataInterface(REFGUID, const IUnknown*) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE SetName(LPCWSTR) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE GetDevice(REFIID, void** out) override {
    *out = nullptr;
    return E_NOINTERFACE;
  }
  HRESULT STDMETHODCALLTYPE Map(UINT, const D3D12_RANGE*, void**) override { return E_NOTIMPL; }
  void STDMETHODCALLTYPE Unmap(UINT, const D3D12_RANGE*) override {}
  D3D12_RESOURCE_DESC STDMETHODCALLTYPE GetDesc() override {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = 64;
    d.Height = 64;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    d.SampleDesc.Count = 1;
    return d;
  }
  D3D12_GPU_VIRTUAL_ADDRESS STDMETHODCALLTYPE GetGPUVirtualAddress() override { return 0; }
  HRESULT STDMETHODCALLTYPE WriteToSubresource(UINT, const D3D12_BOX*, const void*, UINT, UINT) override {
    return E_NOTIMPL;
  }
  HRESULT STDMETHODCALLTYPE ReadFromSubresource(void*, UINT, UINT, UINT, const D3D12_BOX*) override {
    return E_NOTIMPL;
  }
  HRESULT STDMETHODCALLTYPE GetHeapProperties(D3D12_HEAP_PROPERTIES*, D3D12_HEAP_FLAGS*) override { return E_NOTIMPL; }

 private:
  ~Plain() = default;
  ULONG refs_ = 1;
};

std::shared_ptr<rs::HostTexture> texture() { return rs::detail::texture_for_tests(new Plain(), 0, std::nullopt); }

}  // namespace

// A picture of a format no swap chain takes is not shown, and said.
TEST(gpu_host_show_unpresentable_format) {
  const Saved saved;
  ho::set_present_calls(presenting());
  ho::set_show_calls(showing());
  g_desc_format = 41;
  ho::Host host;
  const auto shown = texture();
  CHECK(!ho::present(host, *shown, {}, 1).has_value());
  CHECK(g_said.size() == 1 && g_said[0].find("cannot be presented format=41") != std::string::npos);
}

// The first present makes the presenter and copies the picture whole: to COPY_DEST, the copy, back to PRESENT, the
// list closed and executed, Present, the meter; the next one of another size makes the buffers again.
TEST(gpu_host_show_copy_then_resize) {
  const Saved saved;
  ho::set_present_calls(presenting());
  ho::set_show_calls(showing());
  ho::Host host;
  const auto shown = texture();
  CHECK(ho::present(host, *shown, {}, 1) == std::optional<bool>(false));
  CHECK(host.presenter.value != nullptr && ho::g_shown_in.load() == 0x200);
  std::vector<std::string> copy;
  for (const std::string& s : g_said) {
    if (s == "copy" || s == "Present" || s == "meter" || s == "execute" || s == "reset" || s.starts_with("barrier"))
      copy.push_back(s);
  }
  const std::vector<std::string> want{"reset", "barrier 0x0>0x400", "copy", "barrier 0x400>0x0", "execute", "Present",
                                      "meter"};
  CHECK(copy == want);
  g_said.clear();
  ho::ShowCalls c = showing();
  c.desc = [](ID3D12Resource*) { return ho::ShownDesc{28, 1280, 720}; };
  ho::set_show_calls(c);
  CHECK(ho::present(host, *shown, {}, 2) == std::optional<bool>(false));
  CHECK(g_said.size() > 2 && g_said[0] == "settle" && g_said[1] == "resize 1280x720");
  ho::drop_presenter(host);
  CHECK(host.presenter.value == nullptr);
}

// A presenter whose window went is dropped and made again for the title's current window.
TEST(gpu_host_show_window_gone) {
  const Saved saved;
  ho::set_present_calls(presenting());
  ho::set_show_calls(showing());
  ho::Host host;
  const auto shown = texture();
  CHECK(ho::present(host, *shown, {}, 1).has_value());
  g_said.clear();
  g_alive = false;
  CHECK(ho::present(host, *shown, {}, 2).has_value());
  CHECK(!g_said.empty() && g_said[0].starts_with("swap chain: its window was destroyed"));
  CHECK(std::ranges::count(g_said, std::string("swap chain")) == 1);
  ho::drop_presenter(host);
}
