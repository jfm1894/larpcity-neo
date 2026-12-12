// host.rs's HostList (host_list.cpp) on stand-ins: uses and what they count, the layer's own textures moved for a use
// and back before the close, the twins' copies (refused for a range with a stencil plane, said once; the plane's pass
// outside the queries), the title's barrier entries and the layouts they leave. The host textures are real over a
// stand-in resource. The Rust has no tests here. Every test puts back what it changed.
#include "larp/gpu/host_list.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d12.h>

#include <array>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "check.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;
namespace rs = larp::gpu::resource;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

class Fake final : public ID3D12Resource {
 public:
  explicit Fake(std::array<u32, 3> shape) : shape_(shape) {}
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
    d.Width = 4;
    d.Height = 4;
    d.DepthOrArraySize = static_cast<UINT16>(shape_[1]);
    d.MipLevels = static_cast<UINT16>(shape_[0]);
    d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    d.SampleDesc.Count = 1;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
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
  ~Fake() = default;
  std::array<u32, 3> shape_;
  ULONG refs_ = 1;
};

std::shared_ptr<rs::HostTexture> texture(std::optional<u32> rest, std::array<u32, 3> shape = {1, 1, 1}) {
  return rs::detail::texture_for_tests(new Fake(shape), 0, rest);
}

std::vector<std::string> g_said;
bool g_reuse = false;

void stand_ins() {
  g_said.clear();
  ho::HostListCalls c;
  c.resource_barrier = [](ID3D12GraphicsCommandList*, std::span<const ho::Transition> barriers) {
    for (const ho::Transition& t : barriers) g_said.push_back(std::format("barrier {:#x}->{:#x}", t.before, t.after));
  };
  c.opt_list_reuse = [] { return g_reuse; };
  c.deferred_wrote = [](const ls::HostList&, usize resource, const std::shared_ptr<rs::HostTexture>&) {
    g_said.push_back(std::format("wrote {:#x}", resource));
  };
  c.warn = [](std::string_view, const std::array<u32, 6>&) { g_said.push_back("warn"); };
  c.query_outside = [](const ls::HostList&, const std::function<void()>& f) {
    g_said.push_back("outside");
    f();
  };
  c.depth_written = [](const rs::HostTexture&) { return std::array<gpu::barriers::Texture, 2>{}; };
  c.record_textures = [](ID3D12GraphicsCommandList*, std::span<const gpu::barriers::Texture>) {
    g_said.push_back("textures");
  };
  c.record_twin_copy = [](ID3D12GraphicsCommandList*, const std::shared_ptr<rs::HostTexture>&,
                          const std::shared_ptr<rs::Twin>&, const std::array<u32, 6>&, bool colour) {
    g_said.push_back(colour ? "copy in" : "copy out");
  };
  c.record_plane_pass = [](ID3D12GraphicsCommandList*, ID3D12Resource*, ID3D12Resource*) { g_said.push_back("pass"); };
  ho::set_host_list_calls(c);
  ho::detail::reset_list_said();
}

void put_back() {
  ho::set_host_list_calls(ho::HostListCalls{});
  ho::detail::reset_list_said();
}

}  // namespace

TEST(gpu_host_list_uses_counts) {
  stand_ins();
  ls::HostList list;
  const auto t = texture(std::nullopt);
  const auto r = reinterpret_cast<gpu::object::This>(usize{0x40});
  CK(list.untouched());
  CK(list.uses(r, t, 0x80));         // first: a read
  CK(!list.uses(r, t, 0x40));        // another read: the same class
  CK(list.uses(r, t, 0x8));          // a write after a read (unordered access, which its flags allow)
  CK(list.texture_writes() == 1);
  CK(list.uses_key().second == 2);
  CK(g_said == std::vector<std::string>{"wrote 0x40"});
  CK(!list.untouched());
  CK(!list.skippable_after_steps());
  put_back();
}

TEST(gpu_host_list_own_moved_and_back) {
  stand_ins();
  ls::HostList list;
  const auto own = texture(0x80u);
  (void)list.uses(reinterpret_cast<gpu::object::This>(usize{1}), own, 0x8);
  (void)list.uses(reinterpret_cast<gpu::object::This>(usize{1}), own, 0x8);  // already there
  CK(list.away.size() == 1);
  list.own_back();
  CK((g_said == std::vector<std::string>{"barrier 0x80->0x8", "wrote 0x1", "wrote 0x1", "barrier 0x8->0x80"}));
  CK(list.away.empty());
  g_reuse = true;
  g_said.clear();
  list.own_back();  // nothing out of rest: not even looked at
  CK(g_said.empty());
  g_reuse = false;
  put_back();
}

TEST(gpu_host_list_twins) {
  stand_ins();
  ls::HostList list;
  const auto depth = texture(std::nullopt);
  auto twin = std::make_shared<rs::Twin>();
  rs::g_twins[0].fetch_add(1, std::memory_order_relaxed);
  twin->colour = texture(0x8u);
  twin->plane = texture(0x8u);
  twin->through = new Fake({1, 1, 1});
  const std::array<u32, 6> range = {0, 1, 0, 1, 0, 1};
  list.twin_out(depth, twin, range);
  list.twin_in(depth, twin, range);
  CK((g_said == std::vector<std::string>{"warn"}));  // said once
  CK(list.twins.empty());
  g_said.clear();
  list.twin_out(depth, twin, gpu::barriers::kWhole);
  CK(list.twins.size() == 1);
  CK(list.named.at(static_cast<usize>(reinterpret_cast<uptr>(depth.get()))).write);
  CK((g_said == std::vector<std::string>{"barrier 0x8->0x800", "copy out", "barrier 0x800->0x8", "outside",
                                          "textures", "barrier 0x8->0x80", "pass", "barrier 0x80->0x8", "textures"}));
  CK(list.pass_state_left());
  CK(!list.pass_state_left());
  put_back();
}

TEST(gpu_host_list_stated_layouts) {
  stand_ins();
  ls::HostList list;
  const auto one = texture(std::nullopt);
  const auto mips = texture(std::nullopt, {2, 1, 1});
  list.stated(one, gpu::barriers::kWhole, 5, true);
  list.stated(mips, {1, 0, 0, 0, 0, 0}, 3, false);
  CK(list.layout_now(*one) == std::optional<u32>(5));
  CK(list.layout_now(*mips) == std::nullopt);
  CK(one->layouts()[0].second == 0);
  list.layouts_submitted();
  CK(one->layouts()[0].second == 5);
  CK(mips->layouts().size() == 2 && mips->layouts()[1].second == 3);
  CK(list.named.size() == 2);
  list.mark(ls::Repeat{true, false, true});
  CK(list.repeat().syncs && !list.repeat().again && list.repeat().worked);
  list.mark_hudless(7);
  CK(list.take_hudless() == 7 && list.hudless() == 0);
  list.used_pipeline("p");
  list.used_pipeline("p");
  CK(list.pipelines.size() == 1);
  put_back();
}
