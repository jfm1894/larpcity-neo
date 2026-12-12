// gpu/host_gone.h: Gone's COM methods and its end, the LET_GO diagnostics, fill_gone_hooks, on stand-in calls; and
// Gone as the private data of a real buffer on WARP. Each test saves the tables it changes and puts them back.
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>

#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/host_gone.h"
#include "larp/gpu/host_retire.h"

using namespace larp;
namespace ho = larp::gpu::host;

namespace {

std::vector<std::string> g_said;
std::map<usize, std::vector<void*>> g_kept;  // the stand-in host's private data, by object
std::vector<std::pair<usize, std::string>> g_shows;
u32 g_refs = 2;
i32 g_fail = 0;

struct Saved {
  ho::GoneCalls calls = ho::gone_calls();
  ho::GoneHooks hooks = ho::gone_hooks();
  Saved() {
    g_said.clear();
    g_kept.clear();
    g_shows.clear();
    g_refs = 2;
    g_fail = 0;
    ho::detail::gone_reset_for_tests();
    ho::GoneCalls c;
    c.set_private_data_interface = [](ID3D12Resource* object, const ho::Guid&,
                                      void* unknown) -> std::expected<void, ho::WinError> {
      if (g_fail != 0) return std::unexpected(ho::error_from_hresult(g_fail));
      (*static_cast<const ho::GoneMethods**>(unknown))->add_ref(unknown);
      g_kept[reinterpret_cast<usize>(object)].push_back(unknown);
      return {};
    };
    c.references = [](ID3D12Resource*) { return g_refs; };
    c.desc = [](ID3D12Resource*) { return ho::GoneShape{256, 128, 1, 3, 28, 4}; };
    c.frame = [] { return u64{7}; };
    c.shows_gone = [](usize object, std::string_view shape) { g_shows.emplace_back(object, std::string(shape)); };
    c.log = [](Level, std::string_view text) { g_said.emplace_back(text); };
    ho::set_gone_calls(c);
  }
  ~Saved() {
    ho::set_gone_calls(calls);
    ho::gone_hooks() = hooks;
    ho::detail::gone_reset_for_tests();
  }
};

// The stand-in host destroys `object`: its private data let go of.
void destroy(usize object) {
  for (void* gone : g_kept[object]) (*static_cast<const ho::GoneMethods**>(gone))->release(gone);
  g_kept.erase(object);
}

bool said_with(std::string_view part) {
  for (const auto& s : g_said)
    if (s.find(part) != std::string::npos) return true;
  return false;
}

}  // namespace

TEST(gpu_host_gone_says_the_end_when_the_host_lets_go) {
  const Saved saved;
  auto* object = reinterpret_cast<ID3D12Resource*>(usize{0x1000});
  ho::gone_attach(object, "a texture made", "64x64");
  CHECK(g_said.empty());
  REQUIRE(g_kept[0x1000].size() == 1);
  destroy(0x1000);
  REQUIRE(g_said.size() == 1);
  CHECK(g_said[0] == "noted host objects: one gone, 64x64 what=\"a texture made\"");
}

TEST(gpu_host_gone_without_private_data_goes_at_once) {
  const Saved saved;
  g_fail = static_cast<i32>(0x8007'0057u);
  ho::gone_attach(reinterpret_cast<ID3D12Resource*>(usize{0x2000}), "a buffer made", "1 bytes");
  REQUIRE(g_said.size() == 2);
  CHECK(g_said[0].starts_with("noted host objects: one takes no private data; its end is not said error="));
  CHECK(g_said[0].ends_with(" what=\"a buffer made\""));
  CHECK(g_said[1] == "noted host objects: one gone, 1 bytes what=\"a buffer made\"");
}

TEST(gpu_host_gone_query_is_iunknowns) {
  const Saved saved;
  ho::gone_attach(reinterpret_cast<ID3D12Resource*>(usize{0x3000}), "a texture made", "s");
  void* gone = g_kept[0x3000].at(0);
  const auto* methods = *static_cast<const ho::GoneMethods**>(gone);
  CHECK(methods->query(gone, &ho::kIidUnknown, nullptr) == ho::kEPointer);
  void* out = nullptr;
  CHECK(methods->query(gone, &ho::kGoneKey, &out) == ho::kENoInterface);
  CHECK(out == nullptr);
  CHECK(methods->query(gone, nullptr, &out) == ho::kENoInterface);
  CHECK(methods->query(gone, &ho::kIidUnknown, &out) == ho::kSOk);
  CHECK(out == gone);
  CHECK(methods->release(gone) == 1);
  destroy(0x3000);
  CHECK(g_said.size() == 1);
}

TEST(gpu_host_gone_let_go_at_null_and_shown_after) {
  const Saved saved;
  auto* texture = reinterpret_cast<ID3D12Resource*>(usize{0x4000});
  g_refs = 3;
  int asked = 0;
  ho::let_go_at_null(texture, 12, 0x7f00, "a view", [&] {
    ++asked;
    return std::pair<usize, std::vector<u32>>{2, {5, 9}};
  });
  CHECK(asked == 1);
  CHECK(ho::let_go_count() == 1);
  CHECK(said_with("lets go of a host texture: slot 12 at 0x7f00, frame 7, 256x128x1 levels=3 format=28 flags=0x4, "
                  "object 0x4000; it showed a view; references beside the slot's 1"));
  CHECK(said_with("other slots that keep it: 2 [5, 9]"));
  g_said.clear();
  ho::shown_after_let_go(texture, 30, "a staged view");
  REQUIRE(g_said.size() == 1);
  CHECK(g_said[0].starts_with("freed view slots: slot 30 is made (a staged view) of a host texture"));
  // Again: said as let go before; the walks of a frame are 8.
  for (int i = 0; i < 9; ++i) ho::let_go_at_null(texture, 12, 0x7f00, "a view", [&] {
      ++asked;
      return std::pair<usize, std::vector<u32>>{};
    });
  CHECK(asked == 8);
  CHECK(said_with("(let go by another such null before)"));
  CHECK(said_with("not looked for (the frame's walks are spent)"));
  CHECK(g_kept[0x4000].size() == 1);
  // The host destroys it: LET_GO forgets it and nothing more is said of it.
  destroy(0x4000);
  CHECK(ho::let_go_count() == 0);
  g_said.clear();
  ho::shown_after_let_go(texture, 30, "kept by the slot");
  CHECK(g_said.empty());
}

TEST(gpu_host_gone_watch_shown_tells_shows) {
  const Saved saved;
  ho::watch_shown(reinterpret_cast<ID3D12Resource*>(usize{0x5000}), "shown 3");
  destroy(0x5000);
  REQUIRE(g_shows.size() == 1);
  CHECK(g_shows[0].first == 0x5000 && g_shows[0].second == "shown 3");
  CHECK(g_said.empty());
}

TEST(gpu_host_gone_fill_hooks) {
  const Saved saved;
  ho::gone_hooks() = ho::GoneHooks{};
  ho::fill_gone_hooks();
  const ho::GoneHooks& h = ho::gone_hooks();
  CHECK(h.attach != nullptr && h.watch_shown != nullptr && h.let_go_at_null != nullptr &&
        h.shown_after_let_go != nullptr);
  h.attach(reinterpret_cast<ID3D12Resource*>(usize{0x6000}), "a buffer made", "x");
  CHECK(g_kept[0x6000].size() == 1);
  destroy(0x6000);
  CHECK(g_said.size() == 1);
}

namespace {
ID3D12Device* warp_device() {
  static ID3D12Device* const device = []() -> ID3D12Device* {
    const HMODULE dxgi = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    const HMODULE d3d12 = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (dxgi == nullptr || d3d12 == nullptr) return nullptr;
    using Factory = HRESULT(WINAPI*)(REFIID, void**);
    using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
    const auto factory_fn = reinterpret_cast<Factory>(reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory1")));
    const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(d3d12, "D3D12CreateDevice")));
    if (factory_fn == nullptr || create == nullptr) return nullptr;
    IDXGIFactory4* factory = nullptr;
    if (FAILED(factory_fn(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))) || factory == nullptr) return nullptr;
    IDXGIAdapter* adapter = nullptr;
    const HRESULT hr = factory->EnumWarpAdapter(__uuidof(IDXGIAdapter), reinterpret_cast<void**>(&adapter));
    factory->Release();
    if (FAILED(hr) || adapter == nullptr) return nullptr;
    ID3D12Device* d = nullptr;
    const HRESULT made = create(adapter, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&d));
    adapter->Release();
    return SUCCEEDED(made) ? d : nullptr;
  }();
  return device;
}
}  // namespace

TEST(gpu_host_gone_on_a_real_buffer) {
  ID3D12Device* const device = warp_device();
  if (device == nullptr) {
    std::printf("  (no WARP device: skipped)\n");
    return;
  }
  const Saved saved;
  ho::GoneCalls c = ho::detail::real_gone_calls();
  c.log = [](Level, std::string_view text) { g_said.emplace_back(text); };
  ho::set_gone_calls(c);
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = 4096;
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  ID3D12Resource* buffer = nullptr;
  REQUIRE(SUCCEEDED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON,
                                                    nullptr, __uuidof(ID3D12Resource),
                                                    reinterpret_cast<void**>(&buffer))));
  CHECK(c.references(buffer) == 1);
  CHECK(c.desc(buffer).width == 4096);
  ho::gone_attach(buffer, "a buffer made", "4096 bytes");
  CHECK(g_said.empty());
  buffer->Release();
  REQUIRE(g_said.size() == 1);
  CHECK(g_said[0] == "noted host objects: one gone, 4096 bytes what=\"a buffer made\"");
}
