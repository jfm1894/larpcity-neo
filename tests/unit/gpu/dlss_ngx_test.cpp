// dlss.rs part 2: install() fills the NGX, FSR and DLSS calls' entries; NGX made ready on a stand-in core (its maps
// of layout "declared order", so the probe reads back on the second), a DLSS context made, its jitter queried, a
// dispatch evaluated into a list that holds the feature, and the feature released once the list lets it go. All
// three call tables, NGX and part 1's state are saved or put back.
#include <array>
#include <bit>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/dlss.h"
#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/fsr.h"

using namespace larp;
namespace dl = larp::gpu::dlss;
namespace fs = larp::gpu::fsr;
using larp::gpu::list::HostList;
using larp::gpu::list::RecordState;
using larp::gpu::object::This;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

// A map of layout 1 (kLayouts[1]): u32/i32 Set at 3/4, f32 at 1, resource at 6, pointer at 7; Get u32/i32 at 11/12,
// f32 at 9. Every other slot refuses.
struct TMap {
  const usize* vtable;
  std::vector<std::pair<std::string, u32>> vals;
};
TMap& tmap(dl::Params* p) { return *reinterpret_cast<TMap*>(p); }
void put(dl::Params* p, const char* name, u32 v) {
  for (auto& e : tmap(p).vals)
    if (e.first == name) {
      e.second = v;
      return;
    }
  tmap(p).vals.emplace_back(name, v);
}
u32 t_set_int(dl::Params* p, const char* name, u32 v) {
  if (std::strcmp(name, "larp.probe.f32") != 0) put(p, name, v);
  return 1;
}
u32 t_set_f32(dl::Params* p, const char* name, f32 v) {
  if (std::strcmp(name, "larp.probe.u32") != 0) put(p, name, std::bit_cast<u32>(v));
  return 1;
}
u32 t_set_ptr(dl::Params* p, const char* name, usize v) {
  if (std::strncmp(name, "larp.probe", 10) != 0) put(p, name, static_cast<u32>(v));
  return 1;
}
u32 t_get(dl::Params* p, const char* name, u32* out) {
  for (const auto& e : tmap(p).vals)
    if (e.first == name) {
      *out = e.second;
      return 1;
    }
  return 0xBAD0'0000u;
}
u32 t_none(dl::Params*, const char*, usize) { return 0xBAD0'0000u; }

std::array<usize, 17> g_table{};
std::vector<std::unique_ptr<TMap>> g_maps;
int g_evaluated = 0;
int g_released = 0;
int g_destroyed = 0;
std::vector<std::shared_ptr<void>> g_held;

dl::Params* t_map() {
  g_maps.push_back(std::make_unique<TMap>(TMap{g_table.data(), {}}));
  return reinterpret_cast<dl::Params*>(g_maps.back().get());
}
u32 t_init(const char*, i32, const char*, const char16_t*, void* device, u32, const dl::CommonInfo*) {
  return device ? 1 : 0xBAD0'0000u;
}
u32 t_capability(dl::Params** out) {
  *out = t_map();
  put(*out, "SuperSampling.Available", 1);
  return 1;
}
u32 t_allocate(dl::Params** out) {
  *out = t_map();
  return 1;
}
u32 t_destroy(dl::Params*) {
  ++g_destroyed;
  return 1;
}
u32 t_create(void*, i32 feature, dl::Params* p, void** handle) {
  u32 w = 0;
  if (feature != 1 || t_get(p, "Width", &w) != 1 || w != 1280) return 0xBAD0'0000u;
  *handle = reinterpret_cast<void*>(0xF00D);
  return 1;
}
u32 t_evaluate(void*, const void* handle, const dl::Params* p, const void*) {
  u32 reset = 7;
  (void)t_get(const_cast<dl::Params*>(p), "Reset", &reset);
  if (handle == reinterpret_cast<void*>(0xF00D) && reset == 1) ++g_evaluated;
  return 1;
}
u32 t_release(void* handle) {
  if (handle == reinterpret_cast<void*>(0xF00D)) ++g_released;
  return 1;
}

dl::NgxCalls stand_in() {
  dl::NgxCalls n;
  n.host_device = []() -> void* { return reinterpret_cast<void*>(0xD3D0); };
  n.load_library = [](const std::string& path) -> usize { return path == "_nvngx.dll" ? 0x7100'0000 : 0; };
  n.get_proc = [](usize, const char* name) -> usize {
    const std::string_view s(name);
    if (s == "NVSDK_NGX_D3D12_Init_ProjectID") return reinterpret_cast<usize>(&t_init);
    if (s == "NVSDK_NGX_D3D12_GetCapabilityParameters") return reinterpret_cast<usize>(&t_capability);
    if (s == "NVSDK_NGX_D3D12_AllocateParameters") return reinterpret_cast<usize>(&t_allocate);
    if (s == "NVSDK_NGX_D3D12_DestroyParameters") return reinterpret_cast<usize>(&t_destroy);
    if (s == "NVSDK_NGX_D3D12_CreateFeature") return reinterpret_cast<usize>(&t_create);
    if (s == "NVSDK_NGX_D3D12_EvaluateFeature") return reinterpret_cast<usize>(&t_evaluate);
    if (s == "NVSDK_NGX_D3D12_ReleaseFeature") return reinterpret_cast<usize>(&t_release);
    return 0;
  };
  n.with_state = [](This, const fs::StateBody& body) {
    body(reinterpret_cast<const HostList*>(0x5100), reinterpret_cast<RecordState*>(0x5200));
  };
  n.host_resource = [](This self) -> ID3D12Resource* {
    return self ? reinterpret_cast<ID3D12Resource*>(reinterpret_cast<usize>(self) | 0xA000'0000) : nullptr;
  };
  n.hold = [](const HostList*, std::shared_ptr<void> thing) { g_held.push_back(std::move(thing)); };
  return n;
}

}  // namespace

TEST(dlss_ngx_install_fills_the_three_tables) {
  const dl::NgxCalls n0 = dl::ngx_calls();
  const fs::FsrCalls f0 = fs::fsr_calls();
  const dl::DlssCalls d0 = dl::dlss_calls();
  dl::install();
  const dl::NgxCalls& n = dl::ngx_calls();
  CK(n.host_device && n.registry_text && n.load_library && n.get_proc && n.beside_exe && n.temp_dir);
  CK(n.log_video_memory && n.with_state && n.alias_of && n.texture_alias && n.list_uses && n.host_resource);
  CK(n.cardzones_own && n.command_list && n.after_foreign && n.hold);
  const fs::FsrCalls& f = fs::fsr_calls();
  CK(f.with_state && f.cardzones_own && f.host_side && f.title_transition && f.input_resource && f.output_resource);
  CK(f.command_list && f.after_foreign && f.hold && f.log_video_memory);
  const dl::DlssCalls& d = dl::dlss_calls();
  CK(d.ngx_ready && d.fsr_ready && d.fsr_version && d.env);
  CK(!d.ngx_ready() || dl::ngx() != nullptr);
  dl::set_ngx_calls(n0);
  fs::set_fsr_calls(f0);
  dl::set_dlss_calls(d0);
}

TEST(dlss_ngx_context_made_queried_evaluated_held_and_released) {
  const dl::NgxCalls n0 = dl::ngx_calls();
  const dl::DlssCalls d0 = dl::dlss_calls();
  const dl::Ngx* ngx0 = dl::ngx();
  CK(ngx0 == nullptr);
  for (usize i = 0; i < 17; ++i) g_table[i] = reinterpret_cast<usize>(&t_none);
  g_table[3] = g_table[4] = reinterpret_cast<usize>(&t_set_int);
  g_table[1] = reinterpret_cast<usize>(&t_set_f32);
  g_table[6] = g_table[7] = reinterpret_cast<usize>(&t_set_ptr);
  g_table[9] = g_table[11] = g_table[12] = reinterpret_cast<usize>(&t_get);
  dl::set_ngx_calls(stand_in());
  dl::DlssCalls d;
  d.ngx_ready = [] { return dl::ngx() != nullptr; };
  d.env = [](const char*) -> std::optional<std::string> { return std::nullopt; };
  d.log = [](int, const std::string&) {};
  dl::set_dlss_calls(d);

  const auto ready = dl::prepare();
  CK(ready.has_value());
  CK(dl::ngx() != nullptr && std::string(dl::ngx()->layout.name) == dl::kLayouts[1].name);
  CK(dl::ngx()->preset == dl::kPresetM);
  dl::ask_upscaler(dl::kDlss);
  dl::resetting();

  std::array<u8, 0x30> create{};
  const u64 kind = 0x0001'0000;
  std::memcpy(create.data(), &kind, 8);
  const std::array<u32, 5> sizes{0x20, 1280, 720, 1920, 1080};  // flags (auto exposure), max render, max upscale
  std::memcpy(create.data() + 0x10, sizes.data(), sizeof sizes);
  void* ctx = nullptr;
  CK(dl::create_context(&ctx, create.data(), nullptr) == 0 && ctx != nullptr);

  std::array<u8, 0x30> q{};
  const u64 jitter_kind = 0x0001'0005;
  std::memcpy(q.data(), &jitter_kind, 8);
  const std::array<i32, 2> at{0, 8};
  std::memcpy(q.data() + 0x10, at.data(), sizeof at);
  f32 x = 9;
  f32 y = 9;
  const std::array<f32*, 2> outs{&x, &y};
  std::memcpy(q.data() + 0x18, outs.data(), sizeof outs);
  CK(dl::query(&ctx, q.data()) == 0 && x == 0.0f && y == dl::halton(1, 3) - 0.5f);

  std::array<u8, 0x1B0> dsp{};
  const u64 dispatch_kind = 0x0001'0001;
  std::memcpy(dsp.data(), &dispatch_kind, 8);
  for (const usize offset : {0x10u, 0x18u, 0x48u, 0x78u, 0x138u}) {
    const usize v = 0x1000 + offset;
    std::memcpy(dsp.data() + offset, &v, 8);
  }
  const std::array<u32, 4> render{1280, 720, 1920, 1080};
  std::memcpy(dsp.data() + 0x178, render.data(), sizeof render);
  dsp[0x198] = 1;
  CK(dl::dispatch(&ctx, dsp.data()) == 0);
  CK(g_evaluated == 1 && g_held.size() == 1 && g_released == 0);
  const dl::detail::Counts c = dl::detail::counts();
  CK(c.evaluated >= 1 && c.created >= 1);

  CK(dl::destroy_context(&ctx, nullptr) == 0 && ctx == nullptr);
  CK(g_released == 0);
  g_held.clear();
  CK(g_released == 1);

  dl::detail::forget_ngx_for_tests();
  dl::detail::reset_for_tests();
  dl::set_ngx_calls(n0);
  dl::set_dlss_calls(d0);
  g_maps.clear();
}
