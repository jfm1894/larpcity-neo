// dlssfg.rs part 3a, prepare: each generator's answer with nothing there, and with NGX's capability map, AMD's and
// DittoSR's runtimes and the camera hook there; the calls table saved and restored.
#include <algorithm>
#include <array>
#include <cstring>
#include <expected>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/dlssfg.h"

using namespace larp;
namespace fg = larp::gpu::dlssfg;
namespace dl = larp::gpu::dlss;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_said;

// A capability map of the core's: FrameGeneration.Available 1, at most 3 generated; the rest refused.
u32 get_value(const dl::Params*, const char* name, u64* out) {
  g_said.emplace_back(name);
  if (std::strcmp(name, "FrameGeneration.Available") == 0) {
    *out = 1;
    return 1;
  }
  if (std::strcmp(name, "DLSSG.MultiFrameCountMax") == 0) {
    *out = 3;
    return 1;
  }
  return 0xBAD0'0000u;
}
std::array<usize, 17> g_vtable{};
dl::Params g_params{};
u32 capability(dl::Params** out) {
  *out = &g_params;
  return 1;
}
u32 destroy(dl::Params*) {
  g_said.emplace_back("destroy");
  return 1;
}
dl::Ngx g_ngx{};

std::optional<fg::Camera> no_camera() { return std::nullopt; }

struct Calls {
  fg::DlssfgCalls before = fg::dlssfg_calls();
  explicit Calls(bool there) {
    g_said.clear();
    fg::DlssfgCalls c;
    c.log = [](int, const std::string& text) { g_said.push_back(text); };
    c.effective_max_generated = [](u32 raw) { return raw; };
    c.dlssg_version = [] { return std::string("v"); };
    if (there) {
      const dl::Layout& layout = dl::kLayouts[0];
      g_vtable[layout.get_i32] = reinterpret_cast<usize>(&get_value);
      g_vtable[layout.get_u32] = reinterpret_cast<usize>(&get_value);
      g_params.vtable = g_vtable.data();
      g_ngx.capability = capability;
      g_ngx.destroy = destroy;
      g_ngx.layout = layout;
      c.ngx = []() -> const dl::Ngx* { return &g_ngx; };
      c.model_folder_named = [] { return true; };
      c.unlock_loaded_providers = [] { g_said.emplace_back("unlocked"); };
      c.ffx_prepare = [](gpu::ffx::Library) -> std::expected<std::string, std::string> { return std::string("ok"); };
      c.ffx_versions = [](gpu::ffx::Library, u64) {
        return std::vector<std::pair<u64, std::string>>{{1, "3.1"}, {2, "3.0"}};
      };
    }
    fg::set_dlssfg_calls(c);
    fg::detail::reset_for_tests();
    if (there) fg::set_camera_source(no_camera);
  }
  ~Calls() {
    fg::detail::reset_for_tests();
    fg::set_dlssfg_calls(before);
  }
  Calls(const Calls&) = delete;
  Calls& operator=(const Calls&) = delete;
};

}  // namespace

TEST(dlssfg_prepare_says_why_each_generator_is_not_there) {
  Calls calls(false);
  const std::vector<std::string> lines = fg::prepare();
  CK(lines.size() == 5);
  CK(lines[0] == "frame generation by DLSS not there: NGX is not ready (DLSS's line says why)");
  CK(lines[1] == "frame generation by FSR not there: AMD's FidelityFX runtime is not there: not loaded");
  CK(lines[2] == "frame generation by MVFG not there: no hook for this build (the title's viewport records): no camera");
  CK(lines[3] == "frame generation by DittoSR not there: DittoSR is not there: not loaded");
  CK(lines[4] == "frame generation off at the start; changed in the layer's menu, made at the first present it is on for");
  CK(!fg::offered().has_value());
}

TEST(dlssfg_prepare_keeps_each_generators_offer) {
  Calls calls(true);
  fg::detail::state().asked.store(2);
  const std::vector<std::string> lines = fg::prepare();
  CK(lines.size() == 5);
  CK(lines[0] == "frame generation by DLSS available: at most 3 generated to each frame of the title (4x)");
  CK(lines[1] == "frame generation by FSR available: at most 1 generated to each frame of the title (2x); versions 3.1, 3.0");
  CK(lines[2] == "frame generation by MVFG available: at most 5 generated to each frame of the title (6x)");
  CK(lines[3] == "frame generation by DittoSR available: at most 1 generated to each frame of the title (2x)");
  CK(lines[4] ==
     "frame generation by DLSS at the start, 2 generated to each frame (3x); changed in the layer's menu, made at the "
     "first present it is on for");
  CK(g_said.back() == "unlocked");
  CK(std::find(g_said.begin(), g_said.end(), std::string("destroy")) != g_said.end());
  CK(fg::fsr_version() == "3.1 (offered)");
  // Kept: a second prepare asks no generator again.
  g_said.clear();
  CK(fg::prepare() == lines);
  CK(g_said.empty());
}
