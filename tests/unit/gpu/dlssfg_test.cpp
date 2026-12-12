// dlssfg.rs part 1: the Rust's own tests of these parts (dlssg_version_tests, give_up_tests, the failed evaluation's
// words, Streamline's projection) and what is asked against what is offered, the calls table saved and restored.
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/dlss.h"
#include "larp/gpu/dlssfg.h"

using namespace larp;
namespace fg = larp::gpu::dlssfg;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Calls {
  fg::DlssfgCalls before = fg::dlssfg_calls();
  Calls() {
    fg::DlssfgCalls c;
    c.effective_max_generated = [](u32 raw) { return raw; };
    c.mfg_status_note = []() -> std::optional<std::string> { return std::nullopt; };
    c.slfg_status = []() -> std::optional<std::string> { return std::nullopt; };
    c.upscaler_on = [] { return true; };
    c.env = [](const char*) -> std::optional<std::string> { return std::nullopt; };
    c.log = [](int, const std::string&) {};
    fg::set_dlssfg_calls(c);
    fg::detail::reset_for_tests();
  }
  ~Calls() {
    fg::detail::reset_for_tests();
    fg::set_dlssfg_calls(before);
  }
};

std::vector<u8> fixed(u32 structure, std::array<u16, 4> v) {
  std::vector<u8> out;
  for (const u32 w : {0xFEEF'04BDu, structure, u32{v[0]} << 16 | v[1], u32{v[2]} << 16 | v[3]}) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<u8>(w >> (8 * i)));
  }
  return out;
}

}  // namespace

TEST(dlssfg_a_file_version_is_read_from_the_version_resource) {
  std::vector<u8> file = {0x4D, 0x5A, 0x90, 0x00, 0x03};
  const auto f = fixed(0x0001'0000, {310, 2, 1, 0});
  file.insert(file.end(), f.begin(), f.end());
  file.insert(file.end(), 16, 0);
  CK(fg::file_version(file) == std::array<u16, 4>{310, 2, 1, 0});
  // The signature in code before the resource, with other bytes behind it, is passed over.
  std::vector<u8> code = fixed(0x00D8'850F, {442, 0, 18432, 0});
  code.insert(code.end(), file.begin(), file.end());
  CK(fg::file_version(code) == std::array<u16, 4>{310, 2, 1, 0});
  CK(!fg::file_version(fixed(0x0002'0000, {1, 2, 3, 4})).has_value());
}

TEST(dlssfg_the_models_version_and_place_are_said) {
  CK(fg::dlssg_version_said(std::array<u16, 4>{310, 2, 1, 0}, std::nullopt) ==
     "the nvngx_dlssg.dll loaded is version 310.2.1.0");
  CK(fg::dlssg_version_said(std::nullopt, std::nullopt).starts_with("no nvngx_dlssg.dll is loaded"));
  int asked = 0;
  CK(!fg::count_note(3u, true, [&] { return (++asked, std::string("v")); }).has_value());
  CK(asked == 0);
  const auto note = fg::count_note(std::nullopt, false, [&] { return (++asked, std::string("v")); });
  CK(asked == 1 && note && note->find("larp.exe's folder") != std::string::npos);
}

TEST(dlssfg_a_generator_is_given_up_at_the_eighth_failure_in_a_row) {
  for (u32 f = 0; f < 8; ++f) CK(!fg::gives_up(f));
  CK(fg::gives_up(8) && fg::gives_up(9));
  CK(fg::failures_in_a_row("x") == "8 generations failed in a row, the last: x");
  const auto said = fg::to_try(fg::Generator::Dlss, true, [] { return std::string("V"); });
  CK(said && said->starts_with("another version of nvngx_dlssg.dll in the model folder LARP_DLSS_PATH (V), or another "
                               "generator"));
  CK(!fg::to_try(fg::Generator::Fsr, true, [] { return std::string("V"); }).has_value());
  CK(fg::evaluation_failure(0xBAD0'0005).starts_with("an evaluation returned 0xbad00005 (InvalidParameter: "));
}

TEST(dlssfg_asked_within_offered_and_given_up) {
  Calls calls;
  fg::detail::State& s = fg::detail::state();
  CK(fg::ask(3) == 0);  // nothing prepared
  CK(fg::offered().error().starts_with("DLSS: the layer does not answer the title's upscaler"));
  s.offered[fg::index(fg::Generator::Dlss)].set(3u);
  s.offered[fg::index(fg::Generator::Fsr)].set(1u);
  CK(fg::ask(9) == 3 && fg::asked() == 5);
  CK(fg::status() == "status.fg_next_present status.fg_most");
  fg::give_up(fg::Generator::Dlss, "why", [] { return std::optional<std::string>(); });
  CK(fg::chosen() == fg::Generator::Fsr && fg::wanted().second == 1);
  CK(fg::offered_by(fg::Generator::Dlss).error() == "given up for the rest of the run: why");
  fg::ask_generator(1);
  CK(fg::offered().error() == "DLSS: given up for the rest of the run: why");
  fg::ask_generator(9);
  CK(fg::chosen() == fg::Generator::Fsr);
}

TEST(dlssfg_the_pacers_steps) {
  using std::chrono::milliseconds;
  CK(fg::clamp_step(milliseconds(1)) == milliseconds(4) && fg::clamp_step(milliseconds(500)) == milliseconds(160));
  CK(fg::anchor_wait_cap(milliseconds(32), 1) == milliseconds(15));
  const fg::Instant t{};
  std::deque<std::pair<fg::Instant, fg::Shown>> w = {
      {t + milliseconds(1), fg::Shown{false, 0}}, {t + milliseconds(2), fg::Shown{false, 1}},
      {t + milliseconds(3), fg::Shown{true, 0}}, {t + milliseconds(9), fg::Shown{false, 2}}};
  const auto due = fg::take_due(w, t + milliseconds(5));
  CK(due && due->first.kept && due->second == 2 && w.size() == 1);
}

TEST(dlssfg_streamline_projection_maps_depth_and_inverts_clip_space) {
  const f32 near = 0.2f;
  for (const f32 far : {900.0f, INFINITY, std::numeric_limits<f32>::max()}) {
    for (const bool inverted : {false, true}) {
      const std::array<f32, 2> planes = inverted ? std::array<f32, 2>{far, near} : std::array<f32, 2>{near, far};
      const auto p = fg::StreamlineProjection::make(planes, 1.0f, {2560, 1080}, inverted);
      CK(p.has_value());
      if (!p) continue;
      const auto& m = p->to_clip;
      const auto depth = [&](f32 z) { return m[2][2] + m[3][2] / z; };
      const f32 near_depth = inverted ? 1.0f : 0.0f;
      CK(std::abs(depth(near) - near_depth) < 1e-6f);
      CK(std::abs(depth(far) - (1.0f - near_depth)) < 1e-6f);
      CK(std::abs(m[1][1] / m[0][0] - 2560.0f / 1080.0f) < 1e-6f);
      CK(std::isfinite(p->far_plane));
      fg::M4 a{};
      fg::M4 b{};
      for (usize i = 0; i < 4; ++i) {
        for (usize j = 0; j < 4; ++j) {
          a[i][j] = m[i][j];
          b[i][j] = p->from_clip[i][j];
        }
      }
      const fg::M4 round = fg::mul(a, b);
      for (usize i = 0; i < 4; ++i) {
        for (usize j = 0; j < 4; ++j) CK(std::abs(round[i][j] - (i == j ? 1.0 : 0.0)) < 1e-6);
      }
    }
  }
}

// Neo 0007 (#4191): with no fsr\ folder the menu said only that the layer does not answer the title's upscaler, not
// that the runtime is missing (upstream's a_generator_not_prepared_says_why_its_runtime_is_not_there).
TEST(dlssfg_a_generator_not_prepared_says_why_its_runtime_is_not_there) {
  const std::string said = fg::no_upscaler("no fsr/amd_fidelityfx_loader_dx12.dll");
  CK(said.starts_with("its runtime is not there (no fsr/amd_fidelityfx_loader_dx12.dll)"));
  CK(fg::no_upscaler(std::nullopt) == fg::kNoUpscaler);
  Calls calls;
  larp::gpu::dlss::detail::reset_for_tests();
  larp::gpu::dlss::missing(larp::gpu::dlss::kFsr, "no fsr/x.dll");
  CK(fg::offered_by(fg::Generator::Fsr).error() ==
     "its runtime is not there (no fsr/x.dll), so the layer does not answer the title's upscaler");
  CK(fg::offered_by(fg::Generator::Dlss).error() == fg::kNoUpscaler);
  CK(fg::offered_by(fg::Generator::Mvfg).error() == fg::kNoUpscaler);
  larp::gpu::dlss::detail::reset_for_tests();
}
