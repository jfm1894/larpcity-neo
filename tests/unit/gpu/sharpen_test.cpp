// sharpen.rs part 1: the strength asked, the pass's constants, the shader's source, give_up and the status line, the
// calls tables saved and restored; install() sets fsr's sharpen_strength and keeps the rest of fsr's table.
#include <limits>
#include <optional>
#include <string>
#include <string_view>

#include "check.h"
#include "larp/gpu/dlss.h"
#include "larp/gpu/fsr.h"
#include "larp/gpu/sharpen.h"

using namespace larp;
namespace sh = larp::gpu::sharpen;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

u32 g_upscaler = 0;
int g_warned = 0;

struct Calls {
  sh::SharpenCalls before = sh::sharpen_calls();
  Calls() {
    sh::SharpenCalls c;
    c.upscaler = [] { return g_upscaler; };
    c.log = [](int level, const std::string&) { g_warned += level == 2 ? 1 : 0; };
    sh::set_sharpen_calls(c);
    sh::detail::reset_for_tests();
    g_upscaler = 0;
    g_warned = 0;
  }
  ~Calls() {
    sh::detail::reset_for_tests();
    sh::set_sharpen_calls(before);
  }
};

}  // namespace

TEST(sharpen_strength_is_clamped_and_not_finite_is_off) {
  Calls calls;
  CK(sh::strength() == 0.0f);
  sh::ask(0.25);
  CK(sh::strength() == 0.25f);
  sh::ask(2.0);
  CK(sh::strength() == 1.0f);
  sh::ask(-1.0);
  CK(sh::strength() == 0.0f);
  sh::ask(0.5);
  sh::ask(std::numeric_limits<double>::quiet_NaN());
  CK(sh::strength() == 0.0f);
  sh::ask(std::numeric_limits<double>::infinity());
  CK(sh::strength() == 0.0f);
}

TEST(sharpen_config_in_the_middle_is_nis_defaults) {
  const sh::Config c = sh::config(0.5f, 1920, 1080, false);
  CK(c.detect_ratio == 2.0f * 1127.0f / 1024.0f);
  CK(c.detect_thres == 64.0f / 1024.0f);
  CK(c.min_contrast_ratio == 2.0f);
  CK(c.sharp_strength_min == 0.4f);
  CK(c.sharp_strength_scale == 1.6f - 0.4f);
  CK(c.sharp_limit_min == 0.14f);
  CK(c.dst_norm[0] == 1.0f / 1920.0f && c.src_norm[1] == 1.0f / 1080.0f);
  CK(c.output_viewport[2] == 1920 && c.output_viewport[3] == 1080 && c.input_viewport[0] == 0);
  const sh::Config h = sh::config(0.0f, 64, 64, true);
  CK(h.detect_thres == 32.0f / 1024.0f);
  CK(h.sharp_limit_min == 0.06f);
  CK(h.sharp_strength_min >= 0.0f);
}

TEST(sharpen_source_has_the_options_and_the_header_in_place) {
  for (const bool hdr : {false, true}) {
    const std::string s = sh::source(hdr);
    const std::string_view opts = hdr ? "#define NIS_SCALER 0\n#define NIS_HDR_MODE 1\n#define NIS_CLAMP_OUTPUT 0\n"
                                      : "#define NIS_SCALER 0\n#define NIS_HDR_MODE 0\n#define NIS_CLAMP_OUTPUT 1\n";
    CK(s.starts_with(opts));
    CK(s.find("#define NIS_BLOCK_WIDTH 32\n#define NIS_BLOCK_HEIGHT 32\n#define NIS_THREAD_GROUP_SIZE 128\n") !=
       std::string::npos);
    CK(s.find("#include \"NIS_Scaler.h\"") == std::string::npos);
    CK(s.find("NVIDIA Image Scaling SDK") != std::string::npos);
    CK(s.find("Copyright(c) 2022 NVIDIA CORPORATION & AFFILIATES") != std::string::npos);
  }
  CK(sh::detail::nis_main().size() == 3444);
  CK(sh::detail::nis_scaler().size() == 38662);
}

TEST(sharpen_given_up_once_and_status_says_which) {
  Calls calls;
  CK(sh::status() == "status.sharpen_off");
  sh::ask(0.5);
  g_upscaler = gpu::dlss::kOwn;
  CK(sh::status() == "status.sharpen_title_unsupported");
  g_upscaler = gpu::dlss::kFsr;
  CK(sh::status() == "status.sharpen_fsr");
  g_upscaler = gpu::dlss::kDitto;
  CK(sh::status() == "status.sharpen_title_unsupported");
  g_upscaler = gpu::dlss::kDlss;
  CK(sh::status() == "status.sharpen_nis");
  sh::detail::note_dlss(7, true);
  CK(sh::status() == "status.sharpen_nis_mode");
  CK(!sh::given_up());
  sh::give_up("first");
  sh::give_up("second");
  CK(g_warned == 1);
  CK(sh::given_up() == std::optional<std::string>("first"));
  CK(sh::status() == "status.sharpen_nis_failed");
  sh::ask(0.0);
  CK(sh::status() == "status.sharpen_off");
}

TEST(sharpen_install_sets_fsr_strength_and_keeps_the_rest) {
  Calls calls;
  const gpu::fsr::FsrCalls before = gpu::fsr::fsr_calls();
  gpu::fsr::FsrCalls f = before;
  f.sharpen_strength = nullptr;
  f.log = [](int, const std::string&) {};
  const auto log = f.log;
  gpu::fsr::set_fsr_calls(f);
  sh::install();
  CK(gpu::fsr::fsr_calls().log == log);
  CK(gpu::fsr::fsr_calls().sharpen_strength != nullptr);
  sh::ask(0.75);
  CK(gpu::fsr::fsr_calls().sharpen_strength() == 0.75f);
  gpu::fsr::set_fsr_calls(before);
}
