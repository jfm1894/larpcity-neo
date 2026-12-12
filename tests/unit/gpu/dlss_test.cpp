// dlss.rs part 1: the Rust's own tests of these parts (wanted_tests, result_tests, the folder variable, the jitter
// word, the history, the preset) and the choice taken only at the frame reset, the calls table saved and restored.
#include <optional>
#include <string>

#include "check.h"
#include "larp/gpu/dlss.h"

using namespace larp;
namespace dl = larp::gpu::dlss;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

bool g_ngx = false;

struct Calls {
  dl::DlssCalls before = dl::dlss_calls();
  Calls() {
    dl::DlssCalls c;
    c.ngx_ready = [] { return g_ngx; };
    c.log = [](int, const std::string&) {};
    dl::set_dlss_calls(c);
    dl::detail::reset_for_tests();
  }
  ~Calls() {
    dl::detail::reset_for_tests();
    dl::set_dlss_calls(before);
  }
};

}  // namespace

TEST(dlss_upscaler_off_by_text_or_number_is_unhooked) {
  for (const char* v : {"off", "OFF", " off ", "0", " 0"}) CK(!dl::wanted_for(std::string_view(v)));
  for (const char* v : {"on", "1", "dlss", "", "fsr"}) CK(dl::wanted_for(std::string_view(v)));
  CK(dl::wanted_for(std::nullopt));
}

TEST(dlss_every_failure_of_the_header_has_its_name) {
  for (u32 r = 0xBAD0'0000u; r <= 0xBAD0'0012u; ++r) {
    CK(!dl::succeeded(r));
    CK(dl::result_name(r).has_value());
  }
  CK(!dl::result_name(0xBAD0'0013u).has_value());
  CK(!dl::result_name(0).has_value());
  CK(dl::succeeded(0) && dl::succeeded(1));
}

TEST(dlss_a_result_is_shown_with_its_name_and_meaning_else_as_its_number) {
  CK(dl::result_text(0xBAD0'0005u) ==
     "0xbad00005 (InvalidParameter: a parameter had the wrong value or type, or a required one was missing)");
  CK(dl::result_text(0xBAD0'0099u) == "0xbad00099");
  CK(dl::init_result_text(static_cast<i32>(0xBAD0'000Du)) == "0xbad0000d (OutOfGPUMemory: not enough GPU memory)");
  CK(dl::init_result_text(1) == "0x1");
  CK(dl::init_result_text(std::nullopt) == "not given");
}

TEST(dlss_a_variable_that_is_unset_empty_or_blank_names_no_folder) {
  CK(!dl::folder_of(std::nullopt));
  for (const char* v : {"", "  ", "\t"}) CK(!dl::folder_of(std::string(v)));
  CK(dl::folder_of(std::string("C:\\Larp\\bin\\dlss")) == std::optional<std::string>("C:\\Larp\\bin\\dlss"));
}

TEST(dlss_negate_jitter_word_trims_and_ignores_case) {
  CK(dl::parse_negate_jitter(std::string_view(" negate\n")));
  CK(dl::parse_negate_jitter(std::string_view("NeGaTe")));
  CK(!dl::parse_negate_jitter(std::nullopt));
  CK(!dl::parse_negate_jitter(std::string_view("")));
}

TEST(dlss_a_missed_dispatch_resets_history_once_and_a_failed_cut_is_retried) {
  dl::History h;
  CK(h.needs_reset(1, false));
  h.evaluated(1, 0);
  CK(!h.needs_reset(2, false) && h.needs_reset(2, true));
  CK(!h.skipped(2) && h.skipped(3));
  CK(h.needs_reset(3, false));
  h.evaluated(3, 0xBAD0'0001u);
  CK(h.needs_reset(4, false) && !h.skipped(4));
}

TEST(dlss_the_preset_is_a_letter_or_a_number_ngx_knows_else_refused) {
  CK(dl::parse_preset(std::nullopt).preset == dl::kPresetM && dl::parse_preset(std::string_view(" ")).ok);
  CK(dl::parse_preset(std::string_view("a")).preset == 1 && dl::parse_preset(std::string_view("O")).preset == 15);
  CK(dl::parse_preset(std::string_view("0")).preset == 0 && dl::parse_preset(std::string_view("15")).preset == 15);
  CK(!dl::parse_preset(std::string_view("16")).ok && dl::parse_preset(std::string_view(" P ")).refused == "P");
  CK(dl::preset_name(13) == "M" && dl::preset_name(0) == "0" && dl::preset_name(16) == "16");
}

// 0007 (#4191): why an upscaler's runtime is not there, as missing() was first told; nothing for the title's own
// or a number past DittoSR.
TEST(dlss_why_missing_is_the_first_reason_told) {
  Calls calls;
  CK(!dl::why_missing(dl::kFsr));
  dl::missing(dl::kFsr, "no fsr/amd_fidelityfx_loader_dx12.dll");
  dl::missing(dl::kFsr, "later");
  CK(dl::why_missing(dl::kFsr) == std::optional<std::string>("no fsr/amd_fidelityfx_loader_dx12.dll"));
  CK(!dl::why_missing(dl::kDlss) && !dl::why_missing(dl::kOwn) && !dl::why_missing(4));
  dl::missing(dl::kDitto, "no ditto");
  CK(dl::why_missing(dl::kDitto) == std::optional<std::string>("no ditto"));
}

TEST(dlss_what_is_asked_is_taken_only_at_the_frame_reset) {
  Calls calls;
  g_ngx = true;
  CK(dl::upscaler() == dl::kDlss);
  CK(dl::render_size(1920, 1080) == std::pair<i32, i32>(960, 544));
  dl::ask_upscaler(dl::kOwn);
  dl::ask_scale(1.0);
  CK(dl::render_size(1920, 1080) == std::pair<i32, i32>(960, 544));
  u8 request = 0;
  dl::reset_hooked(reinterpret_cast<usize>(&request));
  dl::render_frame_begins();
  CK(request == 1);
  dl::resetting();
  request = 0;
  dl::render_frame_begins();
  CK(request == 0 && dl::upscaler() == dl::kOwn && !dl::on());
  CK(dl::render_size(1920, 1080) == std::pair<i32, i32>(1920, 1072));
  dl::ask_upscaler(dl::kFsr);
  CK(dl::status() == "status.upscaler_missing");
  dl::not_used("no card");
  CK(dl::status() == "status.not_there" && !dl::answers() && !dl::live());
  g_ngx = false;
}
