// i18n_wiring (gpu-host-g11): fill_i18n_hooks sets the six tables' i18n entries to core/i18n and leaves their other
// entries as they were. Every table is put back.
#include <array>
#include <string>

#include "check.h"
#include "larp/core/i18n.h"
#include "larp/gpu/cardmem.h"
#include "larp/gpu/dlss.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/i18n_wiring.h"
#include "larp/gpu/present_hooks.h"
#include "larp/gpu/sharpen.h"

using namespace larp;
namespace g = larp::gpu;

namespace {

struct Saved {
  g::cardmem::CardmemHooks cm = g::cardmem::cardmem_hooks();
  g::hostmem::HostmemHooks hm = g::hostmem::hostmem_hooks();
  g::present::PresentHooks ph = g::present::present_hooks();
  g::dlss::DlssCalls dc = g::dlss::dlss_calls();
  g::dlssfg::DlssfgCalls fc = g::dlssfg::dlssfg_calls();
  g::sharpen::SharpenCalls sc = g::sharpen::sharpen_calls();
  ~Saved() {
    g::cardmem::set_cardmem_hooks(cm);
    g::hostmem::set_hostmem_hooks(hm);
    g::present::set_present_hooks(ph);
    g::dlss::set_dlss_calls(dc);
    g::dlssfg::set_dlssfg_calls(fc);
    g::sharpen::set_sharpen_calls(sc);
  }
};

bool host_initialized_stand() { return true; }

}  // namespace

TEST(gpu_i18n_wiring_fills) {
  Saved saved;
  g::cardmem::CardmemHooks cm = g::cardmem::cardmem_hooks();
  cm.host_initialized = host_initialized_stand;
  g::cardmem::set_cardmem_hooks(cm);
  g::fill_i18n_hooks();

  const auto& c = g::cardmem::cardmem_hooks();
  REQUIRE(c.i18n_text != nullptr);
  CHECK(c.i18n_text("look.color.navy") == "Navy");
  CHECK(c.i18n_text("no.such") == "no.such");
  CHECK(c.host_initialized == host_initialized_stand);

  const auto& h = g::hostmem::hostmem_hooks();
  REQUIRE(h.i18n_lookup != nullptr);
  CHECK(h.i18n_lookup("look.color.navy") == "Navy");
  CHECK(h.i18n_lookup("no.such").empty());

  const g::present::PresentHooks p = g::present::present_hooks();
  REQUIRE(p.i18n_lookup != nullptr && p.i18n_language != nullptr);
  CHECK(p.i18n_language() == "en");
  CHECK(p.i18n_lookup("no.such").empty());
  CHECK(g::present::text("look.color.navy", "x") == "Navy");
  CHECK(g::present::text("no.such", "fallback") == "fallback");

  const std::array<std::string, 1> one{"9"};
  const auto& d = g::dlss::dlss_calls();
  REQUIRE(d.i18n_text != nullptr && d.i18n_format != nullptr);
  CHECK(d.i18n_text("look.color.navy") == "Navy");
  CHECK(d.i18n_format("no.such {0}", one) == "no.such 9");
  const auto& f = g::dlssfg::dlssfg_calls();
  REQUIRE(f.i18n_text != nullptr && f.i18n_format != nullptr);
  CHECK(f.i18n_text("no.such") == "no.such");
  CHECK(f.i18n_format("look.color.navy", one) == "Navy");
  const auto& s = g::sharpen::sharpen_calls();
  REQUIRE(s.i18n_text != nullptr && s.i18n_format != nullptr);
  CHECK(s.i18n_text("status.sharpen_off") == i18n::text("status.sharpen_off"));
  CHECK(s.i18n_format("{0}", one) == "9");
}
