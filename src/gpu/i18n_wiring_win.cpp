// The GPU modules' i18n entries (see i18n_wiring.h). Windows only: cardmem's and hostmem's tables are.
#include "larp/gpu/i18n_wiring.h"

#include <span>
#include <string>
#include <string_view>

#include "larp/core/i18n.h"
#include "larp/gpu/cardmem.h"
#include "larp/gpu/dlss.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/present_hooks.h"
#include "larp/gpu/sharpen.h"

namespace larp::gpu {

namespace {

std::string_view text_view(std::string_view key) { return i18n::text(key); }
std::string_view lookup_or_empty(std::string_view key) { return i18n::lookup(key).value_or(std::string_view{}); }
std::string_view language() { return i18n::language(); }
std::string text_owned(std::string_view key) { return std::string(i18n::text(key)); }
std::string format_owned(std::string_view key, std::span<const std::string> args) { return i18n::format(key, args); }

}  // namespace

void fill_i18n_hooks() noexcept {
  cardmem::CardmemHooks cm = cardmem::cardmem_hooks();
  cm.i18n_text = text_view;
  cardmem::set_cardmem_hooks(cm);

  hostmem::HostmemHooks hm = hostmem::hostmem_hooks();
  hm.i18n_lookup = lookup_or_empty;
  hostmem::set_hostmem_hooks(hm);

  present::PresentHooks ph = present::present_hooks();
  ph.i18n_lookup = lookup_or_empty;
  ph.i18n_language = language;
  present::set_present_hooks(ph);

  dlss::DlssCalls dc = dlss::dlss_calls();
  dc.i18n_text = text_owned;
  dc.i18n_format = format_owned;
  dlss::set_dlss_calls(dc);

  dlssfg::DlssfgCalls fc = dlssfg::dlssfg_calls();
  fc.i18n_text = text_owned;
  fc.i18n_format = format_owned;
  dlssfg::set_dlssfg_calls(fc);

  sharpen::SharpenCalls sc = sharpen::sharpen_calls();
  sc.i18n_text = text_owned;
  sc.i18n_format = format_owned;
  sharpen::set_sharpen_calls(sc);
}

}  // namespace larp::gpu
