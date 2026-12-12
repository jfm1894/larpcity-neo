// The GPU modules' larp-core i18n entries (SWITCH-ON gap G11; gpu-host-g11): fill_i18n_hooks() points them at
// core/i18n.h, the English catalogue the Rust layer uses in this program (see i18n.h):
// - cardmem::CardmemHooks::i18n_text, hostmem::HostmemHooks::i18n_lookup and present::PresentHooks
//   i18n_lookup/i18n_language (a key English does not have answers empty, which those callers read as none);
// - dlss::DlssCalls, dlssfg::DlssfgCalls and sharpen::SharpenCalls i18n_text/i18n_format.
// The tables' other entries stay as they are. Nothing calls it until host-21's install.
#pragma once

namespace larp::gpu {

void fill_i18n_hooks() noexcept;

}  // namespace larp::gpu
