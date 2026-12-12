// The Rust GPU layer's `mfg` and `slfg` (larp/ffi/gpu_rust_mods.h) as the mods loader's table (mods.h).
// Compiled into every `larp`; without LARP_RUST_GPU there is no such layer and the table is null.
#include "mods.h"

#if defined(LARP_GPU_LAYER)

#include "larp/ffi/gpu_rust_mods.h"
#include "layer_cpp.h"
#include "mods_text.h"

namespace larp::app::mods {

namespace {

Arch arch() {
  switch (LARP_RS(mfg_arch)()) {
    case 0: return Arch::Blackwell;
    case 1: return Arch::Ada;
    case 2: return Arch::AmpereTuring;
    default: return Arch::Other;
  }
}

bool external_loaded() { return LARP_RS(mfg_external_loaded)(); }
void set_external_loaded(bool loaded) { LARP_RS(mfg_set_external_loaded)(loaded); }

std::expected<std::wstring, MissingFile> find_streamline() {
  std::wstring text(1024, L'\0');
  bool found = false;
  static_assert(sizeof(wchar_t) == sizeof(uint16_t));
  usize n = LARP_RS(slfg_find_runtime)(reinterpret_cast<uint16_t*>(text.data()), text.size(), &found);
  if (n > text.size()) {
    text.resize(n);
    n = LARP_RS(slfg_find_runtime)(reinterpret_cast<uint16_t*>(text.data()), text.size(), &found);
  }
  text.resize(n < text.size() ? n : text.size());
  if (found) return text;
  MissingFile missing;
  std::wstring_view rest(text);
  for (bool first = true; !rest.empty() || first; first = false) {
    const usize end = rest.find(L'\n');
    const std::wstring_view line = rest.substr(0, end);
    if (first) {
      missing.file = text::lossy(line);
    } else {
      missing.searched.emplace_back(line);
    }
    if (end == std::wstring_view::npos) break;
    rest.remove_prefix(end + 1);
  }
  return std::unexpected(std::move(missing));
}

void prefer_streamline() { LARP_RS(slfg_prefer)(); }

constexpr Layer kLayer{&arch, &external_loaded, &set_external_loaded, &find_streamline, &prefer_streamline};

}  // namespace

const Layer* rust_layer() noexcept { return &kLayer; }

}  // namespace larp::app::mods

#else

namespace larp::app::mods {
const Layer* rust_layer() noexcept { return nullptr; }
}  // namespace larp::app::mods

#endif
