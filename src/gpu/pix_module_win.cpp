// pix/mod.rs's load() (PIX's capture libraries, under LARP_PIX) and install() (gpu/pix_module.h).
#include "larp/gpu/pix_module.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cstdlib>
#include <filesystem>
#include <format>
#include <string>
#include <system_error>

#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/pipeline.h"

namespace larp::gpu::pix::own {

namespace {

namespace fs = std::filesystem;
constexpr const char* kModule = "larp_gpu::pix";
constexpr const wchar_t* kGpuCapturer = L"WinPixGpuCapturer.dll";
constexpr const wchar_t* kTimingCapturer = L"WinPixTimingCapturer.dll";

// larp_core::switch::on: unset or an off word is off; an on word on; anything else on, with a warning.
bool switch_on(const char* name) {
  const char* const raw = std::getenv(name);
  if (raw == nullptr) return false;
  std::string said(switches::detail::trimmed(raw));
  for (char& ch : said) {
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
  }
  if (said == "1" || said == "on" || said == "true" || said == "yes") return true;
  if (said.empty() || said == "0" || said == "off" || said == "false" || said == "no") return false;
  log_text(Level::Warn, "larp_core::switch",
           std::format("{}: \"{}\" is not a switch word, read as on; use 1 or 0", name, raw));
  return true;
}

// Path::display: an unpaired surrogate becomes U+FFFD.
std::string display(const fs::path& path) {
  const std::wstring& w = path.native();
  const int len = static_cast<int>(w.size());
  const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), len, nullptr, 0, nullptr, nullptr);
  std::string out(static_cast<usize>(n > 0 ? n : 0), '\0');
  if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.data(), len, out.data(), n, nullptr, nullptr);
  return out;
}

// io::Error's Display of an OS error.
std::string os_error(u32 code) {
  std::string text = std::system_category().message(static_cast<int>(code));
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ')) text.pop_back();
  return text + " (os error " + std::to_string(code) + ")";
}

// The newest version folder of PIX's installation; empty: none.
fs::path installed() {
  std::wstring root(MAX_PATH, L'\0');
  for (;;) {
    const DWORD n = GetEnvironmentVariableW(L"ProgramFiles", root.data(), static_cast<DWORD>(root.size()));
    if (n == 0) return {};
    const bool whole = n < root.size();
    root.resize(n);
    if (whole) break;
  }
  std::error_code ec;
  fs::path newest;
  for (fs::directory_iterator at(fs::path(root) / L"Microsoft PIX", ec), end; !ec && at != end; at.increment(ec)) {
    std::error_code none;
    if (fs::is_regular_file(at->path() / kGpuCapturer, none) && newest.native() < at->path().native())
      newest = at->path();
  }
  return newest;
}

}  // namespace

void load() {
  if (!switch_on("LARP_PIX")) return;
  const fs::path folder = installed();
  if (folder.empty()) {
    log_text(Level::Warn, kModule,
             "PIX (LARP_PIX): no WinPixGpuCapturer.dll under %ProgramFiles%\\Microsoft PIX; not loaded");
    return;
  }
  for (const wchar_t* const name : {kGpuCapturer, kTimingCapturer}) {
    const fs::path path = folder / name;
    if (LoadLibraryW(path.c_str()) == nullptr) {
      const DWORD error = GetLastError();
      log_text(Level::Warn, kModule,
               std::format("PIX (LARP_PIX): a capture library did not load path={} error={}", display(path),
                           os_error(error)));
    } else {
      if (name == kGpuCapturer) detail::set_capturing();
      mark_attached();
      log_text(Level::Debug, kModule,
               std::format("PIX (LARP_PIX): capture library loaded; PIX can attach to the process path={}",
                           display(path)));
    }
  }
}

void install() {
  PixHooks h = pix_hooks();
  h.capturing = [] { return own::capturing(); };
  h.enabled = [] { return own::enabled(); };
  h.forward_enabled = [] { return own::forward_enabled(); };
  h.decode_marker_ptr = [](EventKind kind, u32 metadata, const void* data, u32 size) {
    return own::decode_marker_ptr(kind, metadata, data, size);
  };
  h.decode_gpu_marker_ptr = [](u8 opcode, const void* data, u32 size) {
    return own::decode_gpu_marker_ptr(opcode, data, size);
  };
  h.log_marker = [](std::string_view source, const DecodedMarker& marker) { own::log_marker(source, marker); };
  h.log_timing_marker = [](std::string_view source, u8 opcode) { own::log_timing_marker(source, opcode); };
  set_pix_hooks(h);
  pipeline::PipelineHooks p = pipeline::pipeline_hooks();
  p.pix_capturing = [] { return own::capturing(); };
  pipeline::set_pipeline_hooks(p);
}

}  // namespace larp::gpu::pix::own
