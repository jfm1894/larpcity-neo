// shader_replace.rs's real calls (gpu-mods-d-1): std::fs::read_to_string as CreateFileW/ReadFile, its error as the
// Rust's io::Error Display ("<system message> (os error N)", or the UTF-8 refusal). gpu-mods-d-2: read_dir
// (FindFirstFileExW on `<dir>\*`, an empty folder an empty list), is_dir/is_file (the link's target, as metadata()),
// read, current_exe/current_dir, the environment (WTF-8 as OsString's) and the log.
#include "larp/gpu/shader_replace.h"

#include <string>
#include <system_error>

#include "larp/core/log.h"
#include "larp/gpu/host.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace larp::gpu::shader_replace {

namespace {

std::string os_error(u32 code) {
  std::string text = std::system_category().message(static_cast<int>(code));
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ')) text.pop_back();
  return text + " (os error " + std::to_string(code) + ")";
}

// Whether `s` is valid UTF-8 (as Rust's str).
bool valid_utf8(std::string_view s) noexcept {
  usize i = 0;
  while (i < s.size()) {
    const auto c = static_cast<u8>(s[i]);
    usize n = 0;
    u32 cp = 0;
    if (c < 0x80) {
      ++i;
      continue;
    }
    if (c >= 0xC2 && c <= 0xDF) {
      n = 1;
      cp = c & 0x1Fu;
    } else if (c >= 0xE0 && c <= 0xEF) {
      n = 2;
      cp = c & 0x0Fu;
    } else if (c >= 0xF0 && c <= 0xF4) {
      n = 3;
      cp = c & 0x07u;
    } else {
      return false;
    }
    if (i + n >= s.size()) return false;
    for (usize k = 1; k <= n; ++k) {
      const auto d = static_cast<u8>(s[i + k]);
      if ((d & 0xC0) != 0x80) return false;
      cp = (cp << 6) | (d & 0x3Fu);
    }
    if ((n == 2 && cp < 0x800) || (n == 3 && (cp < 0x10000 || cp > 0x10FFFF)) || (cp >= 0xD800 && cp <= 0xDFFF)) {
      return false;
    }
    i += n + 1;
  }
  return true;
}

#ifdef _WIN32
// WTF-8 to UTF-16, a lone surrogate's three bytes kept as it (OsStr's encoding).
std::wstring wide_of(std::string_view s) {
  std::wstring out;
  usize i = 0;
  while (i < s.size()) {
    const auto c = static_cast<u8>(s[i]);
    u32 cp = c;
    usize n = 1;
    if (c >= 0xF0 && i + 3 < s.size()) {
      cp = ((c & 0x07u) << 18) | ((static_cast<u8>(s[i + 1]) & 0x3Fu) << 12) | ((static_cast<u8>(s[i + 2]) & 0x3Fu) << 6) |
           (static_cast<u8>(s[i + 3]) & 0x3Fu);
      n = 4;
    } else if (c >= 0xE0 && i + 2 < s.size()) {
      cp = ((c & 0x0Fu) << 12) | ((static_cast<u8>(s[i + 1]) & 0x3Fu) << 6) | (static_cast<u8>(s[i + 2]) & 0x3Fu);
      n = 3;
    } else if (c >= 0xC0 && i + 1 < s.size()) {
      cp = ((c & 0x1Fu) << 6) | (static_cast<u8>(s[i + 1]) & 0x3Fu);
      n = 2;
    }
    if (cp >= 0x10000) {
      out += static_cast<wchar_t>(0xD800 + ((cp - 0x10000) >> 10));
      out += static_cast<wchar_t>(0xDC00 + ((cp - 0x10000) & 0x3FF));
    } else {
      out += static_cast<wchar_t>(cp);
    }
    i += n;
  }
  return out;
}

// UTF-16 to WTF-8.
std::string wtf8_of(std::wstring_view w) {
  std::string out;
  for (usize i = 0; i < w.size(); ++i) {
    u32 cp = static_cast<u16>(w[i]);
    if (cp >= 0xD800 && cp < 0xDC00 && i + 1 < w.size() && static_cast<u16>(w[i + 1]) >= 0xDC00 &&
        static_cast<u16>(w[i + 1]) < 0xE000) {
      cp = 0x10000 + ((cp - 0xD800) << 10) + (static_cast<u16>(w[i + 1]) - 0xDC00u);
      ++i;
    }
    if (cp < 0x80) {
      out += static_cast<char>(cp);
    } else if (cp < 0x800) {
      out += static_cast<char>(0xC0 | (cp >> 6));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
      out += static_cast<char>(0xE0 | (cp >> 12));
      out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (cp >> 18));
      out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    }
  }
  return out;
}

// io::ErrorKind's Debug of a Windows error (std's decode_error_kind, the codes a file read meets).
std::string kind_of(DWORD code) {
  switch (code) {
    case ERROR_ACCESS_DENIED: return "PermissionDenied";
    case ERROR_ALREADY_EXISTS:
    case ERROR_FILE_EXISTS: return "AlreadyExists";
    case ERROR_FILE_NOT_FOUND:
    case ERROR_PATH_NOT_FOUND: return "NotFound";
    case ERROR_INVALID_NAME:
    case ERROR_BAD_PATHNAME:
    case ERROR_FILENAME_EXCED_RANGE: return "InvalidFilename";
    case ERROR_DIRECTORY: return "NotADirectory";
    case ERROR_NOT_ENOUGH_MEMORY:
    case ERROR_OUTOFMEMORY: return "OutOfMemory";
    case ERROR_INVALID_PARAMETER: return "InvalidInput";
    case ERROR_BROKEN_PIPE: return "BrokenPipe";
    case ERROR_SEM_TIMEOUT:
    case WAIT_TIMEOUT: return "TimedOut";
    case ERROR_NOT_SUPPORTED:
    case ERROR_CALL_NOT_IMPLEMENTED: return "Unsupported";
    case ERROR_BUSY: return "ResourceBusy";
    default: return "Uncategorized";
  }
}

std::expected<std::vector<u8>, ReplaceCalls::ReadError> read_bytes(std::string_view path) {
  const std::wstring wide = wide_of(path);
  HANDLE f = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                         OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (f == INVALID_HANDLE_VALUE) {
    const DWORD code = GetLastError();
    return std::unexpected(ReplaceCalls::ReadError{kind_of(code), os_error(code)});
  }
  std::vector<u8> bytes;
  u8 buf[65536];
  for (;;) {
    DWORD got = 0;
    if (!ReadFile(f, buf, sizeof buf, &got, nullptr)) {
      const DWORD code = GetLastError();
      CloseHandle(f);
      return std::unexpected(ReplaceCalls::ReadError{kind_of(code), os_error(code)});
    }
    if (got == 0) break;
    bytes.insert(bytes.end(), buf, buf + got);
  }
  CloseHandle(f);
  return bytes;
}

std::expected<std::vector<std::string>, std::string> read_dir(std::string_view dir) {
  const std::wstring star = wide_of(wpath::join(dir, "*"));
  WIN32_FIND_DATAW data{};
  HANDLE h = FindFirstFileExW(star.c_str(), FindExInfoBasic, &data, FindExSearchNameMatch, nullptr, 0);
  if (h == INVALID_HANDLE_VALUE) {
    const DWORD code = GetLastError();
    if (code == ERROR_FILE_NOT_FOUND) return std::vector<std::string>{};
    return std::unexpected(os_error(code));
  }
  std::vector<std::string> names;
  do {
    const std::wstring_view n(data.cFileName);
    if (n != L"." && n != L"..") names.push_back(wtf8_of(n));
  } while (FindNextFileW(h, &data));
  FindClose(h);
  return names;
}

// metadata(path)'s attributes (the link followed), none when it fails.
std::optional<DWORD> attributes(std::string_view path) {
  const std::wstring wide = wide_of(path);
  HANDLE f = CreateFileW(wide.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                         FILE_FLAG_BACKUP_SEMANTICS, nullptr);
  if (f != INVALID_HANDLE_VALUE) {
    BY_HANDLE_FILE_INFORMATION info{};
    const BOOL ok = GetFileInformationByHandle(f, &info);
    CloseHandle(f);
    if (ok) return info.dwFileAttributes;
    return std::nullopt;
  }
  const DWORD code = GetLastError();
  if (code != ERROR_SHARING_VIOLATION && code != ERROR_ACCESS_DENIED) return std::nullopt;
  const DWORD a = GetFileAttributesW(wide.c_str());
  if (a == INVALID_FILE_ATTRIBUTES) return std::nullopt;
  return a;
}

bool is_dir(std::string_view path) {
  const auto a = attributes(path);
  return a && (*a & FILE_ATTRIBUTE_DIRECTORY) != 0;
}

bool is_file(std::string_view path) {
  const auto a = attributes(path);
  return a && (*a & FILE_ATTRIBUTE_DIRECTORY) == 0;
}

std::expected<std::string, std::string> current_exe() {
  std::wstring buf(512, L'\0');
  for (;;) {
    SetLastError(0);
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n == 0) return std::unexpected(os_error(GetLastError()));
    if (n < buf.size()) return wtf8_of(std::wstring_view(buf.data(), n));
    buf.resize(buf.size() * 2);
  }
}

std::optional<std::string> current_dir() {
  const DWORD n = GetCurrentDirectoryW(0, nullptr);
  if (n == 0) return std::nullopt;
  std::wstring buf(n, L'\0');
  const DWORD got = GetCurrentDirectoryW(n, buf.data());
  if (got == 0 || got >= n) return std::nullopt;
  return wtf8_of(std::wstring_view(buf.data(), got));
}

std::optional<std::string> env(std::string_view name) {
  const std::wstring wname = wide_of(name);
  SetLastError(0);
  const DWORD n = GetEnvironmentVariableW(wname.c_str(), nullptr, 0);
  if (n == 0) {
    if (GetLastError() == ERROR_ENVVAR_NOT_FOUND) return std::nullopt;
    return std::string();
  }
  std::wstring buf(n, L'\0');
  const DWORD got = GetEnvironmentVariableW(wname.c_str(), buf.data(), n);
  if (got >= n) return std::nullopt;
  return wtf8_of(std::wstring_view(buf.data(), got));
}

void log_line(bool warn, std::string_view text) {
  log_text(warn ? Level::Warn : Level::Info, "larp_gpu::shader_replace", text);
}

void log_debug_line(std::string_view text) { log_text(Level::Debug, "larp_gpu::shader_replace", text); }

std::pair<std::optional<u32>, bool> nvidia_shadow_info() {
  host::Host* h = host::host_if_initialized();
  if (h == nullptr) return {std::nullopt, false};
  const std::optional<u32> version = h->nvidia_driver_version();
  const bool blackwell = h->is_nvidia_blackwell();
  return {version, blackwell};
}
#endif

std::expected<std::string, std::string> read_text(std::string_view path) {
#ifdef _WIN32
  const std::wstring wide = wide_of(path);
  HANDLE f = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                         OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (f == INVALID_HANDLE_VALUE) return std::unexpected(os_error(GetLastError()));
  std::string text;
  char buf[65536];
  for (;;) {
    DWORD got = 0;
    if (!ReadFile(f, buf, sizeof buf, &got, nullptr)) {
      const DWORD code = GetLastError();
      CloseHandle(f);
      return std::unexpected(os_error(code));
    }
    if (got == 0) break;
    text.append(buf, got);
  }
  CloseHandle(f);
  if (!valid_utf8(text)) return std::unexpected(std::string("stream did not contain valid UTF-8"));
  return text;
#else
  (void)path;
  return std::unexpected(std::string("unsupported"));
#endif
}

}  // namespace

ReplaceCalls real_replace_calls() noexcept {
  ReplaceCalls c;
  c.read_text = &read_text;
  c.nvidia_shadow_info = [] { return std::pair<std::optional<u32>, bool>{std::nullopt, false}; };
#ifdef _WIN32
  c.read_dir = &read_dir;
  c.is_dir = &is_dir;
  c.is_file = &is_file;
  c.read = &read_bytes;
  c.current_exe = &current_exe;
  c.current_dir = &current_dir;
  c.env = &env;
  c.log = &log_line;
  c.log_debug = &log_debug_line;
  c.nvidia_shadow_info = &nvidia_shadow_info;
#endif
  return c;
}

}  // namespace larp::gpu::shader_replace
