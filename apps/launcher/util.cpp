#include "util.h"

#include <windows.h>

#include <algorithm>
#include <format>
#include <system_error>

namespace larp::launcher {

std::string utf8(std::wstring_view text) {
  if (text.empty()) return {};
  const int n = WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0, nullptr, nullptr);
  if (n <= 0) return {};
  std::string out(static_cast<usize>(n), '\0');
  WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), n, nullptr, nullptr);
  return out;
}

std::wstring wide(std::string_view text) {
  if (text.empty()) return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
  if (n <= 0) return {};
  std::wstring out(static_cast<usize>(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), n);
  return out;
}

std::string utf8(const Path& path) { return utf8(std::wstring_view(path.native())); }

std::string_view trim(std::string_view text) noexcept {
  const auto blank = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
  while (!text.empty() && blank(text.front())) text.remove_prefix(1);
  while (!text.empty() && blank(text.back())) text.remove_suffix(1);
  return text;
}

std::string lower(std::string_view text) {
  std::string out(text);
  for (char& c : out)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  return out;
}

bool same_text(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (usize i = 0; i < a.size(); ++i) {
    char x = a[i];
    char y = b[i];
    if (x >= 'A' && x <= 'Z') x = static_cast<char>(x - 'A' + 'a');
    if (y >= 'A' && y <= 'Z') y = static_cast<char>(y - 'A' + 'a');
    if (x != y) return false;
  }
  return true;
}

std::vector<std::string_view> lines_of(std::string_view text) {
  std::vector<std::string_view> out;
  while (!text.empty()) {
    const usize end = text.find('\n');
    std::string_view line = text.substr(0, end);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    out.push_back(line);
    if (end == std::string_view::npos) break;
    text.remove_prefix(end + 1);
  }
  return out;
}

std::string_view without_bom(std::string_view text) noexcept {
  if (text.starts_with("\xEF\xBB\xBF")) text.remove_prefix(3);
  return text;
}

namespace {

std::string last_error_text(std::string_view what, const Path& file) {
  return std::format("{} {}: Windows error {}", what, utf8(file), GetLastError());
}

}  // namespace

Result<std::string> read_file(const Path& file, u64 most) {
  const HANDLE handle = CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                    nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (handle == INVALID_HANDLE_VALUE) return fail(last_error_text("could not open", file));
  LARGE_INTEGER size{};
  if (GetFileSizeEx(handle, &size) == 0 || static_cast<u64>(size.QuadPart) > most) {
    CloseHandle(handle);
    return fail(std::format("{} is too large to read", utf8(file)));
  }
  std::string out(static_cast<usize>(size.QuadPart), '\0');
  usize at = 0;
  while (at < out.size()) {
    DWORD got = 0;
    const DWORD want = static_cast<DWORD>(std::min<usize>(out.size() - at, 1u << 20));
    if (ReadFile(handle, out.data() + at, want, &got, nullptr) == 0) {
      CloseHandle(handle);
      return fail(last_error_text("could not read", file));
    }
    if (got == 0) break;
    at += got;
  }
  CloseHandle(handle);
  out.resize(at);
  return out;
}

Result<void> write_file(const Path& file, std::string_view bytes) {
  Path beside = file;
  beside += L".tmp";
  const HANDLE handle =
      CreateFileW(beside.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (handle == INVALID_HANDLE_VALUE) return fail(last_error_text("could not write", beside));
  usize at = 0;
  bool ok = true;
  while (ok && at < bytes.size()) {
    DWORD put = 0;
    const DWORD want = static_cast<DWORD>(std::min<usize>(bytes.size() - at, 1u << 20));
    ok = WriteFile(handle, bytes.data() + at, want, &put, nullptr) != 0 && put != 0;
    at += put;
  }
  ok = ok && FlushFileBuffers(handle) != 0;
  CloseHandle(handle);
  if (!ok) {
    std::string text = last_error_text("could not write", beside);
    DeleteFileW(beside.c_str());
    return fail(std::move(text));
  }
  if (MoveFileExW(beside.c_str(), file.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) == 0) {
    std::string text = last_error_text("could not replace", file);
    DeleteFileW(beside.c_str());
    return fail(std::move(text));
  }
  return {};
}

Result<void> backup_file(const Path& file) {
  if (!is_file(file)) return {};
  Path copy = file;
  copy += L".bak";
  if (CopyFileW(file.c_str(), copy.c_str(), FALSE) == 0) return fail(last_error_text("could not make the backup", copy));
  return {};
}

bool is_file(const Path& path) noexcept {
  const DWORD a = GetFileAttributesW(path.c_str());
  return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY) == 0;
}

bool is_folder(const Path& path) noexcept {
  const DWORD a = GetFileAttributesW(path.c_str());
  return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY) != 0;
}

bool is_empty_folder(const Path& path) noexcept {
  if (!is_folder(path)) return true;
  std::error_code ec;
  std::filesystem::directory_iterator it(path, ec);
  if (ec) return true;
  return it == std::filesystem::directory_iterator();
}

bool same_folder(const Path& a, const Path& b) noexcept {
  if (a.empty() || b.empty()) return false;
  std::error_code ec;
  const bool same = std::filesystem::equivalent(a, b, ec);
  return same && !ec;
}

std::optional<Path> find_folder_with(const Path& picked, const Path& inside, int depth, const Path& except) {
  if (picked.empty() || inside.empty()) return std::nullopt;
  if (is_file(picked / inside)) return picked;
  for (Path up = picked.parent_path(); !up.empty(); up = up.parent_path()) {
    if (is_file(up / inside)) return up;
    if (up == up.parent_path()) break;  // a drive's root
  }
  constexpr usize kMostFolders = 4096;
  usize looked = 0;
  std::vector<Path> level{picked};
  for (int d = 0; d < depth && !level.empty(); ++d) {
    std::vector<Path> next;
    for (const Path& folder : level) {
      std::vector<Path> subs;
      std::error_code ec;
      for (std::filesystem::directory_iterator it(folder, std::filesystem::directory_options::skip_permission_denied, ec),
           end;
           !ec && it != end; it.increment(ec)) {
        std::error_code kind;
        if (it->is_directory(kind) && !kind) subs.push_back(it->path());
      }
      std::sort(subs.begin(), subs.end());
      for (const Path& sub : subs) {
        if (++looked > kMostFolders) return std::nullopt;
        if (same_folder(sub, except)) continue;
        if (is_file(sub / inside)) return sub;
        next.push_back(sub);
      }
    }
    level = std::move(next);
  }
  return std::nullopt;
}

std::string size_text(u64 bytes) {
  if (bytes >= (u64{1} << 30)) return std::format("{:.1f} GB", static_cast<double>(bytes) / (1u << 30));
  if (bytes >= (u64{1} << 20)) return std::format("{} MB", bytes >> 20);
  return std::format("{} KB", (bytes + 1023) >> 10);
}

}  // namespace larp::launcher
