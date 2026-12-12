// LarpCity Neo's launcher: texts, files and small helpers every part uses. No exceptions: what can fail
// answers std::expected with a sentence for the player.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace larp::launcher {

using Path = std::filesystem::path;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using usize = std::size_t;

template <class T>
using Result = std::expected<T, std::string>;
[[nodiscard]] inline std::unexpected<std::string> fail(std::string text) {
  return std::unexpected<std::string>(std::move(text));
}

// UTF-8 and UTF-16, both ways; a broken sequence becomes U+FFFD.
[[nodiscard]] std::string utf8(std::wstring_view text);
[[nodiscard]] std::wstring wide(std::string_view text);
[[nodiscard]] std::string utf8(const Path& path);
[[nodiscard]] inline std::string utf8(const std::wstring& text) { return utf8(std::wstring_view(text)); }
[[nodiscard]] inline std::string utf8(const wchar_t* text) { return utf8(std::wstring_view(text)); }

// Without blanks, tabs, carriage returns and line feeds at both ends.
[[nodiscard]] std::string_view trim(std::string_view text) noexcept;
// ASCII letters in lower case; every other byte as it is.
[[nodiscard]] std::string lower(std::string_view text);
[[nodiscard]] bool same_text(std::string_view a, std::string_view b) noexcept;
// The lines of a text, without their ends (\n or \r\n).
[[nodiscard]] std::vector<std::string_view> lines_of(std::string_view text);
// A text without a UTF-8 signature at its start.
[[nodiscard]] std::string_view without_bom(std::string_view text) noexcept;

// A whole file (at most `most` bytes: a larger one is refused).
[[nodiscard]] Result<std::string> read_file(const Path& file, u64 most = 16u << 20);
// Writes beside the file and renames over it, so a file is never left half written.
[[nodiscard]] Result<void> write_file(const Path& file, std::string_view bytes);
// A copy of `file` as `<file>.bak` (replacing an older one). Nothing when the file is not there.
[[nodiscard]] Result<void> backup_file(const Path& file);

[[nodiscard]] bool is_file(const Path& path) noexcept;
[[nodiscard]] bool is_folder(const Path& path) noexcept;
// No folder, or one with nothing in it.
[[nodiscard]] bool is_empty_folder(const Path& path) noexcept;
// Whether two paths name the same folder (as Windows sees it: case, `..`, links).
[[nodiscard]] bool same_folder(const Path& a, const Path& b) noexcept;

// The folder that has `inside` (a file, as bin\larp.exe) in it, from a folder the player picked that may be
// one level off: the folder picked itself, else a folder above it (a folder inside the one meant was picked),
// else a folder in it, up to `depth` levels down, nearest and then first by name (the folder above the one
// meant was picked). `except` and what is in it are passed over below the folder picked. At most a few
// thousand folders are looked into. None when there is none.
[[nodiscard]] std::optional<Path> find_folder_with(const Path& picked, const Path& inside, int depth = 1,
                                                   const Path& except = {});

// 12.3 GB, 512 MB, 14 KB.
[[nodiscard]] std::string size_text(u64 bytes);

}  // namespace larp::launcher
