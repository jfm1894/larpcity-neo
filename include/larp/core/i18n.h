// larp-core i18n.rs (06c7b857; the release patches leave it as it was) as far as the GPU layer uses it (SWITCH-ON gap
// G11; gpu-host-g11): lookup, text, format, format_template and language over the English catalogue.
//
// The Rust picks the language only in larp.exe's main (initialize) and in larp-hle's settings (set_language). The C++
// program links neither into its GPU layer, so the Rust layer it runs today never leaves CATALOGS[ENGLISH]: its texts
// are English whatever the system or --lang asks for. This port keeps that: the one catalogue is locales/en.json of
// the release (488 messages, i18n_english.inc), language() is "en", and the selection (find_index, select_index,
// initialize, set_language, the system's languages) and the other ten catalogues are not ported. char_width and
// display_width are overlay.h's (gpu::overlay::detail).
//
// gpu/i18n_wiring.h's fill_i18n_hooks() gives these to the GPU modules' i18n entries.
#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "larp/core/base.h"

namespace larp::i18n {

// The variable that names the language in the Rust (LANGUAGE); read by nothing here.
inline constexpr std::string_view kLanguageVariable = "LARP_LANGUAGE";

// The selected language's tag: always "en".
[[nodiscard]] std::string_view language() noexcept;

// The text of `key` (the selected catalogue, then English); none for a key English does not have.
[[nodiscard]] std::optional<std::string_view> lookup(std::string_view key) noexcept;

// The text of `key`, or `key` itself.
[[nodiscard]] std::string_view text(std::string_view key) noexcept;

// `message` with each `{n}` (n as Rust's usize::from_str reads it: digits, a leading '+' allowed) that names one of
// `args` replaced by it; any other brace stays as it is.
[[nodiscard]] std::string format_template(std::string_view message, std::span<const std::string> args);

// format_template(text(key), args).
[[nodiscard]] std::string format(std::string_view key, std::span<const std::string> args);

// The English catalogue's size and its i-th key in order (for the tests and refdiff; i < english_messages()).
[[nodiscard]] usize english_messages() noexcept;
[[nodiscard]] std::string_view english_key(usize i) noexcept;

}  // namespace larp::i18n
