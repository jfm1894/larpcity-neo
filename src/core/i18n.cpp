// larp-core i18n.rs over the English catalogue (see i18n.h).
#include "larp/core/i18n.h"

#include <algorithm>
#include <iterator>
#include <limits>

namespace larp::i18n {

namespace {

struct Message {
  std::string_view key;
  std::string_view text;
};

// Catalog::messages of English: sorted by the key's bytes (build.rs's BTreeMap), so the lookup is a binary search as
// the Rust's binary_search_by_key.
constexpr Message kEnglish[] = {
#include "i18n_english.inc"
};

// Catalog::message.
std::optional<std::string_view> message(std::string_view key) noexcept {
  const auto at = std::lower_bound(std::begin(kEnglish), std::end(kEnglish), key,
                                   [](const Message& m, std::string_view k) { return m.key < k; });
  if (at == std::end(kEnglish) || at->key != key) return std::nullopt;
  return at->text;
}

// str::parse::<usize>: an optional '+', then one or more ASCII digits, no overflow.
std::optional<usize> parse_usize(std::string_view s) noexcept {
  if (!s.empty() && s.front() == '+') s.remove_prefix(1);
  if (s.empty()) return std::nullopt;
  usize v = 0;
  for (const char c : s) {
    if (c < '0' || c > '9') return std::nullopt;
    const usize d = static_cast<usize>(c - '0');
    if (v > (std::numeric_limits<usize>::max() - d) / 10) return std::nullopt;
    v = v * 10 + d;
  }
  return v;
}

}  // namespace

std::string_view language() noexcept { return "en"; }

// lookup_in(current_catalog(), key): the selected catalogue is English, and so is the fallback.
std::optional<std::string_view> lookup(std::string_view key) noexcept { return message(key); }

std::string_view text(std::string_view key) noexcept { return lookup(key).value_or(key); }

std::string format_template(std::string_view message, std::span<const std::string> args) {
  std::string out;
  out.reserve(message.size());
  for (usize open = message.find('{'); open != std::string_view::npos; open = message.find('{')) {
    out += message.substr(0, open);
    const std::string_view rest = message.substr(open + 1);
    const usize close = rest.find('}');
    std::optional<usize> index;
    if (close != std::string_view::npos) index = parse_usize(rest.substr(0, close));
    if (index && *index < args.size()) {
      out += args[*index];
      message = rest.substr(close + 1);
    } else {
      out += '{';
      message = rest;
    }
  }
  out += message;
  return out;
}

std::string format(std::string_view key, std::span<const std::string> args) {
  return format_template(text(key), args);
}

usize english_messages() noexcept { return std::size(kEnglish); }

std::string_view english_key(usize i) noexcept { return i < std::size(kEnglish) ? kEnglish[i].key : std::string_view{}; }

}  // namespace larp::i18n
