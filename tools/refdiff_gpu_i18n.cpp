// refdiff gpu-i18n: core/i18n.h (gpu-host-g11) against larp-core i18n.rs with the language never selected, as the
// GPU layer runs it in this program; the same driver as the Rust's (seed 0x4057_060b): lookup and text of English
// keys, keys with pieces added, cut or upper-cased, and keys made of pieces; format of those keys and of English keys
// whose text has places, with 0 to 4 arguments; format_template of templates made of braces, numbers ('+', '-',
// leading zeros, usize's largest and one past it), names and text; language.
#include <cstdio>
#include <cstdlib>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "larp/core/i18n.h"

using namespace larp;

namespace {

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

constexpr std::string_view kPieces[20] = {
    "a", "z", "0", "9", ".", "_", "-", "{", "}", "+", " ", "\xC3\xA9", "\xE8\xAE\xBE", "status", "perf", "\n", "\\", "Z",
    "label", "\xF0\x9F\x98\x80",
};
constexpr std::string_view kTPieces[26] = {
    "{0}", "{1}", "{2}", "{3}", "{4}", "{+0}", "{-0}", "{}", "{name}", "{", "}", "{{1}}", "{18446744073709551615}",
    "{18446744073709551616}", "{ 1}", "{1 }", "{00}", "{+}", "abc", " ", "\xC3\xA9", "\xE8\xAE\xBE\xE7\xBD\xAE", "{0",
    "1}", "+", "{++1}",
};

std::string esc(std::string_view s) {
  std::string o;
  o.reserve(s.size());
  for (const char c : s) {
    if (c == '\\') o += "\\\\";
    else if (c == '\n') o += "\\n";
    else if (c == '\r') o += "\\r";
    else o += c;
  }
  return o;
}

std::string opt(std::optional<std::string_view> s) { return s ? "some[" + esc(*s) + "]" : std::string("none"); }

std::string pieces(Mix& m, u32 max) {
  std::string s;
  for (u32 i = 0, n = m.below(max + 1); i < n; ++i) s += kPieces[m.below(20)];
  return s;
}

std::string_view english_key(Mix& m) { return i18n::english_key(m.below(static_cast<u32>(i18n::english_messages()))); }

std::string some_key(Mix& m) {
  switch (m.below(6)) {
    case 0:
    case 1: return std::string(english_key(m));
    case 2: {
      std::string k(english_key(m));
      return k + pieces(m, 2);
    }
    case 3: {
      std::string p = pieces(m, 2);
      return p + std::string(english_key(m));
    }
    case 4: {
      const std::string_view k = english_key(m);
      const usize cut = m.below(static_cast<u32>(k.size()) + 1);
      if (m.below(2) == 0) return std::string(k.substr(0, cut));
      std::string u(k);
      for (char& c : u)
        if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
      return u;
    }
    default: return pieces(m, 6);
  }
}

std::string_view placed_key(Mix& m) {
  const usize n = i18n::english_messages();
  const usize at = m.below(static_cast<u32>(n));
  for (usize i = 0; i < n; ++i) {
    const std::string_view k = i18n::english_key((at + i) % n);
    if (i18n::text(k).find('{') != std::string_view::npos) return k;
  }
  std::abort();
}

std::vector<std::string> some_args(Mix& m) {
  std::vector<std::string> a;
  for (u32 i = 0, n = m.below(5); i < n; ++i) {
    if (m.below(3) == 0) {
      const u64 v = m.next();
      a.push_back(std::to_string(v >> m.below(64)));
    } else {
      a.push_back(pieces(m, 4));
    }
  }
  return a;
}

std::string shown(const std::vector<std::string>& a) {
  std::string s;
  for (usize i = 0; i < a.size(); ++i) {
    if (i) s += '|';
    s += esc(a[i]);
  }
  return s;
}

void one_case(Mix& m, u64 c, std::string& out) {
  switch (m.below(6)) {
    case 0: {
      const std::string k = some_key(m);
      out += std::format("{} lookup {} = {}\n", c, esc(k), opt(i18n::lookup(k)));
      break;
    }
    case 1: {
      const std::string k = some_key(m);
      out += std::format("{} text {} = {}\n", c, esc(k), esc(i18n::text(k)));
      break;
    }
    case 2:
    case 3: {
      const std::string k = m.below(2) == 0 ? some_key(m) : std::string(placed_key(m));
      const std::vector<std::string> a = some_args(m);
      const std::string r = i18n::format(k, a);
      out += std::format("{} format {} [{}] = {}\n", c, esc(k), shown(a), esc(r));
      break;
    }
    case 4: {
      std::string t;
      for (u32 i = 0, n = m.below(9); i < n; ++i) t += kTPieces[m.below(26)];
      const std::vector<std::string> a = some_args(m);
      const std::string r = i18n::format_template(t, a);
      out += std::format("{} template {} [{}] = {}\n", c, esc(t), shown(a), esc(r));
      break;
    }
    default: out += std::format("{} language = {}\n", c, i18n::language()); break;
  }
}

}  // namespace

int gpu_i18n_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-i18n") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1000;
  Mix m{0x4057'060b};
  std::string out;
  for (u64 c = 0; c < n; ++c) {
    one_case(m, c, out);
    std::fwrite(out.data(), 1, out.size(), stdout);
    out.clear();
  }
  return 0;
}
