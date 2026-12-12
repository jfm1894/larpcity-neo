// core/i18n (gpu-host-g11): i18n.rs's own tests that apply to the English catalogue (templates; the catalogue sorted
// and unique, the places of its texts), lookup/text/format of known and unknown keys, language.
#include <array>
#include <string>
#include <string_view>

#include "check.h"
#include "larp/core/i18n.h"

using namespace larp;

TEST(core_i18n_templates) {
  const std::array<std::string, 2> two{"two", "1"};
  CHECK(i18n::format_template("{1} of {0} ({0} again)", two) == "1 of two (two again)");
  const std::array<std::string, 1> a{"a"};
  CHECK(i18n::format_template("missing {2}, named {name}, trailing {", a) == "missing {2}, named {name}, trailing {");
  // usize::from_str: a leading '+' and leading zeros are read, '-', spaces and overflow are not.
  CHECK(i18n::format_template("{+0}{00}{-0}{ 0}{18446744073709551616}{}", a) ==
        "aa{-0}{ 0}{18446744073709551616}{}");
  CHECK(i18n::format_template("{{0}}", a) == "{a}");
  CHECK(i18n::format_template("", a).empty());
}

TEST(core_i18n_catalogue_sorted_unique) {
  REQUIRE(i18n::english_messages() == 488);
  for (usize i = 1; i < i18n::english_messages(); ++i) CHECK(i18n::english_key(i - 1) < i18n::english_key(i));
  CHECK(i18n::english_key(i18n::english_messages()).empty());
}

TEST(core_i18n_lookup_text_format) {
  CHECK(i18n::language() == "en");
  REQUIRE(i18n::lookup("status.sharpen_off").has_value());
  CHECK(!i18n::lookup("status.sharpen_off")->empty());
  CHECK(!i18n::lookup("status.no_such_key").has_value());
  CHECK(!i18n::lookup("").has_value());
  CHECK(i18n::text("status.no_such_key") == "status.no_such_key");
  CHECK(i18n::text("look.color.navy") == "Navy");
  const std::array<std::string, 2> v{"7", "x"};
  CHECK(i18n::format("no.such {0}", v) == "no.such 7");
  for (usize i = 0; i < i18n::english_messages(); ++i) {
    const std::string_view k = i18n::english_key(i);
    REQUIRE(i18n::lookup(k).has_value());
    CHECK(i18n::text(k) == *i18n::lookup(k));
    // No English text is empty: the hooks that read an empty answer as none lose nothing.
    CHECK(!i18n::text(k).empty());
  }
}
