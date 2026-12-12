// shader::sources() and the scoped Rust texts, checked from the tree (Neo patch upstream/0109, larp-shader
// tests/sources_completeness.rs): every file the library is built from is registered once, so a file added
// without an entry cannot change a translation while the translator's identity stays; the data tables of the
// rules by hash are the only files left out (by_hash::rules_for keys each program on what of them applies). And
// third_party/larp-scoped holds the eight Rust texts by_hash::scoped_digests() was made from, and nothing else.
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/core/hash.h"
#include "larp/shader/emit/by_hash.h"
#include "larp/shader/emit/emit.h"

using namespace larp;
namespace fs = std::filesystem;

namespace {

std::string bytes_of(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// Every file of `dirs` (under the tree) with one of the extensions, as (path from the tree with `/`, bytes).
std::vector<std::pair<std::string, std::string>> files(const fs::path& root, std::initializer_list<const char*> dirs,
                                                       std::initializer_list<const char*> extensions) {
  std::vector<std::pair<std::string, std::string>> out;
  for (const char* dir : dirs) {
    for (const auto& e : fs::recursive_directory_iterator(root / dir)) {
      if (!e.is_regular_file()) continue;
      const std::string ext = e.path().extension().string();
      if (std::ranges::none_of(extensions, [&](const char* x) { return ext == x; })) continue;
      out.emplace_back(fs::relative(e.path(), root).generic_string(), bytes_of(e.path()));
    }
  }
  std::ranges::sort(out);
  return out;
}

// sources_completeness.rs `check` (its message, empty if none): `found` must be exactly `registered`, as a multiset of contents; the first
// file whose bytes no entry has is named.
std::string unregistered(const std::vector<std::pair<std::string, std::string>>& found,
                  std::vector<std::string_view> registered) {
  for (const auto& [path, text] : found) {
    const auto at = std::ranges::find(registered, std::string_view(text));
    if (at == registered.end()) return path + ": not registered in sources()";
    registered.erase(at);
  }
  if (!registered.empty()) return std::to_string(registered.size()) + " registered sources() entries match no file";
  return {};
}

bool exempt(const std::string& path) {
  return path == "src/shader/emit/by_hash_tables.inc" || path == "src/shader/emit/sites_table.inc";
}

}  // namespace

TEST(shader_sources_complete) {
  const fs::path root = LARP_SOURCE_ROOT;
  REQUIRE(!root.empty() && fs::exists(root / "src/shader"));
  auto found = files(root, {"src/shader", "include/larp/shader"}, {".cpp", ".h", ".inc"});
  std::erase_if(found, [](const auto& f) { return exempt(f.first); });
  std::vector<std::string_view> registered;
  for (const shader::Source& s : shader::sources()) registered.push_back(s.text);
  CHECK(unregistered(found, registered).empty());
  CHECK(found.size() == registered.size());
  // A file no entry has is named (nothing is written to the tree).
  auto more = found;
  more.emplace_back("src/shader/emit/added_later.cpp", "// a source added later\n");
  CHECK(unregistered(more, registered).find("src/shader/emit/added_later.cpp") != std::string::npos);
}

TEST(shader_scoped_texts) {
  const fs::path root = LARP_SOURCE_ROOT;
  REQUIRE(!root.empty());
  const fs::path src = root / "third_party/larp-scoped/crates/larp-shader/src";
  // by_hash.h's `Scoped` order (CMakeLists.txt LARP_SCOPED_FILES).
  const char* const names[] = {"emit/rayquery.rs",      "emit/sites/plan.rs", "emit/alike.rs",
                               "emit/own_bits.rs",      "emit/bitcode/pairs.rs", "emit/intersect.rs",
                               "emit/lower/perm.rs",    "emit/counted.rs"};
  const auto found = files(root / "third_party/larp-scoped", {"crates"}, {".rs"});
  CHECK(found.size() == std::size(names));
  for (usize i = 0; i < std::size(names); ++i) {
    const std::string text = bytes_of(src / names[i]);
    REQUIRE(!text.empty());
    CHECK(text.find('\r') == std::string::npos);
    const std::span<const u8> b(reinterpret_cast<const u8*>(text.data()), text.size());
    CHECK(blake3_256(b) == shader::emit::by_hash::scoped_digests()[i]);
  }
}
