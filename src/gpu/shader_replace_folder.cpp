// shader_replace.rs's folder (gpu-mods-d-2): where it is looked for, its reading (the containers' checks, the
// declarations beside them, the variant folders), what identifies it, open(). See gpu/shader_replace.h. Every outside
// call is a ReplaceCalls entry (shader_replace_win.cpp's real ones).
#include <algorithm>
#include <atomic>
#include <cctype>
#include <format>
#include <mutex>

#include "larp/core/hash.h"
#include "larp/gpu/shader_replace.h"
#include "larp/shader/emit/emit.h"

namespace larp::gpu::shader_replace {

// ---- Rust's Path on Windows.

namespace wpath {

namespace {

enum class Pk : u8 { Verbatim, VerbatimUnc, VerbatimDisk, DeviceNs, Unc, Disk };

struct Prefix {
  Pk kind{};
  std::string_view a;  // Verbatim/DeviceNS's name, the server
  std::string_view b;  // the share
  u8 drive = 0;        // a disk's letter, upper case
  [[nodiscard]] usize len() const noexcept {
    switch (kind) {
      case Pk::Verbatim: return 4 + a.size();
      case Pk::VerbatimUnc: return 8 + a.size() + (b.empty() ? 0 : 1 + b.size());
      case Pk::VerbatimDisk: return 6;
      case Pk::Unc: return 2 + a.size() + (b.empty() ? 0 : 1 + b.size());
      case Pk::DeviceNs: return 4 + a.size();
      case Pk::Disk: return 2;
    }
    return 0;
  }
  [[nodiscard]] bool verbatim() const noexcept {
    return kind == Pk::Verbatim || kind == Pk::VerbatimUnc || kind == Pk::VerbatimDisk;
  }
  friend bool operator==(const Prefix& x, const Prefix& y) noexcept {
    return x.kind == y.kind && x.a == y.a && x.b == y.b && x.drive == y.drive;
  }
};

bool sep(char c) noexcept { return c == '/' || c == '\\'; }

std::optional<u8> drive_of(std::string_view p) noexcept {
  if (p.size() >= 2 && std::isalpha(static_cast<unsigned char>(p[0])) && p[1] == ':' &&
      static_cast<unsigned char>(p[0]) < 0x80) {
    return static_cast<u8>(std::toupper(static_cast<unsigned char>(p[0])));
  }
  return std::nullopt;
}

std::optional<u8> drive_exact(std::string_view p) noexcept {
  if (p.size() <= 2 || p[2] == '\\') return drive_of(p);
  return std::nullopt;
}

// parse_next_component: the component before the first separator and what follows it.
std::pair<std::string_view, std::string_view> next_component(std::string_view p, bool verbatim) noexcept {
  for (usize i = 0; i < p.size(); ++i) {
    if (verbatim ? p[i] == '\\' : sep(p[i])) return {p.substr(0, i), p.substr(i + 1)};
  }
  return {p, {}};
}

std::optional<Prefix> parse_prefix(std::string_view p) noexcept {
  // The first eight bytes with '/' as '\'.
  std::string n(p.substr(0, 8));
  for (char& c : n) {
    if (c == '/') c = '\\';
  }
  const std::string_view nv(n);
  if (nv.starts_with("\\\\")) {
    const bool slash4 = p.substr(0, 4).find('/') != std::string_view::npos;
    if (nv.substr(2).starts_with("?\\") && !slash4) {
      if (nv.substr(4).starts_with("UNC\\")) {
        const auto [server, rest] = next_component(p.substr(8), true);
        const auto [share, more] = next_component(rest, true);
        (void)more;
        return Prefix{Pk::VerbatimUnc, server, share, 0};
      }
      const std::string_view rest = p.substr(4);
      if (const auto d = drive_exact(rest)) return Prefix{Pk::VerbatimDisk, {}, {}, *d};
      return Prefix{Pk::Verbatim, next_component(rest, true).first, {}, 0};
    }
    if (nv.substr(2).starts_with(".\\")) return Prefix{Pk::DeviceNs, next_component(p.substr(4), false).first, {}, 0};
    const auto [server, rest] = next_component(p.substr(2), false);
    const auto [share, more] = next_component(rest, false);
    (void)more;
    if (!server.empty() && !share.empty()) return Prefix{Pk::Unc, server, share, 0};
    return std::nullopt;
  }
  if (const auto d = drive_of(p)) return Prefix{Pk::Disk, {}, {}, *d};
  return std::nullopt;
}

enum class Ck : u8 { Prefix, Root, Cur, Parent, Normal };
struct Comp {
  Ck kind{};
  std::string_view text;  // the bytes as the path has them (Root: "\")
  std::optional<Prefix> prefix;
  friend bool operator==(const Comp& x, const Comp& y) noexcept {
    if (x.kind != y.kind) return false;
    if (x.kind == Ck::Prefix) return x.prefix == y.prefix;
    if (x.kind == Ck::Normal) return x.text == y.text;
    return true;
  }
};

// Components, iterated from the back (next_back), with as_path.
struct Comps {
  std::string_view path;  // what is left
  std::optional<Prefix> prefix;
  bool physical_root = false;
  enum State : u8 { SPrefix, SStartDir, SBody, SDone } back = SBody;

  explicit Comps(std::string_view p) : path(p), prefix(parse_prefix(p)) {
    const std::string_view after = p.substr(std::min(prefix_len(), p.size()));
    physical_root = !after.empty() && sep(after[0]);
  }
  [[nodiscard]] usize prefix_len() const noexcept { return prefix ? prefix->len() : 0; }
  [[nodiscard]] bool verbatim() const noexcept { return prefix && prefix->verbatim(); }
  [[nodiscard]] bool is_sep(char c) const noexcept { return verbatim() ? c == '\\' : sep(c); }
  [[nodiscard]] bool has_root() const noexcept { return physical_root || (prefix && prefix->kind != Pk::Disk); }
  [[nodiscard]] bool include_cur_dir() const noexcept {
    if (has_root()) return false;
    const std::string_view rest = path.substr(std::min(prefix_len(), path.size()));
    if (rest.empty() || rest[0] != '.') return false;
    return rest.size() == 1 || is_sep(rest[1]);
  }
  [[nodiscard]] usize len_before_body() const noexcept {
    return prefix_len() + (physical_root ? 1 : 0) + (include_cur_dir() ? 1 : 0);
  }
  [[nodiscard]] std::optional<Comp> single(std::string_view c) const noexcept {
    if (c == ".") return verbatim() ? std::optional<Comp>(Comp{Ck::Cur, c, {}}) : std::nullopt;
    if (c == "..") return Comp{Ck::Parent, c, {}};
    if (c.empty()) return std::nullopt;
    return Comp{Ck::Normal, c, {}};
  }
  [[nodiscard]] std::pair<usize, std::optional<Comp>> next_component_back() const noexcept {
    const usize start = len_before_body();
    const std::string_view body = path.substr(std::min(start, path.size()));
    for (usize i = body.size(); i > 0; --i) {
      if (is_sep(body[i - 1])) {
        const std::string_view c = body.substr(i);
        return {c.size() + 1, single(c)};
      }
    }
    return {body.size(), single(body)};
  }
  void trim_right() noexcept {
    while (path.size() > len_before_body()) {
      const auto [size, comp] = next_component_back();
      if (comp) return;
      path.remove_suffix(size);
    }
  }
  std::optional<Comp> next_back() noexcept {
    while (back != SDone) {
      if (back == SBody) {
        if (path.size() > len_before_body()) {
          const auto [size, comp] = next_component_back();
          path.remove_suffix(size);
          if (comp) return comp;
        } else {
          back = SStartDir;
        }
      } else if (back == SStartDir) {
        back = SPrefix;
        if (physical_root) {
          path.remove_suffix(1);
          return Comp{Ck::Root, "\\", {}};
        }
        if (prefix) {
          if (prefix->kind != Pk::Disk && !prefix->verbatim()) return Comp{Ck::Root, "\\", {}};
        } else if (include_cur_dir()) {
          path.remove_suffix(1);
          return Comp{Ck::Cur, ".", {}};
        }
      } else {
        back = SDone;
        if (prefix_len() > 0) return Comp{Ck::Prefix, path.substr(0, prefix_len()), prefix};
      }
    }
    return std::nullopt;
  }
  // as_path after next_back: the body's trailing separators and empty components left out.
  [[nodiscard]] std::string_view as_path() const noexcept {
    Comps c = *this;
    if (c.back == SBody) c.trim_right();
    return c.path;
  }
};

std::vector<Comp> components(std::string_view p) {
  Comps c(p);
  std::vector<Comp> out;
  while (auto x = c.next_back()) out.push_back(*x);
  std::reverse(out.begin(), out.end());
  return out;
}

}  // namespace

std::optional<std::string_view> parent(std::string_view p) {
  Comps c(p);
  const auto last = c.next_back();
  if (last && (last->kind == Ck::Normal || last->kind == Ck::Cur || last->kind == Ck::Parent)) return c.as_path();
  return std::nullopt;
}

std::optional<std::string_view> file_name(std::string_view p) {
  Comps c(p);
  const auto last = c.next_back();
  if (last && last->kind == Ck::Normal) return last->text;
  return std::nullopt;
}

std::optional<std::string_view> extension(std::string_view p) {
  const auto name = file_name(p);
  if (!name || *name == "..") return std::nullopt;
  const usize dot = name->rfind('.');
  if (dot == std::string_view::npos || dot == 0) return std::nullopt;
  return name->substr(dot + 1);
}

std::string join(std::string_view p, std::string_view rel) {
  Comps c(p);
  bool need_sep = !p.empty() && !sep(p.back());
  if (c.prefix && c.prefix_len() == p.size() && c.prefix->kind == Pk::Disk) need_sep = false;
  if (c.verbatim() && !rel.empty()) {
    std::vector<Comp> buf = components(p);
    for (const Comp& x : components(rel)) {
      if (x.kind == Ck::Root) {
        buf.resize(std::min<usize>(buf.size(), 1));
        buf.push_back(x);
      } else if (x.kind == Ck::Cur) {
      } else if (x.kind == Ck::Parent) {
        if (!buf.empty() && buf.back().kind == Ck::Normal) buf.pop_back();
      } else {
        buf.push_back(x);
      }
    }
    std::string res;
    bool need = false;
    for (const Comp& x : buf) {
      if (need && x.kind != Ck::Root) res += '\\';
      res += x.text;
      if (x.kind == Ck::Root) need = false;
      else if (x.kind == Ck::Prefix) need = x.prefix->kind != Pk::Disk && x.prefix->len() > 0;
      else need = true;
    }
    return res;
  }
  std::string out(p);
  if (need_sep) out += '\\';
  out += rel;
  return out;
}

bool same(std::string_view a, std::string_view b) { return components(a) == components(b); }

bool is_str(std::string_view p) noexcept {
  for (usize i = 0; i + 1 < p.size(); ++i) {
    if (static_cast<u8>(p[i]) == 0xED && static_cast<u8>(p[i + 1]) >= 0xA0) return false;
  }
  return true;
}

std::string display(std::string_view p) {
  std::string out;
  out.reserve(p.size());
  for (usize i = 0; i < p.size(); ++i) {
    if (i + 2 < p.size() && static_cast<u8>(p[i]) == 0xED && static_cast<u8>(p[i + 1]) >= 0xA0) {
      out += "\xEF\xBF\xBD";
      i += 2;
    } else {
      out += p[i];
    }
  }
  return out;
}

}  // namespace wpath

// ---- The folder.

namespace {

std::atomic<u64> g_refused{0};

std::mutex g_folder_mutex;
std::optional<std::expected<Files, std::string>> g_folder;
std::optional<std::array<u8, 32>> g_read_identity;

void info(std::string_view text) { replace_calls().log(false, text); }
void warn(std::string_view text) { replace_calls().log(true, text); }

bool ieq_ascii(std::string_view a, std::string_view b) noexcept {
  return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
           return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y));
         });
}

// Rust's Debug of a ShaderKind.
std::string kind_debug(shader::ShaderKind k) {
  static constexpr std::array<std::string_view, 16> kNames{
      "Pixel",        "Vertex",   "Geometry",   "Hull", "Domain",   "Compute", "Library",       "RayGeneration",
      "Intersection", "AnyHit",   "ClosestHit", "Miss", "Callable", "Mesh",    "Amplification", "Node"};
  const auto raw = static_cast<u16>(k);
  if (raw < kNames.size()) return std::string(kNames[raw]);
  return std::format("Unknown({})", raw);
}

std::string joined(const std::vector<std::string>& paths) {
  std::string out;
  for (usize i = 0; i < paths.size(); ++i) {
    if (i > 0) out += ", ";
    out += wpath::display(paths[i]);
  }
  return out;
}

// load_variant: the file at `path` (when there is one) with the portable file's views and interface.
std::unique_ptr<File> load_variant(std::string_view path, const File& base, std::string_view label, u64& refused) {
  if (!replace_calls().is_file(path)) return nullptr;
  auto loaded = load(path);
  if (!loaded) {
    ++refused;
    warn(std::format("{} shader replacement refused: {} file={}", label, loaded.error(), wpath::display(path)));
    return nullptr;
  }
  auto v = std::make_unique<File>(std::move(loaded->second));
  v->views = base.views;
  v->interface = base.interface;
  v->heap = base.heap;
  return v;
}

// attach_variants: a variant inherits the portable file's interface and structure views.
void attach_variants(std::string_view dir, ReadFiles& files, u64& refused) {
  for (auto& [key, file] : files) {
    const std::string fname(*wpath::file_name(file.path));
    file.wide = load_variant(wpath::join(wpath::join(dir, "heap-2097152"), fname), file, "wide", refused);
    if (auto od = load_variant(wpath::join(wpath::join(dir, "nvidia-od"), fname), file, "-Od", refused)) {
      od->wide = load_variant(wpath::join(wpath::join(wpath::join(dir, "nvidia-od"), "heap-2097152"), fname), file,
                              "-Od wide", refused);
      file.od = std::move(od);
    }
  }
}

}  // namespace

std::vector<std::string> candidates(std::string_view at) {
  std::vector<std::string> out;
  const auto par = wpath::parent(at);
  std::optional<std::string_view> up;
  if (par) {
    const auto n = wpath::file_name(*par);
    if (n && ieq_ascii(*n, "target")) up = par;
  }
  std::optional<std::string_view> grand;
  if (par) grand = wpath::parent(*par);
  out.push_back(wpath::join(at, "shader-replace"));
  if (up) out.push_back(wpath::join(*up, "shader-replace"));
  if (grand) out.push_back(wpath::join(*grand, "shader-replace"));
  return out;
}

std::optional<std::string> first_folder(std::span<const std::string> looked) {
  for (const std::string& d : looked) {
    if (replace_calls().is_dir(d)) return d;
  }
  return std::nullopt;
}

std::vector<std::string> other_sets(std::string_view taken, std::span<const std::string> looked,
                                    std::optional<std::string_view> cwd) {
  std::vector<std::string> others;
  for (const std::string& d : looked) {
    if (!wpath::same(d, taken) && replace_calls().is_dir(d)) others.push_back(d);
  }
  if (cwd) {
    if (auto built = checkout_build_output(*cwd)) {
      const bool known = std::any_of(others.begin(), others.end(), [&](const std::string& o) {
        return wpath::same(o, *built);
      });
      if (!wpath::same(*built, taken) && !known) others.push_back(std::move(*built));
    }
  }
  return others;
}

std::optional<std::string> checkout_build_output(std::string_view cwd) {
  std::string built = wpath::join(wpath::join(cwd, "target"), "shader-replace");
  if (replace_calls().is_file(wpath::join(cwd, "Cargo.toml")) && replace_calls().is_dir(built)) return built;
  return std::nullopt;
}

std::optional<std::string> named_folder(std::string_view value) {
  if (!wpath::is_str(value)) return std::string(value);
  const std::string_view t = detail::trim_text(value);
  if (t.empty()) return std::nullopt;
  return std::string(t);
}

bool switched_off() {
  const auto v = replace_calls().env("LARP_SHADER_REPLACE");
  return v && wpath::is_str(*v) && off_value(*v);
}

std::expected<std::string, std::string> folder() {
  if (const auto v = replace_calls().env("LARP_SHADER_REPLACE")) {
    if (auto dir = named_folder(*v)) return std::move(*dir);
  }
  const auto exe = replace_calls().current_exe();
  if (!exe) {
    return std::unexpected(
        std::format("no replacement shaders: the executable's folder is not known ({})", exe.error()));
  }
  const std::string_view at = wpath::parent(*exe).value_or(".");
  const std::vector<std::string> looked = candidates(at);
  auto taken = first_folder(looked);
  if (!taken) {
    return std::unexpected(std::format(
        "no replacement shaders: none of these folders exists: {} (LARP_SHADER_REPLACE=<folder> names another)",
        joined(looked)));
  }
  info(std::format("shader replacements: the folder taken folder={}", wpath::display(*taken)));
  const auto cwd = replace_calls().current_dir();
  const auto others =
      other_sets(*taken, looked, cwd ? std::optional<std::string_view>(*cwd) : std::nullopt);
  if (!others.empty()) {
    info(std::format("shader replacements: these other sets exist and are not the one taken folders={}",
                     joined(others)));
  }
  return std::move(*taken);
}

std::vector<std::string> file_names(std::span<const std::string> paths) {
  std::vector<std::string> out;
  for (const std::string& p : paths) {
    const auto n = wpath::file_name(p);
    if (n && wpath::is_str(*n)) out.emplace_back(*n);
  }
  return out;
}

std::expected<std::vector<Binding>, std::string> bindings(const shader::Container& c) {
  const shader::Part* part = c.part(shader::fourcc::kPsv0);
  if (part == nullptr) return std::unexpected(std::string("no PSV0 part: its bindings cannot be checked"));
  const std::span<const u8> psv = part->data;
  const auto word = [&](usize at) -> std::expected<u32, std::string> {
    if (at > psv.size() || psv.size() - at < 4) return std::unexpected(std::string("a PSV0 part cut short"));
    return static_cast<u32>(psv[at]) | (static_cast<u32>(psv[at + 1]) << 8) | (static_cast<u32>(psv[at + 2]) << 16) |
           (static_cast<u32>(psv[at + 3]) << 24);
  };
  const auto info_size = word(0);
  if (!info_size) return std::unexpected(info_size.error());
  const usize inf = *info_size;
  const auto count = word(4 + inf);
  if (!count) return std::unexpected(count.error());
  if (*count == 0) return std::vector<Binding>{};
  const auto stride = word(8 + inf);
  if (!stride) return std::unexpected(stride.error());
  if (*stride < 16) return std::unexpected(std::format("PSV0 resource records of {} bytes", *stride));
  std::vector<Binding> out;
  for (usize i = 0; i < *count; ++i) {
    const usize at = 12 + inf + i * *stride;
    const auto kind = word(at);
    if (!kind) return std::unexpected(kind.error());
    const auto space = word(at + 4);
    if (!space) return std::unexpected(space.error());
    const auto lower = word(at + 8);
    if (!lower) return std::unexpected(lower.error());
    const auto upper = word(at + 12);
    if (!upper) return std::unexpected(upper.error());
    bool structure = false;
    if (*stride >= 24) {
      const auto k = word(at + 16);
      if (!k) return std::unexpected(k.error());
      structure = *k == kKindStructure;
    }
    out.push_back(Binding{*kind, *space, *lower, *upper, structure});
  }
  return out;
}

std::expected<std::pair<std::pair<std::string, std::string_view>, File>, std::string> load(std::string_view path) {
  const auto fname = wpath::file_name(path);
  const std::string_view name = fname && wpath::is_str(*fname) ? *fname : std::string_view();
  const auto k = key(name, ".dxil");
  if (!k) {
    return std::unexpected(std::string(
        "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.dxil (or .views, a declaration)"));
  }
  auto read_bytes = replace_calls().read(path);
  if (!read_bytes) return std::unexpected(std::format("unreadable: {}", read_bytes.error().text));
  std::vector<u8> bytes = std::move(*read_bytes);
  const auto c = shader::Container::parse(bytes);
  if (!c) return std::unexpected(std::format("its container does not parse ({})", c.error().message()));
  if (c->size != bytes.size()) return std::unexpected(std::format("{} bytes, its container {}", bytes.size(), c->size));
  const shader::Part* dxil = c->part(shader::fourcc::kDxil);
  if (dxil == nullptr) return std::unexpected(std::string("a container without a DXIL part"));
  const auto program = shader::DxilProgram::parse(dxil->data);
  if (!program) return std::unexpected(std::format("its DXIL part does not parse: {}", program.error().message()));
  if (program->kind != k->kind) return std::unexpected(std::format("a {} program, named {}", kind_debug(program->kind), k->stage));
  if (c->part(shader::fourcc::kRts0) != nullptr) {
    return std::unexpected(
        std::string("it has a root signature of its own (RTS0); the host's is made from the translation"));
  }
  auto b = bindings(*c);
  if (!b) return std::unexpected(std::move(b.error()));
  const std::array<u8, 16> digest = shader::emit::container_digest(bytes);
  const bool digest_set = !std::equal(digest.begin(), digest.end(), bytes.begin() + 4);
  if (digest_set) std::copy(digest.begin(), digest.end(), bytes.begin() + 4);
  File file;
  file.path = std::string(path);
  file.bytes = std::move(bytes);
  file.digest_set = digest_set;
  file.bindings = std::move(*b);
  return std::pair{std::pair{std::move(k->hash), k->stage}, std::move(file)};
}

std::expected<ReadFiles, std::string> read(std::string_view dir) {
  ReadFiles files;
  u64 refused = 0;
  const auto entries = replace_calls().read_dir(dir);
  if (!entries) {
    return std::unexpected(
        std::format("the replacement shaders' folder {} cannot be read: {}", wpath::display(dir), entries.error()));
  }
  std::vector<std::string> names_sorted = *entries;
  std::sort(names_sorted.begin(), names_sorted.end());
  std::vector<std::string> paths;
  for (const std::string& n : names_sorted) {
    std::string p = wpath::join(dir, n);
    if (replace_calls().is_file(p)) paths.push_back(std::move(p));
  }
  const std::vector<std::string> names = file_names(paths);
  std::vector<std::string> declarations, interfaces, containers;
  for (std::string& p : paths) {
    const auto e = wpath::extension(p);
    if (e && *e == "views") declarations.push_back(std::move(p));
    else if (e && *e == "interface") interfaces.push_back(std::move(p));
    else containers.push_back(std::move(p));
  }
  for (const std::string& path : containers) {
    auto loaded = load(path);
    if (loaded) {
      files.insert_or_assign(std::move(loaded->first), std::move(loaded->second));
    } else {
      ++refused;
      warn(std::format("shader replacement refused: {}; the translation is used file={}", loaded.error(),
                       wpath::display(path)));
    }
  }
  const auto name_of = [](std::string_view path) {
    const auto n = wpath::file_name(path);
    return n && wpath::is_str(*n) ? *n : std::string_view();
  };
  for (const std::string& path : declarations) {
    std::optional<std::string> why;
    const auto k = key(name_of(path), ".views");
    if (!k) {
      why = "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.views";
    } else {
      const std::pair<std::string, std::string_view> fk{k->hash, k->stage};
      const auto at = files.find(fk);
      if (at == files.end()) {
        why = std::format("a declaration of structure views with no usable {}.{}.dxil beside it", fk.first, fk.second);
      } else {
        auto v = views(path);
        if (v) {
          at->second.views = std::move(v->views);
          at->second.heap = v->heap;
        } else {
          const std::string name = wpath::display(at->second.path);
          files.erase(at);
          why = std::format("{}; the replacement {} beside it is not used", v.error(), name);
        }
      }
    }
    if (why) {
      ++refused;
      warn(std::format("shader replacement refused: {}; the translation is used file={}", *why, wpath::display(path)));
    }
  }
  for (const std::string& path : interfaces) {
    std::optional<std::string> why;
    const auto k = key(name_of(path), ".interface");
    if (!k) {
      why = "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.interface";
    } else {
      const auto at = files.find(std::pair<std::string, std::string_view>{k->hash, k->stage});
      if (at == files.end()) {
        why = std::format("an interface with no usable {}.{}.dxil beside it", k->hash, k->stage);
      } else if (auto i = read_interface(path)) {
        at->second.interface = std::move(*i);
      } else {
        why = std::move(i.error());
      }
    }
    if (why) {
      ++refused;
      warn(std::format("shader replacement interface refused: {} file={}", *why, wpath::display(path)));
    }
  }
  attach_variants(dir, files, refused);
  g_refused.fetch_add(refused, std::memory_order_relaxed);
  usize with_views = 0;
  usize with_interface = 0;
  for (const auto& [k, f] : files) {
    with_views += f.views.empty() ? 0 : 1;
    with_interface += f.interface ? 1 : 0;
  }
  info(std::format("shader replacements: folder read folder={} usable={} with_structure_views={} with_interface={} "
                   "refused={}",
                   wpath::display(dir), files.size(), with_views, with_interface, refused));
  if (auto why = nothing_usable(files.size(), names)) {
    warn(std::format("shader replacements: {} folder={}", *why, wpath::display(dir)));
  }
  return files;
}

Files compact(ReadFiles files) {
  Files out;
  while (!files.empty()) {
    auto node = files.extract(files.begin());
    out.insert_or_assign(std::pair{*parse_hash(node.key().first), node.key().second}, std::move(node.mapped()));
  }
  return out;
}

std::array<u8, 32> folder_identity(std::string_view dir) {
  Blake3 hash;
  const auto part = [&](std::string_view bytes) {
    const u64 n = bytes.size();
    std::array<u8, 8> le{};
    for (usize i = 0; i < 8; ++i) le[i] = static_cast<u8>(n >> (8 * i));
    hash.update(le);
    hash.update(bytes.data(), bytes.size());
  };
  part(dir);
  for (const std::string_view sub : {"", "heap-2097152", "nvidia-od", "nvidia-od/heap-2097152"}) {
    const std::string at = sub.empty() ? std::string(dir) : wpath::join(dir, sub);
    const auto entries = replace_calls().read_dir(at);
    if (!entries) {
      part(std::format("{}: none", sub));
      continue;
    }
    std::vector<std::string> names;
    for (const std::string& n : *entries) {
      if (replace_calls().is_file(wpath::join(at, n))) names.push_back(n);
    }
    std::sort(names.begin(), names.end());
    part(std::format("{}: {}", sub, names.size()));
    for (const std::string& name : names) {
      part(name);
      const auto bytes = replace_calls().read(wpath::join(at, name));
      if (bytes) part(std::string_view(reinterpret_cast<const char*>(bytes->data()), bytes->size()));
      else part(std::format("unreadable: {}", bytes.error().kind));
    }
  }
  return hash.finish256();
}

std::expected<void, std::string> open() {
  const std::lock_guard lock(g_folder_mutex);
  if (!g_folder) {
    if (switched_off()) {
      info("shader replacements: off (LARP_SHADER_REPLACE=0), every shader is the translation's");
      g_folder.emplace(Files{});
    } else {
      auto dir = folder();
      if (!dir) {
        g_folder.emplace(std::unexpected(std::move(dir.error())));
      } else {
        // Before the files load: an edit while reading changes this, so it fails closed.
        if (!g_read_identity) g_read_identity = folder_identity(*dir);
        auto r = read(*dir);
        if (r) g_folder.emplace(compact(std::move(*r)));
        else g_folder.emplace(std::unexpected(std::move(r.error())));
      }
    }
  }
  if (*g_folder) return {};
  return std::unexpected(g_folder->error());
}

std::array<u8, 32> identity() {
  Blake3 hash;
  const u8 off = switched_off() ? 1 : 0;
  hash.update(&off, 1);
  const std::lock_guard lock(g_folder_mutex);
  if (!g_folder) {
    hash.update("unopened", 8);
  } else if (!*g_folder) {
    hash.update("unread", 6);
    hash.update(g_folder->error().data(), g_folder->error().size());
  } else {
    hash.update("read", 4);
    static constexpr std::array<u8, 32> kZero{};
    const std::array<u8, 32>& id = g_read_identity ? *g_read_identity : kZero;
    hash.update(id);
  }
  return hash.finish256();
}

usize missing_wide_variants() {
  const std::lock_guard lock(g_folder_mutex);
  if (!g_folder || !*g_folder) return 0;
  usize n = 0;
  for (const auto& [k, f] : **g_folder) n += f.wide ? 0 : 1;
  return n;
}

const Files& files() {
  // Set once by open() and never changed after (but by tests).
  LARP_ASSERT(g_folder && *g_folder);
  return **g_folder;
}

const File* entry(std::string_view hash, std::string_view stage) {
  const auto s = std::find_if(kStages.begin(), kStages.end(), [&](const Stage& x) { return x.name == stage; });
  if (s == kStages.end()) return nullptr;
  const auto h = parse_hash(hash);
  if (!h) return nullptr;
  const Files& f = files();
  const auto at = f.find(std::pair{*h, s->name});
  return at == f.end() ? nullptr : &at->second;
}

u64 refused_count() noexcept { return g_refused.load(std::memory_order_relaxed); }

namespace detail {
void forget_folder_for_tests() {
  const std::lock_guard lock(g_folder_mutex);
  g_folder.reset();
  g_read_identity.reset();
}

void count_refused() noexcept { g_refused.fetch_add(1, std::memory_order_relaxed); }

void set_files_for_tests(Files files) {
  const std::lock_guard lock(g_folder_mutex);
  g_folder.emplace(std::move(files));
  g_read_identity.reset();
}
}  // namespace detail

}  // namespace larp::gpu::shader_replace
