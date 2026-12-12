// refdiff gpu-shader-replace-folder <n>: shader_replace.rs's folder (gpu/shader_replace.h, gpu-mods-d-2) against the
// Rust's lines (gpu-mods-d's harness, src/gpu_shader_replace_folder.rs: the items verbatim over a stand-in file system,
// environment and log, the release's own larp_shader and blake3). A case is one of: Path's parent/file_name/
// extension/join/equality on Windows paths " |P"; candidates/first_folder/other_sets/checkout_build_output " |S";
// folder() " |F"; read() of a generated folder (containers good and broken, declarations, interfaces, variant
// folders) " |R"; open()/identity()/missing_wide_variants()/folder_identity() " |O"; load() of one file " |L". The log's
// lines follow each case; the variants' warnings, whose order the Rust's HashMap leaves unspecified, sorted. Never two
// draws in one expression.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/shader_replace.h"
#include "larp/shader/emit/emit.h"

using namespace larp;
namespace sr = larp::gpu::shader_replace;
namespace wp = larp::gpu::shader_replace::wpath;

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

Mix g_mix{0};
u32 r(u32 n) { return g_mix.below(n); }

std::string g_said;
template <class... T>
void say(std::format_string<T...> f, T&&... args) {
  g_said += std::format(f, std::forward<T>(args)...);
}

// ---- The stand-in file system: nodes by path ('/' read as '\').
struct Node {
  int kind = 0;  // 0 folder, 1 file, 2 unreadable file
  std::vector<u8> bytes;
  std::vector<std::string> kids;
  bool denied = false;
};
std::map<std::string, Node> g_fs;
std::optional<std::string> g_env;
std::optional<std::string> g_exe;
std::optional<std::string> g_cwd;
std::vector<std::string> g_log;

std::string norm(std::string_view p) {
  std::string s(p);
  std::replace(s.begin(), s.end(), '/', '\\');
  return s;
}
Node* node(std::string_view p) {
  const auto at = g_fs.find(norm(p));
  return at == g_fs.end() ? nullptr : &at->second;
}
void mkdir(const std::string& p) {
  if (node(p) == nullptr) g_fs[norm(p)] = Node{};
}
// A kid of folder `dir` (made when missing).
Node* add(const std::string& dir, const std::string& name, int kind) {
  mkdir(dir);
  const std::string p = wp::join(dir, name);
  if (node(p) != nullptr) return nullptr;
  node(dir)->kids.push_back(name);
  Node& n = g_fs[norm(p)];
  n.kind = kind;
  return &n;
}

std::expected<std::vector<std::string>, std::string> fs_read_dir(std::string_view dir) {
  const Node* n = node(dir);
  if (n == nullptr || n->kind != 0) return std::unexpected(std::string("missing (os error 3)"));
  if (n->denied) return std::unexpected(std::string("denied (os error 5)"));
  return n->kids;
}
bool fs_is_dir(std::string_view p) {
  const Node* n = node(p);
  return n != nullptr && n->kind == 0;
}
bool fs_is_file(std::string_view p) {
  const Node* n = node(p);
  return n != nullptr && n->kind != 0;
}
std::expected<std::vector<u8>, sr::ReplaceCalls::ReadError> fs_read(std::string_view p) {
  const Node* n = node(p);
  if (n == nullptr || n->kind == 0) return std::unexpected(sr::ReplaceCalls::ReadError{"NotFound", "missing (os error 2)"});
  if (n->kind == 2) return std::unexpected(sr::ReplaceCalls::ReadError{"PermissionDenied", "denied (os error 5)"});
  return n->bytes;
}
// Whether `s` is UTF-8 (String::from_utf8).
bool utf8(std::string_view s) {
  usize i = 0;
  while (i < s.size()) {
    const auto c = static_cast<u8>(s[i]);
    usize k = 0;
    if (c < 0x80) k = 0;
    else if (c >= 0xC2 && c <= 0xDF) k = 1;
    else if (c >= 0xE0 && c <= 0xEF) k = 2;
    else if (c >= 0xF0 && c <= 0xF4) k = 3;
    else return false;
    if (i + k >= s.size() && k > 0) return false;
    for (usize j = 1; j <= k; ++j) {
      if ((static_cast<u8>(s[i + j]) & 0xC0) != 0x80) return false;
    }
    if (k == 2 && c == 0xED && static_cast<u8>(s[i + 1]) >= 0xA0) return false;
    if (k == 2 && c == 0xE0 && static_cast<u8>(s[i + 1]) < 0xA0) return false;
    i += k + 1;
  }
  return true;
}
std::expected<std::string, std::string> fs_read_text(std::string_view p) {
  auto b = fs_read(p);
  if (!b) return std::unexpected(b.error().text);
  std::string s(b->begin(), b->end());
  if (!utf8(s)) return std::unexpected(std::string("stream did not contain valid UTF-8"));
  return s;
}
std::expected<std::string, std::string> fs_exe() {
  if (!g_exe) return std::unexpected(std::string("no exe (os error 1)"));
  return *g_exe;
}
std::optional<std::string> fs_cwd() { return g_cwd; }
std::optional<std::string> fs_env(std::string_view) { return g_env; }
void fs_log(bool warn, std::string_view text) { g_log.push_back(std::string(warn ? "W:" : "I:") + std::string(text)); }

// ---- The cases' data.
constexpr std::array<std::string_view, 13> kDirs{
    "C:\\games\\larp\\shader-replace", "C:/games/larp/shader-replace/", "\\\\?\\C:\\games\\sr", "\\\\server\\share\\sr",
    "\\\\server", "rel\\sr", ".\\sr", "C:", "C:sr", "\\\\?\\UNC\\srv\\sh\\sr", "\\\\.\\dev\\sr", "C:\\a\\..\\sr\\.",
    "\\\\?\\C:\\a\\.\\..\\sr"};
constexpr std::array<std::string_view, 12> kExes{"C:\\x\\target\\release\\larp.exe",
                                                 "C:\\x\\TARGET\\debug\\larp.exe",
                                                 "C:\\x\\target\\x86_64\\release\\larp.exe",
                                                 "C:\\larp.exe",
                                                 "larp.exe",
                                                 "\\\\?\\C:\\p\\bin\\larp.exe",
                                                 "C:\\p\\bin\\",
                                                 "C:",
                                                 "\\\\server\\share\\larp.exe",
                                                 "C:\\p\\.\\bin\\larp.exe\\.",
                                                 "/p/target/r/larp.exe",
                                                 "\\\\?\\UNC\\s\\h\\target\\r\\x.exe"};
constexpr std::array<std::string_view, 7> kMore{"", "\\", "//server/share/a/b", "\\\\?\\C:", "c:\\A\\b.tar.gz",
                                                "\\\\?\\x\\y\\..", "a\\.\\b\\\\"};
constexpr std::array<std::string_view, 5> kRels{"shader-replace", "nvidia-od/heap-2097152", "..\\x", ".\\y", "a"};
constexpr std::array<std::string_view, 3> kCwds{"C:\\x", "C:\\y\\", "\\\\?\\C:\\x"};
constexpr std::array<std::string_view, 8> kEnvs{"0", " off ", "C:\\elsewhere", "   ", "NONE", "\xED\xA0\x80" "bad",
                                                " C:\\games\\larp\\shader-replace ", "C:\\x\\target\\shader-replace"};
constexpr std::array<std::string_view, 7> kHashes{"0123456789abcdef", "fedcba9876543210", "00000000deadbeef",
                                                  "0123456789abcdef", "fedcba9876543210", "0123456789ABCDEF",
                                                  "0123"};
constexpr std::array<std::string_view, 5> kStageNames{"vertex", "pixel", "compute", "mesh", "geometry"};
constexpr std::array<u32, 5> kStageKinds{1, 0, 5, 13, 2};
constexpr std::array<std::string_view, 6> kSufs{".dxil", ".dxil", ".views", ".interface", ".hlsl", ".DXIL"};
constexpr std::array<std::string_view, 8> kMisc{"README.md", "x.hlsl", ".views", "a.b.c.dxil", "\xED\xA0\x80x.dxil",
                                                "heap-2097152", "nvidia-od", "Shader.HLSL"};
constexpr std::array<u32, 3> kOtherKinds{2, 99, 0};
constexpr std::array<std::string_view, 7> kViews{"0 2 8\n", "1 3 16 positions\nheap\n", "heap\n", "x y z\n",
                                                 "0 2 8\n0 3 16\n", "# none\n", "\xff\n"};
constexpr std::array<std::string_view, 5> kIfaces{"user 4 group-base\n", "strides\nsampler 0 1 2 3 4\n", "bogus\n",
                                                  "sampler 1 0 0 0 0\n", "strides\n"};
constexpr std::array<u32, 10> kRecKinds{1, 2, 3, 4, 5, 6, 7, 8, 9, 16};
constexpr std::array<u32, 6> kStrides{16, 24, 24, 16, 8, 12};
constexpr std::array<u32, 3> kInfos{0, 24, 52};
constexpr std::array<std::string_view, 3> kSubs{"heap-2097152", "nvidia-od", "nvidia-od\\heap-2097152"};

std::array<u64, 24> g_count{};

void put32(std::vector<u8>& v, u32 x) {
  for (int i = 0; i < 4; ++i) v.push_back(static_cast<u8>(x >> (8 * i)));
}
void set32(std::vector<u8>& v, usize at, u32 x) {
  for (usize i = 0; i < 4; ++i) v[at + i] = static_cast<u8>(x >> (8 * i));
}
void put4(std::vector<u8>& v, std::string_view s) { v.insert(v.end(), s.begin(), s.begin() + 4); }

std::vector<u8> dxil_part(u32 kind, u32 broken) {
  std::vector<u8> p;
  put32(p, (kind << 16) | 0x66);
  put32(p, broken == 1 ? 3 : 8);
  put4(p, broken == 2 ? "DXIX" : "DXIL");
  put32(p, 0x106);
  put32(p, 16);
  put32(p, broken == 4 ? 64 : 8);
  put4(p, broken == 3 ? "XC\xC0\xDE" : "BC\xC0\xDE");
  put32(p, 0);
  return p;
}

std::vector<u8> psv_part(bool cut) {
  std::vector<u8> p;
  const u32 info = kInfos[r(3)];
  const u32 count = r(4);
  const u32 stride = kStrides[r(6)];
  put32(p, info);
  p.resize(p.size() + info, 0);
  put32(p, count);
  put32(p, stride);
  for (u32 i = 0; i < count; ++i) {
    std::array<u32, 5> w{};
    w[0] = kRecKinds[r(10)];
    w[1] = r(3);
    w[2] = r(10);
    const u32 up = r(3);
    w[3] = w[2] + up;
    const u32 k2 = r(2);
    w[4] = k2 == 0 ? 16 : 4;
    std::vector<u8> rec(stride, 0);
    for (usize k = 0; k < 5; ++k) {
      if (4 * k + 4 <= stride) set32(rec, 4 * k, w[k]);
    }
    p.insert(p.end(), rec.begin(), rec.end());
  }
  if (cut) {
    const u32 c = r(6) + 1;
    p.resize(p.size() > c ? p.size() - c : 0);
  }
  return p;
}

std::vector<u8> gen_container(u32 kind) {
  const u32 form = r(20);
  std::vector<u8> out;
  if (form == 0) {
    const u32 n = r(40);
    for (u32 i = 0; i < n; ++i) out.push_back(static_cast<u8>(r(256)));
    return out;
  }
  if (form == 1) {
    put4(out, "DXBC");
    out.resize(20, 0);
    return out;
  }
  std::vector<std::pair<std::string_view, std::vector<u8>>> parts;
  const u32 stat = r(3);
  if (stat == 0) parts.emplace_back("STAT", std::vector<u8>{1, 2, 3, 4});
  if (form != 2) {
    const u32 broken = form == 3 ? r(4) + 1 : 0;
    parts.emplace_back("DXIL", dxil_part(kind, broken));
  }
  if (form != 4) parts.emplace_back("PSV0", psv_part(form == 5));
  if (form == 6) parts.emplace_back("RTS0", std::vector<u8>{0, 0, 0, 0});
  put4(out, "DXBC");
  out.resize(20, 0);
  put32(out, 1);
  put32(out, 0);
  put32(out, static_cast<u32>(parts.size()));
  usize at = 32 + 4 * parts.size();
  for (const auto& [f, body] : parts) {
    put32(out, form == 10 ? 0x7000 : static_cast<u32>(at));
    at += 8 + body.size();
  }
  for (const auto& [f, body] : parts) {
    put4(out, f);
    put32(out, static_cast<u32>(body.size()));
    out.insert(out.end(), body.begin(), body.end());
  }
  set32(out, 24, static_cast<u32>(form == 9 ? out.size() + 4 : out.size()));
  if (form == 7 || form == 11) {
    const auto d = shader::emit::container_digest(out);
    std::copy(d.begin(), d.end(), out.begin() + 4);
  }
  if (form == 8) {
    const u32 extra = r(8) + 1;
    out.resize(out.size() + extra, 0);
  }
  return out;
}

std::string gen_name() {
  const u32 k = r(10);
  if (k >= 7) return std::string(kMisc[r(8)]);
  const u32 h = r(7);
  const u32 s = r(5);
  const u32 x = r(6);
  return std::format("{}.{}{}", kHashes[h], kStageNames[s], kSufs[x]);
}

// A file `name` in `dir` with contents by its name.
void gen_file(const std::string& dir, const std::string& name) {
  std::vector<u8> bytes;
  const auto ends = [&](std::string_view s) { return name.ends_with(s); };
  if (ends(".dxil") || ends(".DXIL")) {
    u32 kind = 0;
    for (usize i = 0; i < kStageNames.size(); ++i) {
      if (name.find(std::format(".{}.", kStageNames[i])) != std::string::npos) kind = kStageKinds[i];
    }
    const u32 other = r(8);
    if (other == 0) kind = kOtherKinds[r(3)];
    bytes = gen_container(kind);
  } else if (ends(".views")) {
    const std::string_view t = kViews[r(7)];
    bytes.assign(t.begin(), t.end());
  } else if (ends(".interface")) {
    const std::string_view t = kIfaces[r(5)];
    bytes.assign(t.begin(), t.end());
  } else {
    bytes.assign(name.begin(), name.end());
  }
  const u32 bad = r(12);
  Node* n = add(dir, name, bad == 0 ? 2 : 1);
  if (n != nullptr) n->bytes = std::move(bytes);
}

void gen_folder(const std::string& d) {
  const u32 missing = r(10);
  if (missing == 0) return;
  mkdir(d);
  const u32 denied = r(12);
  if (denied == 0) node(d)->denied = true;
  const u32 n = r(8);
  std::vector<std::string> dxils;
  for (u32 i = 0; i < n; ++i) {
    const std::string name = gen_name();
    const u32 as_dir = r(10);
    if (as_dir == 0) {
      if (add(d, name, 0) != nullptr) mkdir(wp::join(d, name));
      continue;
    }
    gen_file(d, name);
    if (name.ends_with(".dxil")) dxils.push_back(name);
  }
  for (usize i = 0; i < dxils.size(); ++i) {
    const std::string base = dxils[i].substr(0, dxils[i].size() - 5);
    const u32 v = r(3);
    if (v == 0) gen_file(d, base + ".views");
    const u32 f = r(4);
    if (f == 0) gen_file(d, base + ".interface");
  }
  for (const std::string_view sub : kSubs) {
    const u32 made = r(2);
    if (made != 0) continue;
    const std::string at = wp::join(d, sub);
    if (sub == "nvidia-od\\heap-2097152") add(wp::join(d, "nvidia-od"), "heap-2097152", 0);
    else add(d, std::string(sub), 0);
    mkdir(at);
    for (const std::string& name : dxils) {
      const u32 put = r(3);
      if (put != 0) gen_file(at, name);
    }
    const u32 broken = r(8);
    if (broken == 0 && !dxils.empty()) {
      const Node* there = node(wp::join(at, dxils[0]));
      if (there == nullptr) {
        Node* b = add(at, dxils[0], 1);
        if (b != nullptr) b->bytes = {1, 2, 3};
      }
    }
  }
}

std::string hex(const std::array<u8, 32>& h) {
  std::string s;
  for (const u8 b : h) s += std::format("{:02x}", b);
  return s;
}

std::string iface_text(const std::optional<sr::Interface>& i) {
  if (!i) return "-";
  std::string s = std::format("g{}s{}", i->group_base ? std::to_string(*i->group_base) : std::string("-"),
                              i->strides ? 1 : 0);
  for (const auto& [w, c] : i->samplers) s += std::format(",{:x}:{:x}:{:x}:{:x}{}", w[0], w[1], w[2], w[3], c ? "c" : "");
  return s;
}

std::string file_text(const sr::File& f) {
  std::string b;
  for (const sr::Binding& x : f.bindings) b += std::format("{}{};", sr::binding_text(x), x.structure ? "S" : "");
  std::string s = std::format("{}|{}|{}|{}|{}|{}|{}|{:016x}", wp::display(f.path), f.bytes.size(), f.digest_set ? 1 : 0,
                              b, sr::views_text(f.views), f.heap ? 1 : 0, iface_text(f.interface), sr::fnv1(f.bytes));
  s += f.wide ? std::format(" w[{}]", file_text(*f.wide)) : std::string(" w-");
  s += f.od ? std::format(" o[{}]", file_text(*f.od)) : std::string(" o-");
  return s;
}

bool variant_line(const std::string& l) {
  return l.starts_with("W:wide shader") || l.starts_with("W:-Od shader") || l.starts_with("W:-Od wide shader");
}

void say_log() {
  std::vector<std::string> lines = g_log;
  usize i = 0;
  while (i < lines.size()) {
    if (!variant_line(lines[i])) {
      ++i;
      continue;
    }
    usize j = i;
    while (j < lines.size() && variant_line(lines[j])) ++j;
    std::sort(lines.begin() + static_cast<std::ptrdiff_t>(i), lines.begin() + static_cast<std::ptrdiff_t>(j));
    i = j;
  }
  for (const std::string& l : lines) say(" [{}]", wp::display(l));
}

std::string opt(const std::optional<std::string_view>& v) { return v ? wp::display(*v) : std::string("-"); }
std::string opt(const std::optional<std::string>& v) { return v ? wp::display(*v) : std::string("-"); }

std::string list(const std::vector<std::string>& v) {
  std::string s;
  for (const std::string& x : v) s += wp::display(x) + ",";
  return s;
}

std::string_view pick_path() {
  const u32 k = r(static_cast<u32>(kDirs.size() + kExes.size() + kMore.size()));
  if (k < kDirs.size()) return kDirs[k];
  if (k < kDirs.size() + kExes.size()) return kExes[k - kDirs.size()];
  return kMore[k - kDirs.size() - kExes.size()];
}

// Folders for candidates of `at` and a working directory, as op S makes them.
std::optional<std::string> gen_sets(const std::vector<std::string>& looked) {
  for (const std::string& d : looked) {
    const u32 m = r(2);
    if (m == 0) mkdir(d);
  }
  const u32 c = r(4);
  if (c == 3) return std::nullopt;
  const std::string cwd(kCwds[c]);
  const u32 toml = r(2);
  const u32 built = r(2);
  if (toml == 0) {
    Node* n = add(cwd, "Cargo.toml", 1);
    if (n != nullptr) n->bytes = {0x5b};
  }
  if (built == 0) mkdir(wp::join(wp::join(cwd, "target"), "shader-replace"));
  return cwd;
}

void say_read(const std::expected<sr::ReadFiles, std::string>& got) {
  if (!got) {
    say(" E:{}", got.error());
    ++g_count[6];
    return;
  }
  ++g_count[7];
  say(" n={}", got->size());
  usize nowide = 0;
  for (const auto& [k, f] : *got) {
    say(" {}.{}:{}", k.first, k.second, file_text(f));
    nowide += f.wide ? 0 : 1;
    g_count[8] += f.digest_set ? 1 : 0;
    g_count[9] += f.wide ? 1 : 0;
    g_count[10] += f.od ? 1 : 0;
    g_count[11] += f.views.empty() ? 0 : 1;
    g_count[12] += f.interface ? 1 : 0;
    g_count[13] += f.bindings.empty() ? 0 : 1;
  }
  say(" nowide={}", nowide);
}

void one_case() {
  g_fs.clear();
  g_log.clear();
  g_env.reset();
  g_exe.reset();
  g_cwd.reset();
  const u32 op = r(8);
  ++g_count[op];
  if (op == 0) {
    const std::string_view p = pick_path();
    const std::string_view q = pick_path();
    const std::string_view rel = kRels[r(5)];
    const auto par = wp::parent(p);
    const std::string j = wp::join(p, rel);
    say(" |P{} p={} pp={} f={} e={} j={} jf={} same={}{} {}", wp::display(p), opt(par),
        par ? opt(wp::parent(*par)) : std::string("-"), opt(wp::file_name(p)), opt(wp::extension(p)), wp::display(j),
        opt(wp::file_name(j)), wp::same(p, q) ? 1 : 0, wp::same(p, j) ? 1 : 0, wp::display(q));
  } else if (op == 1) {
    const std::string_view exe = kExes[r(static_cast<u32>(kExes.size()))];
    const std::string at(wp::parent(exe).value_or("."));
    const std::vector<std::string> looked = sr::candidates(at);
    const auto cwd = gen_sets(looked);
    const auto first = sr::first_folder(looked);
    const std::string taken = first ? *first : looked[0];
    const auto others = sr::other_sets(taken, looked, cwd ? std::optional<std::string_view>(*cwd) : std::nullopt);
    const auto built = cwd ? sr::checkout_build_output(*cwd) : std::nullopt;
    say(" |S{} c={} f={} o={} b={}", wp::display(at), list(looked), opt(first), list(others), opt(built));
  } else if (op == 2) {
    const u32 e = r(9);
    if (e > 0) g_env = std::string(kEnvs[e - 1]);
    const u32 ee = r(8);
    if (ee != 0) g_exe = std::string(kExes[r(static_cast<u32>(kExes.size()))]);
    if (g_exe) g_cwd = gen_sets(sr::candidates(wp::parent(*g_exe).value_or(".")));
    const auto f = sr::folder();
    if (f) ++g_count[14];
    else ++g_count[15];
    say(" |F{} off={} named={}", f ? wp::display(*f) : "E:" + f.error(), sr::switched_off() ? 1 : 0,
        g_env ? opt(sr::named_folder(*g_env)) : std::string("-"));
  } else if (op <= 5) {
    const std::string d(kDirs[r(static_cast<u32>(kDirs.size()))]);
    gen_folder(d);
    const auto got = sr::read(d);
    say(" |R{}", wp::display(d));
    say_read(got);
    if (got) {
      std::vector<sr::ReadFiles::key_type> keys;
      for (const auto& [k, f] : *got) keys.push_back(k);
      sr::ReadFiles copy;
      for (const auto& k : keys) copy.emplace(k, sr::File{});
      std::string ks;
      for (const auto& [k, f] : sr::compact(std::move(copy))) ks += std::format("{:x}.{},", k.first, k.second);
      say(" k={}", ks);
    }
  } else if (op == 6) {
    const u32 e = r(9);
    if (e > 0) g_env = std::string(kEnvs[e - 1]);
    g_exe = std::string(kExes[r(static_cast<u32>(kExes.size()))]);
    const std::vector<std::string> looked = sr::candidates(wp::parent(*g_exe).value_or("."));
    for (const std::string& d : looked) {
      const u32 m = r(3);
      if (m == 0) gen_folder(d);
    }
    sr::detail::forget_folder_for_tests();
    const std::string before = hex(sr::identity());
    const auto o = sr::open();
    if (o) ++g_count[16];
    else ++g_count[17];
    say(" |O{} {} {} {} m={} fi={}", before, o ? std::string("ok") : "E:" + o.error(), hex(sr::identity()),
        sr::switched_off() ? 1 : 0, sr::missing_wide_variants(), hex(sr::folder_identity(looked[0])));
  } else {
    const std::string d(kDirs[r(static_cast<u32>(kDirs.size()))]);
    const std::string name = gen_name();
    gen_file(d, name);
    const auto got = sr::load(wp::join(d, name));
    if (got) {
      ++g_count[18];
      say(" |L{}.{}:{}", got->first.first, got->first.second, file_text(got->second));
    } else {
      ++g_count[19];
      say(" |LE:{}", got.error());
    }
  }
  say_log();
}

}  // namespace

int gpu_shader_replace_folder_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-shader-replace-folder") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  const sr::ReplaceCalls saved = sr::replace_calls();
  sr::ReplaceCalls c;
  c.read_text = &fs_read_text;
  c.read_dir = &fs_read_dir;
  c.is_dir = &fs_is_dir;
  c.is_file = &fs_is_file;
  c.read = &fs_read;
  c.current_exe = &fs_exe;
  c.current_dir = &fs_cwd;
  c.env = &fs_env;
  c.log = &fs_log;
  sr::set_replace_calls(c);
  g_mix = Mix{0xf01d'e125};
  for (u64 i = 0; i < n; ++i) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(i), g_said.c_str());
  }
  sr::set_replace_calls(saved);
  sr::detail::forget_folder_for_tests();
  std::fprintf(stderr, "case mix (P S F R R R O L, read err/ok, digest set, wide, od, views, iface, bindings, folder ok/err, open ok/err, load ok/err):");
  for (usize i = 0; i < 20; ++i) std::fprintf(stderr, " %llu", static_cast<unsigned long long>(g_count[i]));
  std::fprintf(stderr, "\n");
  return 0;
}
