// shader_replace.rs's declarations' side (gpu-mods-d-1). See gpu/shader_replace.h. The real calls are
// shader_replace_win.cpp's.
#include "larp/gpu/shader_replace.h"

#include <algorithm>
#include <format>

namespace larp::gpu::shader_replace {

namespace {

ReplaceCalls g_calls = real_replace_calls();

// Rust's char::is_whitespace (Unicode White_Space).
bool is_ws(u32 c) noexcept {
  return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
         c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

// The char at byte `at` of UTF-8 text `s` and its length in bytes.
std::pair<u32, usize> char_at(std::string_view s, usize at) noexcept {
  const auto b = [&](usize k) { return static_cast<u32>(static_cast<u8>(s[at + k])); };
  const u32 c0 = b(0);
  if (c0 < 0x80) return {c0, 1};
  if (c0 < 0xE0 && at + 1 < s.size()) return {((c0 & 0x1F) << 6) | (b(1) & 0x3F), 2};
  if (c0 < 0xF0 && at + 2 < s.size()) return {((c0 & 0x0F) << 12) | ((b(1) & 0x3F) << 6) | (b(2) & 0x3F), 3};
  if (at + 3 < s.size()) return {((c0 & 0x07) << 18) | ((b(1) & 0x3F) << 12) | ((b(2) & 0x3F) << 6) | (b(3) & 0x3F), 4};
  return {c0, 1};
}

// str::trim.
std::string_view trim(std::string_view s) noexcept {
  usize a = 0;
  while (a < s.size()) {
    const auto [c, n] = char_at(s, a);
    if (!is_ws(c)) break;
    a += n;
  }
  usize e = s.size();
  while (e > a) {
    usize st = e - 1;
    while (st > a && (static_cast<u8>(s[st]) & 0xC0) == 0x80) --st;
    if (!is_ws(char_at(s, st).first)) break;
    e = st;
  }
  return s.substr(a, e - a);
}

// str::split_whitespace.
std::vector<std::string_view> split_whitespace(std::string_view s) {
  std::vector<std::string_view> words;
  usize at = 0;
  usize start = 0;
  bool in = false;
  while (at < s.size()) {
    const auto [c, n] = char_at(s, at);
    if (is_ws(c)) {
      if (in) words.push_back(s.substr(start, at - start));
      in = false;
    } else if (!in) {
      in = true;
      start = at;
    }
    at += n;
  }
  if (in) words.push_back(s.substr(start));
  return words;
}

// str::lines: split at '\n', a "\r\n" ending's '\r' left out, no empty line after a last '\n'.
std::vector<std::string_view> lines(std::string_view s) {
  std::vector<std::string_view> out;
  while (!s.empty()) {
    const usize nl = s.find('\n');
    if (nl == std::string_view::npos) {
      out.push_back(s);
      break;
    }
    std::string_view line = s.substr(0, nl);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    out.push_back(line);
    s.remove_prefix(nl + 1);
  }
  return out;
}

// The part of a line before its first '#' (`line.split('#').next()`).
std::string_view before_comment(std::string_view line) noexcept { return line.substr(0, line.find('#')); }

// Rust's from_str_radix for an unsigned type whose largest value is `max`: one leading '+' (not alone), then
// digits only, no overflow.
std::optional<u64> parse_uint(std::string_view s, u32 radix, u64 max) noexcept {
  if (s.empty()) return std::nullopt;
  if (s[0] == '+') {
    if (s.size() == 1) return std::nullopt;
    s.remove_prefix(1);
  }
  u64 v = 0;
  for (const char ch : s) {
    u32 d = 0;
    if (ch >= '0' && ch <= '9') d = static_cast<u32>(ch - '0');
    else if (ch >= 'a' && ch <= 'z') d = static_cast<u32>(ch - 'a') + 10;
    else if (ch >= 'A' && ch <= 'Z') d = static_cast<u32>(ch - 'A') + 10;
    else return std::nullopt;
    if (d >= radix) return std::nullopt;
    if (v > (max - d) / radix) return std::nullopt;
    v = v * radix + d;
  }
  return v;
}

bool ieq(std::string_view a, std::string_view b) noexcept {
  return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
           const auto low = [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; };
           return low(x) == low(y);
         });
}

std::string slots_text(std::span<const u8> s) {
  std::string out;
  for (usize i = 0; i < s.size(); ++i) {
    if (i > 0) out += ',';
    out += std::to_string(s[i]);
  }
  return out;
}

bool contains(const std::vector<u8>& v, u8 x) { return std::find(v.begin(), v.end(), x) != v.end(); }

}  // namespace

const ReplaceCalls& replace_calls() noexcept { return g_calls; }

void set_replace_calls(const ReplaceCalls& calls) noexcept {
  const ReplaceCalls real = real_replace_calls();
  g_calls = calls;
  if (g_calls.read_text == nullptr) g_calls.read_text = real.read_text;
  if (g_calls.read_dir == nullptr) g_calls.read_dir = real.read_dir;
  if (g_calls.is_dir == nullptr) g_calls.is_dir = real.is_dir;
  if (g_calls.is_file == nullptr) g_calls.is_file = real.is_file;
  if (g_calls.read == nullptr) g_calls.read = real.read;
  if (g_calls.current_exe == nullptr) g_calls.current_exe = real.current_exe;
  if (g_calls.current_dir == nullptr) g_calls.current_dir = real.current_dir;
  if (g_calls.env == nullptr) g_calls.env = real.env;
  if (g_calls.log == nullptr) g_calls.log = real.log;
  if (g_calls.log_debug == nullptr) g_calls.log_debug = real.log_debug;
  if (g_calls.nvidia_shadow_info == nullptr) g_calls.nvidia_shadow_info = real.nvidia_shadow_info;
}

std::optional<std::string_view> stage_name(shader::HwStage stage) noexcept {
  switch (stage) {
    case shader::HwStage::Vs: return "vertex";
    case shader::HwStage::Ps: return "pixel";
    case shader::HwStage::Cs: return "compute";
    case shader::HwStage::Ms: return "mesh";
    default: return std::nullopt;
  }
}

std::string binding_text(const Binding& b) {
  char cls = '?';
  std::string_view what = "resource of unknown type";
  if (b.kind == 4 && b.structure) {
    cls = 't';
    what = "ray-tracing structure";
  } else {
    switch (b.kind) {
      case 1: cls = 's'; what = "sampler"; break;
      case 2: cls = 'b'; what = "constant buffer"; break;
      case 3: cls = 't'; what = "typed SRV"; break;
      case 4: cls = 't'; what = "raw SRV"; break;
      case 5: cls = 't'; what = "structured SRV"; break;
      case 6: cls = 'u'; what = "typed UAV"; break;
      case 7: cls = 'u'; what = "raw UAV"; break;
      case 8: cls = 'u'; what = "structured UAV"; break;
      case 9: cls = 'u'; what = "structured UAV with a counter"; break;
      default: break;
    }
  }
  std::string out = std::format("{} {}{}", what, cls, b.lower);
  if (b.upper != b.lower) out += std::format("..{}", b.upper);
  out += std::format(" space{}", b.space);
  return out;
}

std::string_view detail::trim_text(std::string_view s) noexcept { return trim(s); }

std::optional<u64> parse_hash(std::string_view hash) noexcept {
  if (hash.size() != 16) return std::nullopt;
  for (const char c : hash) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return std::nullopt;
  }
  return parse_uint(hash, 16, ~u64{0});
}

std::optional<Key> key(std::string_view name, std::string_view suffix) {
  if (!name.ends_with(suffix)) return std::nullopt;
  const std::string_view stem = name.substr(0, name.size() - suffix.size());
  const usize dot = stem.find('.');
  if (dot == std::string_view::npos) return std::nullopt;
  const std::string_view hash = stem.substr(0, dot);
  const std::string_view stage = stem.substr(dot + 1);
  if (!parse_hash(hash)) return std::nullopt;
  for (const Stage& s : kStages) {
    if (s.name == stage) return Key{std::string(hash), s.name, s.kind};
  }
  return std::nullopt;
}

std::expected<Views, std::string> views(std::string_view path) {
  auto text = g_calls.read_text(path);
  if (!text) return std::unexpected(std::format("unreadable: {}", text.error()));
  Views out;
  const auto all = lines(*text);
  for (usize n = 0; n < all.size(); ++n) {
    const std::string_view line = trim(before_comment(all[n]));
    if (line.empty()) continue;
    if (line == "heap") {
      out.heap = true;
      continue;
    }
    const auto bad = [&](std::string_view what) {
      return std::format("line {}: {} (a line is `<k> <root parameter> <dword>` [positions])", n + 1, what);
    };
    std::vector<std::string_view> words = split_whitespace(line);
    const bool positions = words.size() == 4 && words[3] == "positions";
    if (positions) words.pop_back();
    std::vector<u32> nums;
    for (const std::string_view w : words) {
      const auto v = parse_uint(w, 10, 0xFFFF'FFFFu);
      if (!v) return std::unexpected(bad("not three decimal numbers"));
      nums.push_back(static_cast<u32>(*v));
    }
    if (nums.size() != 3) return std::unexpected(bad("not three numbers"));
    const u32 k = nums[0];
    const u32 slot = nums[1];
    const u32 dword = nums[2];
    if (k >= u32{kRtasViews}) {
      return std::unexpected(bad(std::format("structure view {}: there are {} (t{}..)", k, kRtasViews, kSlotRtas)));
    }
    if (slot > 0xFF) return std::unexpected(bad(std::format("root parameter {}", slot)));
    if (dword % 8 != 0) {
      return std::unexpected(bad(std::format("dword {} is not the start of a descriptor (a multiple of 8)", dword)));
    }
    if (std::any_of(out.views.begin(), out.views.end(), [&](const View& v) { return u32{v.k} == k; })) {
      return std::unexpected(bad(std::format("structure view {} declared twice", k)));
    }
    out.views.push_back(View{static_cast<u8>(k), static_cast<u8>(slot), dword, positions});
  }
  if (out.views.empty()) return std::unexpected(std::string("it declares no structure view"));
  return out;
}

std::expected<Interface, std::string> read_interface(std::string_view path) {
  auto text = g_calls.read_text(path);
  if (!text) return std::unexpected(std::format("unreadable: {}", text.error()));
  Interface f;
  const auto all = lines(*text);
  for (usize n = 0; n < all.size(); ++n) {
    const std::string_view line = trim(before_comment(all[n]));
    if (line.empty()) continue;
    const auto bad = [&](std::string_view what) { return std::format("line {}: {}", n + 1, what); };
    const std::vector<std::string_view> words = split_whitespace(line);
    if (words.size() == 3 && words[0] == "user" && words[2] == "group-base") {
      const auto index = parse_uint(words[1], 10, 0xFFFF'FFFFu);
      if (!index) return std::unexpected(bad("not a decimal user-data dword"));
      const bool had = f.group_base.has_value();
      f.group_base = static_cast<u32>(*index);
      if (had) return std::unexpected(bad("the group base declared twice"));
    } else if (words.size() == 1 && words[0] == "strides") {
      f.strides = true;
    } else if (words.size() >= 2 && words[0] == "sampler" && words.size() - 2 >= 4 && words.size() - 2 <= 5) {
      const std::span<const std::string_view> w(words.data() + 2, words.size() - 2);
      const auto at = parse_uint(words[1], 10, ~u64{0});
      if (!at) return std::unexpected(bad("not a decimal sampler number"));
      if (*at != f.samplers.size()) {
        return std::unexpected(bad(std::format("sampler {} where s{} comes next", *at, f.samplers.size())));
      }
      bool compare = false;
      if (w.size() == 5) {
        if (w[4] != "compare") return std::unexpected(bad("the word after the sampler's four is not `compare`"));
        compare = true;
      }
      std::array<u32, 4> sw{};
      for (usize k = 0; k < 4; ++k) {
        std::string_view word = w[k];
        while (word.starts_with("0x")) word.remove_prefix(2);
        const auto v = parse_uint(word, 16, 0xFFFF'FFFFu);
        if (!v) return std::unexpected(bad("a sampler word that is not hex"));
        sw[k] = static_cast<u32>(*v);
      }
      f.samplers.emplace_back(sw, compare);
    } else {
      return std::unexpected(
          bad("not `user <index> group-base`, `strides` or `sampler <n> <four hex words> [compare]`"));
    }
  }
  return f;
}

bool declared(const HostShader& host, const Binding& b, u32 register_) noexcept {
  const auto root = [&](const std::vector<u8>& slots) {
    return b.space == kRootCbvSpace && register_ <= 0xFF && contains(slots, static_cast<u8>(register_));
  };
  switch (b.kind) {
    case 2: return (b.space == kUserDataSpace && register_ == 0 && host.user_data_dwords() > 0) || root(host.root_cbvs);
    case 4: return root(host.root_srvs) && (register_ <= 0xFF && is_rtas_slot(static_cast<u8>(register_))) == b.structure;
    case 7: return root(host.root_uavs);
    case 1: return b.space == kSamplerSpace && usize{register_} < host.static_samplers.size();
    default: return false;
  }
}

std::string root_debug(shader::RootType root) {
  switch (root) {
    case shader::RootType::Constants: return "Constants";
    case shader::RootType::Descriptor: return "Descriptor";
    case shader::RootType::Table: return "Table";
    case shader::RootType::ImmediateSampler: return "ImmediateSampler";
    case shader::RootType::ResourceHeap: return "ResourceHeap";
    case shader::RootType::SamplerHeap: return "SamplerHeap";
    default: return std::format("Other({})", static_cast<u32>(root));
  }
}

std::string interface(const HostShader& host) {
  std::string user;
  for (usize i = 0; i < host.user_data.size(); ++i) {
    const UserData& u = host.user_data[i];
    if (i > 0) user += ' ';
    user += std::format("{}:{}/{}/{}", u.index, u.slot, root_debug(u.root), u.dword);
  }
  std::vector<u8> structures;
  std::vector<u8> raw;
  for (const u8 s : host.root_srvs) (is_rtas_slot(s) ? structures : raw).push_back(s);
  return std::format(
      "user data b0 space0 {} dwords [dword:root parameter/type/dword {}]; root CBVs b space1 [{}]; raw SRVs t "
      "space1 [{}]; structures t space1 [{}]; raw UAVs u space1 [{}]; immediate samplers s0..s{} space0",
      host.user_data_dwords(), user, slots_text(host.root_cbvs), slots_text(raw), slots_text(structures),
      slots_text(host.root_uavs), static_cast<i64>(host.static_samplers.size()) - 1);
}

std::string views_text(std::span<const View> views) {
  if (views.empty()) return "none declared";
  std::string out;
  for (usize i = 0; i < views.size(); ++i) {
    const View& v = views[i];
    if (i > 0) out += ' ';
    out += std::format("t{}={}/{}", static_cast<u32>(kSlotRtas + v.k), v.slot, v.dword);
    if (v.positions) out += std::format("+positions(u{},u{})", static_cast<u32>(kSlotInstances + v.k), kSlotPool);
  }
  return out;
}

u64 fnv1(std::span<const u8> bytes) noexcept {
  u64 h = 0xcbf2'9ce4'8422'2325ull;
  for (const u8 b : bytes) h = (h * 0x0000'0100'0000'01b3ull) ^ u64{b};
  return h;
}

std::expected<HostShader, std::string> with_views(const HostShader& host, std::span<const View> views) {
  HostShader with = host;
  for (const View& v : views) {
    const auto root = static_cast<shader::RootType>(kUserRtas + u32{v.k});
    const auto u = std::find_if(host.user_data.begin(), host.user_data.end(),
                                [&](const UserData& d) { return d.root == root; });
    if (u != host.user_data.end()) {
      if (u->slot != v.slot || u->dword != v.dword) {
        return std::unexpected(std::format(
            "it declares structure view {} at root parameter {} dword {}, the translation at root parameter {} "
            "dword {}",
            v.k, v.slot, v.dword, u->slot, u->dword));
      }
    } else {
      u32 index = 0;
      for (const UserData& d : with.user_data) index = std::max(index, d.index + 1);
      with.user_data.push_back(UserData{index, v.slot, root, v.dword});
    }
    const u8 slot = static_cast<u8>(kSlotRtas + v.k);
    if (!contains(with.root_srvs, slot)) with.root_srvs.push_back(slot);
    if (v.positions) {
      for (const u8 s : {static_cast<u8>(kSlotInstances + v.k), kSlotPool, kSlotRtCounts}) {
        if (!contains(with.root_uavs, s)) with.root_uavs.push_back(s);
      }
    }
  }
  return with;
}

NvidiaShadowPolicy nvidia_shadow_policy(std::string_view hash, std::string_view stage,
                                        std::optional<std::string_view> env_override,
                                        std::optional<u32> driver_version, bool is_blackwell, bool has_od) {
  if (stage != "compute" || hash != "191ecaed66eea3b1") return NvidiaShadowPolicy::UseO3;
  if (env_override) {
    std::string v(trim(*env_override));
    for (char& c : v) {
      if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (v == "1" || v == "o3" || v == "on") return NvidiaShadowPolicy::UseO3;
    if (v == "od") return has_od ? NvidiaShadowPolicy::UseOd : NvidiaShadowPolicy::UseO3;
    if (v == "0" || v == "off" || v == "skip") return NvidiaShadowPolicy::SkipByOverride;
  }
  if (is_blackwell && driver_version && *driver_version >= 61600 && *driver_version < 62100) {
    return has_od ? NvidiaShadowPolicy::UseOd : NvidiaShadowPolicy::SkipMissingOd;
  }
  return NvidiaShadowPolicy::UseO3;
}

bool off_value(std::string_view value) noexcept {
  const std::string_view v = trim(value);
  return ieq(v, "0") || ieq(v, "off") || ieq(v, "none");
}

bool is_hlsl(std::string_view name) noexcept {
  // Path::extension of the name's last component: after its last '.', none for "..", or a '.' only at its start.
  const usize sep = name.find_last_of("/\\");
  std::string_view file = sep == std::string_view::npos ? name : name.substr(sep + 1);
  if (file.empty() || file == "..") return false;
  const usize dot = file.rfind('.');
  if (dot == std::string_view::npos || dot == 0) return false;
  return ieq(file.substr(dot + 1), "hlsl");
}

std::optional<std::string> nothing_usable(usize usable, std::span<const std::string> names) {
  if (usable > 0) return std::nullopt;
  const usize sources = static_cast<usize>(std::count_if(names.begin(), names.end(), [](const std::string& n) {
    return is_hlsl(n);
  }));
  if (sources > 0) {
    return std::format(
        "no usable replacement: the folder holds {} HLSL sources (.hlsl), not compiled .dxil files; name the "
        "compiled folder the build writes (target\\shader-replace, or bin\\shader-replace in the package). Without "
        "them ray traced shadows and reflections are missing",
        sources);
  }
  return std::string(
      "no usable replacement in the folder: every program runs as translated, and ray traced shadows and reflections "
      "are missing (LARP_SHADER_REPLACE=0 is the way to run without them on purpose)");
}

}  // namespace larp::gpu::shader_replace
