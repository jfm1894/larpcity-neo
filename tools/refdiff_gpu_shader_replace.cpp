// refdiff gpu-shader-replace <n>: shader_replace.rs's declarations' side (gpu/shader_replace.h, gpu-mods-d-1) against
// the Rust's lines (gpu-mods-d's harness, src/gpu_shader_replace.rs: the items verbatim over stand-ins for larp_shader's
// types). Both sides read the `.views`/`.interface` text through a stand-in that says " R" and fails one time in ten.
// A case: 1-3 operations of key + the hash's parse " |K", views " |V", read_interface " |I", a binding's text " |B",
// declared + interface " |D", with_views " |W", fnv1 " |F", the NVIDIA shadow policy " |N" and off_value/is_hlsl/
// nothing_usable/stage_name " |M". Never two draws in one expression.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/shader_replace.h"

using namespace larp;
namespace sr = larp::gpu::shader_replace;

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

std::string g_text;

std::expected<std::string, std::string> read_stand_in(std::string_view) {
  say(" R");
  if (r(10) == 0) return std::unexpected(std::string("denied (os error 5)"));
  return g_text;
}

constexpr std::string_view kHex = "0123456789abcdef";
constexpr std::array<std::string_view, 8> kStageW{"vertex", "pixel", "compute", "mesh", "geometry", "", "pixel.x", "Vertex"};
constexpr std::array<std::string_view, 3> kSuf{".dxil", ".views", ".interface"};

std::string hex_word(u32 n) {
  std::string s;
  for (u32 i = 0; i < n; ++i) {
    const u32 d = r(16);
    s.push_back(kHex[d]);
  }
  return s;
}

std::string hash_str() {
  const u32 k = r(7);
  if (k <= 2) return hex_word(16);
  if (k == 3) {
    const u32 len = r(2);
    return hex_word(len == 0 ? 15 : 17);
  }
  if (k == 4) {
    std::string s = hex_word(15);
    s.push_back('F');
    return s;
  }
  if (k == 5) return "191ecaed66eea3b1";
  std::string s = hex_word(15);
  s.push_back('g');
  return s;
}

std::string_view sep() {
  const u32 k = r(6);
  switch (k) {
    case 0: return "\t";
    case 1: return "  ";
    case 2: return "\xC2\xA0";
    case 3: return "\xE3\x80\x80";
    default: return " ";
  }
}

std::string_view eol(bool last) {
  const u32 e = r(5);
  if (last && e == 4) return "";
  if (e == 0) return "\r\n";
  return "\n";
}

std::string num_word(u32 dom) {
  const u32 v = r(10);
  if (v <= 6) {
    const u32 x = r(dom);
    return std::to_string(x);
  }
  if (v == 7) {
    const u32 x = r(dom);
    return std::format("+{}", x);
  }
  if (v == 8) return "x";
  const u32 b = r(2);
  return b == 0 ? "4294967296" : "-1";
}

std::string views_file() {
  std::string text;
  const u32 n = r(6);
  for (u32 i = 0; i < n; ++i) {
    const u32 kind = r(14);
    std::string line;
    if (kind == 0) {
    } else if (kind == 1) {
      line = "# c 1 2 3";
    } else if (kind == 2) {
      line = "heap";
    } else if (kind == 3) {
      line = " heap # x";
    } else if (kind <= 9) {
      std::string s = num_word(5);
      s += sep();
      s += num_word(300);
      s += sep();
      const u32 d = r(4);
      if (d == 0) {
        s += num_word(70);
      } else {
        const u32 m = r(5);
        s += std::to_string(m * 8);
      }
      const u32 pos = r(4);
      if (pos == 0) {
        s += sep();
        s += "positions";
      } else if (pos == 1) {
        s += sep();
        s += "position";
      }
      const u32 lead = r(4);
      line = lead == 0 ? " " + s : s;
    } else if (kind == 10) {
      line = "heaps";
    } else if (kind == 11) {
      line = "1 2";
    } else if (kind == 12) {
      line = "1 2 3 4";
    } else {
      line = "0 1 8 positions # c";
    }
    text += line;
    text += eol(i + 1 == n);
  }
  return text;
}

std::string hexw() {
  const u32 v = r(9);
  switch (v) {
    case 0: return std::format("0x{:x}", r(65536));
    case 1: return std::format("{:X}", r(65536));
    case 2: return std::format("0x0x{:x}", r(256));
    case 3: return "g1";
    case 4: return "100000000";
    case 5: return "+ff";
    case 6: return "0x";
    default: return std::format("{:x}", r(4096));
  }
}

std::string interface_file() {
  std::string text;
  const u32 n = r(6);
  u32 ns = 0;
  for (u32 i = 0; i < n; ++i) {
    const u32 kind = r(11);
    std::string line;
    if (kind == 0) {
    } else if (kind == 1) {
      line = "strides";
    } else if (kind == 2) {
      line = "# x";
    } else if (kind == 3) {
      line = "user";
      line += sep();
      line += num_word(20);
      line += sep();
      line += "group-base";
    } else if (kind <= 7) {
      line = "sampler";
      line += sep();
      const u32 wrong = r(5);
      if (wrong == 0) {
        const u32 x = r(3);
        line += std::to_string(x);
      } else if (wrong == 1) {
        line += "s0";
      } else {
        line += std::to_string(ns);
      }
      ++ns;
      for (int k = 0; k < 4; ++k) {
        line += sep();
        line += hexw();
      }
      const u32 extra = r(4);
      if (extra == 0) line += " compare";
      else if (extra == 1) line += " cmp";
    } else if (kind == 8) {
      line = "sampler 0 1 2 3";
    } else if (kind == 9) {
      line = "user x group-base";
    } else {
      line = "strides extra";
    }
    text += line;
    text += eol(i + 1 == n);
  }
  return text;
}

std::vector<u8> slot_list() {
  std::vector<u8> v;
  const u32 n = r(4);
  for (u32 i = 0; i < n; ++i) {
    const u32 p = r(11);
    v.push_back(p < 5 ? static_cast<u8>(p) : p < 10 ? static_cast<u8>(248 + (p - 5)) : u8{254});
  }
  return v;
}

gpu::HostShader host_shader() {
  gpu::HostShader h;
  const u32 nu = r(4);
  for (u32 i = 0; i < nu; ++i) {
    const u32 index = r(8);
    const auto slot = static_cast<u8>(r(8));
    const u32 rk = r(9);
    shader::RootType root{};
    switch (rk) {
      case 0: root = shader::RootType::Constants; break;
      case 1: root = shader::RootType::Descriptor; break;
      case 2: root = shader::RootType::Table; break;
      case 3: root = shader::RootType::ImmediateSampler; break;
      case 4: root = shader::RootType::ResourceHeap; break;
      case 5: root = shader::RootType::SamplerHeap; break;
      case 6: root = static_cast<shader::RootType>(2); break;
      default: {
        const u32 k = r(4);
        root = static_cast<shader::RootType>(gpu::kUserRtas + k);
      }
    }
    const u32 d = r(4);
    h.user_data.push_back(gpu::UserData{index, slot, root, d * 8});
  }
  h.root_cbvs = slot_list();
  h.root_srvs = slot_list();
  h.root_uavs = slot_list();
  const u32 ns = r(3);
  h.static_samplers.resize(ns);
  return h;
}

// Rust's Debug of a Vec<u8>.
std::string vec_debug(const std::vector<u8>& v) {
  std::string s = "[";
  for (usize i = 0; i < v.size(); ++i) {
    if (i > 0) s += ", ";
    s += std::to_string(v[i]);
  }
  return s + "]";
}

void say_host(const gpu::HostShader& h) {
  std::string user;
  for (usize i = 0; i < h.user_data.size(); ++i) {
    const gpu::UserData& u = h.user_data[i];
    if (i > 0) user += ' ';
    user += std::format("{}:{}/{}/{}", u.index, u.slot, sr::root_debug(u.root), u.dword);
  }
  say(" u[{}] s{} u{}", user, vec_debug(h.root_srvs), vec_debug(h.root_uavs));
}

std::string_view kind_name(shader::ShaderKind k) {
  switch (k) {
    case shader::ShaderKind::Vertex: return "Vertex";
    case shader::ShaderKind::Pixel: return "Pixel";
    case shader::ShaderKind::Compute: return "Compute";
    default: return "Mesh";
  }
}

std::string_view policy_name(sr::NvidiaShadowPolicy p) {
  switch (p) {
    case sr::NvidiaShadowPolicy::UseO3: return "UseO3";
    case sr::NvidiaShadowPolicy::UseOd: return "UseOd";
    case sr::NvidiaShadowPolicy::SkipByOverride: return "SkipByOverride";
    default: return "SkipMissingOd";
  }
}

constexpr std::array<std::string_view, 8> kOffs{"0", " off ", "OFF", "None", "none\t", "0x", "\xE3\x80\x80off", ""};
constexpr std::array<std::string_view, 8> kNames{"a.hlsl", "b.HLSL", ".hlsl", "c.dxil", "d.hlsl.txt", "e.", "..hlsl", "f"};
constexpr std::array<std::string_view, 9> kEnvs{"1", " O3 ", "on", "od", "0", "OFF", "skip", "x", " Od\t"};
constexpr std::array<u32, 5> kDrivers{61599, 61600, 62099, 62100, 58000};
constexpr std::array<shader::HwStage, 8> kHw{shader::HwStage::Ls, shader::HwStage::Hs, shader::HwStage::Es,
                                             shader::HwStage::Gs, shader::HwStage::Vs, shader::HwStage::Ps,
                                             shader::HwStage::Ms, shader::HwStage::Cs};

void one_case() {
  const u32 ops = 1 + r(3);
  for (u32 o = 0; o < ops; ++o) {
    const u32 op = r(9);
    if (op == 0) {
      const std::string h = hash_str();
      const u32 st = r(8);
      const u32 sf = r(4);
      const u32 dot = r(6);
      std::string name = h;
      if (dot != 0) name.push_back('.');
      name += kStageW[st];
      if (sf < 3) name += kSuf[sf];
      const u32 want = r(3);
      const auto k = sr::key(name, kSuf[want]);
      say(" |K{}/{}=", name, want);
      if (k) say("{},{},{}", k->hash, k->stage, kind_name(k->kind));
      else say("-");
      const auto p = sr::parse_hash(std::string_view(name).substr(0, std::min<usize>(name.size(), 16)));
      say(" H{}", p ? std::format("{:x}", *p) : std::string("-"));
    } else if (op == 1) {
      g_text = views_file();
      say(" |V");
      const auto v = sr::views("x.views");
      if (v) {
        for (const sr::View& x : v->views) say("{},{},{},{};", x.k, x.slot, x.dword, x.positions ? 1 : 0);
        say(" heap={} T={}", v->heap ? 1 : 0, sr::views_text(v->views));
      } else {
        say("!{}", v.error());
      }
    } else if (op == 2) {
      g_text = interface_file();
      say(" |I");
      const auto f = sr::read_interface("x.interface");
      if (f) {
        say(" g={} s={}", f->group_base ? std::to_string(*f->group_base) : std::string("-"), f->strides ? 1 : 0);
        for (const auto& [w, c] : f->samplers) say(" {:x}.{:x}.{:x}.{:x}/{}", w[0], w[1], w[2], w[3], c ? 1 : 0);
      } else {
        say("!{}", f.error());
      }
    } else if (op == 3) {
      const u32 kind = r(11);
      const u32 space = r(3);
      const u32 lower = r(300);
      const u32 same = r(2);
      u32 upper = lower;
      if (same != 0) {
        const u32 d = r(4);
        upper = lower + d;
      }
      const u32 st = r(2);
      say(" |B{}", sr::binding_text(sr::Binding{kind, space, lower, upper, st == 1}));
    } else if (op == 4) {
      const gpu::HostShader h = host_shader();
      const u32 kind = r(10);
      const u32 space = r(3);
      const u32 lower = r(260);
      const u32 st = r(2);
      const sr::Binding b{kind, space, lower, lower, st == 1};
      const u32 rr = r(5);
      u32 reg = lower;
      if (rr == 0) reg = r(600);
      else if (rr == 1) reg = 0;
      else if (rr == 2) reg = 248 + r(7);
      const bool d = sr::declared(h, b, reg);
      say(" |D{}@{}={} {}", sr::binding_text(b), reg, d ? 1 : 0, sr::interface(h));
    } else if (op == 5) {
      const gpu::HostShader h = host_shader();
      const u32 nv = r(4);
      std::vector<sr::View> v;
      for (u32 i = 0; i < nv; ++i) {
        const auto k = static_cast<u8>(r(4));
        const auto slot = static_cast<u8>(r(8));
        const u32 d = r(3);
        const u32 p = r(2);
        v.push_back(sr::View{k, slot, d * 8, p == 1});
      }
      say(" |W");
      say_host(h);
      const auto w = sr::with_views(h, v);
      if (w) {
        say(" =");
        say_host(*w);
      } else {
        say(" !{}", w.error());
      }
    } else if (op == 6) {
      const u32 len = r(20);
      std::vector<u8> bytes;
      for (u32 i = 0; i < len; ++i) {
        const u32 b = r(256);
        bytes.push_back(static_cast<u8>(b));
      }
      say(" |F{}", sr::fnv1(bytes));
    } else if (op == 7) {
      const u32 hk = r(2);
      const std::string hash = hk == 0 ? std::string("191ecaed66eea3b1") : hash_str();
      const u32 sk = r(3);
      constexpr std::array<std::string_view, 3> kSt{"compute", "pixel", "Compute"};
      const std::string_view stage = kSt[sk];
      const u32 ek = r(10);
      const std::optional<std::string_view> env =
          ek == 9 ? std::nullopt : std::optional<std::string_view>(kEnvs[ek]);
      const u32 dk = r(6);
      const std::optional<u32> driver = dk == 5 ? std::nullopt : std::optional<u32>(kDrivers[dk]);
      const u32 bw = r(2);
      const u32 od = r(2);
      const sr::NvidiaShadowPolicy p = sr::nvidia_shadow_policy(hash, stage, env, driver, bw == 1, od == 1);
      say(" |N{}/{}={}", hash, stage, policy_name(p));
    } else {
      const u32 o2 = r(8);
      const u32 hl = r(8);
      const u32 u = r(3);
      const u32 nn = r(4);
      std::vector<std::string> names;
      for (u32 i = 0; i < nn; ++i) {
        const u32 k = r(8);
        names.emplace_back(kNames[k]);
      }
      const u32 s = r(8);
      const auto nu = sr::nothing_usable(u == 0 ? 1 : 0, names);
      const auto sn = sr::stage_name(kHw[s]);
      say(" |M{}{} {} {}", sr::off_value(kOffs[o2]) ? 1 : 0, sr::is_hlsl(kNames[hl]) ? 1 : 0,
          nu ? *nu : std::string("-"), sn ? *sn : std::string_view("-"));
    }
  }
}

}  // namespace

int gpu_shader_replace_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-shader-replace") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  const sr::ReplaceCalls saved = sr::replace_calls();
  sr::ReplaceCalls c;
  c.read_text = &read_stand_in;
  sr::set_replace_calls(c);
  g_mix = Mix{0x5ade'7e91};
  for (u64 i = 0; i < n; ++i) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(i), g_said.c_str());
  }
  sr::set_replace_calls(saved);
  return 0;
}
