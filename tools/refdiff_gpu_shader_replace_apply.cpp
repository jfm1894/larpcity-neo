// refdiff gpu-shader-replace-apply <n>: shader_replace.rs's use of the folder (gpu/shader_replace.h, gpu-mods-d-3)
// against the Rust's lines (gpu-mods-d's harness, src/gpu_shader_replace_apply.rs: the items verbatim over the release's
// own larp_shader and blake3, a stand-in environment, host and log). A case takes a view heap limit, a
// LARP_NVIDIA_SHADOW_REPLACE value, a host (none made, none, or an NVIDIA driver version and Blackwell) and a generated
// set of files (bindings, structure views, heap lines, interfaces, wide and -Od variants) as what open() read, then
// runs one to four of: apply on a generated translation " A", untranslated " U", without_translation on a generated
// console layout " T", heap_structures " h", reads_positions of every file " p"; the counts follow each, the log's
// lines the case. Never two draws in one expression.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/shader_replace.h"
#include "larp/shader/emit/sampler.h"
#include "larp/gpu/descriptor.h"
#include "larp/shader/emit/sites.h"

using namespace larp;
namespace sr = larp::gpu::shader_replace;
using shader::HwStage;
using shader::ResourceType;
using shader::RootType;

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

std::array<u64, 16> g_count{};
void count(usize i) { ++g_count[i]; }

// ---- The stand-ins: environment, host, log.
std::optional<std::string> g_env;
int g_host = 0;  // 0 none made, 1 made as none, 2 one
std::optional<u32> g_version;
bool g_blackwell = false;
std::vector<std::string> g_log;

std::optional<std::string> sb_env(std::string_view) { return g_env; }
std::pair<std::optional<u32>, bool> sb_host() {
  if (g_host < 2) return {std::nullopt, false};
  return {g_version, g_blackwell};
}
void sb_log(bool warn, std::string_view text) { g_log.push_back((warn ? "W:" : "I:") + std::string(text)); }
void sb_debug(std::string_view text) { g_log.push_back("D:" + std::string(text)); }

constexpr std::array<std::string_view, 3> kFHashes{"191ecaed66eea3b1", "0123456789abcdef", "fedcba9876543210"};
constexpr std::array<std::string_view, 4> kFStages{"compute", "compute", "pixel", "mesh"};
constexpr std::array<std::string_view, 5> kHashes{"191ecaed66eea3b1", "0123456789abcdef", "fedcba9876543210",
                                                  "191ecaed66eea3b1", "0123"};
constexpr std::array<std::string_view, 5> kStagesW{"compute", "compute", "pixel", "mesh", "geometry"};
const std::array<std::string, 9> kEnvs{"1", "od", " Od ", "off", "skip", "x", "\xED\xA0\x80", "O3", "0"};
constexpr std::array<u32, 5> kDrivers{61599, 61600, 62099, 62100, 58012};
constexpr std::array<u32, 7> kLows{0, 1, 2, 254, 250, 248, 7};
constexpr std::array<u32, 6> kBKinds{1, 2, 4, 7, 7, 3};
constexpr std::array<u32, 3> kLimits{0, (u32{1} << 21) - 1, 1000};
constexpr std::array<u8, 6> kUds{0, 2, 4, 16, 17, 20};
constexpr std::array<HwStage, 8> kHw{HwStage::Ls, HwStage::Hs, HwStage::Es, HwStage::Gs,
                                     HwStage::Vs, HwStage::Ps, HwStage::Ms, HwStage::Cs};
constexpr std::array<ResourceType, 6> kRKinds{ResourceType::Srv,     ResourceType::Cbv, ResourceType::Uav,
                                              ResourceType::Sampler, ResourceType::Srv, static_cast<ResourceType>(9)};
constexpr std::array<u32, 3> kOthers{2, 7, 99};

sr::Binding gen_binding() {
  sr::Binding b;
  b.kind = kBKinds[r(6)];
  b.space = r(3);
  b.lower = kLows[r(7)];
  const u32 u = r(8);
  if (u == 0) b.upper = b.lower - 1;  // wrapping
  else if (u == 1) b.upper = b.lower + 300;
  else b.upper = b.lower + (u - 2) % 3;
  const u32 s = r(2);
  b.structure = b.kind == 4 && s == 0;
  return b;
}

sr::View gen_view() {
  sr::View v;
  v.k = static_cast<u8>(r(4));
  v.slot = static_cast<u8>(r(4));
  v.dword = r(3) * 8;
  v.positions = r(2) == 1;
  return v;
}

sr::Interface gen_iface() {
  sr::Interface i;
  const u32 g = r(3);
  if (g == 0) i.group_base = r(8);
  i.strides = r(2) == 1;
  const u32 ns = r(3);
  for (u32 k = 0; k < ns; ++k) {
    std::array<u32, 4> w{};
    for (usize j = 0; j < 4; ++j) w[j] = r(65536);
    const bool c = r(2) == 1;
    i.samplers.emplace_back(w, c);
  }
  return i;
}

sr::File gen_file(const std::string& path, u32 depth) {
  sr::File f;
  f.path = path;
  const u32 nb = r(6);
  for (u32 k = 0; k < nb; ++k) f.bytes.push_back(static_cast<u8>(r(256)));
  f.digest_set = r(2) == 1;
  const u32 nbind = r(3);
  for (u32 k = 0; k < nbind; ++k) f.bindings.push_back(gen_binding());
  const u32 c = r(4);
  const u32 nv = c < 2 ? 0 : c - 1;
  for (u32 k = 0; k < nv; ++k) f.views.push_back(gen_view());
  f.heap = r(2) == 1;
  const u32 i = r(3);
  if (i == 0) f.interface = gen_iface();
  if (depth < 2) {
    const u32 w = r(2);
    if (w == 0) f.wide = std::make_unique<sr::File>(gen_file(path + "|w", 2));
  }
  if (depth == 0) {
    const u32 o = r(3);
    if (o == 0) f.od = std::make_unique<sr::File>(gen_file(path + "|o", 1));
  }
  return f;
}

std::vector<u8> slot_list() {
  std::vector<u8> v;
  const u32 n = r(4);
  for (u32 k = 0; k < n; ++k) {
    const u32 p = r(11);
    v.push_back(p < 5 ? static_cast<u8>(p) : p < 10 ? static_cast<u8>(248 + (p - 5)) : u8{254});
  }
  return v;
}

gpu::HostShader gen_host() {
  gpu::HostShader h;
  h.stage = kHw[r(8)];
  const u32 nu = r(4);
  for (u32 k = 0; k < nu; ++k) {
    gpu::UserData u;
    u.index = r(8);
    u.slot = static_cast<u8>(r(8));
    const u32 rk = r(9);
    switch (rk) {
      case 0: u.root = RootType::Constants; break;
      case 1: u.root = RootType::Descriptor; break;
      case 2: u.root = RootType::Table; break;
      case 3: u.root = RootType::ImmediateSampler; break;
      case 4: u.root = RootType::ResourceHeap; break;
      case 5: u.root = RootType::SamplerHeap; break;
      case 6: u.root = static_cast<RootType>(2); break;
      default: {
        const u32 x = r(4);
        u.root = static_cast<RootType>(shader::emit::sites::kUserRtas + x);
      }
    }
    const u32 d = r(4);
    u.dword = d * 8;
    h.user_data.push_back(u);
  }
  h.root_cbvs = slot_list();
  h.root_srvs = slot_list();
  h.root_uavs = slot_list();
  const u32 ns = r(3);
  for (u32 k = 0; k < ns; ++k) {
    const u32 w0 = r(16);
    const std::array<u32, 4> words{w0, 0, 0, 0};
    h.samplers.push_back(words);
    h.static_samplers.push_back(shader::emit::StaticSampler::from_words(words));
  }
  const u32 hv = r(2);
  if (hv == 1) {
    const u8 s = static_cast<u8>(r(4));
    const u32 d = r(4) * 4;
    h.half_views.emplace_back(s, d);
  }
  h.half_accesses = r(5);
  h.lds_meetings[0] = r(3);
  h.lds_meetings[1] = r(3);
  const u32 sv = r(2);
  if (sv == 1) {
    const u8 s = static_cast<u8>(r(4));
    const u32 e = r(3);
    h.slot_views.emplace_back(s, e);
  }
  const u32 nd = r(3);
  for (u32 k = 0; k < nd; ++k) h.dxil.push_back(static_cast<u8>(r(256)));
  return h;
}

shader::NativeProgram gen_native() {
  shader::NativeProgram p;
  p.stage = kHw[r(8)];
  const u32 c = r(2);
  if (c == 0) {
    const u32 us = r(20);
    shader::ComputeIo io;
    io.rsrc2 = us << 1;
    io.threads = {1, 1, 1};
    p.io = io;
  }
  const u32 nl = r(5);
  for (u32 k = 0; k < nl; ++k) {
    shader::RootParam rp;
    const u32 rk = r(10);
    switch (rk) {
      case 0:
      case 1: rp.root = RootType::Constants; break;
      case 2:
      case 3: rp.root = RootType::Table; break;
      case 4:
      case 5: rp.root = RootType::Descriptor; break;
      case 6: rp.root = RootType::ImmediateSampler; break;
      case 7: rp.root = RootType::ResourceHeap; break;
      case 8: rp.root = RootType::SamplerHeap; break;
      default: {
        const u32 x = r(3);
        rp.root = static_cast<RootType>(kOthers[x]);
      }
    }
    rp.sgprs = r(4);
    rp.user_data = kUds[r(6)];
    rp.slot = static_cast<u8>(r(3));
    p.layout.push_back(rp);
  }
  const u32 nu = r(5);
  for (u32 k = 0; k < nu; ++k) {
    shader::UsedResource u;
    u.kind = kRKinds[r(6)];
    const u32 rr = r(3);
    constexpr std::array<RootType, 3> kRoots{RootType::Descriptor, RootType::Table, RootType::Constants};
    u.root = kRoots[rr];
    u.dwords = 4;
    u.slot = static_cast<u8>(r(3));
    p.used.push_back(u);
  }
  return p;
}

std::string list(const std::vector<u8>& v) {
  std::string s;
  for (const u8 x : v) s += std::format("{},", u32{x});
  return s;
}

void say_host(const gpu::HostShader& h) {
  const usize st = static_cast<usize>(std::find(kHw.begin(), kHw.end(), h.stage) - kHw.begin());
  std::string user, hv, sv, sm, ss;
  for (const gpu::UserData& u : h.user_data) {
    user += std::format("{}:{}/{}/{},", u.index, u32{u.slot}, sr::root_debug(u.root), u.dword);
  }
  for (const auto& [s, d] : h.half_views) hv += std::format("{}/{},", u32{s}, d);
  for (const auto& [s, e] : h.slot_views) sv += std::format("{}/{:x},", u32{s}, e);
  for (const auto& w : h.samplers) sm += std::format("{:x}:{:x}:{:x}:{:x},", w[0], w[1], w[2], w[3]);
  for (const auto& s : h.static_samplers) {
    ss += std::format("{:x}/{}.{}.{}/{:x}/{}/{}/{}/{:x}/{:x},", s.filter, s.address[0], s.address[1], s.address[2],
                      std::bit_cast<u32>(s.mip_lod_bias), s.max_anisotropy, s.comparison, s.border,
                      std::bit_cast<u32>(s.min_lod), std::bit_cast<u32>(s.max_lod));
  }
  say(" [st{} u{} c{} s{} v{} d{}:{:016x} hv{} ha{} l{}.{} sv{} sm{} ss{}]", st, user, list(h.root_cbvs),
      list(h.root_srvs), list(h.root_uavs), h.dxil.size(), sr::fnv1(h.dxil), hv, h.half_accesses, h.lds_meetings[0],
      h.lds_meetings[1], sv, sm, ss);
}

void one_case() {
  sr::detail::forget_folder_for_tests();
  sr::detail::forget_heap_for_tests();
  g_log.clear();
  g_env.reset();
  g_host = 0;
  g_version.reset();
  g_blackwell = false;
  const u32 limit = kLimits[r(3)];
  gpu::descriptor::set_view_heap_limit(limit);
  const u32 e = r(10);
  if (e > 0) g_env = kEnvs[e - 1];
  const u32 h = r(5);
  if (h == 1) {
    g_host = 1;
  } else if (h > 1) {
    const u32 v = r(6);
    if (v != 5) g_version = kDrivers[v];
    const u32 b = r(3);
    g_blackwell = b != 0;
    g_host = 2;
  }
  const u32 nf = r(5);
  sr::Files files;
  for (u32 k = 0; k < nf; ++k) {
    const u32 hi = r(3);
    const u32 si = r(4);
    const std::string_view hash = kFHashes[hi];
    const std::string_view stage = kFStages[si];
    sr::File f = gen_file(std::format("C:\\sr\\{}.{}.dxil", hash, stage), 0);
    files.insert_or_assign(std::pair{*sr::parse_hash(hash), stage}, std::move(f));
  }
  std::vector<std::pair<u64, std::string_view>> keys;
  for (const auto& [key, f] : files) keys.push_back(key);
  sr::detail::set_files_for_tests(std::move(files));
  say(" L{} E{} H{} n{}", limit, e, h, keys.size());
  const u32 ops = 1 + r(4);
  for (u32 k = 0; k < ops; ++k) {
    const u32 op = r(7);
    if (op <= 2) {
      const std::string_view hash = kHashes[r(5)];
      const std::string_view stage = kStagesW[r(5)];
      gpu::HostShader host = gen_host();
      const std::string* got = sr::apply(hash, stage, host);
      count(got != nullptr ? 0 : 1);
      say(" A{}.{}={}", hash, stage, got != nullptr ? sr::wpath::display(*got) : std::string("-"));
      say_host(host);
    } else if (op == 3) {
      const std::string_view hash = kHashes[r(5)];
      const std::string_view stage = kStagesW[r(5)];
      sr::untranslated(hash, stage);
      say(" U{}.{}", hash, stage);
    } else if (op == 4) {
      const std::string_view hash = kHashes[r(5)];
      const std::string_view stage = kStagesW[r(5)];
      const shader::NativeProgram native = gen_native();
      const std::optional<gpu::HostShader> got = sr::without_translation(hash, stage, native);
      say(" T{}.{}", hash, stage);
      if (got) {
        count(2);
        say_host(*got);
      } else {
        count(3);
        say("-");
      }
    } else if (op == 5) {
      const std::string_view hash = kHashes[r(5)];
      const bool yes = sr::heap_structures(hash);
      count(yes ? 4 : 5);
      say(" h{}", yes ? 1 : 0);
    } else {
      const sr::Files& all = sr::files();
      say(" p");
      for (const auto& key : keys) {
        const bool yes = sr::reads_positions(all.at(key));
        count(yes ? 6 : 7);
        say("{}", yes ? 1 : 0);
      }
    }
    const std::array<u64, 3> c = sr::counts();
    say(" c{}/{}/{}/{}", c[0], c[1], c[2], sr::without_count());
  }
  for (const std::string& l : g_log) {
    if (l.starts_with("W:shader replacement skipped") || l.starts_with("I:shader replacement using -Od")) count(8);
    if (l.starts_with("W:LARP_NVIDIA")) count(9);
    if (l.starts_with("W:shader replacement refused: it binds")) count(10);
    if (l.starts_with("W:shader replacement refused: it declares")) count(11);
    if (l.starts_with("W:shader replacement not used")) count(12);
    if (l.starts_with("W:shader replacement refused: root descriptor") ||
        l.starts_with("W:shader replacement refused: a layout")) {
      count(13);
    }
    if (l.starts_with("W:shader replacement refused: the program") ||
        l.starts_with("W:shader replacement refused: user-data")) {
      count(14);
    }
    say(" [{}]", l);
  }
}

}  // namespace

int gpu_shader_replace_apply_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-shader-replace-apply") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  const sr::ReplaceCalls saved = sr::replace_calls();
  const u32 limit = gpu::descriptor::view_heap_limit();
  sr::ReplaceCalls c = saved;
  c.env = &sb_env;
  c.log = &sb_log;
  c.log_debug = &sb_debug;
  c.nvidia_shadow_info = &sb_host;
  sr::set_replace_calls(c);
  g_mix = Mix{0xa991'e3d3};
  for (u64 i = 0; i < n; ++i) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(i), g_said.c_str());
  }
  sr::set_replace_calls(saved);
  sr::detail::forget_folder_for_tests();
  sr::detail::forget_heap_for_tests();
  gpu::descriptor::set_view_heap_limit(limit);
  std::fprintf(stderr,
               "case mix (apply some/none, without some/none, heap yes/no, positions yes/no, shadow lines, od warn, "
               "binds refused, views refused, not used, layout refused, spill/group refused):");
  for (usize i = 0; i < 15; ++i) std::fprintf(stderr, " %llu", static_cast<unsigned long long>(g_count[i]));
  std::fprintf(stderr, "\n");
  return 0;
}
