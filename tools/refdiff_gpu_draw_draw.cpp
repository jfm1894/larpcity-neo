// refdiff gpu-draw-draw <n>: draw.rs's State::draw and draw_indexed with
// before_shown_target, completes_rects, set_hud_scissors, hud_viewport,
// native_frontend_viewport, program_text and map_hud_scissors_into
// (gpu/draw_draw.h, gpu-draw-9a) against the Rust's lines (refdiff-rs
// src/gpu_draw_draw.rs: the nine verbatim).
// Both sides run the same stand-ins, each saying what it is asked and drawing
// its answer from the case's stream at the ask: masked_out " mo",
// hudless::wanted " hw", hudless::before_target_draw " bt", prepare " pr",
// pipeline::host_pipeline " hp", rectangles " rx", HostList::note_program
// " np" (its text "<…>" where asked), hud_layout::active " ha",
// resource::host_copy_made " hc", the texture's GetDesc " gd",
// descriptor::view " dv", host::read_into " ri" (the radar's words and the
// legacy projection exact, a little off, or other words), hud_layout::viewport
// " hv", NATIVE_OUTPUT " no", the commands DrawInstanced " DI" and
// DrawIndexedInstanced " DX", the free fns viewports " VP[…]" and scissors
// " SC[…]" (floats by their bits), the counters DRAWN " dn" and DROPPED " dr",
// queried " qr", the once lines " once<…>" (said at every ask on both sides)
// and the front end's info line " info<…>" (draw.rs's own Once: said once in
// the run). After each call the state: input vertex kept, radar group, the
// interface's scissors.
// A case: 1-3 pipelines (compute, mesh, rects; the radar quad's, the radar
// texture's or the front end's programs, or others), the bound pipeline, 0-2
// targets, depth, topology, 0-2 viewports, 0-3 scissors, 0-2 graphics roots,
// then 1-8 draws or indexed draws, the pipeline or topology changed before
// some. No hash map. Never two draws in one expression.
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/gpu/draw_draw.h"

using namespace larp;
namespace dr = larp::gpu::draw;
namespace ds = larp::gpu::descriptor;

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
unsigned b(bool v) { return v ? 1u : 0u; }
u32 bits(f32 f) { return std::bit_cast<u32>(f); }
std::string vp(const dr::Viewport& v) {
  return std::format("{:x}.{:x}.{:x}.{:x}.{:x}.{:x}", bits(v.x), bits(v.y), bits(v.width), bits(v.height),
                     bits(v.min_depth), bits(v.max_depth));
}

struct ShaderSI {
  std::string hash;
};
struct StageSI {
  std::shared_ptr<ShaderSI> shader;
};
struct PipeSI {
  bool compute = false;
  bool mesh = false;
  bool rects = false;
  std::vector<StageSI> stages;
  std::string name;
  std::string state;
};
std::vector<PipeSI> g_pipes;

struct StSI {
  usize pipeline = 0;
  std::vector<usize> targets;
  usize depth = 0;
  u32 topology = 0;
  std::optional<u32> input_vertex;
  std::vector<dr::Viewport> viewports;
  std::vector<dr::Rect> scissors;
  std::vector<dr::Rect> hud_scissors;
  u8 hud_radar_group = 0;
  std::vector<dr::Root> graphics;

  bool masked_out() {
    say(" mo");
    return r(8) == 0;
  }
  bool prepare(const dr::HostList*, bool indexed) {
    say(" pr{}", b(indexed));
    return r(5) != 0;
  }
  const std::vector<dr::Root>& roots_ref(bool) const { return graphics; }
};

bool g_frontend_said = false;
constexpr std::array<std::pair<u32, u32>, 3> kOuts = {{{2560, 1440}, {3840, 2160}, {3440, 1440}}};

struct AskSI {
  static const PipeSI* host_pipeline(usize p) {
    say(" hp{:x}", p);
    if (r(6) == 0) return nullptr;
    const u32 k = r(static_cast<u32>(g_pipes.size()));
    return &g_pipes[k];
  }
  static bool hudless_wanted() {
    say(" hw");
    return r(2) == 1;
  }
  static void before_target_draw(const dr::HostList*, usize target, const PipeSI& p, bool triangle) {
    say(" bt{:x}.{}.{}", target, p.name, b(triangle));
  }
  static bool rectangles(const StSI&, const dr::HostList*, u32 count, u32 first) {
    say(" rx{}.{}", count, first);
    return r(3) != 0;
  }
  template <class F>
  static void note_program(const dr::HostList*, F&& what) {
    say(" np");
    if (r(2) == 1) {
      const std::string t = what();
      say("<{}>", t);
    }
  }
  static bool hud_layout_active() {
    say(" ha");
    return r(3) != 0;
  }
  static std::optional<int> host_copy_made(usize t) {
    say(" hc{:x}", t);
    if (r(5) == 0) return std::nullopt;
    return 1;
  }
  static std::array<u64, 3> texture_desc(int) {
    say(" gd");
    const u32 k = r(4);
    if (k <= 1) return {3840, 2160, 28};
    if (k == 2) return {994, 624, 87};
    return {1920, 1080, 28};
  }
  static std::optional<ds::View> view(u64 handle) {
    say(" dv{:x}", handle);
    const u32 k = r(6);
    if (k == 0) return std::nullopt;
    if (k == 4) {
      const u32 s = r(8);
      return ds::View{ds::Shader{0x5000 + usize{s} * 0x10, std::nullopt}};
    }
    if (k == 5) return ds::View{ds::Sampler{}};
    const bool top = r(8) == 0;
    u64 address = 0;
    if (top) {
      const u32 d = r(64);
      address = ~u64{0} - u64{d};
    } else {
      const u32 a = r(64);
      address = 0x7000'0000 + u64{a} * 0x100;
    }
    constexpr std::array<u32, 3> kSizes = {768, 480, 256};
    return ds::View{ds::Constant{address, kSizes[k - 1]}};
  }
  static bool read_into(u64 from, std::span<u8> into) {
    say(" ri{:x}.{}", from, into.size());
    if (r(5) == 0) return false;
    const usize n = into.size() / 4;
    std::vector<u32> words(n, 0);
    const u32 k = r(3);
    for (u32& w : words) w = r(0x4000'0000);
    if (k != 2) {
      if (n == 4) {
        words[0] = bits(0.3229167f);
        words[3] = bits(-0.97083336f);
        if (k == 1) {
          const usize i = r(2) == 0 ? 0 : 3;
          const u32 by = r(3000);
          words[i] += by;
        }
      } else if (n == 16) {
        constexpr std::array<f32, 16> p = {
            2.0f / 3840.0f, 0.0f, 0.0f, 0.0f, 0.0f, -2.0f / 2160.0f, 0.0f, 0.0f,
            0.0f,           0.0f, -1.0f, 0.0f, -1.0f, 1.0f,           0.0f, 1.0f,
        };
        for (usize i = 0; i < 16; ++i) words[i] = bits(p[i]);
        if (k == 1) {
          const usize i = r(16);
          const u32 by = r(3);
          words[i] ^= u32{1} << by;
        }
      }
    }
    for (usize i = 0; i < n; ++i) {
      const u32 w = words[i];
      into[i * 4] = static_cast<u8>(w);
      into[i * 4 + 1] = static_cast<u8>(w >> 8);
      into[i * 4 + 2] = static_cast<u8>(w >> 16);
      into[i * 4 + 3] = static_cast<u8>(w >> 24);
    }
    return true;
  }
  static std::optional<dr::Viewport> hud_layout_viewport(const dr::Viewport& v, bool minimap) {
    say(" hv{}<{}>", b(minimap), vp(v));
    if (r(4) == 0) return std::nullopt;
    const u32 x = r(100);
    const u32 w = r(3000);
    dr::Viewport out = v;
    out.x = static_cast<f32>(x);
    out.width = static_cast<f32>(1000 + w);
    out.height = 1440.0f;
    return out;
  }
  static std::optional<std::pair<u32, u32>> native_output() {
    say(" no");
    if (r(4) == 0) return std::nullopt;
    return kOuts[r(3)];
  }
  static void once_frontend() {
    if (g_frontend_said) return;
    g_frontend_said = true;
    say(" info<the frontend's legacy 4K projection drawn on the 1440p target>");
  }
  static void once_indexed_rects() { say(" once<rectangles: indexed ones not drawn>"); }
  static void viewports(const dr::HostList*, std::span<const dr::Viewport> v) {
    say(" VP[");
    for (const auto& x : v) say("{};", vp(x));
    say("]");
  }
  static void scissors(const dr::HostList*, std::span<const dr::Rect> v) {
    say(" SC[");
    for (const auto& x : v) say("{}.{}.{}.{};", x.left, x.top, x.right, x.bottom);
    say("]");
  }
  static void draw_instanced(const dr::HostList*, u32 n, u32 i, u32 from, u32 fi) {
    say(" DI{}.{}.{}.{}", n, i, from, fi);
  }
  static void draw_indexed_instanced(const dr::HostList*, u32 n, u32 i, u32 first, i32 base, u32 fi) {
    say(" DX{}.{}.{}.{}.{}", n, i, first, base, fi);
  }
  static void drawn() { say(" dn"); }
  static void dropped() { say(" dr"); }
  static void queried(const StSI&, const dr::HostList*, bool ran) { say(" qr{}", b(ran)); }
};

constexpr std::array<const char*, 7> kHashes = {
    "2372f66e8b65736f", "67e814f3c3be6dac", "46447d58f4954cd1", "0602c2384acbb3b2",
    "a78d088fa55aa495", "0000000000000000", "ffffffffffffffff",
};

std::vector<const char*> stages(u32 k) {
  switch (k) {
    case 0: return {kHashes[0], kHashes[5]};
    case 1: return {kHashes[1], kHashes[2]};
    case 2: return {kHashes[3], kHashes[4]};
    case 3: return {kHashes[1], kHashes[6]};
    default: {
      const u32 n = 1 + r(3);
      std::vector<const char*> v;
      for (u32 i = 0; i < n; ++i) {
        const u32 h = r(7);
        v.push_back(kHashes[h]);
      }
      return v;
    }
  }
}

dr::Viewport a_viewport() {
  const u32 k = r(6);
  f32 x = 0.0f, w = 0.0f, h = 0.0f;
  if (k <= 2) {
    w = 3840.0f;
    h = 2160.0f;
  } else if (k == 3) {
    w = 2560.0f;
    h = 1440.0f;
  } else if (k == 4) {
    w = 3440.0f;
    h = 1440.0f;
  } else {
    x = 10.0f;
    w = 3840.0f;
    h = 2160.0f;
  }
  return dr::Viewport{x, 0.0f, w, h, 0.0f, 1.0f};
}

dr::Root a_root() {
  const u32 k = r(5);
  if (k == 0) return dr::Root{};
  if (k == 1) return dr::RootConstants{{1, 2}};
  if (k == 2) return dr::RootView{0x4000, 0};
  if (r(8) == 0) {
    const u32 d = r(64);
    return dr::RootTable{~u64{0} - u64{d}};
  }
  const u32 h = r(256);
  return dr::RootTable{0x6000'0000 + u64{h} * 0x20};
}

usize a_target() {
  const u32 t = r(8);
  return 0x9000 + usize{t} * 0x10;
}

void said_state(const StSI& st) {
  say(" |s iv{} hg{} hs[", b(st.input_vertex.has_value()), unsigned{st.hud_radar_group});
  for (const auto& x : st.hud_scissors) say("{}.{}.{}.{};", x.left, x.top, x.right, x.bottom);
  say("]");
}

void one_case() {
  const u32 np = 1 + r(3);
  g_pipes.clear();
  std::string text;
  for (u32 i = 0; i < np; ++i) {
    const bool compute = r(8) == 0;
    const bool mesh = r(8) == 0;
    const bool rects = r(3) == 0;
    const u32 k = r(5);
    const std::vector<const char*> st = stages(k);
    text += std::format("{}{}{}{}", b(compute), b(mesh), b(rects), st.size());
    for (const char* h : st) text += std::format(".{}", std::string_view(h, 4));
    text += ",";
    PipeSI p{compute, mesh, rects, {}, std::format("p{}", i), std::string()};
    for (const char* h : st) p.stages.push_back(StageSI{std::make_shared<ShaderSI>(ShaderSI{h})});
    g_pipes.push_back(std::move(p));
  }
  const u32 pc = r(16);
  const u32 tk = r(4);
  StSI st;
  if (tk == 1) {
    const usize a = a_target();
    const usize b2 = a_target();
    st.targets = {a, b2};
  } else if (tk >= 2) {
    st.targets = {a_target()};
  }
  st.depth = r(3) == 0 ? 0x8000 : 0;
  st.topology = r(3) == 0 ? dr::kRectangles : 4;
  const u32 vk = r(5);
  if (vk == 1) {
    const dr::Viewport a = a_viewport();
    const dr::Viewport b2 = a_viewport();
    st.viewports = {a, b2};
  } else if (vk >= 2) {
    st.viewports = {a_viewport()};
  }
  const u32 ns = r(4);
  for (u32 i = 0; i < ns; ++i) {
    const i32 left = static_cast<i32>(r(3840));
    const i32 top = static_cast<i32>(r(2160));
    const i32 w = static_cast<i32>(r(500));
    const i32 h = static_cast<i32>(r(500));
    st.scissors.push_back(dr::Rect{left, top, left + w, top + h});
  }
  u32 nr = 0;
  if (r(6) != 0) nr = 1 + r(2);
  for (u32 i = 0; i < nr; ++i) st.graphics.push_back(a_root());
  st.pipeline = 0x1000 + usize{pc} * 0x40;
  st.input_vertex = 7;
  say(" P[{}] S{:x} t{} d{:x} k{} v{} s{} r{}", text, st.pipeline, st.targets.size(), st.depth, st.topology,
      st.viewports.size(), st.scissors.size(), st.graphics.size());
  AskSI a;
  const auto* list = reinterpret_cast<const dr::HostList*>(usize{0x10});
  const u32 calls = 1 + r(8);
  for (u32 c = 0; c < calls; ++c) {
    if (r(4) == 0) {
      const u32 pn = r(16);
      st.pipeline = 0x1000 + usize{pn} * 0x40;
      say(" sp{:x}", st.pipeline);
    }
    if (r(6) == 0) {
      st.topology = r(2) == 0 ? dr::kRectangles : 4;
      say(" st{}", st.topology);
    }
    u32 instances = 1;
    if (r(3) == 0) instances = 1 + r(4);
    const u32 first = r(100);
    const u32 first_instance = r(4);
    if (r(2) == 0) {
      const u32 vk2 = r(3);
      const u32 vertices = vk2 == 0 ? 3 : r(3000);
      say(" |D{}.{}.{}.{}", vertices, instances, first, first_instance);
      dr::draw_by(a, st, list, vertices, instances, first, first_instance);
    } else {
      const u32 indices = r(3000);
      const u32 bb = r(200);
      const i32 base = static_cast<i32>(bb) - 100;
      say(" |X{}.{}.{}.{}.{}", indices, instances, first, base, first_instance);
      dr::draw_indexed_by(a, st, list, indices, instances, first, base, first_instance);
    }
    said_state(st);
    st.input_vertex = 7;
  }
}

}  // namespace

int gpu_draw_draw_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-draw-draw") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  g_mix = Mix{0x9a51'c3d7};
  g_frontend_said = false;
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  return 0;
}
