// refdiff mode gpu-dlssfg-streamline: dlssfg.rs's frame for Streamline (the release Rust with Neo patch upstream/0110,
// #3838: ForStreamline, for_streamline, the title's camera for Streamline, StreamlineCameraConstants, constants())
// against the Rust's own lines on stand-ins (gpu-mods-c rs/ crate, rd/mk_f3e.py). Per case: LARP_SLFG_NO_CAMERA drawn,
// then 1..8 frames: the inputs submitted (or none), the title's camera moving between frames, for_streamline(enabled)
// and the frame's constants; the earlier camera and the counts after each; then StreamlineCameraConstants::of on a
// broken view (the fallback). DlssfgCalls env and log say themselves as the Rust's stand-ins do; our copies are
// numbers (never addresses) and their release is silent. Floats are said by their bits. Never two draws of the Mix in
// one expression.
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "larp/gpu/dlssfg.h"

using namespace larp;
namespace fg = larp::gpu::dlssfg;
namespace abi = larp::gpu::slfg::abi;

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
std::string g_out;
std::optional<std::string> g_env;
u32 g_next = 0;

u32 r(u32 n) { return g_mix.below(n); }

template <class... A>
void said(std::format_string<A...> f, A&&... a) {
  g_out += std::format(f, std::forward<A>(a)...);
}

u32 id() { return ++g_next; }
ID3D12Resource* fake(u32 n) { return reinterpret_cast<ID3D12Resource*>(static_cast<std::uintptr_t>(n)); }
u32 number(ID3D12Resource* p) { return static_cast<u32>(reinterpret_cast<std::uintptr_t>(p)); }

void set_calls() {
  fg::DlssfgCalls c;
  c.env = [](const char* name) -> std::optional<std::string> {
    said(" env{}={}", name, g_env ? *g_env : std::string("-"));
    return g_env;
  };
  c.log = [](int level, const std::string& text) {
    said(" {}<{}>", level >= 3 ? "error" : level == 2 ? "warn" : level == 1 ? "info" : "debug", text);
  };
  c.release = [](ID3D12Resource*) {};
  fg::set_dlssfg_calls(c);
}

u32 bits(f32 v) { return std::bit_cast<u32>(v); }
std::string f4(const fg::F4& m) {
  std::string s;
  for (const auto& row : m) {
    for (const f32 v : row) s += std::format("{:x},", bits(v));
  }
  return s;
}
std::string m4(const fg::M4& m) {
  std::string s;
  for (const auto& row : m) {
    for (const f64 v : row) s += std::format("{:x},", std::bit_cast<u64>(v));
  }
  return s;
}
template <usize N>
std::string fl(const std::array<f32, N>& v) {
  std::string s;
  for (const f32 x : v) s += std::format("{:x},", bits(x));
  return s;
}

void say_camera_constants(const fg::StreamlineCameraConstants& c) {
  said(" cc{} fc{} cp{} pc{} ax{}{}{}{} {:x},{:x},{:x},{:x}", f4(c.to_clip), f4(c.from_clip), f4(c.clip_to_prev_clip),
       f4(c.prev_clip_to_clip), fl(c.axes[0]), fl(c.axes[1]), fl(c.axes[2]), fl(c.axes[3]), bits(c.near_plane),
       bits(c.far_plane), bits(c.fov), bits(c.aspect));
}

void say_constants(const abi::Constants& c) {
  const u32 kind = std::memcmp(&c.base.kind, &abi::kConstants, sizeof(abi::kConstants)) == 0 ? 7 : 0;
  said(" K{}.{} vc{} cv{} lc{} cp{} pc{} j{} ms{} po{} at{} up{} ri{} fw{} {:x},{:x},{:x},{:x},{:x} b{}{}{}{}{}{}{} {:x}",
       kind, c.base.version, f4(c.camera_view_to_clip), f4(c.clip_to_camera_view), f4(c.clip_to_lens_clip),
       f4(c.clip_to_prev_clip), f4(c.prev_clip_to_clip), fl(c.jitter_offset), fl(c.mvec_scale),
       fl(c.camera_pinhole_offset), fl(c.camera_pos), fl(c.camera_up), fl(c.camera_right), fl(c.camera_fwd),
       bits(c.camera_near), bits(c.camera_far), bits(c.camera_fov), bits(c.camera_aspect_ratio),
       bits(c.motion_vectors_invalid_value), c.depth_inverted, c.camera_motion_included, c.motion_vectors_3d, c.reset,
       c.orthographic_projection, c.motion_vectors_dilated, c.motion_vectors_jittered,
       bits(c.min_relative_linear_depth_object_separation));
}

constexpr f32 kRots[6][3][3] = {
    {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}},
    {{0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}},
    {{0.6f, 0.8f, 0.0f}, {-0.8f, 0.6f, 0.0f}, {0.0f, 0.0f, 1.0f}},
    {{1.0f, 0.0f, 0.0f}, {0.0f, 0.6f, -0.8f}, {0.0f, 0.8f, 0.6f}},
    {{0.6f, 0.0f, 0.8f}, {0.0f, 1.0f, 0.0f}, {-0.8f, 0.0f, 0.6f}},
    {{0.36f, 0.48f, -0.8f}, {-0.8f, 0.6f, 0.0f}, {0.48f, 0.64f, 0.6f}},
};
constexpr f32 kInf = std::numeric_limits<f32>::infinity();
constexpr f32 kNan = std::numeric_limits<f32>::quiet_NaN();
constexpr f32 kNears[4] = {0.1f, 0.5f, 1.0f, 0.2f};
constexpr f32 kFars[5] = {1000.0f, 50.0f, 900.0f, kInf, 2000.0f};
constexpr f32 kFovs[5] = {60.0f, 90.0f, 45.5f, 0.1f, 75.0f};
constexpr f32 kAspects[5] = {1.7777778f, 1.0f, 0.05f, 1.3333334f, 2.0f};
constexpr u64 kWidths[3] = {1920, 1280, 64};
constexpr u32 kHeights[3] = {1080, 720, 64};
constexpr u32 kSizesW[5] = {0, 1920, 1280, 64, 2000};
constexpr u32 kSizesH[5] = {0, 1080, 720, 64, 1100};
constexpr f32 kValues[8] = {0.0f, -0.0f, 0.25f, -0.5f, 1.0f, 2.0f, -1920.0f, 0.125f};
constexpr const char* kEnvs[11] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, "1", " On ", "0", "maybe", ""};

std::array<std::array<f32, 4>, 4> matrix(usize ri, const std::array<f32, 3>& at) {
  std::array<std::array<f32, 4>, 4> m{};
  for (usize i = 0; i < 3; ++i) {
    for (usize j = 0; j < 3; ++j) m[i][j] = kRots[ri][i][j];
  }
  for (usize j = 0; j < 3; ++j) m[3][j] = at[j];
  m[3][3] = 1.0f;
  return m;
}

struct Base {
  usize ni, fi, vi, ai;
  u32 sw, inv;
};

void frame_case(u32 step, usize& ri, std::array<f32, 3>& at, const Base& b) {
  const u32 sub = r(6);
  said(" s{} sub{}", step, sub);
  if (sub != 0) {
    const usize dw = r(3);
    const usize dh = r(3);
    const usize vw = r(3);
    const usize vh = r(3);
    auto copies = std::make_shared<fg::InputCopies>();
    copies->depth = fake(id());
    copies->vectors = fake(id());
    copies->made_for = {fg::TextureKey{kWidths[dw], kHeights[dh], 41}, fg::TextureKey{kWidths[vw], kHeights[vh], 16}};
    fg::Inputs inputs;
    inputs.copies = copies;
    inputs.render = {static_cast<u32>(kWidths[dw]), kHeights[dh]};
    const u32 rk = r(8);
    if (rk == 0) {
      const usize a = r(5);
      const usize c = r(5);
      inputs.render = {kSizesW[a], kSizesH[c]};
    }
    inputs.vectors_size = {static_cast<u32>(kWidths[vw]), kHeights[vh]};
    const u32 vk = r(8);
    if (vk == 0) {
      const usize a = r(5);
      const usize c = r(5);
      inputs.vectors_size = {kSizesW[a], kSizesH[c]};
    } else if (vk == 1) {
      inputs.vectors_size = {inputs.vectors_size[0] / 2, inputs.vectors_size[1] / 2};
    }
    const usize j0 = r(8);
    const usize j1 = r(8);
    const usize s0 = r(8);
    const usize s1 = r(8);
    inputs.jitter = {kValues[j0], kValues[j1]};
    inputs.vectors_scale = {kValues[s0], kValues[s1]};
    const u32 jk = r(16);
    if (jk == 0) {
      inputs.jitter[0] = kNan;
    } else if (jk == 1) {
      inputs.vectors_scale[1] = kInf;
    }
    const u32 rs = r(4);
    const u32 mv = r(4);
    if (mv == 1) {
      for (usize j = 0; j < 3; ++j) {
        const u32 p = r(9);
        at[j] += (static_cast<f32>(p) - 4.0f) * 0.125f;
      }
    } else if (mv == 2) {
      ri = r(6);
    } else if (mv == 3) {
      ri = r(6);
      for (usize j = 0; j < 3; ++j) {
        const u32 p = r(200);
        at[j] = (static_cast<f32>(p) - 100.0f) * 0.25f;
      }
    }
    auto m = matrix(ri, at);
    const u32 e = r(16);
    if (e == 0) {
      m[0][0] += 0.005f;
    } else if (e == 1) {
      m[3][1] = kNan;
    }
    const f32 near_plane = b.sw == 0 ? kFars[b.fi] : kNears[b.ni];
    const f32 far_plane = b.sw == 0 ? kNears[b.ni] : kFars[b.fi];
    const u32 ck = r(8);
    if (ck != 0) inputs.camera = fg::Camera{m, near_plane, far_plane, kFovs[b.vi], kAspects[b.ai]};
    const u32 pk = r(8);
    if (pk == 1) {
      inputs.planes = {kFars[b.fi], kNears[b.ni]};
    } else if (pk == 2) {
      inputs.planes = {kNears[b.ni] * 1.01f, kFars[b.fi]};
    } else if (pk == 3) {
      inputs.planes = {kNears[b.ni], kFars[b.fi] * 0.9999f};
    } else if (pk == 4) {
      inputs.planes = {0.0f, kFars[b.fi]};
    } else {
      inputs.planes = {kNears[b.ni], kFars[b.fi]};
    }
    const u32 fk = r(8);
    if (fk == 1) {
      inputs.fov = kFovs[b.vi] * 0.017453292f * 1.01f;
    } else if (fk == 2) {
      inputs.fov = 0.5f;
    } else if (fk == 3) {
      inputs.fov = kFovs[b.vi] * 0.017453292f * 0.9995f;
    } else if (fk == 4) {
      inputs.fov = 3.2f;
    } else {
      inputs.fov = kFovs[b.vi] * 0.017453292f;
    }
    const u32 vj = r(2);
    const u32 vo = r(2);
    said(" in{}{}{}{} rk{} vk{} j{}{}{}{}{} rs{} mv{} r{} e{} c{} p{} k{} {}{}", dw, dh, vw, vh, rk, vk, j0, j1, s0, s1,
         jk, rs, mv, ri, e, ck, pk, fk, vj, vo);
    inputs.reset = rs == 0;
    inputs.depth_inverted = b.inv == 1;
    inputs.vectors_jittered = vj == 1;
    inputs.vectors_at_output = vo == 1;
    fg::detail::InputState& in = fg::detail::inputs_state();
    std::lock_guard held(in.submitted_lock);
    in.submitted = std::move(inputs);
  }
  const u32 en = r(8);
  said(" en{}", en);
  {
    const std::optional<fg::ForStreamline> frame = fg::for_streamline(en != 0);
    if (!frame) {
      said(" none");
    } else {
      const fg::ForStreamline& f = *frame;
      const u32 ear = f.camera ? (f.camera->earlier ? 1 : 0) : 2;
      said(" d{} v{} r{},{} vs{},{} cam{} ear{} rs{} di{} vj{} p{}{}{:x},{:x},{:x},{:x}", number(f.depth),
           number(f.vectors), f.render[0], f.render[1], f.vectors_size[0], f.vectors_size[1], f.has_camera() ? 1 : 0,
           ear, f.reset ? 1 : 0, f.depth_inverted ? 1 : 0, f.vectors_jittered ? 1 : 0, f4(f.projection.to_clip),
           f4(f.projection.from_clip), bits(f.projection.near_plane), bits(f.projection.far_plane),
           bits(f.projection.fov), bits(f.projection.aspect));
      const u32 rh = r(3);
      const abi::Constants constants = f.constants(rh == 0);
      said(" rh{}", rh);
      say_constants(constants);
    }
  }
  {
    fg::detail::StreamlineState& sl = fg::detail::streamline_state();
    std::lock_guard held(sl.lock);
    if (!sl.earlier) {
      said(" E-");
    } else if (!*sl.earlier) {
      said(" E0");
    } else {
      said(" E1:{}{}", m4((*sl.earlier)->to_world), m4((*sl.earlier)->to_clip));
    }
  }
  const fg::detail::PresentingState& st = fg::detail::presenting_state();
  said(" tf{} nc{}", st.title_frames.load(), st.no_camera.load());
}

void broken_case() {
  const u32 x = r(4);
  said(" x{}", x);
  const fg::StreamlineProjection p = *fg::StreamlineProjection::make({1000.0f, 0.1f}, 1.0f, {1280, 720}, true);
  if (x == 1) {
    say_camera_constants(fg::StreamlineCameraConstants::of(nullptr, p));
  } else if (x >= 2) {
    const usize ri = r(6);
    const fg::Camera camera{matrix(ri, {1.0f, 2.0f, 3.0f}), 0.1f, 1000.0f, 60.0f, 1.0f};
    const std::optional<fg::View> good = fg::View::of(camera, fg::ViewInputs{{1000.0f, 0.1f}, 1.0471976f, true});
    if (!good) {
      said(" noview");
      return;
    }
    fg::View broken = *good;
    std::optional<fg::View> earlier;
    if (x == 2) {
      broken.to_world[3][0] = 1e300;
      earlier = *good;
    } else {
      broken.from_clip[0][0] = std::numeric_limits<f64>::quiet_NaN();
    }
    const fg::StreamlineCamera cam{broken, earlier};
    say_camera_constants(fg::StreamlineCameraConstants::of(&cam, p));
    const fg::StreamlineCamera fine{*good, broken};
    say_camera_constants(fg::StreamlineCameraConstants::of(&fine, p));
  }
}

void reset() {
  fg::detail::reset_inputs_for_tests();
  fg::detail::reset_streamline_for_tests();
  fg::detail::PresentingState& st = fg::detail::presenting_state();
  st.title_frames.store(0);
  st.no_camera.store(0);
  g_next = 0;
}

void run(u32 n) {
  set_calls();
  for (u32 c = 0; c < n; ++c) {
    g_mix.s = 0x5eed'f3e0ull ^ (u64{c} << 20);
    reset();
    said("c{}:", c);
    const usize ek = r(11);
    g_env = kEnvs[ek] != nullptr ? std::optional<std::string>(kEnvs[ek]) : std::nullopt;
    Base b{};
    b.ni = r(4);
    b.fi = r(5);
    b.vi = r(5);
    b.ai = r(5);
    b.sw = r(4);
    b.inv = r(2);
    usize ri = r(6);
    std::array<f32, 3> at{};
    for (usize j = 0; j < 3; ++j) {
      const u32 p = r(200);
      at[j] = (static_cast<f32>(p) - 100.0f) * 0.25f;
    }
    const u32 steps = r(8) + 1;
    said(" env{} n{} f{} v{} a{} s{} i{}", ek, b.ni, b.fi, b.vi, b.ai, b.sw, b.inv);
    for (u32 step = 0; step < steps; ++step) frame_case(step, ri, at, b);
    broken_case();
    g_out += '\n';
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  std::fflush(stdout);
}

}  // namespace

int gpu_dlssfg_streamline_run(int argc, char** argv) {
  if (argc < 3 || std::string_view(argv[1]) != "gpu-dlssfg-streamline") return -1;
  run(static_cast<u32>(std::strtoul(argv[2], nullptr, 10)));
  return 0;
}
