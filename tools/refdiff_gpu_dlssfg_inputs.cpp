// refdiff mode gpu-dlssfg-inputs: dlssfg.rs's inputs (larp-gpu 06c7b857, 746-983: our copies of the depth and motion
// vectors, dispatched, discard_recording, submitted; texture) against the Rust's own lines on stand-ins (gpu-mods-c
// rs/ crate). Per case: what is asked and generated, whether there is a host and a camera source, the title's three
// textures; then steps drawn (dispatches on three host lists into ten title lists, discards, submits, lists run,
// a present taking the submitted inputs, a texture resized, the state redrawn; one case in 16 floods the lists with
// dispatches), the module's state said after each. Every call the module makes outside itself (DlssfgCalls) says
// itself where the Rust's stand-in does; nothing in the stand-ins draws. Floats are said by their bits. Never two
// draws of the Mix in one expression.
#include <d3d12.h>

#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/dlssfg.h"

using namespace larp;
namespace fg = larp::gpu::dlssfg;
namespace gpu = larp::gpu;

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
bool g_host = false;
bool g_live = false;
std::deque<u32> g_ccr;
u32 g_next_id = 1000;
std::map<u32, D3D12_RESOURCE_DESC> g_descs;  // by texture id: the title's (101..103) and ours (1000..)
std::optional<fg::Camera> g_cam;
std::array<std::vector<std::shared_ptr<void>>, 4> g_held;  // by host list id (1..3)

u32 r(u32 n) { return g_mix.below(n); }

template <class... A>
void said(std::format_string<A...> f, A&&... a) {
  g_out += std::format(f, std::forward<A>(a)...);
}

u32 id_of(const void* p) { return static_cast<u32>(reinterpret_cast<uintptr_t>(p)); }
ID3D12Resource* res(u32 id) { return reinterpret_cast<ID3D12Resource*>(static_cast<uintptr_t>(id)); }
const gpu::list::HostList* host_list(u32 id) {
  return reinterpret_cast<const gpu::list::HostList*>(static_cast<uintptr_t>(id));
}
gpu::object::This this_of(u32 n) { return reinterpret_cast<gpu::object::This>(static_cast<uintptr_t>(n)); }

std::string desc_text(const D3D12_RESOURCE_DESC& d) {
  return std::format("{}:{}x{}x{}m{}f{}fl{:x}al{}", static_cast<i32>(d.Dimension), d.Width, d.Height,
                     d.DepthOrArraySize, d.MipLevels, static_cast<i32>(d.Format), static_cast<i32>(d.Flags),
                     d.Alignment);
}

std::optional<fg::Camera> camera() {
  said(" cam{}", g_cam ? 1 : 0);
  return g_cam;
}

void set_calls() {
  fg::DlssfgCalls c;
  c.log = [](int level, const std::string& text) {
    const char* kind = level >= 3 ? "error" : level == 2 ? "warn" : level == 1 ? "info" : "debug";
    said(" {}<{}>", kind, text);
  };
  c.slfg_live = [] {
    said(" live{}", g_live ? 1 : 0);
    return g_live;
  };
  c.host_resource = [](gpu::object::This resource) -> ID3D12Resource* {
    const u32 n = id_of(resource);
    said(" hr{}", n);
    return n >= 1 && n <= 3 ? res(100 + n) : nullptr;
  };
  c.desc = [](ID3D12Resource* texture, D3D12_RESOURCE_DESC* out) {
    said(" gd{}", id_of(texture));
    *out = g_descs[id_of(texture)];
  };
  c.create_texture = [](const D3D12_RESOURCE_DESC* desc,
                        i32 state) -> std::optional<std::expected<ID3D12Resource*, std::string>> {
    said(" host{}", g_host ? 1 : 0);
    if (!g_host) return std::nullopt;
    u32 way = 0;
    if (!g_ccr.empty()) {
      way = g_ccr.front();
      g_ccr.pop_front();
    }
    said(" ccr[{} h1 n0 hf0 s{:x} cv0]{}", desc_text(*desc), state, way);
    if (way == 1) return std::unexpected(std::format("refused 0x8007000E #{}", desc->Width % 7));
    if (way == 2) return static_cast<ID3D12Resource*>(nullptr);
    const u32 id = g_next_id++;
    g_descs[id] = *desc;
    return res(id);
  };
  c.texture_made = [](ID3D12Resource* texture) { said(" hm{}h1 rs{}", id_of(texture), id_of(texture)); };
  c.release = [](ID3D12Resource* texture) { said(" rel{}", id_of(texture)); };
  c.uses = [](const gpu::list::HostList* list, gpu::object::This resource, u32 state) {
    said(" us{}:{}:{:x}", id_of(list), id_of(resource), state);
  };
  c.cardzones_own = [](const gpu::list::HostList* list, const char* name) {
    said(" own{}[{}]", id_of(list), name);
  };
  c.transitions = [](const gpu::list::HostList* list, ID3D12Resource* a, ID3D12Resource* b, i32 before, i32 after) {
    said(" rb{}[{}:{:x}>{:x}][{}:{:x}>{:x}]", id_of(list) + 10, id_of(a), before, after, id_of(b), before, after);
  };
  c.copy_resource = [](const gpu::list::HostList* list, ID3D12Resource* to, ID3D12Resource* from) {
    said(" cp{}:{}<{}", id_of(list) + 10, id_of(to), id_of(from));
  };
  c.hold = [](const gpu::list::HostList* list, std::shared_ptr<void> thing) {
    said(" hold{}", id_of(list));
    g_held[id_of(list)].push_back(std::move(thing));
  };
  fg::set_dlssfg_calls(c);
}

void clear_held(u32 list) {
  std::vector<std::shared_ptr<void>>& h = g_held[list];
  while (!h.empty()) h.erase(h.begin());
}

f32 fl() {
  const u32 k = r(8);
  switch (k) {
    case 0: return 0.0f;
    case 1: return -0.0f;
    case 2: return std::bit_cast<f32>(0x7fc0'0000u);
    case 3: return 1.5f;
    case 4: {
      const u32 v = r(100'000);
      return std::bit_cast<f32>(0x3f00'0000u + v * 37);
    }
    default: {
      const u32 v = r(4000);
      return static_cast<f32>(v) / 7.0f;
    }
  }
}

u32 pick(u32 k, std::array<u32, 3> of) { return of[k]; }

D3D12_RESOURCE_DESC desc() {
  const u32 w = r(3);
  const u32 h = r(3);
  const u32 f = r(3);
  const u32 fl = r(8);
  const u32 al = r(3);
  const u32 m = r(2);
  D3D12_RESOURCE_DESC d{};
  d.Dimension = static_cast<D3D12_RESOURCE_DIMENSION>(3);
  d.Alignment = pick(al, {0, 65536, 4'194'304});
  d.Width = pick(w, {64, 128, 1920});
  d.Height = pick(h, {64, 72, 1080});
  d.DepthOrArraySize = 1;
  d.MipLevels = static_cast<u16>(1 + m);
  d.Format = static_cast<DXGI_FORMAT>(pick(f, {10, 40, 16}));
  d.Flags = static_cast<D3D12_RESOURCE_FLAGS>(fl);
  return d;
}

void redesc(u32 t) {
  const D3D12_RESOURCE_DESC d = desc();
  g_descs[101 + t] = d;
  said(" t{}={}", t + 1, desc_text(d));
}

void the_state() {
  const u32 ge = r(4);
  fg::detail::state().generated_each.store(ge);
  const u32 a = r(3);
  fg::detail::state().asked.store(a);
  const u32 l = r(2);
  g_live = l == 1;
  const u32 h = r(6);
  g_host = h != 0;
  said(" ge{} a{} l{} h{}", ge, a, l, h != 0 ? 1 : 0);
}

std::string f2(std::array<f32, 2> v) {
  return std::format("{:x},{:x}", std::bit_cast<u32>(v[0]), std::bit_cast<u32>(v[1]));
}

std::string inputs_text(const fg::Inputs& i) {
  std::string cam;
  if (!i.camera) {
    cam = "-";
  } else {
    const fg::Camera& c = *i.camera;
    for (const auto& row : c.matrix) {
      for (const f32 v : row) cam += std::format("{:x},", std::bit_cast<u32>(v));
    }
    cam += std::format("{:x},{:x},{:x},{:x}", std::bit_cast<u32>(c.near_plane), std::bit_cast<u32>(c.far_plane),
                       std::bit_cast<u32>(c.fov_degrees), std::bit_cast<u32>(c.aspect));
  }
  return std::format("{}:{} r{}x{} vs{}x{} sc{} j{} re{} pl{} fov{:x} di{} vj{} vo{} cam{}", id_of(i.copies->depth),
                     id_of(i.copies->vectors), i.render[0], i.render[1], i.vectors_size[0], i.vectors_size[1],
                     f2(i.vectors_scale), f2(i.jitter), i.reset ? 1 : 0, f2(i.planes), std::bit_cast<u32>(i.fov),
                     i.depth_inverted ? 1 : 0, i.vectors_jittered ? 1 : 0, i.vectors_at_output ? 1 : 0, cam);
}

void show() {
  fg::detail::InputState& s = fg::detail::inputs_state();
  std::string out = " P[";
  {
    std::lock_guard held(s.pending_lock);
    for (const auto& [k, i] : s.pending) out += std::format("k{}<{}>", k, inputs_text(i));
  }
  out += std::format("] a{}", s.pending_any.load() ? 1 : 0);
  {
    std::lock_guard held(s.submitted_lock);
    if (!s.submitted) {
      out += " S-";
    } else {
      out += std::format(" S<{}>", inputs_text(*s.submitted));
    }
  }
  {
    std::lock_guard held(s.copies_lock);
    if (!s.copies) {
      out += " C-";
    } else {
      const fg::InputCopies& c = *s.copies;
      const auto& k = c.made_for;
      out += std::format(" C{}:{} {}x{}f{},{}x{}f{} n{}", id_of(c.depth), id_of(c.vectors), k[0].width, k[0].height,
                         k[0].format, k[1].width, k[1].height, k[1].format, s.copies.use_count());
    }
  }
  out += std::format(" #{},{},{}", s.copied.load(), s.unsubmitted.load(), s.copies_made.load());
  g_out += out;
}

void dispatch_op() {
  const u32 li = r(3);
  const u32 tl = r(10);
  const u32 title_list = tl + 1;
  g_ccr.clear();
  const u32 n = r(3);
  for (u32 k = 0; k < n; ++k) {
    const u32 w = r(8);
    const u32 way = w <= 5 ? 0 : w - 5;
    g_ccr.push_back(way);
  }
  const u32 ck = r(3);
  if (ck == 0) {
    g_cam.reset();
  } else {
    fg::Camera cam;
    for (auto& row : cam.matrix) {
      for (f32& v : row) v = fl();
    }
    const f32 near_plane = fl();
    const f32 far_plane = fl();
    const f32 fov_degrees = fl();
    const f32 aspect = fl();
    cam.near_plane = near_plane;
    cam.far_plane = far_plane;
    cam.fov_degrees = fov_degrees;
    cam.aspect = aspect;
    g_cam = cam;
  }
  const u32 dk = r(8);
  const u32 depth = dk <= 5 ? 1 : dk == 6 ? 2 : 4;
  const u32 vk = r(8);
  const u32 vectors = vk <= 5 ? 2 : vk == 6 ? 3 : 4;
  const u32 r0 = r(4000);
  const u32 r1 = r(4000);
  const u32 u0 = r(8000);
  const u32 u1 = r(8000);
  const f32 s0 = fl();
  const f32 s1 = fl();
  const f32 j0 = fl();
  const f32 j1 = fl();
  const u32 re = r(4);
  const f32 p0 = fl();
  const f32 p1 = fl();
  const f32 fov = fl();
  const u32 di = r(2);
  const u32 vj = r(2);
  const u32 vo = r(2);
  fg::Dispatched d;
  d.depth = this_of(depth);
  d.vectors = this_of(vectors);
  d.render[0] = r0 + 1;
  d.render[1] = r1 + 1;
  d.upscale[0] = u0 + 1;
  d.upscale[1] = u1 + 1;
  d.vectors_scale[0] = s0;
  d.vectors_scale[1] = s1;
  d.jitter[0] = j0;
  d.jitter[1] = j1;
  d.reset = re == 0;
  d.planes[0] = p0;
  d.planes[1] = p1;
  d.fov = fov;
  d.depth_inverted = di == 1;
  d.vectors_jittered = vj == 1;
  d.vectors_at_output = vo == 1;
  const u32 list = li + 1;
  said(" D{}:{}:{}:{}:{}:{}", list, title_list, depth, vectors, n, ck);
  fg::dispatched(host_list(list), this_of(title_list), d);
}

void a_case() {
  the_state();
  const u32 cs = r(4);
  if (cs != 0) fg::set_camera_source(camera);
  said(" cs{}", cs != 0 ? 1 : 0);
  for (u32 t = 0; t < 3; ++t) redesc(t);
  const u32 flood = r(16);
  u32 n = 0;
  if (flood == 0) {
    const u32 more = r(6);
    n = 14 + more;
  } else {
    const u32 more = r(12);
    n = 3 + more;
  }
  said(" f{}", flood == 0 ? 1 : 0);
  for (u32 step = 0; step < n; ++step) {
    const u32 op = flood == 0 ? r(5) : r(14);
    said(" |{}:{}", step, op);
    if (op <= 4) {
      dispatch_op();
    } else if (op == 5 || op == 6) {
      const u32 k = r(10);
      fg::discard_recording(this_of(k + 1));
    } else if (op == 7 || op == 8) {
      const u32 m = r(5);
      std::vector<gpu::object::This> lists;
      std::string text = "[";
      for (u32 k = 0; k < m; ++k) {
        const u32 x = r(10);
        lists.push_back(this_of(x + 1));
        text += std::format("{}{}", k ? ", " : "", x + 1);
      }
      said(" {}]", text);
      fg::submitted(lists);
    } else if (op == 9 || op == 10) {
      const u32 li = r(3);
      said(" ran{}", li + 1);
      clear_held(li + 1);
    } else if (op == 11) {
      fg::detail::InputState& s = fg::detail::inputs_state();
      std::optional<fg::Inputs> taken;
      {
        std::lock_guard held(s.submitted_lock);
        taken = std::exchange(s.submitted, std::nullopt);
      }
      said(" take{}", taken ? 1 : 0);
      taken.reset();
    } else if (op == 12) {
      const u32 t = r(3);
      redesc(t);
    } else {
      the_state();
    }
    show();
  }
  said(" end");
  for (u32 li = 1; li <= 3; ++li) clear_held(li);
  // As the Rust's driver: pending let go in order, then the submitted inputs, then the copies (the counts kept).
  fg::detail::InputState& s = fg::detail::inputs_state();
  {
    std::lock_guard held(s.pending_lock);
    while (!s.pending.empty()) s.pending.erase(s.pending.begin());
  }
  {
    std::optional<fg::Inputs> taken;
    {
      std::lock_guard held(s.submitted_lock);
      taken = std::exchange(s.submitted, std::nullopt);
    }
  }
  {
    std::shared_ptr<fg::InputCopies> taken;
    {
      std::lock_guard held(s.copies_lock);
      taken = std::exchange(s.copies, nullptr);
    }
  }
  show();
}

void run(u32 n) {
  set_calls();
  for (u32 c = 0; c < n; ++c) {
    g_mix.s = 0x5eed'f2f2ull ^ (u64{c} << 20);
    fg::detail::reset_for_tests();
    g_next_id = 1000;
    said("c{}:", c);
    a_case();
    g_out += '\n';
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  std::fflush(stdout);
}

}  // namespace

int gpu_dlssfg_inputs_run(int argc, char** argv) {
  if (argc < 3 || std::string_view(argv[1]) != "gpu-dlssfg-inputs") return -1;
  run(static_cast<u32>(std::strtoul(argv[2], nullptr, 10)));
  return 0;
}
