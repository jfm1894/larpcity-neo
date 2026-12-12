// refdiff mode gpu-dlssfg-feature: dlssfg.rs's feature (larp-gpu 06c7b857: make_feature, make_ngx, NgxFeature's
// letting go, evaluate, Pictures/InputCopies let go) against the Rust's own lines on stand-ins (gpu-mods-c rs/ crate).
// Per case: NGX's core (a fake parameter map whose Set overloads say themselves through its table as the core's is
// called), the host, FSR's and MVFG's contexts and the feature to make are drawn; the feature is made and let go; then
// an evaluation on drawn pictures, inputs and view, and what was made and kept is said. Every call the module makes
// outside itself (DlssfgCalls) says itself where the Rust's stand-in does; nothing in the stand-ins draws. Never two
// draws of the Mix in one expression.
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/fsrfg.h"
#include "larp/gpu/mvfg.h"
#include <d3d12.h>
#include <algorithm>

using namespace larp;
namespace fg = larp::gpu::dlssfg;
namespace dl = larp::gpu::dlss;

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
u32 g_ngx_k = 0;
u32 g_alloc_code = 1;
bool g_alloc_null = false;
u32 g_create_code = 1;
bool g_create_null = false;
usize g_create_handle = 0;
u32 g_rel = 1;
u32 g_eval = 1;
bool g_host = false;
u32 g_fsrmk = 0;
// fsrfg's and mvfg's real contexts behind silent stand-ins: the runtime (ffx::Api) and mvfg's D3D12 calls.
usize g_mv_next = 0;   // stand-in D3D12 objects of mvfg, numbered by a counter
bool g_mv_mark = false;  // the next texture made is a context's first (its release: the context let go)
std::vector<usize> g_mv_firsts;
void set_generator_stand_ins();
u32 g_mvmk = 0;

u32 r(u32 n) { return g_mix.below(n); }

template <class... A>
void said(std::format_string<A...> f, A&&... a) {
  g_out += std::format(f, std::forward<A>(a)...);
}

usize id(const void* p) { return reinterpret_cast<usize>(p); }
ID3D12Resource* res(usize i) { return reinterpret_cast<ID3D12Resource*>(i); }

u64 memory_of(u32 k) {
  switch (k) {
    case 1: return 0;
    case 2: return (u64{37} << 20) + 5;
    default: return 123;
  }
}

// ---- NGX's fake core.
void su(dl::Params*, const char* name, u32 v) { said(" su[{}]={:x}", name, v); }
void sf(dl::Params*, const char* name, f32 v) { said(" sf[{}]={:x}", name, std::bit_cast<u32>(v)); }
void sr(dl::Params*, const char* name, void* v) { said(" sr[{}]={:x}", name, id(v)); }
void sp(dl::Params*, const char* name, const void* v) {
  std::string s;
  const f32* f = static_cast<const f32*>(v);
  for (usize i = 0; i < 16; ++i) {
    if (i > 0) s += ',';
    s += std::format("{:x}", std::bit_cast<u32>(f[i]));
  }
  said(" sp[{}]={}", name, s);
}

std::array<std::array<usize, 17>, 2> g_vtables{};
std::array<dl::Params, 2> g_params{};
std::array<dl::Ngx, 2> g_ngx{};

u32 alloc(dl::Params** out) {
  said(" alloc");
  *out = g_alloc_null ? nullptr : &g_params[g_ngx_k - 1];
  return g_alloc_code;
}
u32 des(dl::Params*) {
  said(" destroy");
  return 1;
}
u32 create(void* list, i32 feature, dl::Params*, void** handle) {
  said(" create{:x},{}", id(list), feature);
  *handle = g_create_null ? nullptr : reinterpret_cast<void*>(g_create_handle);
  return g_create_code;
}
u32 evaluate(void* list, const void* handle, const dl::Params*, const void* progress) {
  said(" evaluate{:x},{:x},{}", id(list), id(handle), progress == nullptr ? 1 : 0);
  return g_eval;
}
u32 release(void* handle) {
  said(" release{:x}", id(handle));
  return g_rel;
}

void make_core() {
  for (usize k = 0; k < 2; ++k) {
    const dl::Layout& layout = dl::kLayouts[k];
    g_vtables[k][layout.set_u32] = reinterpret_cast<usize>(&su);
    g_vtables[k][layout.set_f32] = reinterpret_cast<usize>(&sf);
    g_vtables[k][layout.set_d3d12] = reinterpret_cast<usize>(&sr);
    g_vtables[k][layout.set_pointer] = reinterpret_cast<usize>(&sp);
    g_params[k].vtable = g_vtables[k].data();
    g_ngx[k].allocate = alloc;
    g_ngx[k].destroy = des;
    g_ngx[k].create = create;
    g_ngx[k].evaluate = evaluate;
    g_ngx[k].release = release;
    g_ngx[k].layout = layout;
  }
}

void set_calls() {
  fg::DlssfgCalls c;
  c.log = [](int level, const std::string& text) {
    said(" {}<{}>", level >= 3 ? "error" : level == 2 ? "warn" : level == 1 ? "info" : "debug", text);
  };
  c.ngx = []() -> const dl::Ngx* {
    const u32 k = g_ngx_k;
    said(" ngx{}", k);
    return k == 0 ? nullptr : &g_ngx[k - 1];
  };
  c.unlock_loaded_providers = [] { said(" unlock"); };
  c.release = [](ID3D12Resource* t) { said(" rel{:x}", id(t)); };
  c.log_video_memory = [](const char* when) {
    const bool h = g_host;
    said(" host{}", h ? 1 : 0);
    if (h) said(" vm[{}]", when);
  };
  c.fsrfg_make = [](larp::gpu::ffx::Library library, std::array<u32, 2> size, i32 format, std::array<u32, 2> render,
                    u32 flags) -> std::expected<larp::gpu::fsrfg::Context, std::string> {
    const u32 k = g_fsrmk;
    const u32 lib = static_cast<u32>(library);
    said(" fsrmake{} {}x{} f{} r{}x{} fl{:x} ={}", lib, size[0], size[1], format, render[0], render[1], flags, k);
    if (k == 0) return std::unexpected(std::format("no context {}", lib));
    // A real context, made and destroyed through the silent stand-in runtime (its destruction says " fsrctx drop").
    std::expected<larp::gpu::fsrfg::Context, std::string> made =
        larp::gpu::fsrfg::Context::make(library, size, format, render, flags);
    if (!made) return std::unexpected("stand-in runtime: " + made.error());
    larp::gpu::fsrfg::Context context = std::move(*made);
    context.provider = std::format("fsr 3.1.{}", k);
    context.memory = memory_of(k);
    return context;
  };
  c.mvfg_make = [](std::array<u32, 2> size, i32 format,
                   std::array<u32, 2> render) -> std::expected<larp::gpu::mvfg::Context, std::string> {
    const u32 k = g_mvmk;
    said(" mvmake {}x{} f{} r{}x{} ={}", size[0], size[1], format, render[0], render[1], k);
    if (k == 0) return std::unexpected(std::string("no shaders"));
    // A real context, made through the silent stand-in D3D12 calls (its first texture's release says " mvctx drop").
    g_mv_mark = true;
    std::expected<larp::gpu::mvfg::Context, std::string> made = larp::gpu::mvfg::Context::make(size, format, render);
    if (!made) return std::unexpected("stand-in D3D12: " + made.error());
    larp::gpu::mvfg::Context context = std::move(*made);
    context.memory = memory_of(k);
    return context;
  };
  fg::set_dlssfg_calls(c);
  set_generator_stand_ins();
}

f32 f32_of() {
  const u32 k = r(8);
  switch (k) {
    case 0: return 0.0f;
    case 1: return -0.0f;
    case 2: return 1.0f;
    case 3: return 0.5f;
    case 4: return std::numeric_limits<f32>::quiet_NaN();
    case 5: return 1e30f;
    case 6: return -3.25f;
    default: {
      const u32 v = r(1000);
      return static_cast<f32>(v) / 7.0f;
    }
  }
}

f64 f64_of() {
  const u32 k = r(8);
  switch (k) {
    case 0: return 0.0;
    case 1: return -0.0;
    case 2: return 1.0;
    case 3: return -1.0;
    case 4: return 0.25;
    case 5: return 1e300;
    case 6: return std::numeric_limits<f64>::quiet_NaN();
    default: {
      const u32 v = r(1000);
      return static_cast<f64>(v) / 3.0;
    }
  }
}

fg::M4 m4() {
  fg::M4 m{};
  for (auto& row : m) {
    for (f64& v : row) v = f64_of();
  }
  return m;
}

fg::F4 m4f() {
  fg::F4 m{};
  for (auto& row : m) {
    for (f32& v : row) v = f32_of();
  }
  return m;
}

u32 size_of(u32 k) { return k == 0 ? 0u : k == 1 ? 1u : k == 2 ? 1920u : 3840u; }
i32 format_of(u32 k) { return k == 0 ? 10 : k == 1 ? 28 : k == 2 ? 24 : 87; }

void one_case() {
  const u32 nk = r(3);
  g_ngx_k = nk;
  const u32 ac = r(5);
  const u32 an = r(6);
  g_alloc_code = ac == 0 ? 0xBAD0'0001u : 1u;
  g_alloc_null = an == 0;
  const u32 cc = r(5);
  const u32 cn = r(6);
  const u32 ch = r(8);
  g_create_code = cc == 0 ? 0xBAD0'0004u : cc == 1 ? 0xBAD0'000Bu : 1u;
  g_create_null = cn == 0;
  g_create_handle = 0x5000 + usize{ch};
  const u32 rc = r(4);
  g_rel = rc == 0 ? 0xBAD0'0002u : 1u;
  const u32 ec = r(3);
  g_eval = ec == 0 ? 0xBAD0'0003u : ec == 1 ? 0xBAD0'000Bu : 1u;
  const u32 host = r(3);
  g_host = host != 0;
  const u32 fk = r(4);
  g_fsrmk = fk;
  const u32 mk = r(4);
  g_mvmk = mk;
  const u32 ge = r(6);
  fg::detail::state().generated_each.store(ge, std::memory_order_relaxed);
  const u32 g = r(4);
  const u32 w = r(4);
  const u32 h = r(4);
  const u32 fm = r(4);
  const u32 rw = r(4);
  const u32 rh = r(4);
  const u32 fl = r(3);
  const u32 flags = fl == 0 ? 0u : fl == 1 ? 1u : 0x2cu;
  fg::Made made;
  made.generator = fg::kAllGenerators[g];
  made.picture = fg::PictureKey{size_of(w), size_of(h), format_of(fm)};
  made.render = {size_of(rw), size_of(rh)};
  made.flags = flags;
  const u32 lid = r(16);
  auto* list = reinterpret_cast<ID3D12GraphicsCommandList*>(0x100 + usize{lid});
  said(" n{} a{},{} c{},{},{} r{} e{} h{} fk{} mk{} ge{} g{} p{},{},{} r{},{} fl{} l{}", nk, ac, an, cc, cn, ch, rc, ec,
       host, fk, mk, ge, g, w, h, fm, rw, rh, fl, lid);
  std::optional<fg::Feature> feature = fg::make_feature(list, made);
  if (!feature) {
    said(" none");
  } else {
    std::string kind;
    if (const auto* n = std::get_if<0>(&feature->of)) {
      kind = std::format("ngx{:x}", n->handle);
    } else if (const auto* c = std::get_if<1>(&feature->of)) {
      kind = std::format("fsr[{}]{}", c->provider, c->memory);
    } else {
      kind = std::format("mvfg{}", std::get<2>(feature->of).memory);
    }
    said(" made {} eq{}", kind, feature->made_for == made ? 1 : 0);
  }
  feature.reset();
  said(" |");

  // An evaluation.
  const u32 hk = r(8);
  const usize fp = nk == 0 ? usize{0x9} : id(&g_params[nk - 1]);
  std::optional<fg::NgxFeature> ngx_feature(std::in_place, 0x6000 + usize{hk}, fp);
  const u32 n = r(3);
  std::optional<fg::Pictures> pictures(std::in_place);
  pictures->kept = res(0x200);
  for (u32 i = 0; i <= n; ++i) pictures->generated.push_back(res(0x210 + usize{i}));
  const u32 no = r(3);
  for (u32 i = 0; i < no; ++i) {
    const u32 of = r(4);
    pictures->over.emplace_back(res(0x220 + usize{i}), format_of(of));
    pictures->over_for.push_back(fg::TextureKey{u64{size_of(of)}, size_of(of), format_of(of)});
  }
  const u32 pf = r(4);
  pictures->made_for = fg::PictureKey{1920, 1080, format_of(pf)};
  const u32 iw = r(4);
  const u32 ih = r(4);
  const u32 vw = r(4);
  const u32 vh = r(4);
  auto copies = std::make_shared<fg::InputCopies>();
  copies->depth = res(0x300);
  copies->vectors = res(0x301);
  copies->made_for = {fg::TextureKey{1, 2, 3}, fg::TextureKey{4, 5, 6}};
  const f32 vs0 = f32_of();
  const f32 vs1 = f32_of();
  const f32 j0 = f32_of();
  const f32 j1 = f32_of();
  const u32 di = r(2);
  const u32 vj = r(2);
  std::optional<fg::Inputs> inputs(std::in_place);
  inputs->copies = std::move(copies);
  inputs->render = {size_of(iw), size_of(ih)};
  inputs->vectors_size = {size_of(vw), size_of(vh)};
  inputs->vectors_scale = {vs0, vs1};
  inputs->jitter = {j0, j1};
  inputs->reset = false;
  inputs->planes = {0.1f, 100.0f};
  inputs->fov = 1.0f;
  inputs->depth_inverted = di == 1;
  inputs->vectors_jittered = vj == 1;
  inputs->vectors_at_output = false;
  fg::View view;
  view.to_world = m4();
  view.from_world = m4();
  view.to_clip = m4();
  view.from_clip = m4();
  view.near_plane = f32_of();
  view.far_plane = f32_of();
  view.fov = f32_of();
  view.aspect = f32_of();
  const fg::F4 clip_to_earlier = m4f();
  const fg::F4 earlier_to_clip = m4f();
  const u32 rs = r(2);
  const u32 count = r(4);
  const u32 hu = r(2);
  ID3D12Resource* hud = res(0x400);
  const u32 index = r(n + 1) + 1;
  said(" hk{} n{} no{} pf{} i{},{} v{},{} di{} vj{} rs{} c{} hu{} x{}", hk, n, no, pf, iw, ih, vw, vh, di, vj, rs, count,
       hu, index);
  fg::Evaluation e;
  e.feature = &*ngx_feature;
  e.pictures = &*pictures;
  e.inputs = &*inputs;
  e.view = &view;
  e.clip_to_earlier = clip_to_earlier;
  e.earlier_to_clip = earlier_to_clip;
  e.reset = rs == 1;
  e.count = count;
  e.hudless = hu == 1 ? hud : nullptr;
  const u32 result = fg::evaluate(list, e, index);
  said(" ev{:x} |", result);
  ngx_feature.reset();
  said(" rel{:x}", id(hud));  // the Rust's hud, a resource of its own, let go here
  pictures.reset();
  inputs.reset();
  std::string fs;
  for (const fg::Generator x : fg::kAllGenerators) {
    if (!fs.empty()) fs += ',';
    fs += std::format("{}", fg::features_made(x));
  }
  std::string runs = "-";
  {
    fg::detail::State& s = fg::detail::state();
    const std::lock_guard<std::mutex> l(s.fsr_runs_lock);
    if (s.fsr_runs) runs = *s.fsr_runs;
  }
  said(" F{} runs={}", fs, runs);
}

void run(u32 n) {
  make_core();
  set_calls();
  for (u32 c = 0; c < n; ++c) {
    g_mix.s = 0x5eed'f3b0ull ^ (u64{c} << 20);
    fg::detail::reset_features_for_tests();
    {
      fg::detail::State& s = fg::detail::state();
      const std::lock_guard<std::mutex> l(s.fsr_runs_lock);
      s.fsr_runs.reset();
    }
    fg::detail::state().generated_each.store(0, std::memory_order_relaxed);
    said("c{}:", c);
    one_case();
    g_out += '\n';
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  std::fflush(stdout);
}


u32 __cdecl ffx_create(larp::gpu::ffx::Context* c, larp::gpu::ffx::Header*, const void*) {
  *c = reinterpret_cast<larp::gpu::ffx::Context>(usize{0xF5C});
  return larp::gpu::ffx::kOk;
}
u32 __cdecl ffx_destroy(larp::gpu::ffx::Context*, const void*) {
  said(" fsrctx drop");
  return larp::gpu::ffx::kOk;
}
u32 __cdecl ffx_configure(larp::gpu::ffx::Context*, const larp::gpu::ffx::Header*) { return larp::gpu::ffx::kOk; }
u32 __cdecl ffx_query(larp::gpu::ffx::Context*, larp::gpu::ffx::Header*) { return 1; }
u32 __cdecl ffx_dispatch(larp::gpu::ffx::Context*, const larp::gpu::ffx::Header*) { return larp::gpu::ffx::kOk; }
const larp::gpu::ffx::Api g_ffx_api{ffx_create, ffx_destroy, ffx_configure, ffx_query, ffx_dispatch};

ID3D12Device* mv_device() { return reinterpret_cast<ID3D12Device*>(usize{0xDE0}); }

void set_generator_stand_ins() {
  larp::gpu::fsrfg::FsrfgCalls f;
  f.api = [](larp::gpu::ffx::Library) -> const larp::gpu::ffx::Api* { return &g_ffx_api; };
  f.backend = []() -> std::optional<larp::gpu::ffx::BackendDx12> { return larp::gpu::ffx::BackendDx12{}; };
  f.provider = [](larp::gpu::ffx::Library, larp::gpu::ffx::Context*) -> std::optional<std::string> { return std::nullopt; };
  f.resource = [](ID3D12Resource* t, u32 state) {
    larp::gpu::ffx::Resource r;
    r.resource = t;
    r.state = state;
    return r;
  };
  f.log = [](int, const std::string&) {};
  larp::gpu::fsrfg::set_fsrfg_calls(f);
  using larp::gpu::host::WinError;
  larp::gpu::mvfg::MvfgCalls m;
  m.env = [](const char*) -> std::optional<std::string> { return std::nullopt; };
  m.log = [](int, const std::string&) {};
  m.clock_ms = []() -> u64 { return 0; };
  m.host_device = [] { return mv_device(); };
  m.serialize_root_signature =
      [](const D3D12_ROOT_SIGNATURE_DESC*) -> std::expected<std::optional<std::vector<u8>>, WinError> {
    return std::optional<std::vector<u8>>(std::vector<u8>{1, 2, 3, 4});
  };
  m.create_root_signature = [](ID3D12Device*, u32, const u8*, usize) -> std::expected<ID3D12RootSignature*, WinError> {
    return reinterpret_cast<ID3D12RootSignature*>((++g_mv_next) << 4);
  };
  m.create_descriptor_heap = [](ID3D12Device*,
                                const D3D12_DESCRIPTOR_HEAP_DESC*) -> std::expected<ID3D12DescriptorHeap*, WinError> {
    return reinterpret_cast<ID3D12DescriptorHeap*>((++g_mv_next) << 4);
  };
  m.heap_cpu_start = [](ID3D12DescriptorHeap*) -> usize { return 0x1000; };
  m.heap_gpu_start = [](ID3D12DescriptorHeap*) -> u64 { return 0x2000; };
  m.increment_size = [](ID3D12Device*, u32) -> u32 { return 32; };
  m.compile = [](std::string_view, const char*, const char*) -> std::expected<std::vector<u8>, WinError> {
    return std::vector<u8>{1, 2, 3, 4};
  };
  m.create_compute_pipeline = [](ID3D12Device*,
                                 const D3D12_COMPUTE_PIPELINE_STATE_DESC*) -> std::expected<ID3D12PipelineState*, WinError> {
    return reinterpret_cast<ID3D12PipelineState*>((++g_mv_next) << 4);
  };
  m.create_committed_resource = [](ID3D12Device*, const D3D12_HEAP_PROPERTIES*, u32, const D3D12_RESOURCE_DESC*, u32,
                                   const D3D12_CLEAR_VALUE*, ID3D12Resource** made) -> std::expected<void, WinError> {
    const usize k = ++g_mv_next;
    if (g_mv_mark) g_mv_firsts.push_back(k);
    g_mv_mark = false;
    *made = reinterpret_cast<ID3D12Resource*>(k << 4);
    return {};
  };
  m.release = [](void* object) {
    const auto at = std::find(g_mv_firsts.begin(), g_mv_firsts.end(), reinterpret_cast<usize>(object) >> 4);
    if (at == g_mv_firsts.end()) return;
    g_mv_firsts.erase(at);
    said(" mvctx drop");
  };
  larp::gpu::mvfg::set_mvfg_calls(m);
}
}  // namespace

int gpu_dlssfg_feature_run(int argc, char** argv) {
  if (argc < 3 || std::string_view(argv[1]) != "gpu-dlssfg-feature") return -1;
  run(static_cast<u32>(std::strtoul(argv[2], nullptr, 10)));
  return 0;
}
