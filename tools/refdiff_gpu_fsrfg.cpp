// refdiff gpu-fsrfg <n>: fsrfg.rs (fsrfg.cpp: flags, Context's make/generate/destroy) against the Rust's (rd13's own
// crate: fsrfg.rs 37-380 verbatim, ffx.rs's pure parts, backend and provider verbatim, the same driver). The runtime's
// entry points here are the Rust's stand-ins: each says what it is given, field by field (floats as bits); one call in
// the world's odds fails with a code drawn from kCodes; create can answer OK with no context. ffx::api is set to them
// (ffx::detail::set_api) so that ffx::provider is ffx's own; FsrfgCalls api/backend/resource are the Rust's
// stand-ins. One world at a time (" Z", one case in 24): the three slots emptied in order, the runtimes there or
// not, the host, the odds. Then 1-6 steps: flags " fl", make " mk", drop " dr", generate " g", a runtime " ap", the
// host " ho", the odds " od"; then the slots' state. Never two draws of the Mix in one expression.
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/ffx.h"
#include "larp/gpu/fsrfg.h"

namespace {

using namespace larp;
namespace fg = larp::gpu::fsrfg;
namespace ffx = larp::gpu::ffx;

struct Mix {
  u64 s = 0xf5f9'0001;
  u64 next() {
    s += 0x9e37'79b9'7f4a'7c15ull;
    u64 z = s;
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
};
Mix g_mix;
u32 r(u32 n) { return static_cast<u32>(g_mix.next() % n); }

std::string g_said;
template <class... A>
void said(std::format_string<A...> f, A&&... a) {
  g_said += std::format(f, std::forward<A>(a)...);
}

// ---- the world ----
u32 g_odds = 0;
u64 g_next_context = 1;
bool g_api_on[2] = {false, false};
bool g_host_on = true;
constexpr std::array<u32, 5> kCodes{1, 2, 6, 0x8000'0000u, 0xFFFF'FFFFu};

u32 outcome() {
  if (g_odds == 0 || r(g_odds) != 0) return ffx::kOk;
  const usize c = r(5);
  return kCodes[c];
}

std::string res_text(const ffx::Resource& x) {
  const ffx::ResourceDescription& d = x.description;
  return std::format("{:x},{},{},{},{},{},{},{},{},{}", reinterpret_cast<usize>(x.resource), d.kind, d.format, d.width,
                     d.height, d.depth, d.mip_count, d.flags, d.usage, x.state);
}
u32 bits(f32 v) { return std::bit_cast<u32>(v); }
std::string bits2(const std::array<f32, 2>& v) { return std::format("{:08x},{:08x}", bits(v[0]), bits(v[1])); }
std::string bits3(const std::array<f32, 3>& v) {
  return std::format("{:08x},{:08x},{:08x}", bits(v[0]), bits(v[1]), bits(v[2]));
}

u32 __cdecl sb_create(ffx::Context* context, ffx::Header* header, const void* alloc) {
  said(" cx{}", alloc == nullptr ? 1 : 0);
  for (ffx::Header* p = header; p != nullptr; p = p->next) {
    const u64 kind = p->kind;
    said(":{:x}", kind);
    if (kind == ffx::kCreateFramegeneration) {
      const auto* d = reinterpret_cast<const fg::detail::CreateDesc*>(p);
      said("[{:x},{},{},{},{},{}]", d->flags, d->display[0], d->display[1], d->max_render[0], d->max_render[1],
           d->format);
    } else if (kind == ffx::kCreateFramegenerationVersion) {
      said("[{:x}]", reinterpret_cast<const fg::detail::CreateVersion*>(p)->version);
    } else if (kind == ffx::kCreateBackendDx12) {
      said("[{:x}]", reinterpret_cast<usize>(reinterpret_cast<const ffx::BackendDx12*>(p)->device));
    } else {
      said("[?]");
    }
  }
  const u32 code = outcome();
  said("={:x}", code);
  if (code == ffx::kOk) {
    const bool none = g_odds != 0 && r(g_odds * 2) == 0;
    if (none) {
      said("n");
    } else {
      const u64 id = g_next_context++;
      said("h{}", id);
      *context = reinterpret_cast<ffx::Context>(static_cast<usize>(id << 8));
    }
  }
  return code;
}

u32 __cdecl sb_destroy(ffx::Context* context, const void* alloc) {
  said(" ds{:x},{}", reinterpret_cast<usize>(*context), alloc == nullptr ? 1 : 0);
  const u32 code = outcome();
  said("={:x}", code);
  return code;
}

u32 __cdecl sb_configure(ffx::Context* context, const ffx::Header* header) {
  const u64 kind = header->kind;
  said(" cf{:x}:{:x}", reinterpret_cast<usize>(*context), kind);
  if (kind == ffx::kConfigureFramegeneration) {
    const auto* d = reinterpret_cast<const fg::detail::Configure*>(header);
    said("[{:x},{:x},{:x},{:x},{:x},{},{},{},{:x},{},{},{},{},{},{},{}]", reinterpret_cast<usize>(d->swap_chain),
         reinterpret_cast<usize>(d->present_callback), reinterpret_cast<usize>(d->present_callback_context),
         reinterpret_cast<usize>(d->generation_callback), reinterpret_cast<usize>(d->generation_callback_context),
         d->enabled ? 1 : 0, d->allow_async ? 1 : 0, res_text(d->hudless), d->flags, d->only_generated ? 1 : 0,
         d->rect[0], d->rect[1], d->rect[2], d->rect[3], d->frame, d->header.next == nullptr ? 1 : 0);
  }
  const u32 code = outcome();
  said("={:x}", code);
  return code;
}

constexpr std::array<const char*, 4> kNames{"FSR 4.0.2", "FSR 3.1.4 \xff\xfe(bad)", "", "DittoSR warp \xc3\xa9 1.2"};
constexpr std::array<u64, 4> kTotals{0, u64{1} << 20, 123'456'789, ~u64{0}};

u32 __cdecl sb_query(ffx::Context* context, ffx::Header* header) {
  const u64 kind = header->kind;
  said(" q{:x}:{:x}", reinterpret_cast<usize>(*context), kind);
  const u32 code = outcome();
  said("={:x}", code);
  if (code != ffx::kOk) return code;
  if (kind == ffx::kQueryGetProviderVersion) {
    const usize n = r(5);
    auto* q = reinterpret_cast<ffx::ProviderVersion*>(header);
    q->id = 0x1234'0000 + n;
    q->name = n == 4 ? nullptr : kNames[n];
    said("p{}", n);
  } else if (kind == ffx::kQueryFramegenerationGpuMemoryUsage) {
    const usize t = r(4);
    const auto* q = reinterpret_cast<const fg::detail::MemoryQuery*>(header);
    said("u{},{}", t, q->usage == nullptr ? 1 : 0);
    q->usage->total = kTotals[t];
    q->usage->aliasable = 7;
  }
  return code;
}

u32 __cdecl sb_dispatch(ffx::Context* context, const ffx::Header* header) {
  const u64 kind = header->kind;
  said(" dx{:x}:{:x}", reinterpret_cast<usize>(*context), kind);
  if (kind == ffx::kDispatchFramegenerationPrepareV2 || kind == ffx::kDispatchFramegenerationPrepare) {
    const auto* d = reinterpret_cast<const fg::detail::Prepare*>(header);
    said("[{},{:x},{:x},{},{},{},{},{:08x},{},{:08x},{:08x},{:08x},{:08x},{},{},{},{},{},{}]", d->frame, d->flags,
         reinterpret_cast<usize>(d->list), d->render[0], d->render[1], bits2(d->jitter), bits2(d->vectors_scale),
         bits(d->frame_ms), d->reset ? 1 : 0, bits(d->near_plane), bits(d->far_plane), bits(d->fov), bits(d->meters),
         res_text(d->depth), res_text(d->vectors), bits3(d->position), bits3(d->up), bits3(d->right),
         bits3(d->forward));
  } else if (kind == ffx::kDispatchFramegeneration) {
    const auto* d = reinterpret_cast<const fg::detail::Generate*>(header);
    said("[{:x},{},{},{},{},{},{},{},{},{},{},{},{},{},{}]", reinterpret_cast<usize>(d->list), res_text(d->picture),
         res_text(d->outputs[0]), res_text(d->outputs[1]), res_text(d->outputs[2]), res_text(d->outputs[3]), d->count,
         d->reset ? 1 : 0, d->transfer, bits2(d->luminance), d->rect[0], d->rect[1], d->rect[2], d->rect[3],
         d->frame);
  }
  const u32 code = outcome();
  said("={:x}", code);
  return code;
}

const ffx::Api kApi{sb_create, sb_destroy, sb_configure, sb_query, sb_dispatch};

usize index(ffx::Library l) { return l == ffx::Library::Amd ? 0 : 1; }

void set_api_on(usize l, bool on) {
  g_api_on[l] = on;
  ffx::detail::set_api(l == 0 ? ffx::Library::Amd : ffx::Library::Ditto, on ? &kApi : nullptr);
}

const ffx::Api* sb_api(ffx::Library l) { return g_api_on[index(l)] ? &kApi : nullptr; }

std::optional<ffx::BackendDx12> sb_backend() {
  if (!g_host_on) return std::nullopt;
  return ffx::BackendDx12{ffx::Header{ffx::kCreateBackendDx12, nullptr}, reinterpret_cast<void*>(usize{1} << 4)};
}

ffx::Resource sb_resource(ID3D12Resource* texture, u32 state) {
  const u32 id = static_cast<u32>(reinterpret_cast<usize>(texture) >> 4);
  said(" rr{},{}", id, state);
  ffx::Resource out;
  out.resource = texture;
  out.description = ffx::ResourceDescription{id % 5, id % 40, id * 640u, id * 360u, 1 + id % 2, 1 + id % 3, 0, id % 7};
  out.state = state;
  return out;
}

void sb_log(int level, const std::string& text) {
  const char l = level >= 3 ? 'E' : level == 2 ? 'W' : level == 1 ? 'I' : 'D';
  said(" {}[{}]", l, text);
}

// ---- the driver ----
constexpr std::array<i32, 8> kFormats{28, 10, 24, 87, 2, 0, 91, 40};
constexpr std::array<std::array<u32, 2>, 6> kSizes{
    {{1920, 1080}, {3840, 2160}, {1280, 720}, {1, 1}, {0, 0}, {0x8000'0001u, 7}}};
constexpr std::array<u32, 5> kFlagSets{0, 0x2e, 0x08, 0x26, 0xFFFF'FFFFu};
constexpr std::array<u32, 4> kOddsSet{0, 2, 4, 9};
constexpr std::array<u32, 12> kFloats{0x0000'0000, 0x8000'0000, 0x3f00'0000, 0xbe80'0000, 0x3f80'0000, 0x7fc0'0000,
                                      0xffc0'0001, 0x7f80'0000, 0x0da2'4260, 0x44f0'0000, 0x4185'5559, 0x3f86'0a92};
constexpr std::array<usize, 3> kSwapChains{0, 0x1234'5670, ~usize{0xF}};

f32 f() {
  const usize i = r(12);
  return std::bit_cast<f32>(kFloats[i]);
}
std::array<f32, 2> f2() {
  const f32 a = f();
  const f32 b = f();
  return {a, b};
}
std::array<f32, 3> f3() {
  const f32 a = f();
  const f32 b = f();
  const f32 c = f();
  return {a, b, c};
}
std::array<u32, 2> pick_size() {
  const bool rare = r(4) == 0;
  const usize i = rare ? r(6) : r(3);
  return kSizes[i];
}
i32 pick_format() {
  const usize i = r(8);
  return kFormats[i];
}

std::array<std::optional<fg::Context>, 3> g_slots;
// The stand-ins' ids: the textures 1-6, the list 7 (as the Rust's sb allocates them).
std::array<ID3D12Resource*, 6> g_textures;
ID3D12GraphicsCommandList* g_list = nullptr;

void world() {
  said(" Z");
  for (auto& s : g_slots) s.reset();
  const bool a = r(8) != 0;
  const bool d = r(3) != 0;
  set_api_on(0, a);
  set_api_on(1, d);
  g_host_on = r(10) != 0;
  const usize o = r(4);
  g_odds = kOddsSet[o];
  said("{},{},{},{}", a ? 1 : 0, d ? 1 : 0, g_host_on ? 1 : 0, kOddsSet[o]);
}

ID3D12Resource* texture() {
  const usize i = r(6);
  return g_textures[i];
}

void generate_step(usize s) {
  if (!g_slots[s]) {
    said("-");
    return;
  }
  const fg::Context& context = *g_slots[s];
  fg::Frame frame;
  const usize sc = r(3);
  frame.swap_chain = reinterpret_cast<void*>(kSwapChains[sc]);
  frame.depth = texture();
  frame.vectors = texture();
  frame.picture = texture();
  frame.output = texture();
  frame.size = pick_size();
  frame.format = pick_format();
  frame.render = pick_size();
  frame.jitter = f2();
  frame.vectors_scale = f2();
  frame.planes = f2();
  frame.fov = f();
  frame.frame_ms = f();
  frame.reset = r(4) == 0;
  frame.position = f3();
  frame.up = f3();
  frame.right = f3();
  frame.forward = f3();
  const bool bare = r(3) == 0;
  frame.hudless = bare ? texture() : nullptr;
  said("[{},{},{},{},{}]", sc, frame.reset ? 1 : 0, bare ? 1 : 0, frame.size[0], frame.format);
  const std::expected<void, std::string> done = context.generate(g_list, frame);
  if (done) {
    said("=ok");
  } else {
    said("=e[{}]", done.error());
  }
}

void one_case() {
  if (r(24) == 0) world();
  const u32 steps = 1 + r(6);
  for (u32 k = 0; k < steps; ++k) {
    const u32 step = r(16);
    if (step <= 1) {
      const bool a = r(2) == 1;
      const bool b = r(2) == 1;
      const bool o = r(2) == 1;
      const i32 fm = pick_format();
      said(" fl{}{}{}{}={:x}", a ? 1 : 0, b ? 1 : 0, o ? 1 : 0, fm, fg::flags(a, b, o, fm));
    } else if (step <= 4) {
      const usize s = r(3);
      const ffx::Library lib = r(2) == 0 ? ffx::Library::Amd : ffx::Library::Ditto;
      const std::array<u32, 2> size = pick_size();
      const i32 fm = pick_format();
      const std::array<u32, 2> render = pick_size();
      const usize fi = r(5);
      said(" mk{},{}", s, ffx::name(lib));
      std::expected<fg::Context, std::string> made = fg::Context::make(lib, size, fm, render, kFlagSets[fi]);
      if (made) {
        said("=ok[{}],{},{}", made->provider, made->memory, ffx::name(made->library()));
        g_slots[s] = std::move(*made);
      } else {
        said("=e[{}]", made.error());
      }
    } else if (step == 5) {
      const usize s = r(3);
      said(" dr{}", s);
      g_slots[s].reset();
    } else if (step == 13) {
      const usize l = r(2);
      const bool on = r(4) != 0;
      set_api_on(l, on);
      said(" ap{}{}", l, on ? 1 : 0);
    } else if (step == 14) {
      g_host_on = r(6) != 0;
      said(" ho{}", g_host_on ? 1 : 0);
    } else if (step == 15) {
      const usize o = r(4);
      g_odds = kOddsSet[o];
      said(" od{}", kOddsSet[o]);
    } else {
      const usize s = r(3);
      said(" g{}", s);
      generate_step(s);
    }
  }
  said(" |");
  for (const auto& s : g_slots) {
    if (s) {
      said(" {}{}", ffx::name(s->library()), s->next_frame());
    } else {
      said(" -");
    }
  }
}

}  // namespace

int gpu_fsrfg_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-fsrfg") != 0) return -1;
  const u64 n = std::strtoull(argv[2], nullptr, 10);
  const fg::FsrfgCalls before = fg::fsrfg_calls();
  const ffx::Api* const api_before[2] = {ffx::api(ffx::Library::Amd), ffx::api(ffx::Library::Ditto)};
  fg::FsrfgCalls calls;
  calls.api = sb_api;
  calls.backend = sb_backend;
  calls.resource = sb_resource;
  calls.log = sb_log;
  fg::set_fsrfg_calls(calls);
  for (usize i = 0; i < 6; ++i) g_textures[i] = reinterpret_cast<ID3D12Resource*>((i + 1) << 4);
  g_list = reinterpret_cast<ID3D12GraphicsCommandList*>(usize{7} << 4);
  world();
  std::string out;
  for (u64 k = 0; k < n; ++k) {
    if (k > 0) g_said.clear();
    one_case();
    out = std::format("c{}:{}\n", k, g_said);
    std::fwrite(out.data(), 1, out.size(), stdout);
  }
  for (auto& s : g_slots) s.reset();
  fg::set_fsrfg_calls(before);
  ffx::detail::set_api(ffx::Library::Amd, api_before[0]);
  ffx::detail::set_api(ffx::Library::Ditto, api_before[1]);
  return 0;
}
