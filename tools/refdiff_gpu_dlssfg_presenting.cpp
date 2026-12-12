// refdiff mode gpu-dlssfg-presenting: dlssfg.rs's presenting side (larp-gpu 06c7b857, 1226-1534: Presenting's
// making, land, run, retire, show, present, catch_up, wait, pictures_for) against the Rust's own lines on stand-ins
// (gpu-mods-c rs/ crate). Per case: whether there is a host (texture()), whether the card's time is summed, tearing,
// a refused fence and the window are drawn; a Presenting is made, then 1..12 steps are drawn (pictures asked for, a
// picture shown, a list of ours run, landed, a thing retired, a catch-up over drawn waiting pictures, a wait, a
// present, the fence jumping ahead), each with the calls that fail once, how the fence moves, the clock and the
// planes', overlay's and Present's answers drawn first, and the presenting state said after it; then the Presenting
// is let go. Every call the module makes outside itself (DlssfgCalls) says itself where the Rust's stand-in does;
// nothing in the stand-ins draws. Never two draws of the Mix in one expression.
#include <d3d12.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <expected>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/cardzones.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/host_present.h"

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

constexpr u32 kFailFence = 1;
constexpr u32 kFailAlloc = 2;
constexpr u32 kFailList = 4;
constexpr u32 kFailClose = 8;
constexpr u32 kFailAreset = 16;
constexpr u32 kFailLreset = 32;
constexpr u32 kFailRun = 64;
constexpr u32 kFailBuffer = 128;

Mix g_mix{0};
std::string g_out;
bool g_host = false;
std::deque<u32> g_ccr;
u32 g_next_id = 1000;
std::map<u32, D3D12_RESOURCE_DESC> g_descs;  // by texture id: the title's (501..) and ours (1000..)
u32 g_next_obj = 1;
u32 g_fails = 0;
u64 g_done = 0;
u64 g_sig = 0;
u32 g_fmode = 0;
std::map<const gpu::cardzones::OwnerLanded*, u32> g_zones;  // numbered as first used (= as made)
bool g_times = false;
u32 g_back = 0;
i32 g_hr = 0;
bool g_expo = false;
bool g_aspect = false;
bool g_oshown = false;
bool g_orec = false;
u64 g_clock = 0;
u32 g_things = 0;
u32 g_title_id = 500;

u32 r(u32 n) { return g_mix.below(n); }

template <class... A>
void said(std::format_string<A...> f, A&&... a) {
  g_out += std::format(f, std::forward<A>(a)...);
}

u32 id_of(const void* p) { return static_cast<u32>(reinterpret_cast<uintptr_t>(p)); }
template <class T = void>
T* ptr(u32 id) {
  return reinterpret_cast<T*>(static_cast<uintptr_t>(id));
}
ID3D12Resource* res(u32 id) { return ptr<ID3D12Resource>(id); }

bool fails(u32 bit) {
  const bool f = (g_fails & bit) != 0;
  g_fails &= ~bit;
  return f;
}
std::string err(u32 bit) { return std::format("0x887A00{:02X} failed", bit); }
u32 obj() { return g_next_obj++; }
u32 zone(const gpu::cardzones::OwnerLanded& z) {
  auto it = g_zones.find(&z);
  if (it != g_zones.end()) return it->second;
  const u32 id = static_cast<u32>(g_zones.size()) + 1;
  g_zones[&z] = id;
  return id;
}

std::string desc_text(const D3D12_RESOURCE_DESC& d) {
  return std::format("{}:{}x{}x{}m{}f{}fl{:x}al{}", static_cast<i32>(d.Dimension), d.Width, d.Height,
                     d.DepthOrArraySize, d.MipLevels, static_cast<i32>(d.Format), static_cast<i32>(d.Flags),
                     d.Alignment);
}

std::expected<void, std::string> ok_or(u32 bit) {
  if (fails(bit)) {
    said("!");
    return std::unexpected(err(bit));
  }
  return {};
}

void set_calls() {
  fg::DlssfgCalls c;
  c.log = [](int level, const std::string& text) {
    const char* kind = level >= 3 ? "error" : level == 2 ? "warn" : level == 1 ? "info" : "debug";
    said(" {}<{}>", kind, text);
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
  c.release_object = [](void* object) { said(" ro{}", id_of(object)); };
  // Part 3c's.
  c.create_fence = []() -> void* {
    if (fails(kFailFence)) {
      said(" cf!");
      return nullptr;
    }
    const u32 id = obj();
    said(" cf{}", id);
    return ptr(id);
  };
  c.fence_completed = [](void*) -> u64 {
    if (g_fmode == 1) {
      g_done = std::min(g_done + 1, g_sig);
    } else if (g_fmode == 2) {
      g_done = g_sig;
    }
    said(" f{}", g_done);
    return g_done;
  };
  c.add_ref_object = [](void* object) { said(" ar{}", id_of(object)); };
  c.create_allocator = []() -> std::expected<ID3D12CommandAllocator*, std::string> {
    said(" ca0");
    if (std::expected<void, std::string> f = ok_or(kFailAlloc); !f) return std::unexpected(f.error());
    const u32 id = obj();
    said("={}", id);
    return ptr<ID3D12CommandAllocator>(id);
  };
  c.create_list = [](ID3D12CommandAllocator* a) -> std::expected<ID3D12GraphicsCommandList*, std::string> {
    said(" cl0:{}", id_of(a));
    if (std::expected<void, std::string> f = ok_or(kFailList); !f) return std::unexpected(f.error());
    const u32 id = obj();
    said("={}", id);
    return ptr<ID3D12GraphicsCommandList>(id);
  };
  c.close_list = [](ID3D12GraphicsCommandList* l) -> std::expected<void, std::string> {
    said(" lc{}", id_of(l));
    return ok_or(kFailClose);
  };
  c.reset_allocator = [](ID3D12CommandAllocator* a) -> std::expected<void, std::string> {
    said(" aR{}", id_of(a));
    return ok_or(kFailAreset);
  };
  c.reset_list = [](ID3D12GraphicsCommandList* l, ID3D12CommandAllocator* a) -> std::expected<void, std::string> {
    said(" lR{}:{}", id_of(l), id_of(a));
    return ok_or(kFailLreset);
  };
  c.run_own = [](ID3D12GraphicsCommandList* l, void* fence, u64 value) -> std::expected<void, std::string> {
    said(" run{}:{}={}", id_of(l), id_of(fence), value);
    if (std::expected<void, std::string> f = ok_or(kFailRun); !f) return f;
    g_sig = value;
    return {};
  };
  c.back_buffer = [](void*) -> std::expected<ID3D12Resource*, std::string> {
    const u32 k = g_back;
    said(" bi{}", k);
    said(" gb{}", k);
    if (std::expected<void, std::string> f = ok_or(kFailBuffer); !f) return std::unexpected(f.error());
    return res(900 + k);
  };
  c.barrier = [](ID3D12GraphicsCommandList* l, ID3D12Resource* rs, i32 before, i32 after) {
    said(" rb{}[{}:{:x}>{:x}]", id_of(l), id_of(rs), before, after);
  };
  c.copy_whole = [](ID3D12GraphicsCommandList* l, ID3D12Resource* to, ID3D12Resource* from) {
    said(" cp{}:{}<{}", id_of(l), id_of(to), id_of(from));
  };
  c.exposure_active = [] {
    const bool v = g_expo;
    said(" ex{}", v ? 1 : 0);
    return v;
  };
  c.aspect_viewport = [](std::array<u32, 2> size) {
    const bool v = g_aspect;
    said(" av{}x{}={}", size[0], size[1], v ? 1 : 0);
    return v;
  };
  c.planes_record = [](ID3D12GraphicsCommandList* l, ID3D12Resource* back, std::array<u32, 2> size, i32 format,
                       ID3D12Resource* plane, i32 viewed, bool blend) {
    said(" pr{}:{}<{} {}x{} f{} v{} b{}", id_of(l), id_of(back), id_of(plane), size[0], size[1], format, viewed,
         blend ? 1 : 0);
  };
  c.overlay_shown = [] {
    const bool v = g_oshown;
    said(" os{}", v ? 1 : 0);
    return v;
  };
  c.overlay_record = [](ID3D12GraphicsCommandList* l, ID3D12Resource* back, i32 format, u32 w,
                        u32 h) -> std::shared_ptr<void> {
    said(" or{}:{} f{} {}x{}", id_of(l), id_of(back), format, w, h);
    if (!g_orec) {
      said("=-");
      return nullptr;
    }
    const u32 id = obj();
    said("=p{}", id);
    return std::shared_ptr<void>(ptr(id), [](void* p) { said(" pan{}", id_of(p)); });
  };
  c.present = [](void* swap_chain, u32 flags) -> i32 {
    const i32 hr = g_hr;
    said(" P{}:0:{:x}={:x}", id_of(swap_chain), flags, static_cast<u32>(hr));
    g_back = (g_back + 1) % 3;
    return hr;
  };
  c.presented = [](i32 result) { said(" pd{:x}", static_cast<u32>(result)); };
  c.card_times = [] {
    const bool v = g_times;
    said(" tm{}", v ? 1 : 0);
    return v;
  };
  c.zones_begin = [](gpu::cardzones::OwnerLanded& z, ID3D12GraphicsCommandList* l, const char* name) {
    said(" zb{}:{}[{}]", zone(z), id_of(l), name);
  };
  c.zones_close = [](gpu::cardzones::OwnerLanded& z, ID3D12GraphicsCommandList* l) {
    said(" zc{}:{}", zone(z), id_of(l));
  };
  c.zones_not_sent = [](gpu::cardzones::OwnerLanded& z) { said(" zn{}", zone(z)); };
  c.zones_landed = [](gpu::cardzones::OwnerLanded& z) { said(" zl{}", zone(z)); };
  c.now = [] { return fg::Instant(fg::Nanos(static_cast<i64>(g_clock))); };
  c.sleep = [](std::chrono::nanoseconds d) {
    said(" zz{}", d.count() / 1000);
    g_clock += 10'000'000;
  };
  fg::set_dlssfg_calls(c);
}

u32 pick(u32 k, std::span<const u32> of) { return of[k]; }

// A title plane's texture: its description drawn, said.
ID3D12Resource* title_texture() {
  const u32 w = r(3);
  const u32 h = r(3);
  const u32 f = r(3);
  const u32 fl = r(8);
  const u32 al = r(3);
  const u32 m = r(2);
  D3D12_RESOURCE_DESC d{};
  d.Dimension = static_cast<D3D12_RESOURCE_DIMENSION>(3);
  d.Alignment = pick(al, std::array<u32, 3>{0, 65536, 4'194'304});
  d.Width = pick(w, std::array<u32, 3>{64, 128, 1920});
  d.Height = pick(h, std::array<u32, 3>{64, 72, 1080});
  d.DepthOrArraySize = 1;
  d.MipLevels = static_cast<u16>(1 + m);
  d.Format = static_cast<DXGI_FORMAT>(pick(f, std::array<u32, 3>{10, 40, 16}));
  d.Flags = static_cast<D3D12_RESOURCE_FLAGS>(fl);
  d.SampleDesc.Count = 1;
  d.SampleDesc.Quality = 0;
  const u32 id = ++g_title_id;
  said(" t{}={}", id, desc_text(d));
  g_descs[id] = d;
  return res(id);
}

std::string ids(std::span<ID3D12Resource* const> v) {
  std::string s;
  for (usize i = 0; i < v.size(); ++i) {
    if (i > 0) s += ',';
    s += std::format("{}", id_of(v[i]));
  }
  return s;
}

void state(const fg::Presenting& p) {
  std::string lists;
  for (usize i = 0; i < p.lists.size(); ++i) lists += std::format("{}{}", i > 0 ? "," : "", p.lists[i].sent);
  std::string retiring;
  for (usize i = 0; i < p.retiring.size(); ++i) retiring += std::format("{}{}", i > 0 ? "," : "", p.retiring[i].first);
  std::string pics = "-";
  if (p.pictures) {
    const fg::Pictures& x = *p.pictures;
    pics = std::format("{}x{}f{}n{}o{}", x.made_for.width, x.made_for.height, x.made_for.format, x.generated.size(),
                       x.over.size());
  }
  const fg::detail::PresentingState& s = fg::detail::presenting_state();
  said(" | s{} l[{}] r[{}] w{} a{} p{} P{} L{} D{}", p.sent, lists, retiring, p.waiting.size(), p.anchor ? 1 : 0,
       pics, s.presented.load(), s.late.load(), s.dropped.load());
}

struct Ask {
  std::array<u32, 2> size{};
  i32 format = 0;
  usize count = 0;
  std::vector<fg::PlaneOver> over;
};

void one_case() {
  const u32 h = r(8);
  g_host = h != 0;
  const u32 tm = r(2);
  g_times = tm == 1;
  const u32 te = r(2);
  gpu::host::g_tearing.store(te == 1);
  const u32 ff = r(10);
  if (ff == 0) g_fails = kFailFence;
  const u32 ws = r(3);
  const u32 wf = r(3);
  const std::array<u32, 2> size = {pick(ws, std::array<u32, 3>{1920, 1280, 64}),
                                   pick(ws, std::array<u32, 3>{1080, 720, 64})};
  const i32 format = static_cast<i32>(pick(wf, std::array<u32, 3>{28, 87, 10}));
  said(" h{} tm{} te{} ff{} ws{} wf{}", h, tm, te, ff, ws, wf);
  std::optional<fg::Presenting> p = fg::Presenting::make(ptr(77), size, format);
  if (!p) {
    said(" none");
    return;
  }
  const u32 ops = r(12) + 1;
  std::optional<Ask> last;
  for (u32 op = 0; op < ops; ++op) {
    const u32 k = r(10);
    const u32 fz = r(4);
    const u32 fb = r(8);
    const u32 fails_now = fz == 0 ? 1u << fb : 0u;
    g_fails = fails_now;
    const u32 fm = r(3);
    g_fmode = fm;
    const u32 adv = r(40);
    g_clock += u64{adv} * 1'000'000;
    const u32 ex = r(4);
    g_expo = ex == 0;
    const u32 av = r(4);
    g_aspect = av == 0;
    const u32 os = r(3);
    g_oshown = os == 0;
    const u32 orr = r(2);
    g_orec = orr == 1;
    const u32 hr = r(5);
    g_hr = hr == 0 ? static_cast<i32>(0x887A'0001u) : 0;
    said("\n o{} f{:x} m{} t{} x{}{}{}{}{}:", k, fails_now, fm, adv, ex, av, os, orr, hr);
    switch (k) {
      case 0:
      case 1: {
        const u32 rp = r(3);
        Ask ask;
        if (last && rp == 0) {
          said(" again");
          ask = *last;
        } else {
          const u32 sw = r(3);
          const u32 fw = r(3);
          const u32 n = r(4);
          const u32 no = r(3);
          ask.size = sw == 0 ? size : sw == 1 ? std::array<u32, 2>{1280, 720} : std::array<u32, 2>{64, 64};
          ask.format = fw == 0 ? format : static_cast<i32>(pick(fw, std::array<u32, 3>{0, 10, 24}));
          for (u32 i = 0; i < no; ++i) {
            ID3D12Resource* t = title_texture();
            const u32 vf = r(3);
            ask.over.emplace_back(t, static_cast<i32>(pick(vf, std::array<u32, 3>{28, 29, 87})));
          }
          said(" ask{}{}{}{}", sw, fw, n, no);
          ask.count = n;
        }
        const u32 cc = r(8);
        switch (cc) {
          case 0: g_ccr = {1}; break;
          case 1: g_ccr = {0, 0, 1}; break;
          case 2: g_ccr = {0, 2}; break;
          case 3: g_ccr = {0, 0, 0, 0, 1}; break;
          default: break;
        }
        said(" cc{}", cc);
        std::shared_ptr<fg::Pictures> got = p->pictures_for(ask.size, ask.format, ask.count, ask.over);
        if (!got) {
          said(" pf-");
        } else {
          std::vector<ID3D12Resource*> o;
          std::string of;
          for (usize i = 0; i < got->over.size(); ++i) {
            o.push_back(got->over[i].first);
            of += std::format("{}{}", i > 0 ? "," : "", got->over[i].second);
          }
          said(" pf k{} g[{}] o[{}] v[{}]", id_of(got->kept), ids(got->generated), ids(o), of);
        }
        got.reset();
        last = std::move(ask);
        break;
      }
      case 2:
      case 3: {
        const u32 which = r(4);
        fg::Shown shown{true, 0};
        if (p->pictures && which < p->pictures->generated.size()) shown = fg::Shown{false, which};
        said(" show{}", which);
        p->show(shown);
        break;
      }
      case 4: {
        const bool ran = p->run(fg::kCardKept.data(), [](ID3D12GraphicsCommandList* list, gpu::cardzones::OwnerLanded&) {
          said(" rec{}", id_of(list));
        });
        said(" ran{}", ran ? 1 : 0);
        break;
      }
      case 5:
        said(" land");
        p->land();
        break;
      case 6: {
        const u32 n = ++g_things;
        said(" retire{}", n);
        p->retire(std::shared_ptr<void>(ptr(n), [](void* t) { said(" th{}", id_of(t)); }));
        break;
      }
      case 7: {
        const u32 m = r(4);
        for (u32 i = 0; i < m; ++i) {
          const u32 kd = r(3);
          const u32 at = r(50);
          const fg::Shown shown = kd == 0 ? fg::Shown{true, 0} : fg::Shown{false, kd};
          p->waiting.emplace_back(fg::Instant(fg::Nanos(i64{at} * 1'000'000)), shown);
          said(" w{}@{}", kd, at);
        }
        const u32 an = r(2);
        if (an == 1) p->anchor = std::pair<u64, fg::Instant>{5, fg::Instant(fg::Nanos(static_cast<i64>(g_clock)))};
        said(" catch{}", an);
        p->catch_up();
        break;
      }
      case 8:
        said(" wait");
        p->wait();
        break;
      default: {
        const u32 pj = r(2);
        if (pj == 0) {
          said(" present");
          p->present();
        } else {
          g_done = g_sig;
          said(" fj{}", g_sig);
        }
        break;
      }
    }
    g_ccr.clear();
    g_fails = 0;
    state(*p);
  }
  said("\n drop");
  p.reset();
  said(" end");
}

void run(u32 n) {
  set_calls();
  for (u32 c = 0; c < n; ++c) {
    g_mix.s = 0x5eed'f3c0ull ^ (u64{c} << 20);
    fg::detail::PresentingState& s = fg::detail::presenting_state();
    s.presented.store(0);
    s.late.store(0);
    s.dropped.store(0);
    fg::detail::inputs_state().texture_said.store(false);
    g_next_id = 1000;
    g_ccr.clear();
    g_next_obj = 1;
    g_fails = 0;
    g_done = 0;
    g_sig = 0;
    g_fmode = 0;
    g_zones.clear();
    g_back = 0;
    g_clock = 0;
    g_things = 0;
    g_title_id = 500;
    said("c{}:", c);
    one_case();
    g_out += '\n';
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  std::fflush(stdout);
}

}  // namespace

int gpu_dlssfg_presenting_run(int argc, char** argv) {
  if (argc < 3 || std::string_view(argv[1]) != "gpu-dlssfg-presenting") return -1;
  run(static_cast<u32>(std::strtoul(argv[2], nullptr, 10)));
  return 0;
}
