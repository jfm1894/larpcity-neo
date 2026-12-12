// refdiff mode gpu-dlssfg-switch: dlssfg.rs's switch, forget_inputs, before_resize and pacer (larp-gpu 06c7b857,
// 1940-2007, 2357-2368, 2395-2453) against the Rust's own lines on stand-ins (gpu-mods-c rs/ crate). Per case: whether
// there is a host, whether the card's time is summed, tearing, whether a generator was asked for by name, and the
// window are drawn; then 1..14 steps (a switch to a drawn generator and count, a resize, inputs gathered (pending by
// list, submitted, our copies), inputs forgotten, pictures made, pictures that wait with or without an anchor, a list
// of ours run, the pacer run until its budget of waits is spent), each with the calls that fail once, how the fence
// moves, the clock and the planes', overlay's and Present's answers drawn first, and the state said after it; then
// the presenting side and the inputs are let go. The pacer waits through a fake that moves the clock as drawn (all of
// the time asked, half, none) and ends it once its budget is spent; a wait without a time ends it at once. Every call
// the module makes outside itself (DlssfgCalls) says itself where the Rust's stand-in does; nothing in the stand-ins
// draws but the pacer's wait. Never two draws of the Mix in one expression.
#include <d3d12.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <expected>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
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
// Numbered as first used (= as made: a list's first use is in the run() that makes it), from a counter as the Rust's
// ZONE: the entries of lists let go are forgotten after each step (prune_zones), so that a list made later at the
// same address takes a number of its own.
std::map<const gpu::cardzones::OwnerLanded*, u32> g_zones;
u32 g_zone_next = 0;
bool g_times = false;
u32 g_back = 0;
i32 g_hr = 0;
bool g_expo = false;
bool g_aspect = false;
bool g_oshown = false;
bool g_orec = false;
u64 g_clock = 0;
u32 g_budget = 0;
bool g_stopped = false;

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
  const u32 id = ++g_zone_next;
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
  // Part 3d1's.
  c.start_pacer = [] { said(" spawn[larp-frame-pacer]"); };
  c.frame_thread = [] { said(" ft"); };
  c.has_host = [] {
    said(" host{}", g_host ? 1 : 0);
    return g_host;
  };
  fg::set_dlssfg_calls(c);
}

u32 pick(u32 k, std::span<const u32> of) { return of[k]; }

std::string ids(std::span<ID3D12Resource* const> v) {
  std::string s;
  for (usize i = 0; i < v.size(); ++i) {
    if (i > 0) s += ',';
    s += std::format("{}", id_of(v[i]));
  }
  return s;
}

i64 nanos_of(fg::Instant t) { return std::max<i64>(0, t.time_since_epoch().count()); }
fg::Instant clock_now() { return fg::Instant(fg::Nanos(static_cast<i64>(g_clock))); }

std::shared_ptr<fg::InputCopies> new_copies() {
  const u32 d = g_next_id++;
  const u32 v = g_next_id++;
  said(" mk{},{}", d, v);
  auto c = std::make_shared<fg::InputCopies>();
  c->depth = res(d);
  c->vectors = res(v);
  c->made_for = {fg::TextureKey{64, 64, 10}, fg::TextureKey{64, 64, 10}};
  return c;
}

fg::Inputs inputs(const std::shared_ptr<fg::InputCopies>& c) {
  fg::Inputs i;
  i.copies = c;
  return i;
}

void state() {
  fg::detail::PresentingState& s = fg::detail::presenting_state();
  {
    std::lock_guard held(s.lock);
    if (!s.presenting) {
      said(" | -");
    } else {
      const fg::Presenting& p = *s.presenting;
      std::string lists;
      for (usize i = 0; i < p.lists.size(); ++i) lists += std::format("{}{}", i > 0 ? "," : "", p.lists[i].sent);
      std::string retiring;
      for (usize i = 0; i < p.retiring.size(); ++i) {
        retiring += std::format("{}{}", i > 0 ? "," : "", p.retiring[i].first);
      }
      std::string pics = "-";
      if (p.pictures) {
        const fg::Pictures& x = *p.pictures;
        pics = std::format("{}x{}f{}n{}", x.made_for.width, x.made_for.height, x.made_for.format, x.generated.size());
      }
      std::string waits;
      for (usize i = 0; i < p.waiting.size(); ++i) {
        const i64 ns = nanos_of(p.waiting[i].first);
        const fg::Shown& w = p.waiting[i].second;
        waits += i > 0 ? "," : "";
        waits += w.kept ? std::format("k{}", ns) : std::format("g{}@{}", w.generated, ns);
      }
      const std::string anchor =
          p.anchor ? std::format("{}@{}", p.anchor->first, nanos_of(p.anchor->second)) : std::string("-");
      said(" | s{} l[{}] r[{}] w[{}] a{} p{} n{}f{}e{}", p.sent, lists, retiring, waits, anchor, pics, p.anew ? 1 : 0,
           p.failures, p.earlier ? 1 : 0);
    }
  }
  fg::detail::InputState& in = fg::detail::inputs_state();
  std::string pending;
  for (usize i = 0; i < in.pending.size(); ++i) {
    pending += std::format("{}{}:{}", i > 0 ? "," : "", in.pending[i].first, id_of(in.pending[i].second.copies->depth));
  }
  const u32 pa = in.pending_any.load() ? 1 : 0;
  const std::string su = in.submitted ? std::format("{}", id_of(in.submitted->copies->depth)) : std::string("-");
  const std::string co = in.copies ? std::format("{}", id_of(in.copies->depth)) : std::string("-");
  const fg::detail::State& st = fg::detail::state();
  said(" ge{} ru{} pe[{}]{} su{} co{} P{} L{} D{}", st.generated_each.load(), st.running.load(), pending, pa, su, co,
       s.presented.load(), s.late.load(), s.dropped.load());
}

// Forgets the numbers of lists no longer the presenting side's (let go with it).
void prune_zones() {
  fg::detail::PresentingState& s = fg::detail::presenting_state();
  std::set<const gpu::cardzones::OwnerLanded*> live;
  if (s.presenting) {
    for (const fg::OwnList& l : s.presenting->lists) live.insert(l.zones.get());
  }
  std::erase_if(g_zones, [&](const auto& e) { return !live.contains(e.first); });
}

bool fake_wait(std::unique_lock<std::mutex>&, std::optional<fg::Nanos> at_most) {
  if (!at_most) {
    said(" W- stop");
    g_stopped = true;
    return false;
  }
  said(" W{}", std::chrono::duration_cast<std::chrono::microseconds>(*at_most).count());
  if (g_budget == 0) {
    said(" stop");
    g_stopped = true;
    return false;
  }
  --g_budget;
  const u32 how = r(3);
  const u64 d = static_cast<u64>(at_most->count());
  g_clock += how == 0 ? d : how == 1 ? d / 2 : 0;
  said("+{}", how);
  return true;
}

void one_case() {
  fg::detail::PresentingState& s = fg::detail::presenting_state();
  fg::detail::InputState& in = fg::detail::inputs_state();
  const u32 h = r(8);
  g_host = h != 0;
  const u32 tm = r(2);
  g_times = tm == 1;
  const u32 te = r(2);
  gpu::host::g_tearing.store(te == 1);
  const u32 ag = r(2);
  fg::detail::state().asked_generator.store(ag);
  const u32 ws = r(3);
  const u32 wf = r(3);
  const std::array<u32, 2> size = {pick(ws, std::array<u32, 3>{1920, 1280, 64}),
                                   pick(ws, std::array<u32, 3>{1080, 720, 64})};
  const i32 format = static_cast<i32>(pick(wf, std::array<u32, 3>{28, 87, 10}));
  said(" h{} tm{} te{} ag{} ws{} wf{}", h, tm, te, ag, ws, wf);
  const u32 ops = r(14) + 1;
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
      case 1:
      case 2: {
        const u32 gi = r(4);
        const u32 wanted = r(5);
        const u32 ff = r(8);
        if (ff == 0) g_fails |= kFailFence;
        said(" switch{}:{} ff{}", gi, wanted, ff);
        u32 n = 0;
        {
          std::lock_guard held(s.lock);
          n = fg::switch_to(s.presenting, ptr(77), size, format, fg::kAllGenerators[gi], wanted);
        }
        said(" ={}", n);
        break;
      }
      case 3:
        said(" resize");
        fg::before_resize();
        break;
      case 4: {
        const u32 m = r(3);
        std::shared_ptr<fg::InputCopies> made;
        for (u32 i = 0; i < m; ++i) {
          const u32 sh = r(2);
          const u32 list = r(4);
          std::shared_ptr<fg::InputCopies> c = made && sh == 0 ? made : new_copies();
          said(" pend{}", list);
          in.pending.emplace_back(usize{list}, inputs(c));
          made = std::move(c);
        }
        in.pending_any.store(!in.pending.empty());
        const u32 su = r(3);
        if (su == 0) {
          std::shared_ptr<fg::InputCopies> c = new_copies();
          said(" sub");
          in.submitted = inputs(c);
        }
        const u32 co = r(3);
        if (co == 0) {
          std::shared_ptr<fg::InputCopies> c = new_copies();
          said(" copies");
          in.copies = std::move(c);
        } else if (co == 1 && made) {
          said(" copies-shared");
          in.copies = made;
        }
        made.reset();
        said(" inputs{}{}{}", m, su, co);
        break;
      }
      case 5:
        said(" forget");
        fg::forget_inputs();
        break;
      case 6: {
        const u32 n = r(3);
        const u32 cc = r(6);
        said(" pics{} cc{}", n, cc);
        if (cc == 0) g_ccr.push_back(1);
        std::lock_guard held(s.lock);
        if (!s.presenting) {
          said(" -");
        } else if (!s.presenting->waiting.empty()) {
          said(" busy");
        } else {
          std::shared_ptr<fg::Pictures> got = s.presenting->pictures_for(size, format, n, {});
          if (!got) {
            said(" pf-");
          } else {
            said(" pf k{} g[{}]", id_of(got->kept), ids(got->generated));
          }
          got.reset();
        }
        break;
      }
      case 7: {
        const u32 m = r(4);
        const u32 an = r(3);
        std::lock_guard held(s.lock);
        if (!s.presenting) {
          said(" waits{}{} -", m, an);
        } else {
          fg::Presenting& p = *s.presenting;
          for (u32 i = 0; i < m; ++i) {
            const u32 kd = r(3);
            const u32 at = r(80);
            const usize made = p.pictures ? p.pictures->generated.size() : 0;
            const fg::Shown shown = kd == 0 || made == 0 ? fg::Shown{true, 0} : fg::Shown{false, (kd - 1) % made};
            p.waiting.emplace_back(clock_now() + std::chrono::milliseconds(at), shown);
            said(" w{}@{}", kd, at);
          }
          if (an != 0) p.anchor = std::pair<u64, fg::Instant>{p.sent + an - 1, clock_now()};
          said(" waits{}{}", m, an);
        }
        break;
      }
      case 8: {
        std::lock_guard held(s.lock);
        if (!s.presenting) {
          said(" run -");
        } else {
          const bool ran = s.presenting->run(
              fg::kCardKept.data(),
              [](ID3D12GraphicsCommandList* list, gpu::cardzones::OwnerLanded&) { said(" rec{}", id_of(list)); });
          said(" ran{}", ran ? 1 : 0);
        }
        break;
      }
      default: {
        const u32 b = r(6);
        g_budget = b;
        g_stopped = false;
        said(" pacer{}", b);
        fg::pacer(fake_wait);
        said(" pz{}", g_stopped ? 1 : 0);
        break;
      }
    }
    g_ccr.clear();
    g_fails = 0;
    prune_zones();
    state();
  }
  said("\n drop");
  {
    std::lock_guard held(s.lock);
    s.presenting.reset();
  }
  said(" inputs");
  while (!in.pending.empty()) in.pending.erase(in.pending.begin());
  in.submitted.reset();
  in.copies.reset();
  said(" end");
}

void run(u32 n) {
  set_calls();
  for (u32 c = 0; c < n; ++c) {
    g_mix.s = 0x5eed'f3d1ull ^ (u64{c} << 20);
    fg::detail::PresentingState& s = fg::detail::presenting_state();
    s.presented.store(0);
    s.late.store(0);
    s.dropped.store(0);
    s.pacer_started.store(false);
    fg::detail::State& st = fg::detail::state();
    st.generated_each.store(0);
    st.running.store(0);
    for (fg::Once<std::string>& g : st.gave_up) g.reset_for_tests();
    fg::detail::inputs_state().pending_any.store(false);
    fg::detail::inputs_state().texture_said.store(false);
    g_next_id = 1000;
    g_ccr.clear();
    g_next_obj = 1;
    g_fails = 0;
    g_done = 0;
    g_sig = 0;
    g_fmode = 0;
    g_zones.clear();
    g_zone_next = 0;
    g_back = 0;
    g_clock = 0;
    g_budget = 0;
    g_stopped = false;
    said("c{}:", c);
    one_case();
    g_out += '\n';
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  std::fflush(stdout);
}

}  // namespace

int gpu_dlssfg_switch_run(int argc, char** argv) {
  if (argc < 3 || std::string_view(argv[1]) != "gpu-dlssfg-switch") return -1;
  run(static_cast<u32>(std::strtoul(argv[2], nullptr, 10)));
  return 0;
}
