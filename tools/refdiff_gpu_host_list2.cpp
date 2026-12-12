// `refdiff gpu-host-list2 <n>` (the Rust side: rd/mk_list2.py's, host.rs 11909-12047, 12336-12384, 12428-12509,
// 1124-1127, 4115-4144 and pix/mod.rs's with_utf16_nul verbatim beside gpu-host-list's lines, with the same driver on
// the same stand-ins): host_list.cpp's HostList opened, closed, reset and released on stand-in allocators' leases,
// its prelude of the fills done on the card and the markers it notes, beside gpu-host-list's calls of 8a. Per case
// a list as gpu-host-list's and 8b's answers (device-removed data on or off, the prelude's list or none, which
// allocator opens and which Close fail); then 1-16 calls, each said; a call that fails (host::fail, a stand-in that
// returns) ends there, as the Rust's panic does; at the end the list's state, then its drop. The command lists are
// numbers (the list 0, its prelude 1); every call outside host_list.cpp is a stand-in that says it. Never two draws
// of the Mix in one expression.
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/shadow_copy.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d12.h>

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <expected>
#include <span>
#include <tuple>

using namespace larp;

namespace {

namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;
namespace rs = larp::gpu::resource;
namespace ba = larp::gpu::barriers;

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

std::string g_out;
void say(std::string s) {
  g_out += s;
  g_out += '\n';
}

// A resource that is its number: GetDesc answers the flags and shape it was made with; nothing else is asked.
class Fake final : public ID3D12Resource {
 public:
  Fake(usize id, u32 flags, std::array<u32, 3> shape) : id_(id), flags_(flags), shape_(shape) {}
  usize id() const { return id_; }
  HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void** out) override {
    *out = nullptr;
    return E_NOINTERFACE;
  }
  ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
  ULONG STDMETHODCALLTYPE Release() override {
    const ULONG left = --refs_;
    if (left == 0) delete this;
    return left;
  }
  HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID, UINT*, void*) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID, UINT, const void*) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE SetPrivateDataInterface(REFGUID, const IUnknown*) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE SetName(LPCWSTR) override { return E_NOTIMPL; }
  HRESULT STDMETHODCALLTYPE GetDevice(REFIID, void** out) override {
    *out = nullptr;
    return E_NOINTERFACE;
  }
  HRESULT STDMETHODCALLTYPE Map(UINT, const D3D12_RANGE*, void**) override { return E_NOTIMPL; }
  void STDMETHODCALLTYPE Unmap(UINT, const D3D12_RANGE*) override {}
  D3D12_RESOURCE_DESC STDMETHODCALLTYPE GetDesc() override {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = 4;
    d.Height = 4;
    d.DepthOrArraySize = static_cast<UINT16>(shape_[1]);
    d.MipLevels = static_cast<UINT16>(shape_[0]);
    d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    d.SampleDesc.Count = 1;
    d.Flags = static_cast<D3D12_RESOURCE_FLAGS>(flags_);
    return d;
  }
  D3D12_GPU_VIRTUAL_ADDRESS STDMETHODCALLTYPE GetGPUVirtualAddress() override { return 0; }
  HRESULT STDMETHODCALLTYPE WriteToSubresource(UINT, const D3D12_BOX*, const void*, UINT, UINT) override {
    return E_NOTIMPL;
  }
  HRESULT STDMETHODCALLTYPE ReadFromSubresource(void*, UINT, UINT, UINT, const D3D12_BOX*) override {
    return E_NOTIMPL;
  }
  HRESULT STDMETHODCALLTYPE GetHeapProperties(D3D12_HEAP_PROPERTIES*, D3D12_HEAP_FLAGS*) override { return E_NOTIMPL; }

 private:
  ~Fake() = default;
  usize id_;
  u32 flags_;
  std::array<u32, 3> shape_;
  ULONG refs_ = 1;
};

usize rid(const void* r) { return static_cast<const Fake*>(static_cast<const ID3D12Resource*>(r))->id(); }

std::string sub_text(const std::array<u32, 6>& s) {
  return std::format("[{}, {}, {}, {}, {}, {}]", s[0], s[1], s[2], s[3], s[4], s[5]);
}
const char* tf(bool b) { return b ? "true" : "false"; }

// The case's answers.
bool g_reuse = false;
bool g_work = false;
u32 g_busy = 0;
std::map<usize, usize> g_wrote;

void install() {
  ho::HostListCalls c;
  c.resource_barrier = [](ID3D12GraphicsCommandList*, std::span<const ho::Transition> barriers) {
    std::string s = std::format("ResourceBarrier {}", barriers.size());
    for (const ho::Transition& t : barriers) {
      const D3D12_RESOURCE_BARRIER b = ho::transition(t);
      s += std::format(" [t{} f{} r{} s{:#x} {:#x}->{:#x}]", static_cast<i32>(b.Type), static_cast<i32>(b.Flags),
                       rid(b.Transition.pResource), b.Transition.Subresource,
                       static_cast<i32>(b.Transition.StateBefore), static_cast<i32>(b.Transition.StateAfter));
    }
    say(std::move(s));
  };
  c.opt_list_reuse = [] { return g_reuse; };
  c.depth_written = [](const rs::HostTexture& depth) {
    say(std::format("depth_written r{}", rid(depth.texture)));
    std::array<ba::Texture, 2> t{};
    t[0].resource = depth.texture;
    t[0].flags = 0;
    t[1].resource = depth.texture;
    t[1].flags = 1;
    return t;
  };
  c.record_textures = [](ID3D12GraphicsCommandList*, std::span<const ba::Texture> textures) {
    std::string s = "record_textures";
    for (const ba::Texture& t : textures) s += std::format(" r{}:{}", rid(t.resource), t.flags);
    say(std::move(s));
  };
  c.warn = [](std::string_view text, const std::array<u32, 6>& sub) {
    say(std::format("warn sub={} {}", sub_text(sub), text));
  };
  c.deferred_wrote = [](const ls::HostList&, usize resource, const std::shared_ptr<rs::HostTexture>& copy) {
    const auto found = g_wrote.find(resource);
    if (found != g_wrote.end()) {
      say(std::format("wrote {:#x} kept r{}", resource, found->second));
    } else {
      const usize t = rid(copy->texture);
      say(std::format("wrote {:#x} r{}", resource, t));
      g_wrote.emplace(resource, t);
    }
  };
  c.deferred_empty = [](const ls::HostList&) { return g_busy >= 9; };
  c.queries_has_work = [](const ls::HostList&) { return g_work; };
  c.cardzones_own = [](const ls::HostList&, const char* what) { say(std::format("cardzones::own {}", what)); };
  c.query_outside = [](const ls::HostList&, const std::function<void()>& f) {
    say("outside {");
    f();
    say("outside }");
  };
  c.record_twin_copy = [](ID3D12GraphicsCommandList*, const std::shared_ptr<rs::HostTexture>& depth,
                          const std::shared_ptr<rs::Twin>& twin, const std::array<u32, 6>& sub, bool colour) {
    say(std::format("record_twin_copy r{} r{} {} {}", rid(depth->texture), rid(twin->colour->texture), sub_text(sub),
                    tf(colour)));
  };
  c.record_plane_pass = [](ID3D12GraphicsCommandList*, ID3D12Resource* depth, ID3D12Resource* plane) {
    say(std::format("record_plane_pass r{} r{}", rid(depth), rid(plane)));
  };
  ho::set_host_list_calls(c);
}

constexpr std::array<u32, 14> kStates = {0, 0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80, 0xC0, 0x100, 0x400, 0x800, 0x1000};
constexpr std::array<u32, 6> kRests = {0x8, 0x80, 0xC0, 0x0, 0x4, 0x400};
constexpr std::array<std::array<u32, 3>, 4> kShapes = {{{1, 1, 1}, {2, 1, 1}, {1, 3, 1}, {3, 2, 1}}};
constexpr std::array<std::string_view, 4> kNames = {"a", "b", "pipe c", "\xc3\xa9 d"};

std::shared_ptr<rs::HostTexture> texture(usize id, u32 flags, std::array<u32, 3> shape, u32 layout,
                                         std::optional<u32> rest) {
  return rs::detail::texture_for_tests(new Fake(id, flags, shape), layout, rest);
}

u32 state(Mix& m) {
  switch (m.below(8)) {
    case 0: return kStates[m.below(14)];
    case 1: return m.below(0x2000);
    case 2: return 0x8;
    case 3: return 0x80;
    case 4: return 0x400;
    case 5: return 0x800;
    case 6: return 0x4;
    default: return 0x10;
  }
}

std::array<u32, 6> sub(Mix& m) {
  switch (m.below(4)) {
    case 0: return ba::kWhole;
    case 1: {
      const u32 i = m.below(8);
      return {i, 0, 0, 0, 0, 0};
    }
    case 2: {
      const u32 a = m.below(3);
      const u32 b = 1 + m.below(3);
      const u32 c = m.below(3);
      const u32 d = 1 + m.below(3);
      const u32 e = m.below(2);
      const u32 f = 1 + m.below(2);
      return {a, b, c, d, e, f};
    }
    default: return {0, 0, 0, 0, 0, 0};
  }
}

std::string layouts_of(const rs::HostTexture& t) {
  std::string s = std::format("r{}", rid(t.texture));
  for (const auto& [sb, l] : t.layouts()) s += std::format(" {}={}", sub_text(sb), l);
  return s;
}

void op(Mix& m, ls::HostList& list, const std::vector<std::shared_ptr<rs::HostTexture>>& pool,
        const std::vector<std::shared_ptr<rs::Twin>>& twins) {
  const u32 k = m.below(14);
  const u32 n = static_cast<u32>(pool.size());
  switch (k) {
    case 0:
    case 1: {
      const usize resource = 0x1000 + m.below(5);
      const usize c = m.below(n);
      const u32 wanted = state(m);
      const bool b = list.uses(reinterpret_cast<gpu::object::This>(resource), pool[c], wanted);
      say(std::format("uses {:#x} r{} {:#x} -> {} changed {} writes {}", resource, rid(pool[c]->texture), wanted, tf(b),
                      list.uses_changed.load(), list.texture_writes()));
      break;
    }
    case 2: {
      const usize c = m.below(n);
      const std::array<u32, 6> s = sub(m);
      const u32 layout = m.below(6);
      const bool written = m.below(2) == 0;
      say(std::format("stated r{} {} {} {}", rid(pool[c]->texture), sub_text(s), layout, tf(written)));
      list.stated(pool[c], s, layout, written);
      break;
    }
    case 3:
      say("layouts_submitted");
      list.layouts_submitted();
      for (const auto& t : pool) say(layouts_of(*t));
      break;
    case 4: {
      const usize c = m.below(n);
      const std::optional<u32> l = list.layout_now(*pool[c]);
      if (l) {
        say(std::format("layout_now r{} {}", rid(pool[c]->texture), *l));
      } else {
        say(std::format("layout_now r{} none", rid(pool[c]->texture)));
      }
      break;
    }
    case 5:
      say("own_back");
      list.own_back();
      break;
    case 6: {
      const usize t = m.below(2);
      say(std::format("holds_twin {}", t));
      list.holds_twin(twins[t]);
      break;
    }
    case 7:
    case 8: {
      const usize d = m.below(4);
      const usize t = m.below(2);
      const std::array<u32, 6> s = sub(m);
      say(std::format("twin_{} r{} {} {}", k == 7 ? "in" : "out", rid(pool[d]->texture), t, sub_text(s)));
      if (k == 7) {
        list.twin_in(pool[d], twins[t], s);
      } else {
        list.twin_out(pool[d], twins[t], s);
      }
      break;
    }
    case 9: {
      const bool b = list.pass_state_left();
      say(std::format("pass_state_left {}", tf(b)));
      break;
    }
    case 10: {
      const bool syncs = m.below(2) == 0;
      const bool again = m.below(2) == 0;
      const bool worked = m.below(2) == 0;
      list.mark(ls::Repeat{syncs, again, worked});
      const ls::Repeat r = list.repeat();
      const u64 id = m.next() % 100;
      list.mark_hudless(id);
      const u64 h = list.hudless();
      const bool take = m.below(2) == 0;
      const u64 taken = take ? list.take_hudless() : 0;
      say(std::format("mark {} {} {} hudless {} taken {} now {}", tf(r.syncs), tf(r.again), tf(r.worked), h, taken,
                      list.hudless()));
      break;
    }
    case 11: {
      if (m.below(2) == 0) list.noted_barrier();
      const bool u = list.untouched();
      const bool s = list.skippable_after_steps();
      say(std::format("untouched {} skippable {}", tf(u), tf(s)));
      break;
    }
    case 12: {
      const usize i = m.below(4);
      list.used_pipeline(kNames[i]);
      std::string joined;
      for (const std::string& p : list.pipelines) {
        if (!joined.empty()) joined += '|';
        joined += p;
      }
      say(std::format("used_pipeline {} {}", list.pipelines.size(), joined));
      break;
    }
    default: {
      if (m.below(3) == 0) list.mark_title();
      const auto [a, b] = list.uses_key();
      const auto [c, d] = list.refresh_key();
      say(std::format("keys {} {} {} {} writes {} id {} title {}", a, b, c, d, list.texture_writes(), list.id(),
                      tf(list.is_title())));
      break;
    }
  }
}


// ---- gpu-host-8b's stand-ins and driver ----

char g_lists[2];
ID3D12GraphicsCommandList* lp(usize i) { return reinterpret_cast<ID3D12GraphicsCommandList*>(&g_lists[i]); }
usize lid(const ID3D12GraphicsCommandList* l) {
  return static_cast<usize>(reinterpret_cast<const char*>(l) - &g_lists[0]);
}

bool g_dred = false;
bool g_prelude_none = false;
u32 g_open_fails = 0;
u32 g_close_fails = 0;
u32 g_opens = 0;
u32 g_closes = 0;
usize g_leases = 0;
bool g_failed = false;
u64 g_scratch_current = 0;
u64 g_scratch_used = 0;
std::vector<usize> g_scratch_chunks;
std::optional<std::tuple<usize, u64, bool>> g_constants;

class StandLease final : public ls::HeldLease {
 public:
  explicit StandLease(usize no) : no_(no) {}
  ~StandLease() override { say(std::format("lease {} given back", no_)); }
  void closed() noexcept override { say(std::format("lease {} closed", no_)); }

 private:
  usize no_;
};

std::string units(const u16* d, u32 size) {
  const usize n = size / 2;
  const auto hex = [&](usize a, usize b) {
    std::string s;
    for (usize i = a; i < b; ++i) {
      if (i > a) s += ',';
      s += std::format("{:x}", d[i]);
    }
    return s;
  };
  if (n <= 24) return "[" + hex(0, n) + "]";
  return "[" + hex(0, 12) + ".." + hex(n - 12, n) + "]";
}

std::string debug_list(const std::vector<usize>& v) {
  std::string s = "[";
  for (usize i = 0; i < v.size(); ++i) s += std::format("{}{}", i ? ", " : "", v[i]);
  return s + "]";
}

std::string constants_text() {
  if (!g_constants) return "None";
  return std::format("Some(({}, {}, {}))", std::get<0>(*g_constants), std::get<1>(*g_constants),
                     tf(std::get<2>(*g_constants)));
}

void install8b() {
  ho::HostListCalls c = ho::host_list_calls();
  c.resource_barrier = [](ID3D12GraphicsCommandList* list, std::span<const ho::Transition> barriers) {
    std::string s = std::format("l{} ResourceBarrier {}", lid(list), barriers.size());
    for (const ho::Transition& t : barriers) {
      const D3D12_RESOURCE_BARRIER b = ho::transition(t);
      s += std::format(" [t{} f{} r{} s{:#x} {:#x}->{:#x}]", static_cast<i32>(b.Type), static_cast<i32>(b.Flags),
                       rid(b.Transition.pResource), b.Transition.Subresource,
                       static_cast<i32>(b.Transition.StateBefore), static_cast<i32>(b.Transition.StateAfter));
    }
    say(std::move(s));
  };
  c.end_event = [](ID3D12GraphicsCommandList* list) { say(std::format("l{} EndEvent", lid(list))); };
  c.close = [](ID3D12GraphicsCommandList* list) -> std::optional<std::string> {
    const u32 n = g_closes++;
    const bool bad = n < 8 && ((g_close_fails >> n) & 1) == 1;
    say(std::format("l{} Close {}", lid(list), bad ? "fails" : "ok"));
    if (bad) return std::format("e{:#x}", 0x8007'0057u);
    return std::nullopt;
  };
  c.set_marker = [](ID3D12GraphicsCommandList* list, u32 metadata, const u16* text, u32 bytes) {
    say(std::format("l{} SetMarker {} {} {}", lid(list), metadata, bytes, units(text, bytes)));
  };
  c.begin_event = [](ID3D12GraphicsCommandList* list, u32 metadata, const u16* text, u32 bytes) {
    say(std::format("l{} BeginEvent {} {} {}", lid(list), metadata, bytes, units(text, bytes)));
  };
  c.uav_barrier = [](ID3D12GraphicsCommandList* list) { say(std::format("l{} ResourceBarrier 1 [uav]", lid(list))); };
  c.copy_buffer_region = [](ID3D12GraphicsCommandList* list, ID3D12Resource* to, u64 to_at, ID3D12Resource* from,
                            u64 from_at, u64 bytes) {
    say(std::format("l{} CopyBufferRegion r{} {} r{} {} {}", lid(list), rid(to), to_at, rid(from), from_at, bytes));
  };
  c.release_list = [](ID3D12GraphicsCommandList*) {};
  c.open_allocator = [](ID3D12GraphicsCommandList* list) -> std::expected<std::unique_ptr<ls::HeldLease>, std::string> {
    const u32 n = g_opens++;
    const bool bad = n < 8 && ((g_open_fails >> n) & 1) == 1;
    if (bad) {
      say(std::format("allocators::open l{} fails", lid(list)));
      return std::unexpected(std::format("e{:#x}", 0x887a'0005u));
    }
    g_leases += 1;
    say(std::format("allocators::open l{} lease {}", lid(list), g_leases));
    return std::make_unique<StandLease>(g_leases);
  };
  c.fail = [](std::string what) {
    say(std::format("fail {}", what));
    g_failed = true;
  };
  c.dred_on = [] { return g_dred; };
  c.query_close = [](const ls::HostList&) { say("query::close"); };
  c.query_reset = [](const ls::HostList&) { say("query::reset"); };
  c.cardzones_close = [](const ls::HostList&) { say("cardzones::close"); };
  c.zones_reset = [](const ls::HostList&) { say("zones.reset"); };
  c.cardzones_layer = [](ID3D12GraphicsCommandList* list, bool ahead, const char* name) {
    say(std::format("l{} cardzones::layer {} {}", lid(list), tf(ahead), name));
  };
  c.cardzones_layer_close = [](ID3D12GraphicsCommandList* list) {
    say(std::format("l{} cardzones::layer_close", lid(list)));
  };
  c.card_budget_out = [](const ls::HostList&) { say("card_budget_out"); };
  c.deferred_at_close = [](const ls::HostList&) { say("at_close.run true"); };
  c.deferred_clear = [](const ls::HostList&) {
    say("deferred.clear");
    g_wrote.clear();
  };
  c.scratch_reset = [](const ls::HostList&) {
    g_scratch_current = 0;
    g_scratch_used = 0;
    say(std::format("give_chunks {}", debug_list(g_scratch_chunks)));
    g_scratch_chunks.clear();
  };
  c.card_constants_reset = [](const ls::HostList&) {
    if (g_constants) {
      std::get<1>(*g_constants) = 0;
      std::get<2>(*g_constants) = false;
    }
  };
  c.fill_late_prelude = [] { say("FILL_LATE[5] +1"); };
  c.prelude_list = []() -> ID3D12GraphicsCommandList* {
    say(std::format("prelude_list {}", g_prelude_none ? "none" : "l1"));
    return g_prelude_none ? nullptr : lp(1);
  };
  ho::set_host_list_calls(c);
}

std::string name(u32 k) {
  switch (k) {
    case 0: return "a";
    case 1: return "pipe \xc3\xa9";
    case 2: return std::string("x\0y", 3);
    case 3: return "\xf0\x9f\x98\x80 z";
    default: return std::string(1023, 'a') + "\xf0\x9f\x98\x80" + "bc";
  }
}

std::string notes_of(const ls::HostList& list) {
  std::lock_guard lock(list.notes_mu);
  std::string s = "[";
  for (usize i = 0; i < list.notes.size(); ++i) {
    s += std::format("{}{}{}", i ? "," : "", list.notes[i].first.size(), list.notes[i].second ? "r" : "");
  }
  return s + "]";
}

using Shadows = std::vector<std::shared_ptr<larp::gpu::shadow::Shadow>>;

void op2(Mix& m, ls::HostList& list, const std::vector<std::shared_ptr<rs::HostTexture>>& pool,
         const std::vector<std::shared_ptr<rs::Twin>>& twins, const Shadows& shadows,
         const std::array<ID3D12Resource*, 3>& chunks) {
  const u32 k = m.below(26);
  if (k <= 9) {
    op(m, list, pool, twins);
    return;
  }
  switch (k) {
    case 10:
    case 11:
      say("close");
      list.close();
      if (!g_failed) say(std::format("closed released {}", tf(list.released())));
      break;
    case 12:
    case 13:
      say("reset");
      list.reset();
      if (!g_failed) say(std::format("reset id {} dirty {}", list.id(), tf(list.dirty.load())));
      break;
    case 14:
      say("open");
      list.open();
      if (!g_failed) say(std::format("opened dirty {}", tf(list.dirty.load())));
      break;
    case 15:
      say("release");
      list.release();
      say(std::format("released {} id {}", tf(list.released()), list.id()));
      break;
    case 16: {
      const bool r = list.released();
      say(std::format("released? {}", tf(r)));
      break;
    }
    case 17:
    case 18: {
      const u32 n = 1 + m.below(3);
      for (u32 j = 0; j < n; ++j) {
        const usize chunk = m.below(3);
        const u64 at = m.below(1000);
        const usize s = m.below(3);
        const u64 from = m.below(1000);
        const u64 len = 1 + u64{m.below(256)};
        say(std::format("fill r{} {} s{} {} {}", 200 + chunk, at, s, from, len));
        std::lock_guard lock(list.card_fills_mu);
        list.card_fills.push_back(ls::CardFill{chunks[chunk], at, shadows[s], from, len});
      }
      break;
    }
    case 19: {
      say("prelude");
      ls::PreludeNotes noted;
      ID3D12GraphicsCommandList* const r = list.prelude(noted);
      if (g_failed) break;
      std::string read;
      for (usize j = 0; j < noted.read.size(); ++j) {
        usize at = 0;
        while (reinterpret_cast<usize>(shadows[at].get()) != noted.read[j]) ++at;
        read += std::format("{}{}", j ? "," : "", at);
      }
      say(std::format("prelude -> {} read [{}] moves {}", r != nullptr ? std::format("l{}", lid(r)) : "none", read,
                      noted.moves.size()));
      break;
    }
    case 20: {
      const u32 n = m.below(5);
      say(std::format("note_program {}", n));
      const std::string nm = name(n);
      list.note_program(
          [](const void* context) { return std::format("draw {}", *static_cast<const std::string*>(context)); },
          &nm);
      break;
    }
    case 21: {
      const u32 n = m.below(5);
      say(std::format("pix_set_marker {}", n));
      list.pix_set_marker(name(n));
      break;
    }
    case 22: {
      const u32 n = m.below(5);
      say(std::format("pix_begin_event {}", n));
      list.pix_begin_event(name(n));
      break;
    }
    case 23:
      say("pix_end_event");
      list.pix_end_event();
      break;
    case 24: {
      const usize i = m.below(8);
      const u64 v = m.next() % 1000;
      list.held_lately[i].store(static_cast<usize>(v));
      say(std::format("held {} {}", i, v));
      break;
    }
    default:
      say(std::format("state released {} dirty {} pix_depth {} notes {} id {}", tf(list.released()),
                      tf(list.dirty.load()), list.pix_depth(), notes_of(list), list.id()));
      break;
  }
}

}  // namespace

int gpu_host_list2_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-list2") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  install();
  install8b();
  ho::detail::reset_list_said();
  const std::array<ID3D12Resource*, 3> chunks = {new Fake(200, 0, {1, 1, 1}), new Fake(201, 0, {1, 1, 1}),
                                                 new Fake(202, 0, {1, 1, 1})};
  Mix m{0x4057'8b22};
  std::string all;
  for (u64 i = 0; i < n; ++i) {
    g_reuse = m.below(2) == 0;
    g_dred = m.below(2) == 0;
    g_prelude_none = m.below(8) == 0;
    g_open_fails = 0;
    if (m.below(4) == 0) g_open_fails = m.below(256);
    g_close_fails = 0;
    if (m.below(4) == 0) g_close_fails = m.below(256);
    g_opens = 0;
    g_closes = 0;
    g_leases = 0;
    g_failed = false;
    std::vector<std::shared_ptr<rs::HostTexture>> pool;
    for (usize t = 0; t < 4; ++t) {
      const u32 flags = m.below(16);
      const std::array<u32, 3> shape = kShapes[m.below(4)];
      const u32 layout = m.below(4);
      pool.push_back(texture(1 + t, flags, shape, layout, std::nullopt));
    }
    for (usize t = 0; t < 2; ++t) {
      const u32 rest = kRests[m.below(6)];
      const u32 flags = m.below(16);
      pool.push_back(texture(5 + t, flags, {1, 1, 1}, 0, rest));
    }
    std::vector<std::shared_ptr<rs::Twin>> twins;
    for (usize t = 0; t < 2; ++t) {
      auto twin = std::make_shared<rs::Twin>();
      rs::g_twins[0].fetch_add(1, std::memory_order_relaxed);
      twin->colour = texture(20 + t, 0x4, {1, 1, 1}, 0, 0x8);
      const bool through = m.below(2) == 0;
      bool plane = false;
      if (through) plane = m.below(2) == 0;
      if (plane) twin->plane = texture(40 + t, 0x4, {1, 1, 1}, 0, 0x8);
      pool.push_back(twin->colour);
      if (plane) pool.push_back(twin->plane);
      if (through) twin->through = new Fake(30 + t, 0, {1, 1, 1});
      twins.push_back(std::move(twin));
    }
    Shadows shadows;
    for (usize s = 0; s < 3; ++s) {
      auto shadow = std::make_shared<larp::gpu::shadow::Shadow>();
      ID3D12Resource* const buffer = new Fake(300 + s, 0, {1, 1, 1});
      shadow->buffer = larp::gpu::shadow::HostRef(static_cast<void*>(buffer),
                                                  [](void* p) { static_cast<ID3D12Resource*>(p)->Release(); });
      shadows.push_back(std::move(shadow));
    }
    const bool title = m.below(2) == 0;
    const u64 id = m.next() % 1000;
    const u64 epoch = m.below(5);
    g_work = m.below(4) == 0;
    g_busy = m.below(12);
    g_wrote.clear();
    auto list = std::make_unique<ls::HostList>();
    list->list = lp(0);
    if (title) list->mark_title();
    list->id_.store(id);
    list->refresh_epoch_.store(epoch);
    for (auto& h : list->held_lately) {
      if (m.below(3) == 0) {
        const u64 v = 1 + m.next() % 1000;
        h.store(static_cast<usize>(v));
      }
    }
    g_scratch_current = m.below(5);
    g_scratch_used = m.below(100);
    const usize nchunks = m.below(3);
    g_scratch_chunks.clear();
    for (usize j = 0; j < nchunks; ++j) g_scratch_chunks.push_back(100 + j);
    g_constants.reset();
    if (m.below(3) != 0) {
      const u64 bytes = m.below(500);
      const bool state = m.below(2) == 0;
      g_constants = std::tuple<usize, u64, bool>{7, bytes, state};
    }
    const usize reads = m.below(3);
    for (usize j = 0; j < reads; ++j) list->card_reads.emplace_back(j, j + 1, j + 2);
    say(std::format("c{} reuse {} dred {} prelude_none {} open_fails {:#x} close_fails {:#x} title {} id {} epoch {} "
                    "work {} busy {} twins {} {} {} {} scratch {} {} {} constants {} reads {}",
                    i, tf(g_reuse), tf(g_dred), tf(g_prelude_none), g_open_fails, g_close_fails, tf(title), id, epoch,
                    tf(g_work), g_busy, tf(twins[0]->through != nullptr), tf(twins[0]->plane != nullptr),
                    tf(twins[1]->through != nullptr), tf(twins[1]->plane != nullptr), g_scratch_current,
                    g_scratch_used, nchunks, constants_text(), reads));
    const u32 ops = 1 + m.below(16);
    for (u32 o = 0; o < ops; ++o) {
      op2(m, *list, pool, twins, shadows, chunks);
      if (g_failed) {
        say("failed");
        g_failed = false;
      }
    }
    {
      std::string held;
      for (usize j = 0; j < list->held_lately.size(); ++j) {
        held += std::format("{}{}", j ? "," : "", list->held_lately[j].load());
      }
      say(std::format("end released {} dirty {} pix_depth {} notes {} id {} held [{}] scratch {} {} {} constants {} "
                      "reads {} fills {} named {} entries {} twins {} pipelines {} repeat {} hudless {} has_away {} "
                      "has_barrier {} pass_state {} wrote {}",
                      tf(list->released()), tf(list->dirty.load()), list->pix_depth(), notes_of(*list), list->id(),
                      held, g_scratch_current, g_scratch_used, g_scratch_chunks.size(), constants_text(),
                      list->card_reads.size(), list->card_fills.size(), list->named.size(), list->entries.size(),
                      list->twins.size(), list->pipelines.size(), list->repeat_.load(), list->hudless_.load(),
                      tf(list->has_away.load()), tf(list->has_barrier.load()), tf(list->pass_state.load()),
                      g_wrote.size()));
    }
    say("drop");
    list.reset();
    const auto& counters = ho::report_counters();
    say(std::format("alive {} fresh {}", counters.alive[0].load(), counters.lists[3].load()));
    all += g_out;
    g_out.clear();
    if (all.size() > (usize{1} << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::fwrite(all.data(), 1, all.size(), stdout);
  return 0;
}
