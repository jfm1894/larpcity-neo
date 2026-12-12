// `refdiff gpu-host-list <n>` (the Rust side: host.rs 3528-3572, 17501-17532, 18184-18202, 12049-12331, 12516-12600,
// 13221-13226, 13311-13314 and resource.rs's HostTexture rest/layouts/stated/shape/flags verbatim, with the same driver
// on the same stand-ins): host_list.cpp's HostList, per case a list (title or not, its number, its Deferred busy or
// not, its queries with work or not), four title textures, two of the layer's own and two twins, then 1-12 calls of
// the list's, each said; at the end what the list names, holds and has out of rest. The host textures are real
// (resource::detail::texture_for_tests) over stand-in resources that answer GetDesc; every call the list makes
// outside host_list.cpp is a stand-in that says it. Never two draws of the Mix in one expression.
#include "larp/gpu/host_list.h"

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

}  // namespace

int gpu_host_list_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-list") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  install();
  ho::detail::reset_list_said();
  Mix m{0x4057'8a11};
  std::string all;
  for (u64 i = 0; i < n; ++i) {
    g_reuse = m.below(2) == 0;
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
    const bool title = m.below(2) == 0;
    const u64 id = m.next() % 1000;
    const u64 epoch = m.below(5);
    g_work = m.below(4) == 0;
    g_busy = m.below(12);
    g_wrote.clear();
    ls::HostList list;
    if (title) list.mark_title();
    list.id_.store(id);
    list.refresh_epoch_.store(epoch);
    all += std::format("c{} reuse {} title {} id {} epoch {} work {} busy {} twins {} {} {} {}\n", i, tf(g_reuse),
                       tf(title), id, epoch, tf(g_work), g_busy, tf(twins[0]->through != nullptr),
                       tf(twins[0]->plane != nullptr), tf(twins[1]->through != nullptr),
                       tf(twins[1]->plane != nullptr));
    const u32 ops = 1 + m.below(12);
    for (u32 k = 0; k < ops; ++k) op(m, list, pool, twins);
    for (const auto& t : pool) {
      const auto found = list.named.find(static_cast<usize>(reinterpret_cast<uptr>(t.get())));
      if (found != list.named.end()) {
        say(std::format("named r{} last {:#x} seen {:#x} write {}", rid(t->texture), found->second.last,
                        found->second.seen, tf(found->second.write)));
      }
    }
    std::string held;
    for (usize t = 0; t < twins.size(); ++t) {
      if (list.twins.contains(static_cast<usize>(reinterpret_cast<uptr>(twins[t].get())))) {
        if (!held.empty()) held += ',';
        held += std::to_string(t);
      }
    }
    say(std::format("twins held [{}]", held));
    for (const auto& [c, s] : list.away) say(std::format("away r{} {:#x}", rid(c->texture), s));
    say(std::format("entries {} has_away {} has_barrier {} pass_state {}", list.entries.size(), tf(list.has_away.load()),
                    tf(list.has_barrier.load()), tf(list.pass_state.load())));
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
