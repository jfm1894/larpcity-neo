// refdiff mode gpu-copyback-buffers: copyback/buffers.rs (larp-gpu 06c7b857) against the Rust's own lines on
// stand-ins (gpu-mods-c rs/ crate). Per case: 1-10 calls of the module's (texture_buffer, forget, written with
// record/sent or not_recorded, ran, card_written, item_block, item_copy, item_free) over twelve resources whose
// answers come from a table per 64 cases; every call the module makes outside itself with an effect says itself,
// and the counts close the line. The host textures are real (resource::detail::texture_for_tests) over stand-in
// resources. Never two draws of the Mix in one expression.
#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/copyback.h"

using namespace larp;

namespace {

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

namespace cb = larp::gpu::copyback;
namespace rs = larp::gpu::resource;

usize rid(const void* r) { return static_cast<const Fake*>(static_cast<const ID3D12Resource*>(r))->id(); }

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
bool g_host = true;
u64 g_frame = 0;
u64 g_next = 1;
u64 g_epoch = 0;
std::optional<std::pair<usize, u8>> g_reenter;
std::map<usize, std::shared_ptr<rs::HostTexture>> g_copies;

u32 r(u32 n) { return g_mix.below(n); }
void said(std::string_view s) { g_out += s; }

// Buffers of ours: small numbers as pointers (never called through).
ID3D12Resource* buf(u64 id) { return reinterpret_cast<ID3D12Resource*>(static_cast<uintptr_t>(id * 16)); }
u64 bid(const ID3D12Resource* b) { return reinterpret_cast<uintptr_t>(b) / 16; }

struct Attrs {
  bool is_res, tex;
  u32 flags, samples, console, swz, eb, pitch;
  bool made, copy, fills, wrote;
  u64 w;
  u32 h, mips, doa;
  bool volume;
};
constexpr std::array<u64, 9> kWidths{3, 13, 14, 26, 64, 100, 256, 27, 1};
u32 row_pitch(u64 w) { return (static_cast<u32>(w) * 4 + 255) / 256 * 256; }

Attrs attrs(usize id) {
  Mix m{(static_cast<u64>(id) * 0x9e37'79b9ull) ^ (g_epoch << 32)};
  Attrs a{};
  a.is_res = m.below(10) != 0;
  a.tex = m.below(8) != 0;
  a.flags = m.below(9) == 0 ? 0x2 : 0x1;
  a.samples = m.below(11) == 0 ? 4 : 1;
  a.console = m.below(6);
  a.swz = m.below(4) == 0 ? 2 : 0;
  constexpr std::array<u32, 4> kEb{1, 2, 4, 8};
  a.eb = kEb[m.below(4)];
  const bool odd = m.below(3) == 0;
  const u32 odd_pitch = m.below(300);
  a.made = m.below(3) == 0;
  a.copy = a.made;
  if (!a.copy) a.copy = m.below(5) != 0;
  a.fills = m.below(2) == 0;
  a.wrote = m.below(2) == 0;
  a.w = kWidths[m.below(9)];
  a.h = m.below(64) + 1;
  a.mips = m.below(3) + 1;
  a.doa = m.below(3) + 1;
  a.volume = m.below(4) == 0;
  a.pitch = odd ? odd_pitch : row_pitch(a.w) / a.eb;
  return a;
}

std::shared_ptr<rs::HostTexture> copy_of(usize id) {
  auto& c = g_copies[id];
  if (!c) c = rs::detail::texture_for_tests(new Fake(id, 0, {1, 1, 1}), 0, std::nullopt);
  return c;
}

cb::Footprints footprints(const rs::HostTexture& copy, u32 sub) {
  const Attrs a = attrs(rid(copy.texture));
  cb::Footprints f;
  if (a.w % 13 == 0) return f;
  const u32 mip = sub % std::max(a.mips, 1u);
  const u32 w = static_cast<u32>(std::max<u64>(a.w >> mip, 1));
  const u32 h = std::max<u32>(a.h >> mip, 1);
  const u32 depth = a.volume ? std::max<u32>(a.doa >> mip, 1) : 1;
  const u32 pitch = row_pitch(w);
  f.footprint = rs::PlacedFootprint{0, 28, w, h, depth, pitch};
  f.rows = h;
  f.total = a.w % 13 == 1 ? ~u64{0} : u64{pitch} * u64{h * depth - 1} + u64{w} * 4;
  return f;
}

void said_ask(usize res, u8 c);

ID3D12Resource* create_readback(u64 size) {
  const u64 width = std::max<u64>(size, 1);
  if (r(12) == 0) {
    said(std::format(" create{}!", width));
    return nullptr;
  }
  const auto again = std::exchange(g_reenter, std::nullopt);
  if (again && r(4) == 0) {
    said(" [again");
    said_ask(again->first, again->second);
    said("]");
  }
  const u64 id = g_next++;
  said(std::format(" create{}={}", width, id));
  return buf(id);
}

void install() {
  cb::CopybackCalls c;
  c.is_resource = [](usize res) { return attrs(res).is_res; };
  c.texture = [](usize res) -> std::optional<cb::TextureFacts> {
    const Attrs a = attrs(res);
    if (!a.tex) return std::nullopt;
    cb::TextureFacts f{a.flags, a.samples, std::nullopt};
    if (a.console >= 3) f.console = std::pair<bool, u64>(a.swz == 0, u64{a.pitch} * u64{a.eb});
    return f;
  };
  c.host_copy_made = [](usize res) { return attrs(res).made ? copy_of(res) : nullptr; };
  c.host_copy = [](usize res) { return attrs(res).copy ? copy_of(res) : nullptr; };
  c.title_fills = [](usize res) { return attrs(res).fills; };
  c.host_wrote = [](usize res) { return attrs(res).wrote; };
  c.host_present = [] { return g_host; };
  c.shape = [](const rs::HostTexture& copy) {
    const Attrs a = attrs(rid(copy.texture));
    return cb::CopyShape{a.mips, a.volume, a.doa};
  };
  c.footprints = footprints;
  c.create_readback = create_readback;
  c.map = [](ID3D12Resource* b) -> u8* {
    if (r(15) == 0) {
      said(std::format(" map{}!", bid(b)));
      return nullptr;
    }
    said(std::format(" map{}", bid(b)));
    return reinterpret_cast<u8*>(static_cast<uintptr_t>(0x1000'0000 + bid(b) * 0x1000));
  };
  c.zero = [](u8* data, usize size) { said(std::format(" zero{:x}+{}", reinterpret_cast<uintptr_t>(data), size)); };
  c.committed = [](ID3D12Resource* b) { said(std::format(" committed{}h3", bid(b))); };
  c.add_ref = [](ID3D12Resource* b) { said(std::format(" addref{}", bid(b))); };
  c.release = [](ID3D12Resource* b) { said(std::format(" release{}", bid(b))); };
  c.retire = [](ID3D12Resource* b) { said(std::format(" retire{}", bid(b))); };
  c.copy_region = [](ID3D12GraphicsCommandList* list, ID3D12Resource* b, const rs::PlacedFootprint& f,
                     ID3D12Resource* texture) {
    said(std::format(" copy L{} b{}t1 {} {}x{}x{} p{} f{} <- t{}t0 s0", reinterpret_cast<uintptr_t>(list) - 1, bid(b),
                     f.offset, f.width, f.height, f.depth, f.row_pitch, f.format, rid(texture)));
  };
  c.frame_current = [] { return g_frame; };
  c.copy_into_block = [](usize list, usize res, u32 sub, ID3D12Resource* b, const rs::PlacedFootprint& f) {
    const bool ok = r(5) != 0;
    said(std::format(" block L{} r{} s{} b{} {}x{}x{} p{} ={}", list, res, sub, bid(b), f.width, f.height, f.depth,
                     f.row_pitch, ok ? 1 : 0));
    return ok;
  };
  c.warn = [](std::string_view t) { said(std::format(" warn<{}>", t)); };
  c.debug = [](std::string_view t) { said(std::format(" debug<{}>", t)); };
  cb::set_copyback_calls(c);
}

constexpr std::array<cb::Case, cb::kCases> kCaseOf{cb::Case::RegionMap, cb::Case::QueryTarget, cb::Case::WaterTarget,
                                                   cb::Case::Item, cb::Case::ReadMap};

void said_ask(usize res, u8 c) {
  const auto a = cb::texture_buffer(res, kCaseOf[c]);
  if (a)
    said(std::format(" T{},{}={:x}", res, c, *a));
  else
    said(std::format(" T{},{}!{}", res, c, a.error()));
}

using Flight = std::pair<std::vector<cb::Work>, u64>;

// A work list let go front to back, each pair's Kept before its copy (the Rust's drop order).
void drop_work(std::vector<cb::Work>& work) {
  for (cb::Work& w : work) w = cb::Work{};
  work.clear();
}

}  // namespace

int gpu_copyback_buffers_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-copyback-buffers") return -1;
  const u32 n = argc > 2 ? static_cast<u32>(std::strtoul(argv[2], nullptr, 10)) : 30000;
  install();
  std::deque<Flight> flights;
  std::vector<usize> items;
  for (u32 kase = 0; kase < n; ++kase) {
    g_mix = Mix{0x5eed'c5b0ull ^ (static_cast<u64>(kase) << 20)};
    said(std::format("c{}:", kase));
    if (kase % 64 == 0) {
      said(" reset");
      while (!flights.empty()) {
        Flight f = std::move(flights.front());
        flights.pop_front();
        drop_work(f.first);
      }
      cb::detail::reset_buffers();
      g_copies.clear();
      items.clear();
      g_epoch = kase / 64;
    }
    g_host = r(20) != 0;
    const u32 ops = r(10) + 1;
    for (u32 o = 0; o < ops; ++o) {
      const u32 op = r(10);
      const usize res = r(12) + 1;
      if (op <= 2) {
        const u8 c = static_cast<u8>(r(5));
        if (r(3) == 0) g_reenter = std::pair<usize, u8>(res, c);
        said_ask(res, c);
        g_reenter.reset();
      } else if (op == 3) {
        said(std::format(" F{}", res));
        cb::forget(res);
      } else if (op == 4) {
        const u32 nl = r(3);
        std::vector<std::vector<std::pair<usize, std::shared_ptr<rs::HostTexture>>>> lists;
        for (u32 l = 0; l < nl; ++l) {
          const u32 nw = r(4);
          std::vector<std::pair<usize, std::shared_ptr<rs::HostTexture>>> wrote;
          for (u32 k = 0; k < nw; ++k) {
            const usize w = r(12) + 1;
            if (attrs(w).copy) wrote.emplace_back(w, copy_of(w));
          }
          lists.push_back(std::move(wrote));
        }
        std::vector<cb::Work> work = cb::written_from(lists);
        said(std::format(" W{}", work.size()));
        for (const auto& [k, copy] : work) said(std::format(" {}/{}", bid(k->buffer), rid(copy->texture)));
        if (r(4) != 0) {
          const u32 list = r(3);
          cb::record(reinterpret_cast<ID3D12GraphicsCommandList*>(static_cast<uintptr_t>(list) + 1), work);
          cb::sent(work, g_frame);
          flights.emplace_back(std::move(work), g_frame);
        } else {
          cb::not_recorded(work);
          drop_work(work);
        }
        g_frame += r(3);
      } else if (op == 5) {
        if (!flights.empty()) {
          Flight f = std::move(flights.front());
          flights.pop_front();
          said(std::format(" R{}", f.second));
          for (const auto& w : f.first) cb::ran(*w.first, f.second);
          drop_work(f.first);
        }
      } else if (op == 6) {
        said(std::format(" C{}={}", res, cb::card_written(res) ? 1 : 0));
      } else if (op == 7) {
        const u32 level = r(3);
        const u32 slice = r(2);
        constexpr std::array<u32, 6> kPitch{0, 256, 512, 300, 1024, 4096};
        const u32 pitch = kPitch[r(6)];
        const u32 size = r(70000);
        const auto a = cb::item_block(res, level, slice, pitch, size);
        if (a) {
          items.push_back(*a);
          said(std::format(" I{},{},{},{},{}={:x}", res, level, slice, pitch, size, *a));
        } else {
          said(std::format(" I{},{},{},{},{}!{}", res, level, slice, pitch, size, a.error()));
        }
      } else {
        const usize pick = r(static_cast<u32>(items.size()) + 1);
        const usize block = pick < items.size() ? items[pick] : 0x777;
        if (r(2) == 0) {
          const usize list = r(4);
          const bool done = cb::item_copy(list, block);
          said(std::format(" X{},{:x}={}", list, block, done ? 1 : 0));
        } else {
          const bool done = cb::item_free(block);
          said(std::format(" Z{:x}={}", block, done ? 1 : 0));
        }
      }
    }
    said(" E");
    for (usize i = 0; i < cb::kBufferCounts; ++i) said(std::format(",{}", cb::ever(i)));
    g_out += '\n';
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  return 0;
}
