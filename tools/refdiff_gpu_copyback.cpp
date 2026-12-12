// refdiff mode gpu-copyback: copyback.rs 56-285 (larp-gpu 06c7b857: lock_mode, mapped, behind, ran) against the
// Rust's own lines on stand-ins (gpu-mods-c rs/ crate). Per case: 1-6 of a read Map (the title's lock, its texture
// and mode, the read range and buffers' answer each drawn: out null, unreadable, no object, object unreadable, another
// resource, the lock's own), a submission's copies behind (0-3 runs over four lists with 0-3 writes of six buffers
// over five host copies and 0-2 readback copies each, 0-2 barriers per copy, no list behind 1 in 5) and the runs of
// the backs deferred. Every call the module makes outside itself (CopiesCalls) says itself; nothing in the stand-ins
// draws. The counts close the line. Never two draws of the Mix in one expression.
#include <windows.h>
#include <d3d12.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/copyback.h"

using namespace larp;
namespace cb = larp::gpu::copyback;
namespace rs = larp::gpu::resource;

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
std::map<usize, u8> g_mem;
bool g_tf = false;
bool g_hw = false;
std::optional<usize> g_tb;
u64 g_frame = 0;
bool g_behind_none = false;
std::array<u32, 6> g_bracket{};
u64 g_next_copy = 1;

template <class... A>
void said(std::format_string<A...> f, A&&... a) {
  g_out += std::format(f, std::forward<A>(a)...);
}
u32 r(u32 n) { return g_mix.below(n); }

// The pools (leaked: nothing of theirs is let go at the exit).
std::vector<std::shared_ptr<cb::Kept>>* g_kept = nullptr;
std::vector<std::shared_ptr<rs::HostTexture>>* g_tex = nullptr;

u32 kept_id(const cb::Kept& k) { return static_cast<u32>(k.data); }
u32 tex_id(const rs::HostTexture* t) {
  for (usize i = 0; i < g_tex->size(); ++i) {
    if ((*g_tex)[i].get() == t) return static_cast<u32>(i + 1);
  }
  return 0;
}

// A host list: its writes as the driver sets them.
struct Run {
  u64 id = 0;
  std::vector<cb::Work> wrote;
  u32 copies = 0;
  std::vector<cb::Back> stash;
};
const gpu::list::HostList* as_list(const Run* r) { return reinterpret_cast<const gpu::list::HostList*>(r); }
Run* as_run(const gpu::list::HostList* l) { return const_cast<Run*>(reinterpret_cast<const Run*>(l)); }
usize list_id(const ID3D12GraphicsCommandList* l) { return reinterpret_cast<usize>(l); }

std::string ids(std::span<const cb::Work> work) {
  std::string s;
  for (const cb::Work& w : work) s += std::format("{}.{},", kept_id(*w.first), tex_id(w.second.get()));
  return s;
}
u64 copy_id(const cb::readbacks::Copy& c) { return c.ranges[0].first; }
std::string ids(std::span<const cb::readbacks::Copy> copies) {
  std::string s;
  for (const cb::readbacks::Copy& c : copies) s += std::format("{},", copy_id(c));
  return s;
}

void stand_ins() {
  cb::CopybackCalls k;
  k.release = [](ID3D12Resource*) {};
  cb::set_copyback_calls(k);
  cb::readbacks::ReadbacksCalls rb;
  rb.release = [](ID3D12Resource*) {};
  cb::readbacks::set_readbacks_calls(rb);
  cb::CopiesCalls c;
  c.read_title = [](usize start, std::span<u8> into) {
    bool ok = true;
    for (usize i = 0; i < into.size(); ++i) {
      const auto it = g_mem.find(start + i);
      if (it == g_mem.end()) {
        ok = false;
        break;
      }
      into[i] = it->second;
    }
    said(" rt{:x},{}={}", start, into.size(), ok ? 1 : 0);
    return ok;
  };
  c.title_fills = [](rs::This res) {
    said(" tf{:x}={}", reinterpret_cast<usize>(res), g_tf ? 1 : 0);
    return g_tf;
  };
  c.host_wrote = [](rs::This res) {
    said(" hw{:x}={}", reinterpret_cast<usize>(res), g_hw ? 1 : 0);
    return g_hw;
  };
  c.texture_buffer = [](usize resource, cb::Case k) -> std::expected<usize, std::string_view> {
    if (k != cb::Case::ReadMap) std::abort();
    if (g_tb) {
      said(" tb{:x}={:x}", resource, *g_tb);
      return *g_tb;
    }
    said(" tb{:x}!", resource);
    return std::unexpected(std::string_view("refused"));
  };
  c.written = [](std::span<const gpu::list::HostList* const> runs) {
    std::vector<cb::Work> out;
    for (const gpu::list::HostList* l : runs) {
      for (const cb::Work& w : as_run(l)->wrote) out.push_back(w);
    }
    said(" written{}", out.size());
    return out;
  };
  c.record = [](ID3D12GraphicsCommandList* l, std::span<const cb::Work> w) { said(" brec{}:{}", list_id(l), ids(w)); };
  c.not_recorded = [](std::span<const cb::Work> w) { said(" bnot:{}", ids(w)); };
  c.sent = [](std::span<const cb::Work> w, u64 frame) { said(" bsent{}:{}", frame, ids(w)); };
  c.ran = [](cb::Kept& k, u64 sent) { said(" bran{},{}", kept_id(k), sent); };
  c.copies = [](std::span<const gpu::list::HostList* const> runs, u64 number) {
    std::vector<cb::readbacks::Copy> out;
    for (const gpu::list::HostList* l : runs) {
      for (u32 i = 0; i < as_run(l)->copies; ++i) {
        const u64 id = g_next_copy++;
        out.emplace_back(nullptr, nullptr, nullptr, std::vector<std::pair<usize, usize>>{{id, id}});
      }
    }
    said(" copies{}:{}", number, ids(out));
    return out;
  };
  c.readbacks_record = [](ID3D12GraphicsCommandList* l, std::span<const cb::readbacks::Copy> x) {
    said(" rrec{}:{}", list_id(l), ids(x));
  };
  c.readbacks_not_recorded = [](std::span<const cb::readbacks::Copy> x) { said(" rnot:{}", ids(x)); };
  c.readbacks_recorded = [](const gpu::list::HostList* last, std::vector<cb::readbacks::Copy> x, u64 frame) {
    said(" rdone{},{}:{}", as_run(last)->id, frame, ids(x));
  };
  c.frame_current = [] {
    said(" frame{}", g_frame);
    return g_frame;
  };
  c.bracket = [](const rs::HostTexture& copy, u32 access) {
    const u32 id = tex_id(&copy);
    const u32 n = g_bracket[id];
    said(" bracket{},{:x}={}", id, access, n);
    std::pair<std::vector<gpu::barriers::Texture>, std::vector<gpu::barriers::Texture>> out;
    for (u32 i = 0; i < n; ++i) {
      gpu::barriers::Texture t{};
      t.resource = reinterpret_cast<void*>(static_cast<usize>(id * 10 + i));
      out.first.push_back(t);
    }
    for (u32 i = 0; i < n; ++i) {
      gpu::barriers::Texture t{};
      t.resource = reinterpret_cast<void*>(static_cast<usize>(id * 10 + 5 + i));
      out.second.push_back(t);
    }
    return out;
  };
  c.record_textures = [](ID3D12GraphicsCommandList* l, std::span<const gpu::barriers::Texture> textures) {
    std::string s;
    for (const gpu::barriers::Texture& t : textures) s += std::format("{},", reinterpret_cast<usize>(t.resource));
    said(" bar{}:{}", list_id(l), s);
  };
  c.record_behind = [](const gpu::list::HostList& last,
                       const std::function<void(ID3D12GraphicsCommandList*)>& record) -> ID3D12GraphicsCommandList* {
    const Run* run = as_run(&last);
    if (g_behind_none) {
      said(" behind{}!", run->id);
      return nullptr;
    }
    ID3D12GraphicsCommandList* const list = reinterpret_cast<ID3D12GraphicsCommandList*>(static_cast<usize>(100 + run->id));
    said(" behind{}[", run->id);
    record(list);
    said(" ]");
    return list;
  };
  c.defer_texture_backs = [](const gpu::list::HostList& last, std::vector<cb::Back> backs) {
    Run* run = as_run(&last);
    said(" defer{}:{}", run->id, backs.size());
    for (cb::Back& b : backs) run->stash.push_back(std::move(b));
  };
  c.warn = [](std::string_view t) { said(" warn<{}>", t); };
  cb::set_copies_calls(c);
}

constexpr std::array<u8, 8> kModes = {1, 1, 1, 1, 2, 3, 4, 0};

void put(usize at, const u8* bytes, usize n) {
  for (usize i = 0; i < n; ++i) g_mem[at + i] = bytes[i];
}
void put_usize(usize at, usize v) {
  u8 b[8];
  std::memcpy(b, &v, 8);
  put(at, b, 8);
}

void map_op(u32 c) {
  const u32 kind = r(6);
  const u32 mode_i = r(8);
  const u32 tf = r(2);
  const u32 hw = r(2);
  const u32 rkind = r(4);
  const u32 off = r(4) + 1;
  const u32 tb = r(3);
  const u32 res_i = r(4);
  const usize resource = 0x5000 + static_cast<usize>(res_i) * 0x40;
  const usize lock = 0x20000 + static_cast<usize>(c % 16) * 0x100;
  const usize object = 0x30000 + static_cast<usize>(res_i) * 0x80;
  said(" map k{} m{} f{}{} r{},{} tb{} res{}", kind, mode_i, tf, hw, rkind, off, tb, res_i);
  const usize out = kind == 0 ? 0 : lock;
  if (kind >= 2) {
    std::array<u8, 64> bytes{};
    for (usize i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<u8>(static_cast<u32>(i) * 7 + c);
    const usize o = kind == 2 ? 0 : object;
    std::memcpy(&bytes[0x30], &o, 8);
    bytes[0x3C] = kModes[mode_i];
    put(lock, bytes.data(), bytes.size());
  }
  if (kind == 4) {
    put_usize(object + 0x20, resource + 8);
  } else if (kind == 5) {
    put_usize(object + 0x20, resource);
  }
  const usize read = rkind == 0 ? 0 : 0x40000;
  if (rkind >= 2) {
    const usize begin = rkind == 2 ? 0 : static_cast<usize>(off) * 0x100;
    put_usize(read, begin);
    put_usize(read + 8, begin + 64);
  }
  g_tf = tf == 1;
  g_hw = hw == 1;
  g_tb = tb == 0 ? std::nullopt : std::optional<usize>(0x7000'0000 + static_cast<usize>(c) * 0x10 + tb);
  const std::optional<u8*> answer = cb::mapped(reinterpret_cast<rs::This>(resource),
                                               reinterpret_cast<const void*>(read), reinterpret_cast<u8**>(out));
  if (!answer) {
    said(" => none");
  } else {
    said(" => {:x}", reinterpret_cast<usize>(*answer));
  }
  g_mem.clear();
}

void run(u32 n) {
  stand_ins();
  g_kept = new std::vector<std::shared_ptr<cb::Kept>>;
  for (usize id = 1; id <= 6; ++id) {
    g_kept->push_back(std::make_shared<cb::Kept>(cb::Case::ReadMap, nullptr, id, 0, rs::PlacedFootprint{}));
  }
  g_tex = new std::vector<std::shared_ptr<rs::HostTexture>>;
  for (usize id = 1; id <= 5; ++id) {
    g_tex->push_back(rs::detail::texture_for_tests(new Fake(id, 0, {1, 1, 1}), 0, std::nullopt));
  }
  std::array<Run, 4> lists;
  for (usize i = 0; i < lists.size(); ++i) lists[i].id = i + 1;
  u64 number = 1;
  for (u32 c = 0; c < n; ++c) {
    g_mix.s = 0x5eed'c7b0ull ^ (static_cast<u64>(c) << 20);
    said("c{}:", c);
    std::vector<usize> moved;
    const u32 ops = r(6) + 1;
    for (u32 op = 0; op < ops; ++op) {
      const u32 what = r(8);
      if (what <= 2) {
        map_op(c);
      } else if (what <= 6) {
        const u32 nr = r(4);
        std::vector<const gpu::list::HostList*> runs;
        for (u32 j = 0; j < nr; ++j) {
          const u32 li = r(4);
          const u32 nw = r(4);
          std::vector<cb::Work> wrote;
          for (u32 w = 0; w < nw; ++w) {
            const u32 ki = r(6);
            const u32 ti = r(5);
            wrote.emplace_back((*g_kept)[ki], (*g_tex)[ti]);
          }
          const u32 nc = r(3);
          lists[li].wrote = std::move(wrote);
          lists[li].copies = nc;
          runs.push_back(as_list(&lists[li]));
        }
        for (usize t = 1; t <= 5; ++t) {
          const u32 b = r(3);
          g_bracket[t] = b;
        }
        const u32 none = r(5);
        g_behind_none = none == 0;
        g_frame = static_cast<u64>(c) * 16 + op;
        said(" behind n{} #{}", nr, number);
        ID3D12GraphicsCommandList* const list = cb::behind(runs, number, moved);
        number += 1;
        if (list == nullptr) {
          said(" => none");
        } else {
          said(" => {}", list_id(list));
        }
        said(" moved:");
        for (const usize m : moved) said("{},", tex_id(reinterpret_cast<const rs::HostTexture*>(m)));
      } else {
        std::vector<cb::Back> backs;
        for (Run& l : lists) {
          for (cb::Back& b : l.stash) backs.push_back(std::move(b));
          l.stash.clear();
        }
        said(" ran{}", backs.size());
        cb::ran(std::move(backs));
      }
    }
    said(" ever:");
    for (usize i = 0; i < cb::kMapCounts; ++i) said("{},", cb::map_ever(i));
    g_out += '\n';
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  std::fflush(stdout);
}

}  // namespace

int gpu_copyback_run(int argc, char** argv) {
  if (argc < 3 || std::string_view(argv[1]) != "gpu-copyback") return -1;
  run(static_cast<u32>(std::strtoul(argv[2], nullptr, 10)));
  return 0;
}
