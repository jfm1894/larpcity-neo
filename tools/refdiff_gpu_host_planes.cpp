// `refdiff gpu-host-planes <n>` (the Rust side: host.rs 3568-4005 verbatim, with the same driver on the same
// stand-ins): host_planes.cpp's plane pass and twin copies. Per case: whether there is a host, the heap's answer,
// the answers of up to four compiles, two root signatures and three pipelines, ten described resources, then 1-6
// calls of record_plane_pass or record_twin_copy (the twin with or without its buffer and rows, with or without a
// depth plane's twin, a whole range or one mip or a range past the shape); every call outside host_planes.cpp is a
// stand-in that says it; at the end the copy and pass counters. The pass is new each case (the Rust's OnceLock
// holds for one case). Never two draws of the Mix in one expression.
#include "larp/gpu/host_planes.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

using namespace larp;

namespace {

namespace ho = larp::gpu::host;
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

u64 fnv(std::string_view bytes) {
  u64 h = 0xcbf2'9ce4'8422'2325ull;
  for (const char b : bytes) {
    h ^= static_cast<u8>(b);
    h *= 0x100'0000'01b3ull;
  }
  return h;
}

struct Desc {
  i32 format = 0;
  u64 width = 0;
  u32 height = 0;
  u16 depth = 0;
  u16 mips = 0;
};

struct Answer {
  i32 hr = 0;
  std::optional<std::string> errors;
  std::optional<usize> code;
};

struct Case {
  bool host = false;
  i32 heap_hr = 0;
  usize heap_cpu = 0;
  u64 heap_gpu = 0;
  u32 heap_step = 0;
  std::deque<Answer> compiles;
  std::deque<i32> roots;
  std::deque<i32> pipelines;
  std::vector<Desc> descs;
  usize next_object = 0;
  usize next_dsv = 0;
};
Case g_case;

usize object() { return ++g_case.next_object; }
usize oid(const void* p) { return reinterpret_cast<usize>(p); }
template <class T>
T* as_object(usize id) {
  return reinterpret_cast<T*>(id);
}

// A resource that is its number: GetDesc answers the case's description of it; nothing else is asked.
class Fake final : public ID3D12Resource {
 public:
  explicit Fake(usize id) : id_(id) {}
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
    const Desc& c = id_ < g_case.descs.size() ? g_case.descs[id_] : g_case.descs[0];
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = c.width;
    d.Height = c.height;
    d.DepthOrArraySize = c.depth;
    d.MipLevels = c.mips;
    d.Format = static_cast<DXGI_FORMAT>(c.format);
    d.SampleDesc.Count = 1;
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
  ULONG refs_ = 1;
};

usize rid(const ID3D12Resource* r) { return r == nullptr ? 0 : static_cast<const Fake*>(r)->id(); }

std::string location(const D3D12_TEXTURE_COPY_LOCATION& l) {
  if (l.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX)
    return std::format("r{}[{}]", rid(l.pResource), l.SubresourceIndex);
  const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& p = l.PlacedFootprint;
  const D3D12_SUBRESOURCE_FOOTPRINT& f = p.Footprint;
  return std::format("r{}@{}:{}x{}x{}/{}:{}", rid(l.pResource), p.Offset, f.Width, f.Height, f.Depth, f.RowPitch,
                     static_cast<i32>(f.Format));
}

ho::WinError fail(i32 hr) { return ho::error_from_hresult(hr); }

ho::PlanesCalls stand_ins() {
  ho::PlanesCalls c;
  c.host = [] {
    say("HOST");
    return g_case.host;
  };
  c.create_descriptor_heap = [](const D3D12_DESCRIPTOR_HEAP_DESC& d) -> std::expected<ID3D12DescriptorHeap*, ho::WinError> {
    say(std::format("CreateDescriptorHeap {} {} {} {}", static_cast<i32>(d.Type), d.NumDescriptors,
                    static_cast<i32>(d.Flags), d.NodeMask));
    if (g_case.heap_hr != 0) return std::unexpected(fail(g_case.heap_hr));
    return as_object<ID3D12DescriptorHeap>(object());
  };
  c.heap_cpu_start = [](ID3D12DescriptorHeap* h) {
    say(std::format("heap cpu start o{}", oid(h)));
    return g_case.heap_cpu;
  };
  c.heap_gpu_start = [](ID3D12DescriptorHeap* h) {
    say(std::format("heap gpu start o{}", oid(h)));
    return g_case.heap_gpu;
  };
  c.increment_size = [](D3D12_DESCRIPTOR_HEAP_TYPE kind) {
    say(std::format("GetDescriptorHandleIncrementSize {}", static_cast<i32>(kind)));
    return g_case.heap_step;
  };
  c.d3d_compile = [](std::string_view source, const char* entry, const char* target) {
    say(std::format("D3DCompile {} {:016x} larp {} {} 0 0 errors true", source.size(), fnv(source), entry, target));
    Answer a{0, std::nullopt, usize{12}};
    if (!g_case.compiles.empty()) {
      a = g_case.compiles.front();
      g_case.compiles.pop_front();
    }
    ho::Compiled out;
    out.errors = a.errors;
    if (a.code) {
      std::vector<u8> code(*a.code);
      for (usize k = 0; k < *a.code; ++k) code[k] = static_cast<u8>(k * 7 + *a.code);
      out.code = std::move(code);
    }
    if (a.hr != 0) out.error = fail(a.hr);
    return out;
  };
  c.root_signature = [](std::span<const D3D12_ROOT_PARAMETER> params) -> std::expected<ID3D12RootSignature*, ho::WinError> {
    std::string line = "root_signature";
    for (const D3D12_ROOT_PARAMETER& p : params) {
      line += std::format(" type {} vis {}", static_cast<i32>(p.ParameterType), static_cast<i32>(p.ShaderVisibility));
      for (u32 i = 0; i < p.DescriptorTable.NumDescriptorRanges; ++i) {
        const D3D12_DESCRIPTOR_RANGE& r = p.DescriptorTable.pDescriptorRanges[i];
        line += std::format(" range {} {} {} {} {:#x}", static_cast<i32>(r.RangeType), r.NumDescriptors,
                            r.BaseShaderRegister, r.RegisterSpace, r.OffsetInDescriptorsFromTableStart);
      }
    }
    say(std::move(line));
    i32 hr = 0;
    if (!g_case.roots.empty()) {
      hr = g_case.roots.front();
      g_case.roots.pop_front();
    }
    if (hr != 0) return std::unexpected(fail(hr));
    return as_object<ID3D12RootSignature>(object());
  };
  c.create_pipeline = [](const D3D12_GRAPHICS_PIPELINE_STATE_DESC& d) -> std::expected<ID3D12PipelineState*, ho::WinError> {
    const std::string_view vs(static_cast<const char*>(d.VS.pShaderBytecode), d.VS.BytecodeLength);
    const std::string_view ps(static_cast<const char*>(d.PS.pShaderBytecode), d.PS.BytecodeLength);
    const D3D12_RASTERIZER_DESC& r = d.RasterizerState;
    const D3D12_DEPTH_STENCIL_DESC& s = d.DepthStencilState;
    say(std::format("CreateGraphicsPipelineState o{} vs {} {:016x} ps {} {:016x} mask {:#x} raster {} {} {} {} {:.1f} "
                    "{:.1f} {} {} {} {} {} depth {} {} {} {} {} {} topology {} targets {} dsv {} sample {} {} node {} "
                    "flags {}",
                    oid(d.pRootSignature), vs.size(), fnv(vs), ps.size(), fnv(ps), d.SampleMask,
                    static_cast<i32>(r.FillMode), static_cast<i32>(r.CullMode), r.FrontCounterClockwise, r.DepthBias,
                    r.DepthBiasClamp, r.SlopeScaledDepthBias, r.DepthClipEnable, r.MultisampleEnable,
                    r.AntialiasedLineEnable, r.ForcedSampleCount, static_cast<i32>(r.ConservativeRaster),
                    s.DepthEnable, static_cast<i32>(s.DepthWriteMask), static_cast<i32>(s.DepthFunc), s.StencilEnable,
                    u32{s.StencilReadMask}, u32{s.StencilWriteMask}, static_cast<i32>(d.PrimitiveTopologyType),
                    d.NumRenderTargets, static_cast<i32>(d.DSVFormat), d.SampleDesc.Count, d.SampleDesc.Quality,
                    d.NodeMask, static_cast<u32>(d.Flags)));
    i32 hr = 0;
    if (!g_case.pipelines.empty()) {
      hr = g_case.pipelines.front();
      g_case.pipelines.pop_front();
    }
    if (hr != 0) return std::unexpected(fail(hr));
    return as_object<ID3D12PipelineState>(object());
  };
  c.release = [](IUnknown*) {};
  c.desc = [](ID3D12Resource* r) { return r->GetDesc(); };
  c.dsv = [](ID3D12Resource* r, const D3D12_DEPTH_STENCIL_VIEW_DESC& d) {
    const usize at = 0x9000 + ++g_case.next_dsv * 8;
    say(std::format("dsv r{} {} {} {} {} {} {} -> {:#x}", rid(r), static_cast<i32>(d.Format),
                    static_cast<i32>(d.ViewDimension), static_cast<i32>(d.Flags), d.Texture2DArray.MipSlice,
                    d.Texture2DArray.FirstArraySlice, d.Texture2DArray.ArraySize, at));
    return at;
  };
  c.create_srv = [](ID3D12Resource* r, const D3D12_SHADER_RESOURCE_VIEW_DESC& d, usize cpu) {
    const D3D12_TEX2D_ARRAY_SRV& t = d.Texture2DArray;
    say(std::format("CreateShaderResourceView r{} {} {} {} {} {} {} {} {} {:.1f} {:#x}", rid(r),
                    static_cast<i32>(d.Format), static_cast<i32>(d.ViewDimension), d.Shader4ComponentMapping,
                    t.MostDetailedMip, t.MipLevels, t.FirstArraySlice, t.ArraySize, t.PlaneSlice,
                    t.ResourceMinLODClamp, cpu));
  };
  c.shows_wrote = [](usize cpu, ID3D12Resource* r, const char* what) {
    say(std::format("shows::wrote {:#x} r{} {}", cpu, rid(r), what));
  };
  c.set_descriptor_heap = [](ID3D12GraphicsCommandList*, ID3D12DescriptorHeap* h) {
    say(std::format("SetDescriptorHeaps 1 o{}", oid(h)));
  };
  c.set_root_signature = [](ID3D12GraphicsCommandList*, ID3D12RootSignature* r) {
    say(std::format("SetGraphicsRootSignature o{}", oid(r)));
  };
  c.set_pipeline = [](ID3D12GraphicsCommandList*, ID3D12PipelineState* p) {
    say(std::format("SetPipelineState o{}", oid(p)));
  };
  c.set_topology = [](ID3D12GraphicsCommandList*, D3D_PRIMITIVE_TOPOLOGY t) {
    say(std::format("IASetPrimitiveTopology {}", static_cast<i32>(t)));
  };
  c.set_root_table = [](ID3D12GraphicsCommandList*, u32 index, u64 gpu) {
    say(std::format("SetGraphicsRootDescriptorTable {} {:#x}", index, gpu));
  };
  c.set_depth_target = [](ID3D12GraphicsCommandList*, usize dsv) {
    say(std::format("OMSetRenderTargets 0 false false {:#x}", dsv));
  };
  c.set_viewport = [](ID3D12GraphicsCommandList*, const D3D12_VIEWPORT& v) {
    say(std::format("RSSetViewports {:.1f} {:.1f} {:.1f} {:.1f} {:.1f} {:.1f} of 1", v.TopLeftX, v.TopLeftY, v.Width,
                    v.Height, v.MinDepth, v.MaxDepth));
  };
  c.set_scissor = [](ID3D12GraphicsCommandList*, const D3D12_RECT& r) {
    say(std::format("RSSetScissorRects {} {} {} {}", r.left, r.top, r.right, r.bottom));
  };
  c.draw = [](ID3D12GraphicsCommandList*, u32 a, u32 b, u32 cc, u32 d) {
    say(std::format("DrawInstanced {} {} {} {}", a, b, cc, d));
  };
  c.copy_resource = [](ID3D12GraphicsCommandList*, ID3D12Resource* to, ID3D12Resource* from) {
    say(std::format("CopyResource r{} r{}", rid(to), rid(from)));
  };
  c.copy_region = [](ID3D12GraphicsCommandList*, const D3D12_TEXTURE_COPY_LOCATION& to,
                     const D3D12_TEXTURE_COPY_LOCATION& from) {
    say(std::format("CopyTextureRegion {} 0 0 0 {} false", location(to), location(from)));
  };
  c.barrier = [](ID3D12GraphicsCommandList*, const ho::Transition& t) {
    say(std::format("ResourceBarrier r{} {:#x} {:#x}", rid(t.resource), t.before, t.after));
  };
  c.log = [](Level level, std::string_view text) {
    say(std::format("{} {}", level == Level::Warn ? "WARN" : "LOG", text));
  };
  return c;
}

constexpr std::array<u32, 5> kHrs = {0x8000'4005, 0x8007'000E, 0x8007'0057, 0x887A'0005, 0x1234'5678};
constexpr std::array<std::string_view, 4> kTexts = {"x.hlsl(3,1): error X3000: syntax error\n", "",
                                                    "bad \xff\xfe bytes \xe2\x82", "warn\r\n\t "};
constexpr std::array<i32, 9> kFormats = {44, 19, 45, 20, 40, 55, 53, 41, 61};

i32 hr(Mix& m) { return static_cast<i32>(kHrs[m.below(5)]); }

std::string sub_text(const std::array<u32, 6>& s) {
  return std::format("[{}, {}, {}, {}, {}, {}]", s[0], s[1], s[2], s[3], s[4], s[5]);
}

}  // namespace

int gpu_host_planes_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-planes") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  const ho::PlanesCalls saved = ho::planes_calls();
  ho::set_planes_calls(stand_ins());
  Mix m{0x9b1a'7e5d};
  std::string all;
  for (u64 kase = 0; kase < n; ++kase) {
    ho::detail::reset_plane_pass();
    say(std::format("case {}", kase));
    Case c;
    c.host = m.below(16) != 0;
    const bool heap_fails = m.below(10) == 0;
    c.heap_hr = heap_fails ? hr(m) : 0;
    c.heap_cpu = static_cast<usize>(m.below(1u << 20)) * 64;
    const u64 g = m.below(1u << 30);
    c.heap_gpu = g << 12;
    constexpr std::array<u32, 4> kSteps = {32, 64, 16, 1};
    c.heap_step = kSteps[m.below(4)];
    u32 k = m.below(5);
    for (u32 i = 0; i < k; ++i) {
      const u32 r = m.below(8);
      Answer a;
      if (r == 0) {
        a.hr = hr(m);
        const u32 t = m.below(4);
        a.errors = std::string(kTexts[t]);
      } else if (r == 1) {
        a.hr = hr(m);
      } else if (r == 2) {
        a.hr = 0;
      } else {
        a.code = 1 + static_cast<usize>(m.below(40));
      }
      c.compiles.push_back(a);
    }
    k = m.below(3);
    for (u32 i = 0; i < k; ++i) {
      const bool f = m.below(4) == 0;
      c.roots.push_back(f ? hr(m) : 0);
    }
    k = m.below(4);
    for (u32 i = 0; i < k; ++i) {
      const bool f = m.below(4) == 0;
      c.pipelines.push_back(f ? hr(m) : 0);
    }
    c.descs.push_back(Desc{});
    for (int i = 0; i < 10; ++i) {
      Desc d;
      d.format = kFormats[m.below(9)];
      const bool big = m.below(8) == 0;
      const u64 w = u64{m.below(5000)} + 1;
      d.width = big ? w << 22 : w;
      d.height = m.below(5000) + 1;
      d.depth = static_cast<u16>(m.below(5));
      d.mips = static_cast<u16>(m.below(5));
      c.descs.push_back(d);
    }
    c.next_object = 100;
    g_case = std::move(c);
    std::array<Fake*, 21> pool{};
    for (usize i = 1; i < pool.size(); ++i) pool[i] = new Fake(i);
    const auto texture = [&](u32 id) {
      pool[id]->AddRef();
      return rs::detail::texture_for_tests(pool[id], 0, std::nullopt);
    };
    ID3D12GraphicsCommandList* const list = nullptr;
    const u32 ops = 1 + m.below(6);
    for (u32 op = 0; op < ops; ++op) {
      if (m.below(2) == 0) {
        const u32 d = 1 + m.below(8);
        const u32 p = 1 + m.below(8);
        say(std::format("op plane r{} r{}", d, p));
        ho::record_plane_pass(list, pool[d], pool[p]);
      } else {
        const u32 d = 1 + m.below(8);
        const u32 colour_id = 1 + m.below(8);
        const bool through = m.below(2) == 0;
        const u32 rows = m.below(4);
        std::vector<rs::PlacedFootprint> through_rows;
        for (u32 i = 0; i < rows; ++i) {
          const u64 o = m.below(1u << 20);
          const u32 format = m.below(100);
          const u32 width = m.below(100);
          const u32 height = m.below(100);
          const u32 pitch = m.below(16) * 256;
          through_rows.push_back(rs::PlacedFootprint{o * 256, format, width, height, 1, pitch});
        }
        const bool plane = m.below(2) == 0;
        const u32 plane_id = 1 + m.below(8);
        const u32 r = m.below(4);
        std::array<u32, 6> sub{};
        if (r == 0) {
          sub = ba::kWhole;
        } else if (r == 1) {
          const u32 a = m.below(4);
          const u32 b = m.below(4);
          const u32 cc = m.below(3);
          sub = {a, 0, b, cc, 0, 0};
        } else {
          const u32 a = m.below(5);
          const u32 b = m.below(5);
          const u32 cc = m.below(5);
          const bool huge = m.below(8) == 0;
          u32 dd = 0;
          if (huge) {
            dd = 0xFFFF'FFFFu - m.below(3);
          } else {
            dd = m.below(5);
          }
          sub = {a, b, cc, dd, 0, 0};
        }
        const bool colour = m.below(2) == 0;
        say(std::format("op twin r{} r{} through {} rows {} plane {} sub {} colour {}", d, colour_id, through, rows,
                        plane, sub_text(sub), colour));
        auto twin = std::make_shared<rs::Twin>();
        twin->colour = texture(colour_id);
        if (through) {
          pool[20]->AddRef();
          twin->through = pool[20];
        }
        twin->through_rows = std::move(through_rows);
        if (plane) twin->plane = texture(plane_id);
        const auto depth = texture(d);
        ho::record_twin_copy(list, *depth, *twin, sub, colour);
      }
    }
    say(std::format("counters {} {} {} {}", rs::g_twins[2].load(), rs::g_twins[3].load(), rs::g_planes[0].load(),
                    rs::g_planes[1].load()));
    for (usize i = 1; i < pool.size(); ++i) pool[i]->Release();
    all += g_out;
    g_out.clear();
    if (all.size() > (usize{1} << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::fwrite(all.data(), 1, all.size(), stdout);
  ho::detail::reset_plane_pass();
  ho::set_planes_calls(saved);
  return 0;
}
