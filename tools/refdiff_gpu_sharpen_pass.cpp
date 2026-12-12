// refdiff gpu-sharpen-pass <n>: sharpen.rs's pass (sharpen_pass.cpp: Pass made once per process, its pipelines, our
// copy of the output, usable, record) against the Rust's (rd12's own crate: sharpen.rs 50-466 verbatim on the windows
// crate's types and errors, the same driver). The SharpenCalls entries here are the Rust's stand-ins: D3D12 objects
// are ids with a reference count (" fr<id>" where it reaches 0), each call says what it gets, a world's one failure
// point fails one call in three there (Error::new, Error::empty or Error::from_hresult, as the Rust draws them).
// One world at a time (" Z", one case in 24): the pass forgotten, the lists' keeps and the outputs released, the
// strength, the given-up why and the last DLSS evaluation back to the start's; the world's failure point, step, handle
// bases, frame, host and four outputs. Then 1-6 steps: ask " ak", record " rc", a list reset " lr", an output's
// description " od", the frame " fm", the host " ho", usable " us", the pass forgotten " fp"; then the state.
// Never two draws of the Mix in one expression.
#include <d3d12.h>

#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/sharpen.h"

namespace {

using namespace larp;
namespace sh = larp::gpu::sharpen;
namespace ho = larp::gpu::host;
using larp::gpu::list::HostList;
using larp::gpu::list::RecordState;

struct Mix {
  u64 s = 0x5ba7'0002;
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

u64 fnv(const void* data, usize n) {
  const u8* b = static_cast<const u8*>(data);
  u64 h = 0xcbf2'9ce4'8422'2325ull;
  for (usize i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 0x100'0000'01b3ull;
  }
  return h;
}

// ---- the world ----
constexpr u32 kSer = 1, kBlob = 2, kRoot = 3, kHeap = 4, kCompile = 5, kPso = 6, kFmtErr = 7, kFmtBits = 8, kCcErr = 9,
              kCcNone = 10, kCcErrSome = 11, kPlain = 12;
u32 g_fail = 0;
u64 g_step = 32;
usize g_cpu_base = 0;
u64 g_gpu_base = 0;
u64 g_frame = 0;
bool g_host_on = true;

bool fails(u32 p) { return g_fail == p && r(3) == 0; }

constexpr std::array<u32, 8> kCodes{0x8007'0057, 0x8007'000E, 0x887A'0005, 0x8000'4005,
                                    0x887A'0006, 0xD000'0022, 0x1234'5678, 0};
constexpr std::array<u32, 4> kFails{0x8007'0057, 0x8000'4005, 0x887A'0005, 0x8007'000E};
constexpr std::array<std::string_view, 4> kMsgs{"stand-in: the device said no", "a \"quoted\" \\ name\twith a tab",
                                                "two\nlines\r\nand an \xC3\xA9", "trailing spaces   "};

ho::WinError err() {
  const u32 k = r(10);
  if (k < 2) {
    const u32 c = r(4);
    const u32 m = r(4);
    return ho::error_new(static_cast<i32>(kFails[c]), kMsgs[m]);
  }
  if (k == 2) return ho::error_empty();
  const u32 c = r(8);
  return ho::error_from_hresult(static_cast<i32>(kCodes[c]));
}

// ---- objects ----
usize g_next_id = 1;
std::map<usize, i64> g_refs;
std::map<usize, D3D12_RESOURCE_DESC> g_descs;

usize id_of(const void* p) { return reinterpret_cast<usize>(p) >> 4; }
usize alloc() {
  const usize id = g_next_id++;
  g_refs[id] = 1;
  return id;
}
template <class T>
T* object(usize id) {
  return reinterpret_cast<T*>(id << 4);
}
void add_ref(void* p) { g_refs.at(id_of(p)) += 1; }
void release(void* p) {
  const usize id = id_of(p);
  if (--g_refs.at(id) == 0) {
    g_refs.erase(id);
    said(" fr{}", id);
  }
}

std::string desc_text(const D3D12_RESOURCE_DESC& d) {
  return std::format("{},{},{},{},{},{},{},{},{},{},{}", static_cast<i32>(d.Dimension), d.Alignment, d.Width, d.Height,
                     d.DepthOrArraySize, d.MipLevels, static_cast<i32>(d.Format), d.SampleDesc.Count,
                     d.SampleDesc.Quality, static_cast<i32>(d.Layout), static_cast<i32>(d.Flags));
}

std::vector<u8> bytes(usize n, u8 seed, usize times) {
  std::vector<u8> v(n);
  for (usize i = 0; i < n; ++i) v[i] = static_cast<u8>(seed + static_cast<u8>(i * times));
  return v;
}

// ---- the entries ----

ID3D12Device* host_device() { return g_host_on ? object<ID3D12Device>(1) : nullptr; }
u64 frame_current() { return g_frame; }

std::expected<std::vector<u8>, ho::WinError> serialize(const D3D12_ROOT_SIGNATURE_DESC* d) {
  said(" sr{}", d->NumParameters);
  for (u32 i = 0; i < d->NumParameters; ++i) {
    const D3D12_ROOT_PARAMETER& p = d->pParameters[i];
    said(":{},{}", static_cast<i32>(p.ParameterType), static_cast<i32>(p.ShaderVisibility));
    if (p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
      said("c{},{},{}", p.Constants.ShaderRegister, p.Constants.RegisterSpace, p.Constants.Num32BitValues);
    } else if (p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
      said("t{}", p.DescriptorTable.NumDescriptorRanges);
      for (u32 j = 0; j < p.DescriptorTable.NumDescriptorRanges; ++j) {
        const D3D12_DESCRIPTOR_RANGE& g = p.DescriptorTable.pDescriptorRanges[j];
        said("[{},{},{},{},{}]", static_cast<i32>(g.RangeType), g.NumDescriptors, g.BaseShaderRegister,
             g.RegisterSpace, g.OffsetInDescriptorsFromTableStart);
      }
    } else {
      said("?");
    }
  }
  said(";{}", d->NumStaticSamplers);
  for (u32 i = 0; i < d->NumStaticSamplers; ++i) {
    const D3D12_STATIC_SAMPLER_DESC& s = d->pStaticSamplers[i];
    said(":{},{},{},{},{:08x},{},{},{},{:08x},{:08x},{},{},{}", static_cast<i32>(s.Filter), static_cast<i32>(s.AddressU),
         static_cast<i32>(s.AddressV), static_cast<i32>(s.AddressW), std::bit_cast<u32>(s.MipLODBias), s.MaxAnisotropy,
         static_cast<i32>(s.ComparisonFunc), static_cast<i32>(s.BorderColor), std::bit_cast<u32>(s.MinLOD),
         std::bit_cast<u32>(s.MaxLOD), s.ShaderRegister, s.RegisterSpace, static_cast<i32>(s.ShaderVisibility));
  }
  // The version (1) and no error blob asked: what the pass passes.
  said(";{},{},{}", static_cast<i32>(d->Flags), 1, 0);
  if (fails(kSer)) {
    said("=E");
    return std::unexpected(err());
  }
  if (fails(kBlob)) {
    said("=N");
    return std::unexpected(ho::error_empty());
  }
  const usize n = 8 + r(40);
  const u8 seed = static_cast<u8>(r(256));
  said("={}", n);
  return bytes(n, seed, 7);
}

std::expected<ID3D12RootSignature*, ho::WinError> create_root(ID3D12Device*, u32 node, const u8* b, usize n) {
  said(" rs{},{},{:016x}", node, n, fnv(b, n));
  if (fails(kRoot)) {
    said("=E");
    return std::unexpected(err());
  }
  const usize id = alloc();
  said("={}", id);
  return object<ID3D12RootSignature>(id);
}

std::expected<ID3D12DescriptorHeap*, ho::WinError> create_heap(ID3D12Device*, const D3D12_DESCRIPTOR_HEAP_DESC* d) {
  said(" hp{},{},{},{}", static_cast<i32>(d->Type), d->NumDescriptors, static_cast<i32>(d->Flags), d->NodeMask);
  if (fails(kHeap)) {
    said("=E");
    return std::unexpected(err());
  }
  const usize id = alloc();
  said("={}", id);
  return object<ID3D12DescriptorHeap>(id);
}

usize heap_cpu(ID3D12DescriptorHeap* h) {
  said(" hc{}", id_of(h));
  return g_cpu_base + id_of(h) * 0x1000;
}
u64 heap_gpu(ID3D12DescriptorHeap* h) {
  said(" hg{}", id_of(h));
  return g_gpu_base + static_cast<u64>(id_of(h)) * 0x1000;
}
u32 increment(ID3D12Device*, u32 type) {
  const u32 step = static_cast<u32>(g_step);
  said(" is{}={}", static_cast<i32>(type), step);
  return step;
}

std::expected<std::vector<u8>, ho::WinError> compile(std::string_view source, const char* entry, const char* target) {
  said(" co{},{:016x},{},{}", source.size(), fnv(source.data(), source.size()), entry, target);
  if (fails(kCompile)) {
    said("=E");
    return std::unexpected(err());
  }
  const usize n = 16 + r(32);
  const u8 seed = static_cast<u8>(r(256));
  said("={}", n);
  return bytes(n, seed, 13);
}

std::expected<ID3D12PipelineState*, ho::WinError> create_pipeline(ID3D12Device*,
                                                                   const D3D12_COMPUTE_PIPELINE_STATE_DESC* d) {
  said(" cp{},{},{:016x},{},{},{},{}", id_of(d->pRootSignature), d->CS.BytecodeLength,
       fnv(d->CS.pShaderBytecode, d->CS.BytecodeLength), d->NodeMask, d->CachedPSO.pCachedBlob == nullptr ? 1 : 0,
       d->CachedPSO.CachedBlobSizeInBytes, static_cast<i32>(d->Flags));
  if (fails(kPso)) {
    said("=E");
    return std::unexpected(err());
  }
  const usize id = alloc();
  said("={}", id);
  return object<ID3D12PipelineState>(id);
}

void resource_desc(ID3D12Resource* res, D3D12_RESOURCE_DESC* out) {
  said(" gd{}", id_of(res));
  *out = g_descs.at(id_of(res));
}

i32 check_feature(ID3D12Device*, u32 feature, void* data, u32 size) {
  auto* support = static_cast<D3D12_FEATURE_DATA_FORMAT_SUPPORT*>(data);
  said(" fs{},{},{}", static_cast<i32>(feature), size, static_cast<i32>(support->Format));
  if (fails(kFmtErr)) {
    said("=E");
    (void)err();
    return static_cast<i32>(E_FAIL);
  }
  const i32 sample = D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE;
  const i32 uav = D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW;
  const i32 store = D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE;
  i32 s1 = sample | uav | 1;
  i32 s2 = store | 2;
  if (fails(kFmtBits)) {
    const u32 k = r(3);
    if (k == 0) {
      s1 = sample;
      s2 = store;
    } else if (k == 1) {
      s1 = uav;
      s2 = store;
    } else {
      s1 = sample | uav;
      s2 = 0;
    }
  }
  support->Support1 = static_cast<D3D12_FORMAT_SUPPORT1>(s1);
  support->Support2 = static_cast<D3D12_FORMAT_SUPPORT2>(s2);
  said("={:x},{:x}", s1, s2);
  return 0;
}

std::expected<void, ho::WinError> create_committed(ID3D12Device*, const D3D12_HEAP_PROPERTIES* h, u32 flags,
                                                   const D3D12_RESOURCE_DESC* d, u32 state,
                                                   const D3D12_CLEAR_VALUE* clear, ID3D12Resource** made) {
  said(" cc{},{},{},{},{};{};{};{};{}", static_cast<i32>(h->Type), static_cast<i32>(h->CPUPageProperty),
       static_cast<i32>(h->MemoryPoolPreference), h->CreationNodeMask, h->VisibleNodeMask, static_cast<i32>(flags),
       desc_text(*d), static_cast<i32>(state), clear != nullptr ? 1 : 0);
  if (fails(kCcErr)) {
    said("=E");
    return std::unexpected(err());
  }
  if (fails(kCcNone)) {
    said("=N");
    return {};
  }
  if (fails(kCcErrSome)) {
    const usize id = alloc();
    g_descs[id] = *d;
    said("=E{}", id);
    *made = object<ID3D12Resource>(id);
    return std::unexpected(err());
  }
  const usize id = alloc();
  g_descs[id] = *d;
  said("={}", id);
  *made = object<ID3D12Resource>(id);
  return {};
}

void hostmem_committed(const D3D12_HEAP_PROPERTIES* h, ID3D12Resource* res) {
  said(" hm{},{}", id_of(res), static_cast<i32>(h->Type));
}
void set_residency(ID3D12Device*, ID3D12Resource* res) { said(" rz{}", id_of(res)); }

void create_srv(ID3D12Device*, ID3D12Resource* res, const D3D12_SHADER_RESOURCE_VIEW_DESC* d, usize at) {
  said(" sv{},{},{},{:x},{},{},{},{:08x}@{:x}", id_of(res), static_cast<i32>(d->Format),
       static_cast<i32>(d->ViewDimension), d->Shader4ComponentMapping, d->Texture2D.MostDetailedMip,
       d->Texture2D.MipLevels, d->Texture2D.PlaneSlice, std::bit_cast<u32>(d->Texture2D.ResourceMinLODClamp), at);
}
void create_uav(ID3D12Device*, ID3D12Resource* res, ID3D12Resource* counter, const D3D12_UNORDERED_ACCESS_VIEW_DESC* d,
                usize at) {
  said(" uv{},{},{},{},{},{}@{:x}", id_of(res), counter != nullptr ? id_of(counter) : 0, static_cast<i32>(d->Format),
       static_cast<i32>(d->ViewDimension), d->Texture2D.MipSlice, d->Texture2D.PlaneSlice, at);
}

// The host lists: list k at (k + 1) * 0x10; its command list at (k + 1) * 0x100.
std::array<std::vector<usize>, 3> g_keeps;
usize list_index(const HostList* l) { return reinterpret_cast<usize>(l) / 0x10 - 1; }
const HostList* list_at(usize k) { return reinterpret_cast<const HostList*>((k + 1) * 0x10); }

ID3D12GraphicsCommandList* command_list(const HostList* l) {
  return reinterpret_cast<ID3D12GraphicsCommandList*>((list_index(l) + 1) * 0x100);
}
void cardzones_own(const HostList*, const char* name) { said(" own[{}]", name); }

void record_textures(ID3D12GraphicsCommandList*, const larp::gpu::barriers::Texture* b, usize n) {
  said(" bt");
  for (usize i = 0; i < n; ++i) {
    const larp::gpu::barriers::Texture& t = b[i];
    said("[{:x},{:x},{:x},{:x},{:x},{:x},{},{:x},{:x},{:x},{:x},{:x},{:x},{:x}]", t.sync[0], t.sync[1], t.access[0],
         t.access[1], t.layout[0], t.layout[1], id_of(t.resource), t.sub[0], t.sub[1], t.sub[2], t.sub[3], t.sub[4],
         t.sub[5], t.flags);
  }
}

void copy_region(ID3D12GraphicsCommandList*, const D3D12_TEXTURE_COPY_LOCATION* d, u32 x, u32 y, u32 z,
                 const D3D12_TEXTURE_COPY_LOCATION* s, const D3D12_BOX* box) {
  said(" ct{},{},{},{},{},{},{},{},{},{}", id_of(d->pResource), static_cast<i32>(d->Type), d->SubresourceIndex, x, y, z,
       id_of(s->pResource), static_cast<i32>(s->Type), s->SubresourceIndex, box != nullptr ? 1 : 0);
}
void set_heaps(ID3D12GraphicsCommandList*, u32 n, ID3D12DescriptorHeap* const* heaps) {
  said(" dh{}", n);
  for (u32 i = 0; i < n; ++i) said(":{}", heaps[i] != nullptr ? id_of(heaps[i]) : 0);
}
void set_root(ID3D12GraphicsCommandList*, ID3D12RootSignature* root) { said(" sg{}", id_of(root)); }
void set_pipeline(ID3D12GraphicsCommandList*, ID3D12PipelineState* p) { said(" ps{}", id_of(p)); }
void set_constants(ID3D12GraphicsCommandList*, u32 index, u32 count, const void* data, u32 offset) {
  said(" k{},{},{:016x},{}", index, count, fnv(data, static_cast<usize>(count) * 4), offset);
}
void set_table(ID3D12GraphicsCommandList*, u32 index, u64 gpu) { said(" tb{},{:x}", index, gpu); }
void dispatch(ID3D12GraphicsCommandList*, u32 x, u32 y, u32 z) { said(" dp{},{},{}", x, y, z); }
void keep(const HostList* l, ID3D12Resource* res) {
  said(" kp{}", id_of(res));
  add_ref(res);
  g_keeps[list_index(l)].push_back(id_of(res));
}
void after_foreign(RecordState*, const HostList*) { said(" af"); }

void log(int level, const std::string& text) { said(" {}[{}]", level >= 2 ? 'W' : level == 1 ? 'I' : 'D', text); }

sh::SharpenCalls stand_ins() {
  sh::SharpenCalls c;
  c.log = &log;
  c.host_device = &host_device;
  c.frame_current = &frame_current;
  c.serialize_root_signature = &serialize;
  c.create_root_signature = &create_root;
  c.create_descriptor_heap = &create_heap;
  c.heap_cpu_start = &heap_cpu;
  c.heap_gpu_start = &heap_gpu;
  c.increment_size = &increment;
  c.compile = &compile;
  c.create_compute_pipeline = &create_pipeline;
  c.resource_desc = &resource_desc;
  c.check_feature_support = &check_feature;
  c.create_committed_resource = &create_committed;
  c.hostmem_committed = &hostmem_committed;
  c.set_residency = &set_residency;
  c.create_srv = &create_srv;
  c.create_uav = &create_uav;
  c.command_list = &command_list;
  c.cardzones_own = &cardzones_own;
  c.record_textures = &record_textures;
  c.copy_texture_region = &copy_region;
  c.set_descriptor_heaps = &set_heaps;
  c.set_compute_root_signature = &set_root;
  c.set_pipeline_state = &set_pipeline;
  c.set_compute_root_constants = &set_constants;
  c.set_compute_root_table = &set_table;
  c.dispatch = &dispatch;
  c.keep = &keep;
  c.after_foreign = &after_foreign;
  c.add_ref = &add_ref;
  c.release = &release;
  return c;
}

// ---- the driver ----

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr std::array<double, 12> kAsks{0.0, 1.0, 0.5, 0.25, 0.333, 0.75, 1e-9, -0.5, 1.5, kNan, 0.1, 0.9};
constexpr std::array<u64, 8> kWidths{1920, 3840, 1280, 1, 33, 4103, 0x1'0000'0010ull, 0};
constexpr std::array<u32, 6> kHeights{1080, 2160, 720, 1, 31, 0xFFFF'FFFFu};
constexpr std::array<i32, 7> kFormats{10, 28, 24, 87, 2, 0, -1};
constexpr std::array<u64, 4> kFrames{0, 1, 7, ~u64{0}};
constexpr std::array<i32, 5> kDims{2, 4, 1, 0, -7};
constexpr std::array<u16, 3> kDepths{2, 6, 0};
constexpr std::array<u32, 2> kCounts{4, 0};
constexpr std::array<u64, 3> kAligns{0, 65536, 4194304};
constexpr std::array<u16, 4> kMips{1, 1, 0, 11};
constexpr std::array<u32, 3> kQualities{0, 0, 3};
constexpr std::array<i32, 4> kLayouts{0, 0, 1, 3};
constexpr std::array<i32, 5> kFlags{4, 4, 5, 0, -1};
constexpr std::array<u64, 4> kSteps{32, 64, 32, 0x1000'0001};

D3D12_RESOURCE_DESC out_desc() {
  const u32 odd = g_fail == kPlain ? 4 : 40;
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  d.DepthOrArraySize = 1;
  d.SampleDesc.Count = 1;
  if (r(odd) == 0) {
    const u32 k = r(3);
    if (k == 0) {
      const u32 i = r(5);
      d.Dimension = static_cast<D3D12_RESOURCE_DIMENSION>(kDims[i]);
    } else if (k == 1) {
      const u32 i = r(3);
      d.DepthOrArraySize = kDepths[i];
    } else {
      const u32 i = r(2);
      d.SampleDesc.Count = kCounts[i];
    }
  }
  const bool wide = r(4) == 0;
  const u32 w = wide ? r(8) : r(3);
  d.Width = kWidths[w];
  const bool tall = r(4) == 0;
  const u32 h = tall ? r(6) : r(3);
  d.Height = kHeights[h];
  const bool rare = r(5) == 0;
  const u32 f = rare ? r(7) : r(2);
  d.Format = static_cast<DXGI_FORMAT>(kFormats[f]);
  const u32 a = r(3);
  d.Alignment = kAligns[a];
  const u32 m = r(4);
  d.MipLevels = kMips[m];
  const u32 q = r(3);
  d.SampleDesc.Quality = kQualities[q];
  const u32 l = r(4);
  d.Layout = static_cast<D3D12_TEXTURE_LAYOUT>(kLayouts[l]);
  const u32 g = r(5);
  d.Flags = static_cast<D3D12_RESOURCE_FLAGS>(kFlags[g]);
  return d;
}

std::vector<usize> g_outputs;

void world() {
  said(" Z");
  sh::detail::forget_pass_for_tests();
  for (std::vector<usize>& keeps : g_keeps) {
    for (const usize id : keeps) release(object<void>(id));
    keeps.clear();
  }
  for (const usize id : g_outputs) release(object<void>(id));
  g_outputs.clear();
  sh::detail::reset_for_tests();
  const u32 f = r(26);
  g_fail = f >= 13 ? 0 : f;
  const u32 s = r(4);
  g_step = kSteps[s];
  const bool high_cpu = r(8) == 0;
  g_cpu_base = high_cpu ? ~usize{0} - 0xFFF : 0x10'0000;
  const bool high_gpu = r(8) == 0;
  g_gpu_base = high_gpu ? 0xFFFF'FFFF'FFFF'F000ull : 0x1'0000'0000ull;
  const u32 fr = r(4);
  g_frame = kFrames[fr];
  const bool on = r(12) != 0;
  g_host_on = on;
  said("{},{},{},{},{},{}", g_fail, s, high_cpu ? 1 : 0, high_gpu ? 1 : 0, fr, on ? 1 : 0);
  for (int i = 0; i < 4; ++i) {
    const usize id = alloc();
    const D3D12_RESOURCE_DESC d = out_desc();
    said(" o{}={}", id, desc_text(d));
    g_descs[id] = d;
    g_outputs.push_back(id);
  }
}

void one_case() {
  if (r(24) == 0) world();
  const u32 steps = 1 + r(6);
  for (u32 n = 0; n < steps; ++n) {
    switch (r(16)) {
      case 0:
      case 1: {
        const u32 i = r(12);
        sh::ask(kAsks[i]);
        said(" ak{}", i);
        break;
      }
      case 9: {
        const u32 k = r(3);
        said(" lr{}", k);
        for (const usize id : g_keeps[k]) release(object<void>(id));
        g_keeps[k].clear();
        break;
      }
      case 10: {
        const u32 o = r(4);
        const D3D12_RESOURCE_DESC d = out_desc();
        said(" od{}={}", o, desc_text(d));
        g_descs[g_outputs[o]] = d;
        break;
      }
      case 11: {
        const u32 f = r(4);
        g_frame = kFrames[f];
        said(" fm{}", f);
        break;
      }
      case 12: {
        const bool on = r(4) != 0;
        g_host_on = on;
        said(" ho{}", on ? 1 : 0);
        break;
      }
      case 13: {
        const u32 f = r(7);
        said(" us{}", kFormats[f]);
        const bool u = sh::usable(object<ID3D12Device>(1), kFormats[f]);
        said("={}", u ? 1 : 0);
        break;
      }
      case 14: {
        const bool rare = r(4) == 0;
        if (rare) {
          said(" fp");
          sh::detail::forget_pass_for_tests();
        }
        break;
      }
      default: {
        const u32 k = r(3);
        const u32 o = r(5);
        const bool hdr = r(2) == 1;
        said(" rc{},{},{}", k, o, hdr ? 1 : 0);
        ID3D12Resource* output = o == 4 ? nullptr : object<ID3D12Resource>(g_outputs[o]);
        // The draw state: the stand-in's after_foreign never reads it.
        sh::record(list_at(k), reinterpret_cast<RecordState*>(0x8), output, hdr);
        break;
      }
    }
  }
  const auto [last, hdr] = sh::detail::last_dlss();
  const sh::detail::PassCounts counts = sh::detail::pass_counts();
  said(" |{:08x} {} {} {} {} {}", std::bit_cast<u32>(sh::strength()), sh::given_up() ? 1 : 0, last, hdr ? 1 : 0,
       counts.passes, counts.made);
}

}  // namespace

// -1 where the mode is not this one's.
int gpu_sharpen_pass_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-sharpen-pass") != 0) return -1;
  const u64 n = std::strtoull(argv[2], nullptr, 10);
  const sh::SharpenCalls before = sh::sharpen_calls();
  sh::set_sharpen_calls(stand_ins());
  world();
  std::string out;
  for (u64 k = 0; k < n; ++k) {
    if (k > 0) g_said.clear();
    one_case();
    out = std::format("{}:{}\n", k, g_said);
    std::fwrite(out.data(), 1, out.size(), stdout);
  }
  sh::detail::forget_pass_for_tests();
  sh::detail::reset_for_tests();
  sh::set_sharpen_calls(before);
  return 0;
}
