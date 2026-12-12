// refdiff gpu-mvfg <n>: mvfg.rs (mvfg.cpp: the shared root signature, heap and eight pipelines made once, Context's
// make and generate, interface_ready, interface) against the Rust's (rd13's own crate: mvfg.rs 23-674 verbatim on the
// windows crate's types and errors, host.rs's root_param_constants and transition verbatim, the same driver). The
// MvfgCalls entries here are the Rust's stand-ins: D3D12 objects are ids with a reference count (" fr<id>" where it
// reaches 0), each call says what it gets, a world's one failure point fails one call in its odds there
// (Error::new, Error::empty or Error::from_hresult, as the Rust draws them); the clock moves by the world's step at
// each reading. One world at a time (" Z", one case in 24): the three slots emptied in order, the shared objects and
// LARP_MVFG_OFF's flags forgotten, then LARP_MVFG_OFF, the failure point and odds, the heap's step and handle bases,
// the host, the clock's step and eight textures' descriptions. Then 1-6 steps: make " mk", drop " dr", generate " g",
// a texture's description " td", interface_ready " ir", interface " if", the host " ho", the shared objects forgotten
// " fs", the clock " ck"; then the state. Never two draws of the Mix in one expression.
#include <d3d12.h>

#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/mvfg.h"

namespace {

using namespace larp;
namespace mv = larp::gpu::mvfg;
namespace ho = larp::gpu::host;

struct Mix {
  u64 s = 0x3f9a'0001;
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
constexpr u32 kSer = 1, kBlob = 2, kRoot = 3, kHeap = 4, kCompile = 5, kPso = 6, kCcErr = 9, kCcNone = 10,
              kCcErrSome = 11;
u32 g_fail = 0;
u32 g_odds = 3;
u64 g_step = 32;
usize g_cpu_base = 0;
u64 g_gpu_base = 0;
bool g_host_on = true;
u64 g_clock = 0;
u64 g_clock_step = 0;
std::optional<std::string> g_mvfg_off;

bool fails(u32 p) { return g_fail == p && r(g_odds) == 0; }

constexpr std::array<u32, 8> kCodes{0x8007'0057, 0x8007'000E, 0x887A'0005, 0x8000'4005,
                                    0x887A'0006, 0xD000'0022, 0x1234'5678, 0};
constexpr std::array<u32, 4> kFails{0x8007'0057, 0x8000'4005, 0x887A'0005, 0x8007'000E};
constexpr std::array<std::string_view, 4> kMsgs{"stand-in: the device said no", "a \"quoted\" \\ name\twith a tab",
                                                "two\nlines\r\nand an \xc3\xa9", "trailing spaces   "};

ho::WinError err() {
  const u32 k = r(10);
  if (k < 2) {
    const usize c = r(4);
    const usize m = r(4);
    return ho::error_new(static_cast<i32>(kFails[c]), kMsgs[m]);
  }
  if (k == 2) return ho::error_empty();
  const usize c = r(8);
  return ho::error_from_hresult(static_cast<i32>(kCodes[c]));
}

// ---- objects ----
usize g_next_id = 1;
std::map<usize, i64> g_refs;
std::map<usize, D3D12_RESOURCE_DESC> g_descs;

void* alloc() {
  const usize id = g_next_id++;
  g_refs[id] = 1;
  return reinterpret_cast<void*>(id << 4);
}
usize id(const void* p) { return reinterpret_cast<usize>(p) >> 4; }

void sb_release(void* object) {
  const usize i = id(object);
  auto it = g_refs.find(i);
  if (--it->second == 0) {
    g_refs.erase(it);
    said(" fr{}", i);
  }
}

std::string desc_text(const D3D12_RESOURCE_DESC& d) {
  return std::format("{},{},{},{},{},{},{},{},{},{},{}", static_cast<i32>(d.Dimension), d.Alignment, d.Width, d.Height,
                     d.DepthOrArraySize, d.MipLevels, static_cast<i32>(d.Format), d.SampleDesc.Count,
                     d.SampleDesc.Quality, static_cast<i32>(d.Layout), static_cast<i32>(d.Flags));
}

std::vector<u8> bytes(usize n, u8 seed, usize mul) {
  std::vector<u8> v(n);
  for (usize i = 0; i < n; ++i) v[i] = static_cast<u8>(seed + static_cast<u8>(i * mul));
  return v;
}

std::optional<std::string> sb_env(const char* name) {
  said(" ev{}", g_mvfg_off ? 1 : 0);
  (void)name;
  return g_mvfg_off;
}

void sb_log(int level, const std::string& text) {
  const char l = level >= 3 ? 'E' : level == 2 ? 'W' : level == 1 ? 'I' : 'D';
  said(" {}[{}]", l, text);
}

u64 sb_clock() {
  const u64 t = g_clock;
  g_clock += g_clock_step;
  return t;
}

ID3D12Device* sb_host_device() { return g_host_on ? reinterpret_cast<ID3D12Device*>(usize{1} << 4) : nullptr; }

std::expected<std::optional<std::vector<u8>>, ho::WinError> sb_serialize(const D3D12_ROOT_SIGNATURE_DESC* d) {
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
    said(":{},{},{},{},{:08x},{},{},{},{:08x},{:08x},{},{},{}", static_cast<i32>(s.Filter),
         static_cast<i32>(s.AddressU), static_cast<i32>(s.AddressV), static_cast<i32>(s.AddressW),
         std::bit_cast<u32>(s.MipLODBias), s.MaxAnisotropy, static_cast<i32>(s.ComparisonFunc),
         static_cast<i32>(s.BorderColor), std::bit_cast<u32>(s.MinLOD), std::bit_cast<u32>(s.MaxLOD),
         s.ShaderRegister, s.RegisterSpace, static_cast<i32>(s.ShaderVisibility));
  }
  // (the real entry passes D3D_ROOT_SIGNATURE_VERSION_1 and no error blob)
  said(";{},{},{}", static_cast<i32>(d->Flags), 1, 0);
  if (fails(kSer)) {
    said("=E");
    return std::unexpected(err());
  }
  if (fails(kBlob)) {
    said("=N");
    return std::optional<std::vector<u8>>();
  }
  const usize n = 8 + r(40);
  const u8 seed = static_cast<u8>(r(256));
  said("={}", n);
  return std::optional<std::vector<u8>>(bytes(n, seed, 7));
}

std::expected<ID3D12RootSignature*, ho::WinError> sb_root(ID3D12Device*, u32 node, const u8* b, usize n) {
  said(" rs{},{},{:016x}", node, n, fnv(b, n));
  if (fails(kRoot)) {
    said("=E");
    return std::unexpected(err());
  }
  void* o = alloc();
  said("={}", id(o));
  return static_cast<ID3D12RootSignature*>(o);
}

std::expected<ID3D12DescriptorHeap*, ho::WinError> sb_heap(ID3D12Device*, const D3D12_DESCRIPTOR_HEAP_DESC* d) {
  said(" hp{},{},{},{}", static_cast<i32>(d->Type), d->NumDescriptors, static_cast<i32>(d->Flags), d->NodeMask);
  if (fails(kHeap)) {
    said("=E");
    return std::unexpected(err());
  }
  void* o = alloc();
  said("={}", id(o));
  return static_cast<ID3D12DescriptorHeap*>(o);
}

usize sb_cpu(ID3D12DescriptorHeap* h) {
  said(" hc{}", id(h));
  return g_cpu_base + id(h) * 0x1000;
}
u64 sb_gpu(ID3D12DescriptorHeap* h) {
  said(" hg{}", id(h));
  return g_gpu_base + static_cast<u64>(id(h)) * 0x1000;
}
u32 sb_increment(ID3D12Device*, u32 kind) {
  const u32 step = static_cast<u32>(g_step);
  said(" is{}={}", kind, step);
  return step;
}

std::expected<std::vector<u8>, ho::WinError> sb_compile(std::string_view source, const char* entry,
                                                        const char* target) {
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

std::expected<ID3D12PipelineState*, ho::WinError> sb_pso(ID3D12Device*, const D3D12_COMPUTE_PIPELINE_STATE_DESC* d) {
  said(" cp{},{},{:016x},{},{},{},{}", id(d->pRootSignature), d->CS.BytecodeLength,
       fnv(d->CS.pShaderBytecode, d->CS.BytecodeLength), d->NodeMask, d->CachedPSO.pCachedBlob == nullptr ? 1 : 0,
       d->CachedPSO.CachedBlobSizeInBytes, static_cast<i32>(d->Flags));
  if (fails(kPso)) {
    said("=E");
    return std::unexpected(err());
  }
  void* o = alloc();
  said("={}", id(o));
  return static_cast<ID3D12PipelineState*>(o);
}

std::expected<void, ho::WinError> sb_committed(ID3D12Device*, const D3D12_HEAP_PROPERTIES* h, u32 flags,
                                               const D3D12_RESOURCE_DESC* d, u32 state, const D3D12_CLEAR_VALUE* clear,
                                               ID3D12Resource** made) {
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
    void* o = alloc();
    g_descs[id(o)] = *d;
    said("=E{}", id(o));
    *made = static_cast<ID3D12Resource*>(o);
    return std::unexpected(err());
  }
  void* o = alloc();
  g_descs[id(o)] = *d;
  said("={}", id(o));
  *made = static_cast<ID3D12Resource*>(o);
  return {};
}

void sb_hostmem(const D3D12_HEAP_PROPERTIES* heap, ID3D12Resource* made) {
  said(" hm{},{}", id(made), static_cast<i32>(heap->Type));
}
void sb_residency(ID3D12Device*, ID3D12Resource* made) { said(" rz{}", id(made)); }

void sb_desc(ID3D12Resource* r, D3D12_RESOURCE_DESC* out) {
  said(" gd{}", id(r));
  *out = g_descs.at(id(r));
}

void sb_srv(ID3D12Device*, ID3D12Resource* resource, const D3D12_SHADER_RESOURCE_VIEW_DESC* d, usize at) {
  said(" sv{},{},{},{:x},{},{},{},{:08x}@{:x}", id(resource), static_cast<i32>(d->Format),
       static_cast<i32>(d->ViewDimension), d->Shader4ComponentMapping, d->Texture2D.MostDetailedMip,
       d->Texture2D.MipLevels, d->Texture2D.PlaneSlice, std::bit_cast<u32>(d->Texture2D.ResourceMinLODClamp), at);
}

void sb_uav(ID3D12Device*, ID3D12Resource* resource, ID3D12Resource* counter, const D3D12_UNORDERED_ACCESS_VIEW_DESC* d,
            usize at) {
  said(" uv{},{},{},{}", id(resource), id(counter), static_cast<i32>(d->Format), static_cast<i32>(d->ViewDimension));
  if (d->ViewDimension == D3D12_UAV_DIMENSION_BUFFER) {
    said(",b{},{},{},{},{}", d->Buffer.FirstElement, d->Buffer.NumElements, d->Buffer.StructureByteStride,
         d->Buffer.CounterOffsetInBytes, static_cast<i32>(d->Buffer.Flags));
  } else {
    said(",{},{}", d->Texture2D.MipSlice, d->Texture2D.PlaneSlice);
  }
  said("@{:x}", at);
}

void sb_heaps(ID3D12GraphicsCommandList*, u32 n, ID3D12DescriptorHeap* const* heaps) {
  said(" dh{}", n);
  for (u32 i = 0; i < n; ++i) said(":{}", id(heaps[i]));
}
void sb_signature(ID3D12GraphicsCommandList*, ID3D12RootSignature* root) { said(" sg{}", id(root)); }
void sb_pipeline(ID3D12GraphicsCommandList*, ID3D12PipelineState* p) { said(" ps{}", id(p)); }
void sb_constants(ID3D12GraphicsCommandList*, u32 index, u32 count, const void* data, u32 offset) {
  said(" k{},{},{:016x},{}", index, count, fnv(data, usize{count} * 4), offset);
}
void sb_table(ID3D12GraphicsCommandList*, u32 index, u64 at) { said(" tb{},{:x}", index, at); }
void sb_dispatch(ID3D12GraphicsCommandList*, u32 x, u32 y, u32 z) { said(" dp{},{},{}", x, y, z); }
void sb_barrier(ID3D12GraphicsCommandList*, u32 n, const D3D12_RESOURCE_BARRIER* b) {
  said(" rb{}", n);
  for (u32 i = 0; i < n; ++i) {
    said(":{},{}", static_cast<i32>(b[i].Type), static_cast<i32>(b[i].Flags));
    if (b[i].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) {
      const D3D12_RESOURCE_TRANSITION_BARRIER& t = b[i].Transition;
      said(",{},{:x},{},{}", id(t.pResource), t.Subresource, static_cast<i32>(t.StateBefore),
           static_cast<i32>(t.StateAfter));
    } else {
      said(",{}", id(b[i].UAV.pResource));
    }
  }
}
void sb_copy(ID3D12GraphicsCommandList*, ID3D12Resource* to, ID3D12Resource* from) {
  said(" cr{},{}", id(to), id(from));
}

mv::MvfgCalls stand_ins() {
  mv::MvfgCalls c;
  c.env = sb_env;
  c.log = sb_log;
  c.clock_ms = sb_clock;
  c.host_device = sb_host_device;
  c.serialize_root_signature = sb_serialize;
  c.create_root_signature = sb_root;
  c.create_descriptor_heap = sb_heap;
  c.heap_cpu_start = sb_cpu;
  c.heap_gpu_start = sb_gpu;
  c.increment_size = sb_increment;
  c.compile = sb_compile;
  c.create_compute_pipeline = sb_pso;
  c.create_committed_resource = sb_committed;
  c.hostmem_committed = sb_hostmem;
  c.set_residency = sb_residency;
  c.resource_desc = sb_desc;
  c.create_srv = sb_srv;
  c.create_uav = sb_uav;
  c.set_descriptor_heaps = sb_heaps;
  c.set_compute_root_signature = sb_signature;
  c.set_pipeline_state = sb_pipeline;
  c.set_compute_root_constants = sb_constants;
  c.set_compute_root_table = sb_table;
  c.dispatch = sb_dispatch;
  c.resource_barrier = sb_barrier;
  c.copy_resource = sb_copy;
  c.release = sb_release;
  return c;
}

// ---- the driver ----
constexpr std::array<const char*, 7> kOffs{nullptr,
                                           nullptr,
                                           "",
                                           "nogap",
                                           "nogap, noedge,mvflip",
                                           "nofringe,bogus, noshade",
                                           "nocore,noboth"};
constexpr std::array<u32, 13> kFailSet{0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 9, 10, 11};
constexpr std::array<u32, 3> kOddsSet{3, 12, 40};
constexpr std::array<u64, 3> kSteps{32, 64, 0x1000'0001};
constexpr std::array<u64, 3> kClockSteps{0, 7, 1500};
constexpr std::array<u64, 5> kWidths{1920, 960, 1, 3840, 0};
constexpr std::array<u32, 5> kHeights{1080, 540, 1, 2160, 0};
constexpr std::array<i32, 22> kFormats{40, 39, 19, 20, 44, 45, 53, 55, 33, 15, 9,
                                       27, 87, 90, 23, 28, 29, 91, 10, 34, 0,  2};
constexpr std::array<i32, 5> kTflags{0, 2, 4, 6, 0x45};
constexpr std::array<std::array<u32, 2>, 6> kSizes{
    {{1920, 1080}, {960, 540}, {1280, 720}, {1, 1}, {0, 0}, {0xFFFF'FFFFu, 3}}};
constexpr std::array<u32, 10> kFloats{0x0000'0000, 0x8000'0000, 0x3f00'0000, 0x3f80'0000, 0x7fc0'0000,
                                      0xffc0'0001, 0x7f80'0000, 0x3dcc'cccd, 0x447a'0000, 0xc020'0000};

f32 f() {
  const usize i = r(10);
  return std::bit_cast<f32>(kFloats[i]);
}
std::array<f32, 2> f2() {
  const f32 a = f();
  const f32 b = f();
  return {a, b};
}
std::array<u32, 2> pick_size() {
  const bool rare = r(4) == 0;
  const usize i = rare ? r(6) : r(3);
  return kSizes[i];
}
i32 pick_format() {
  const bool rare = r(3) == 0;
  const usize i = rare ? r(22) : 15 + r(5);
  return kFormats[i];
}
D3D12_RESOURCE_DESC tex_desc() {
  D3D12_RESOURCE_DESC d{};
  d.Dimension = static_cast<D3D12_RESOURCE_DIMENSION>(3);
  const usize w = r(5);
  d.Width = kWidths[w];
  const usize h = r(5);
  d.Height = kHeights[h];
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  const usize fm = r(22);
  d.Format = static_cast<DXGI_FORMAT>(kFormats[fm]);
  d.SampleDesc.Count = 1;
  const usize g = r(5);
  d.Flags = static_cast<D3D12_RESOURCE_FLAGS>(kTflags[g]);
  const bool a = r(3) == 0;
  d.Alignment = a ? 65536 : 0;
  return d;
}

std::array<std::optional<mv::Context>, 3> g_slots;
// The slots' contexts' own size, format and render (the Rust's driver reads the context's fields): as made.
std::array<std::array<u32, 2>, 3> g_made_size{};
std::array<i32, 3> g_made_format{};
std::array<std::array<u32, 2>, 3> g_made_render{};
// The stand-ins' ids: the textures 1-8, the list 9 (as the Rust's sb allocates them).
std::array<ID3D12Resource*, 8> g_textures;
ID3D12GraphicsCommandList* g_list = nullptr;

void set_desc(ID3D12Resource* t) {
  const D3D12_RESOURCE_DESC d = tex_desc();
  said("={}", desc_text(d));
  g_descs[id(t)] = d;
}

void world() {
  said(" Z");
  for (auto& s : g_slots) s.reset();
  mv::detail::forget_shared_for_tests();
  mv::detail::forget_switches_for_tests();
  const usize o = r(7);
  g_mvfg_off = kOffs[o] ? std::optional<std::string>(kOffs[o]) : std::nullopt;
  const usize fp = r(13);
  g_fail = kFailSet[fp];
  const usize od = r(3);
  g_odds = kOddsSet[od];
  const usize s = r(3);
  g_step = kSteps[s];
  const bool high_cpu = r(8) == 0;
  g_cpu_base = high_cpu ? ~usize{0} - 0xFFF : 0x10'0000;
  const bool high_gpu = r(8) == 0;
  g_gpu_base = high_gpu ? 0xFFFF'FFFF'FFFF'F000ull : 0x1'0000'0000ull;
  g_host_on = r(12) != 0;
  const usize ck = r(3);
  g_clock_step = kClockSteps[ck];
  said("{},{},{},{},{},{},{},{}", o, kFailSet[fp], kOddsSet[od], s, high_cpu ? 1 : 0, high_gpu ? 1 : 0,
       g_host_on ? 1 : 0, ck);
  for (ID3D12Resource* t : g_textures) {
    said(" t{}", id(t));
    set_desc(t);
  }
}

ID3D12Resource* texture() {
  const usize i = r(8);
  return g_textures[i];
}

std::vector<ID3D12Resource*> outputs() {
  const u32 n = r(8);
  std::vector<ID3D12Resource*> v;
  for (u32 k = 0; k < n; ++k) v.push_back(texture());
  said("o{}", n);
  return v;
}

void generate_step(usize s) {
  if (!g_slots[s]) {
    said("-");
    return;
  }
  const mv::Context& context = *g_slots[s];
  mv::Frame f;
  f.depth = texture();
  f.vectors = texture();
  f.picture = texture();
  const std::vector<ID3D12Resource*> outs = outputs();
  f.outputs = outs;
  const bool same_size = r(4) != 0;
  f.size = same_size ? g_made_size[s] : pick_size();
  const bool same_format = r(4) != 0;
  f.format = same_format ? g_made_format[s] : pick_format();
  const u32 k = r(4);
  f.render = k == 0   ? pick_size()
             : k == 1 ? std::array<u32, 2>{g_made_render[s][0] / 2, g_made_render[s][1]}
                      : g_made_render[s];
  f.vectors_scale = f2();
  f.planes = f2();
  f.depth_inverted = r(2) == 1;
  f.reset = r(5) == 0;
  said("[{},{},{},{},{},{},{}]", f.size[0], f.size[1], f.format, f.render[0], f.render[1], f.depth_inverted ? 1 : 0,
       f.reset ? 1 : 0);
  const std::expected<void, std::string> done = context.generate(g_list, f);
  if (done) {
    said("=ok");
  } else {
    said("=e[{}]", done.error());
  }
}

void one_case() {
  if (r(24) == 0) world();
  const u32 steps = 1 + r(6);
  for (u32 n = 0; n < steps; ++n) {
    const u32 step = r(16);
    if (step <= 2) {
      const usize s = r(3);
      const std::array<u32, 2> size = pick_size();
      const i32 format = pick_format();
      const std::array<u32, 2> render = pick_size();
      said(" mk{},{},{},{},{},{}", s, size[0], size[1], format, render[0], render[1]);
      std::expected<mv::Context, std::string> made = mv::Context::make(size, format, render);
      if (made) {
        said("=ok,{}", made->memory);
        g_slots[s] = std::move(*made);
        g_made_size[s] = size;
        g_made_format[s] = format;
        g_made_render[s] = render;
      } else {
        said("=e[{}]", made.error());
      }
    } else if (step == 3) {
      const usize s = r(3);
      said(" dr{}", s);
      g_slots[s].reset();
    } else if (step == 11) {
      const usize i = r(8);
      said(" td{}", i);
      set_desc(g_textures[i]);
    } else if (step == 12) {
      const bool ready = mv::interface_ready();
      said(" ir={}", ready ? 1 : 0);
    } else if (step == 13) {
      ID3D12Resource* const picture = texture();
      ID3D12Resource* const hudless = texture();
      const std::vector<ID3D12Resource*> outs = outputs();
      const std::array<u32, 2> size = pick_size();
      const i32 format = pick_format();
      said(" if{},{},{}", size[0], size[1], format);
      const std::expected<void, std::string> done = mv::interface_back(g_list, picture, hudless, outs, size, format);
      if (done) {
        said("=ok");
      } else {
        said("=e[{}]", done.error());
      }
    } else if (step == 14) {
      const u32 k = r(4);
      if (k == 0) {
        said(" fs");
        mv::detail::forget_shared_for_tests();
      } else {
        g_host_on = k != 1;
        said(" ho{}", g_host_on ? 1 : 0);
      }
    } else if (step == 15) {
      const usize ck = r(3);
      g_clock_step = kClockSteps[ck];
      said(" ck{}", ck);
    } else {
      const usize s = r(3);
      said(" g{}", s);
      generate_step(s);
    }
  }
  said(" |");
  for (const auto& s : g_slots) {
    if (s) {
      const mv::Context::HistoryState h = s->history();
      said(" {},{},{},{},{:08x},{:08x}", s->memory, h.valid ? 1 : 0, h.render[0], h.render[1],
           std::bit_cast<u32>(h.vectors_scale[0]), std::bit_cast<u32>(h.vectors_scale[1]));
    } else {
      said(" -");
    }
  }
  const std::optional<i64> shared = mv::detail::shared_state();
  if (!shared) {
    said(" s-");
  } else if (*shared < 0) {
    said(" sx");
  } else {
    said(" s{}", *shared);
  }
}

}  // namespace

int gpu_mvfg_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-mvfg") != 0) return -1;
  const u64 n = std::strtoull(argv[2], nullptr, 10);
  const mv::MvfgCalls before = mv::mvfg_calls();
  mv::set_mvfg_calls(stand_ins());
  for (usize i = 0; i < g_textures.size(); ++i) {
    g_textures[i] = static_cast<ID3D12Resource*>(alloc());
  }
  g_list = static_cast<ID3D12GraphicsCommandList*>(alloc());
  world();
  std::string out;
  for (u64 k = 0; k < n; ++k) {
    if (k > 0) g_said.clear();
    one_case();
    out = std::format("c{}:{}\n", k, g_said);
    std::fwrite(out.data(), 1, out.size(), stdout);
  }
  for (auto& s : g_slots) s.reset();
  mv::detail::forget_shared_for_tests();
  mv::detail::forget_switches_for_tests();
  mv::set_mvfg_calls(before);
  return 0;
}
