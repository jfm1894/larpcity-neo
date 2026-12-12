// mvfg.rs (rel-src 06c7b857), whole: see gpu/mvfg.h. Every D3D12 call and every outside call is an MvfgCalls entry. A
// D3D12 object held is a reference of ours, let go where the Rust drops it and in its order (the windows crate's
// clones that never reach the last reference are left out).
#include <d3d12.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <format>
#include <mutex>
#include <utility>

#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/mvfg.h"

namespace larp::gpu::mvfg {

namespace {

constexpr std::string_view kModule = "larp_gpu::mvfg";

// Pyramid levels below the render size (7 textures in all).
constexpr usize kLevels = 6;
// Descriptors in one generated frame's table: t0-t5, then u0 (dilated motion), u1 (keys), u2-u8 (the levels), u9 (the
// output).
constexpr u32 kTable = 16;
constexpr u32 kSrvs = 6;
// Tables in our heap, used as a ring: each lasts until its list has run.
constexpr u32 kTables = 96;
// The constants' 32-bit values (`Constants` in the shader).
constexpr u32 kConstants = 16;
// The passes, by the shader's PASS number.
constexpr usize kClear = 0;
constexpr usize kPrep = 1;
constexpr usize kKeys = 2;
constexpr usize kScatter = 3;
constexpr usize kDown = 4;
constexpr usize kUp = 5;
constexpr usize kResolve = 6;
constexpr usize kInterface = 7;
constexpr usize kPasses = 8;
// The shader's flags.
constexpr u32 kDepthInverted = 1;
constexpr u32 kHdr = 2;
constexpr u32 kShowB = 4;
// The state our history copies rest in: a shader's read outside the pixel stage, as the inputs.
constexpr D3D12_RESOURCE_STATES kHistoryRest = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

std::mutex g_calls_lock;
MvfgCalls g_calls;
const MvfgCalls& calls() { return g_calls; }

void say(int level, const std::string& text) {
  if (calls().log) {
    calls().log(level, text);
    return;
  }
  const Level l = level >= 3 ? Level::Error : level == 2 ? Level::Warn : level == 1 ? Level::Info : Level::Debug;
  log_text(l, kModule, text);
}

void release(void* object) {
  if (object != nullptr && calls().release) calls().release(object);
}

// One reference of ours to a D3D12 object (the windows crate's interface value): let go when dropped.
class Ref {
 public:
  Ref() = default;
  explicit Ref(void* p) : p_(p) {}
  Ref(Ref&& o) noexcept : p_(std::exchange(o.p_, nullptr)) {}
  Ref& operator=(Ref&& o) noexcept {
    if (this != &o) {
      reset();
      p_ = std::exchange(o.p_, nullptr);
    }
    return *this;
  }
  Ref(const Ref&) = delete;
  Ref& operator=(const Ref&) = delete;
  ~Ref() { reset(); }
  void reset() { release(std::exchange(p_, nullptr)); }
  template <class T>
  [[nodiscard]] T* as() const {
    return static_cast<T*>(p_);
  }

 private:
  void* p_ = nullptr;
};

// A Vec of them: let go first to last.
class Refs {
 public:
  Refs() = default;
  Refs(Refs&&) noexcept = default;
  Refs& operator=(Refs&& o) noexcept {
    reset();
    v_ = std::move(o.v_);
    return *this;
  }
  ~Refs() { reset(); }
  void reset() {
    for (Ref& r : v_) r.reset();
    v_.clear();
  }
  void push(Ref r) { v_.push_back(std::move(r)); }
  [[nodiscard]] usize size() const { return v_.size(); }
  [[nodiscard]] const Ref& operator[](usize i) const { return v_[i]; }

 private:
  std::vector<Ref> v_;
};

u32 div_ceil(u32 a, u32 b) noexcept { return a / b + (a % b != 0 ? 1u : 0u); }


// The rules turned off for comparing, as the shader's flag bits: LARP_MVFG_OFF, names separated by commas (nogap,
// noedge, noshade, nocore, noboth, nofringe), and mvflip for vectors that point the other way.
std::mutex g_switches_lock;
std::optional<u32> g_switches;

u32 switches() {
  const std::lock_guard guard(g_switches_lock);
  if (g_switches) return *g_switches;
  u32 flags = 0;
  std::optional<std::string> list;
  if (calls().env) {
    list = calls().env("LARP_MVFG_OFF");
  } else if (const char* v = std::getenv("LARP_MVFG_OFF")) {
    list = std::string(v);
  }
  if (list) {
    std::string_view rest = *list;
    for (;;) {
      const usize comma = rest.find(',');
      const std::string_view name = switches::detail::trimmed(rest.substr(0, comma));
      flags |= name == "nogap"      ? 8u
               : name == "noedge"   ? 16u
               : name == "noshade"  ? 32u
               : name == "nocore"   ? 64u
               : name == "noboth"   ? 128u
               : name == "mvflip"   ? 256u
               : name == "nofringe" ? 0x8000'0000u
                                    : 0u;
      if (comma == std::string_view::npos) break;
      rest.remove_prefix(comma + 1);
    }
    if (flags != 0) say(1, std::format("MVFG frame generation: rules off by LARP_MVFG_OFF={} flags={:#x}", *list, flags));
  }
  g_switches = flags;
  return flags;
}

// `Constants` in the shader.
struct Constants {
  std::array<u32, 2> rsz{};
  std::array<u32, 2> rsz_a{};
  std::array<u32, 2> osz{};
  std::array<f32, 2> vscale{};
  std::array<f32, 2> vscale_a{};
  f32 t = 0.0f;
  u32 level = 0;
  u32 flags = 0;
  f32 near_plane = 0.0f;
  f32 far_plane = 0.0f;
  u32 pad = 0;
};
static_assert(sizeof(Constants) == kConstants * 4);

u64 clock_ms() {
  if (calls().clock_ms) return calls().clock_ms();
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now().time_since_epoch())
                              .count());
}

// The root signature, the pipelines and the heap, made once for the run. Let go as the Rust drops its fields: the
// root signature, the pipelines, the heap.
struct Shared {
  Ref root;
  Refs pipelines;
  Ref views;
  usize cpu = 0;
  u64 gpu = 0;
  u32 step = 0;
  std::atomic<u32> next{0};
  ~Shared() {
    root.reset();
    pipelines.reset();
    views.reset();
  }
};

std::expected<std::unique_ptr<Shared>, std::string> make_shared_objects(ID3D12Device* device) {
  const auto range = [](D3D12_DESCRIPTOR_RANGE_TYPE kind, u32 count, u32 at) {
    D3D12_DESCRIPTOR_RANGE r{};
    r.RangeType = kind;
    r.NumDescriptors = count;
    r.BaseShaderRegister = 0;
    r.RegisterSpace = 0;
    r.OffsetInDescriptorsFromTableStart = at;
    return r;
  };
  const std::array<D3D12_DESCRIPTOR_RANGE, 2> ranges{range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, kSrvs, 0),
                                                     range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, kTable - kSrvs, kSrvs)};
  std::array<D3D12_ROOT_PARAMETER, 2> params{};
  // host::root_param_constants(0, CONSTANTS).
  params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  params[0].Constants.ShaderRegister = 0;
  params[0].Constants.RegisterSpace = 0;
  params[0].Constants.Num32BitValues = kConstants;
  params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  params[1].DescriptorTable.NumDescriptorRanges = static_cast<u32>(ranges.size());
  params[1].DescriptorTable.pDescriptorRanges = ranges.data();
  params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  D3D12_STATIC_SAMPLER_DESC sampler{};
  sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
  sampler.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  sampler.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  sampler.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
  sampler.MaxLOD = std::numeric_limits<f32>::max();
  sampler.ShaderRegister = 0;
  sampler.RegisterSpace = 0;
  sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  D3D12_ROOT_SIGNATURE_DESC desc{};
  desc.NumParameters = static_cast<u32>(params.size());
  desc.pParameters = params.data();
  desc.NumStaticSamplers = 1;
  desc.pStaticSamplers = &sampler;
  desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
  const D3D12_DESCRIPTOR_HEAP_TYPE kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;

  std::expected<std::optional<std::vector<u8>>, host::WinError> blob =
      calls().serialize_root_signature ? calls().serialize_root_signature(&desc)
                                       : std::expected<std::optional<std::vector<u8>>, host::WinError>(
                                             std::unexpected(host::error_empty()));
  if (!blob) return std::unexpected(std::format("its root signature ({})", host::error_text(blob.error())));
  if (!*blob) return std::unexpected(std::string("its root signature (no blob)"));
  const std::vector<u8>& bytes = **blob;
  std::expected<ID3D12RootSignature*, host::WinError> made_root =
      calls().create_root_signature ? calls().create_root_signature(device, 0, bytes.data(), bytes.size())
                                    : std::unexpected(host::error_empty());
  if (!made_root) return std::unexpected(std::format("its root signature ({})", host::error_text(made_root.error())));
  Ref root(*made_root);
  D3D12_DESCRIPTOR_HEAP_DESC heap_desc{};
  heap_desc.Type = kind;
  heap_desc.NumDescriptors = kTable * kTables;
  heap_desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
  heap_desc.NodeMask = 0;
  std::expected<ID3D12DescriptorHeap*, host::WinError> made_views =
      calls().create_descriptor_heap ? calls().create_descriptor_heap(device, &heap_desc)
                                     : std::unexpected(host::error_empty());
  if (!made_views) return std::unexpected(std::format("its heap ({})", host::error_text(made_views.error())));
  Ref views(*made_views);
  const u64 started = clock_ms();
  Refs pipelines;
  for (usize pass = 0; pass < kPasses; ++pass) {
    const std::string source = std::format("#define PASS {}\n{}", pass, detail::source());
    std::expected<std::vector<u8>, host::WinError> code =
        calls().compile ? calls().compile(source, "main", "cs_5_1") : std::unexpected(host::error_empty());
    if (!code) return std::unexpected(std::format("its pass {} did not compile ({})", pass, host::error_text(code.error())));
    D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
    pso.pRootSignature = root.as<ID3D12RootSignature>();
    pso.CS.pShaderBytecode = code->data();
    pso.CS.BytecodeLength = code->size();
    std::expected<ID3D12PipelineState*, host::WinError> made =
        calls().create_compute_pipeline ? calls().create_compute_pipeline(device, &pso)
                                        : std::unexpected(host::error_empty());
    if (!made) return std::unexpected(std::format("its pass {}'s pipeline ({})", pass, host::error_text(made.error())));
    pipelines.push(Ref(*made));
  }
  say(1, std::format("MVFG frame generation: {} passes compiled ms={}", kPasses, clock_ms() - started));
  auto shared = std::make_unique<Shared>();
  shared->cpu = calls().heap_cpu_start ? calls().heap_cpu_start(views.as<ID3D12DescriptorHeap>()) : 0;
  shared->gpu = calls().heap_gpu_start ? calls().heap_gpu_start(views.as<ID3D12DescriptorHeap>()) : 0;
  shared->step = calls().increment_size ? calls().increment_size(device, kind) : 0;
  shared->views = std::move(views);
  shared->root = std::move(root);
  shared->pipelines = std::move(pipelines);
  return shared;
}

std::mutex g_shared_lock;
std::optional<std::expected<std::unique_ptr<Shared>, std::string>> g_shared;

std::expected<Shared*, std::string> shared(ID3D12Device* device) {
  const std::lock_guard guard(g_shared_lock);
  if (!g_shared) g_shared = make_shared_objects(device);
  if (!*g_shared) return std::unexpected(g_shared->error());
  return g_shared->value().get();
}

ID3D12Device* host_device() { return calls().host_device ? calls().host_device() : nullptr; }

D3D12_HEAP_PROPERTIES heap_default() {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  return heap;
}

std::expected<Ref, std::string> make_resource(const D3D12_RESOURCE_DESC& desc, D3D12_RESOURCE_STATES state,
                                              std::string_view what) {
  ID3D12Device* const device = host_device();
  if (device == nullptr) return std::unexpected(std::string("no host device"));
  const D3D12_HEAP_PROPERTIES heap = heap_default();
  ID3D12Resource* raw = nullptr;
  const std::expected<void, host::WinError> result =
      calls().create_committed_resource
          ? calls().create_committed_resource(device, &heap, D3D12_HEAP_FLAG_NONE, &desc, static_cast<u32>(state),
                                              nullptr, &raw)
          : std::unexpected(host::error_empty());
  Ref made(raw);
  if (!result) return std::unexpected(std::format("{} could not be made ({})", what, host::error_text(result.error())));
  if (raw == nullptr) return std::unexpected(std::format("{} could not be made", what));
  if (calls().hostmem_committed) calls().hostmem_committed(&heap, raw);
  if (calls().set_residency) calls().set_residency(device, raw);
  return made;
}

D3D12_RESOURCE_DESC texture_desc(std::array<u32, 2> size, i32 format, D3D12_RESOURCE_FLAGS flags) {
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  d.Width = u64{std::max(size[0], 1u)};
  d.Height = std::max(size[1], 1u);
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.Format = static_cast<DXGI_FORMAT>(format);
  d.SampleDesc = DXGI_SAMPLE_DESC{1, 0};
  d.Flags = flags;
  return d;
}

D3D12_RESOURCE_DESC desc_of(ID3D12Resource* r) {
  D3D12_RESOURCE_DESC d{};
  if (calls().resource_desc) calls().resource_desc(r, &d);
  return d;
}

// host::transition.
D3D12_RESOURCE_BARRIER transition(ID3D12Resource* resource, D3D12_RESOURCE_STATES before,
                                  D3D12_RESOURCE_STATES after) {
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
  b.Transition.pResource = resource;
  b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  b.Transition.StateBefore = before;
  b.Transition.StateAfter = after;
  return b;
}

D3D12_RESOURCE_BARRIER all_uav() {
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  b.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
  b.UAV.pResource = nullptr;
  return b;
}

void barriers(ID3D12GraphicsCommandList* list, std::span<const D3D12_RESOURCE_BARRIER> b) {
  if (calls().resource_barrier) calls().resource_barrier(list, static_cast<u32>(b.size()), b.data());
}

D3D12_SHADER_RESOURCE_VIEW_DESC srv_desc(i32 format) {
  D3D12_SHADER_RESOURCE_VIEW_DESC d{};
  d.Format = static_cast<DXGI_FORMAT>(detail::read_format(format));
  d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  d.Texture2D.MostDetailedMip = 0;
  d.Texture2D.MipLevels = 1;
  return d;
}

D3D12_UNORDERED_ACCESS_VIEW_DESC uav_tex_desc(i32 format) {
  D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
  d.Format = static_cast<DXGI_FORMAT>(format);
  d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
  d.Texture2D.MipSlice = 0;
  d.Texture2D.PlaneSlice = 0;
  return d;
}

}  // namespace

const MvfgCalls& mvfg_calls() noexcept { return g_calls; }

void set_mvfg_calls(const MvfgCalls& c) noexcept {
  const std::lock_guard guard(g_calls_lock);
  g_calls = c;
}

namespace detail {

i32 read_format(i32 format) noexcept {
  switch (static_cast<DXGI_FORMAT>(format)) {
    case DXGI_FORMAT_D32_FLOAT:
    case DXGI_FORMAT_R32_TYPELESS:
      return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
    case DXGI_FORMAT_R32G8X24_TYPELESS:
      return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
    case DXGI_FORMAT_R24G8_TYPELESS:
      return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    case DXGI_FORMAT_D16_UNORM:
    case DXGI_FORMAT_R16_TYPELESS:
      return DXGI_FORMAT_R16_UNORM;
    case DXGI_FORMAT_R16G16_TYPELESS:
      return DXGI_FORMAT_R16G16_FLOAT;
    case DXGI_FORMAT_R32G32_TYPELESS:
      return DXGI_FORMAT_R32G32_FLOAT;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
      return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
      return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
      return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS:
      return DXGI_FORMAT_R10G10B10A2_UNORM;
    default:
      return format;
  }
}

i32 write_format(i32 format) noexcept {
  const i32 read = read_format(format);
  if (read == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB) return DXGI_FORMAT_R8G8B8A8_UNORM;
  if (read == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB) return DXGI_FORMAT_B8G8R8A8_UNORM;
  return read;
}

std::optional<i64> shared_state() {
  const std::lock_guard guard(g_shared_lock);
  if (!g_shared) return std::nullopt;
  if (!*g_shared) return -1;
  return static_cast<i64>(g_shared->value()->next.load(std::memory_order_relaxed));
}

void forget_shared_for_tests() noexcept {
  const std::lock_guard guard(g_shared_lock);
  g_shared.reset();
}

void forget_switches_for_tests() noexcept {
  const std::lock_guard guard(g_switches_lock);
  g_switches.reset();
}

}  // namespace detail

// The frame before: our copies of its picture, depth and motion vectors, the part of the latter in use and their
// scale; `valid` once a generation has copied them. The context's textures, let go as the Rust drops its fields.
struct Context::State {
  std::array<u32, 2> size{};
  i32 format = 0;
  std::array<u32, 2> render{};
  Ref dilated;
  Ref keys;
  Refs levels;
  std::vector<std::array<u32, 2>> level_size;
  mutable std::mutex history_lock;
  struct History {
    Ref picture;
    std::optional<Ref> depth;
    std::optional<Ref> vectors;
    std::array<u32, 2> render{};
    std::array<f32, 2> vectors_scale{};
    bool valid = false;
  };
  mutable History history;
  State() = default;
  State(const State&) = delete;
  State& operator=(const State&) = delete;
  ~State() {
    dilated.reset();
    keys.reset();
    levels.reset();
    history.picture.reset();
    history.depth.reset();
    history.vectors.reset();
  }
};

std::expected<Context, std::string> Context::make(std::array<u32, 2> size, i32 format, std::array<u32, 2> render) {
  ID3D12Device* const device = host_device();
  if (device == nullptr) return std::unexpected(std::string("no host device"));
  if (std::expected<Shared*, std::string> s = shared(device); !s) return std::unexpected(s.error());
  const D3D12_RESOURCE_FLAGS uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  const D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  std::expected<Ref, std::string> dilated =
      make_resource(texture_desc(render, DXGI_FORMAT_R16G16B16A16_FLOAT, uav), state, "the dilated motion");
  if (!dilated) return std::unexpected(dilated.error());
  const u64 elements = u64{std::max(render[0], 1u)} * u64{std::max(render[1], 1u)};
  D3D12_RESOURCE_DESC keys_desc{};
  keys_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  keys_desc.Width = elements * 4;
  keys_desc.Height = 1;
  keys_desc.DepthOrArraySize = 1;
  keys_desc.MipLevels = 1;
  keys_desc.Format = DXGI_FORMAT_UNKNOWN;
  keys_desc.SampleDesc = DXGI_SAMPLE_DESC{1, 0};
  keys_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  keys_desc.Flags = uav;
  std::expected<Ref, std::string> keys = make_resource(keys_desc, state, "the scatter keys");
  if (!keys) return std::unexpected(keys.error());
  Refs levels;
  std::vector<std::array<u32, 2>> level_size;
  std::array<u32, 2> s = render;
  for (usize l = 0; l <= kLevels; ++l) {
    if (l > 0) s = {std::max(div_ceil(s[0], 2), 1u), std::max(div_ceil(s[1], 2), 1u)};
    std::expected<Ref, std::string> level =
        make_resource(texture_desc(s, DXGI_FORMAT_R16G16B16A16_FLOAT, uav), state, "a motion level");
    if (!level) return std::unexpected(level.error());
    levels.push(std::move(*level));
    level_size.push_back(s);
  }
  std::expected<Ref, std::string> picture =
      make_resource(texture_desc(size, format, D3D12_RESOURCE_FLAG_NONE), kHistoryRest, "the picture before");
  if (!picture) return std::unexpected(picture.error());
  const u64 memory = 8 * u64{render[0]} * u64{render[1]} * 2 + elements * 4 + 4 * u64{size[0]} * u64{size[1]};
  auto st = std::make_shared<State>();
  st->size = size;
  st->format = format;
  st->render = render;
  st->dilated = std::move(*dilated);
  st->keys = std::move(*keys);
  st->levels = std::move(levels);
  st->level_size = std::move(level_size);
  st->history.picture = std::move(*picture);
  Context made;
  made.state_ = std::move(st);
  made.memory = memory;
  return made;
}

Context::HistoryState Context::history() const {
  const std::lock_guard guard(state_->history_lock);
  const State::History& h = state_->history;
  return HistoryState{h.valid, h.render, h.vectors_scale};
}

std::expected<void, std::string> Context::generate(ID3D12GraphicsCommandList* list, const Frame& f) const {
  ID3D12Device* const device = host_device();
  if (device == nullptr) return std::unexpected(std::string("no host device"));
  std::expected<Shared*, std::string> got = shared(device);
  if (!got) return std::unexpected(got.error());
  Shared& sh = **got;
  const State& self = *state_;
  if (f.size != self.size || f.format != self.format || f.render[0] > self.render[0] ||
      f.render[1] > self.render[1]) {
    return std::unexpected(std::format("the frame ({}x{} format {}, render {}x{}) does not fit the context", f.size[0],
                                       f.size[1], f.format, f.render[0], f.render[1]));
  }
  const usize count = std::min<usize>(f.outputs.size(), kMost);
  if (count == 0) return {};
  const std::lock_guard guard(self.history_lock);
  State::History& history = self.history;
  // Our copies of the frame's depth and motion vectors for the next generation: like the inputs, made again when
  // theirs change.
  const auto like = [](ID3D12Resource* r) {
    D3D12_RESOURCE_DESC d = desc_of(r);
    d.Alignment = 0;
    d.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    return d;
  };
  const auto fits = [](const std::optional<Ref>& ours, ID3D12Resource* theirs) {
    if (!ours) return false;
    const D3D12_RESOURCE_DESC a = desc_of(ours->as<ID3D12Resource>());
    const D3D12_RESOURCE_DESC b = desc_of(theirs);
    return a.Width == b.Width && a.Height == b.Height && a.Format == b.Format;
  };
  if (!fits(history.depth, f.depth) || !fits(history.vectors, f.vectors)) {
    std::expected<Ref, std::string> depth = make_resource(like(f.depth), kHistoryRest, "the depth before");
    if (!depth) return std::unexpected(depth.error());
    history.depth = std::move(*depth);
    std::expected<Ref, std::string> vectors = make_resource(like(f.vectors), kHistoryRest, "the motion vectors before");
    if (!vectors) return std::unexpected(vectors.error());
    history.vectors = std::move(*vectors);
    history.valid = false;
  }
  if (!history.depth || !history.vectors) return std::unexpected(std::string("no copies of the frame before"));
  ID3D12Resource* const depth_a = history.depth->as<ID3D12Resource>();
  ID3D12Resource* const vectors_a = history.vectors->as<ID3D12Resource>();
  const bool show_b = !history.valid || f.reset;
  u32 flags = switches();
  if (f.depth_inverted) flags |= kDepthInverted;
  if (detail::read_format(f.format) == DXGI_FORMAT_R16G16B16A16_FLOAT) flags |= kHdr;
  if (show_b) flags |= kShowB;
  const std::array<u32, 2> a_render = history.valid ? history.render : f.render;
  const std::array<f32, 2> a_scale = history.valid ? history.vectors_scale : f.vectors_scale;
  Constants base;
  base.rsz = {std::max(f.render[0], 1u), std::max(f.render[1], 1u)};
  base.rsz_a = {std::max(a_render[0], 1u), std::max(a_render[1], 1u)};
  base.osz = f.size;
  base.vscale = f.vectors_scale;
  base.vscale_a = a_scale;
  base.t = 0.5f;
  base.level = 0;
  base.flags = flags;
  base.near_plane = f.planes[0];
  base.far_plane = f.planes[1];
  base.pad = 0;

  // The tables: one per generated frame, alike but for the output.
  const u32 first = sh.next.fetch_add(static_cast<u32>(count), std::memory_order_relaxed);
  const auto srv = [&](ID3D12Resource* resource, i32 format, usize at) {
    const D3D12_SHADER_RESOURCE_VIEW_DESC desc = srv_desc(format);
    if (calls().create_srv) calls().create_srv(device, resource, &desc, at);
  };
  const auto uav_tex = [&](ID3D12Resource* resource, i32 format, usize at) {
    const D3D12_UNORDERED_ACCESS_VIEW_DESC desc = uav_tex_desc(format);
    if (calls().create_uav) calls().create_uav(device, resource, nullptr, &desc, at);
  };
  const auto format_of = [](ID3D12Resource* r) { return static_cast<i32>(desc_of(r).Format); };
  std::vector<u64> tables;
  tables.reserve(count);
  for (usize k = 0; k < count; ++k) {
    const u32 slot = (first + static_cast<u32>(k)) % kTables * kTable;
    const auto cpu = [&](u32 at) { return sh.cpu + static_cast<usize>((slot + at) * sh.step); };
    srv(history.picture.as<ID3D12Resource>(), f.format, cpu(0));
    srv(f.picture, f.format, cpu(1));
    const i32 depth_format = format_of(f.depth);
    srv(f.depth, depth_format, cpu(2));
    const i32 vectors_format = format_of(f.vectors);
    srv(f.vectors, vectors_format, cpu(3));
    const i32 depth_a_format = format_of(depth_a);
    srv(depth_a, depth_a_format, cpu(4));
    const i32 vectors_a_format = format_of(vectors_a);
    srv(vectors_a, vectors_a_format, cpu(5));
    uav_tex(self.dilated.as<ID3D12Resource>(), DXGI_FORMAT_R16G16B16A16_FLOAT, cpu(6));
    D3D12_UNORDERED_ACCESS_VIEW_DESC keys{};
    keys.Format = DXGI_FORMAT_R32_UINT;
    keys.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    keys.Buffer.FirstElement = 0;
    keys.Buffer.NumElements = std::max(self.render[0], 1u) * std::max(self.render[1], 1u);
    if (calls().create_uav) calls().create_uav(device, self.keys.as<ID3D12Resource>(), nullptr, &keys, cpu(7));
    for (usize l = 0; l < self.levels.size(); ++l) {
      uav_tex(self.levels[l].as<ID3D12Resource>(), DXGI_FORMAT_R16G16B16A16_FLOAT, cpu(8 + static_cast<u32>(l)));
    }
    uav_tex(f.outputs[k], detail::write_format(f.format), cpu(15));
    tables.push_back(sh.gpu + u64{slot * sh.step});
  }

  const D3D12_RESOURCE_BARRIER uav_all = all_uav();
  const auto dispatch = [&](usize pass, u64 table, const Constants& c, std::array<u32, 2> size) {
    if (calls().set_pipeline_state) calls().set_pipeline_state(list, sh.pipelines[pass].as<ID3D12PipelineState>());
    if (calls().set_compute_root_constants) calls().set_compute_root_constants(list, 0, kConstants, &c, 0);
    if (calls().set_compute_root_table) calls().set_compute_root_table(list, 1, table);
    if (calls().dispatch) calls().dispatch(list, div_ceil(size[0], 8), div_ceil(size[1], 8), 1);
    barriers(list, std::span(&uav_all, 1));
  };
  ID3D12DescriptorHeap* const heaps[1] = {sh.views.as<ID3D12DescriptorHeap>()};
  if (calls().set_descriptor_heaps) calls().set_descriptor_heaps(list, 1, heaps);
  if (calls().set_compute_root_signature) calls().set_compute_root_signature(list, sh.root.as<ID3D12RootSignature>());
  if (!show_b) dispatch(kPrep, tables[0], base, f.render);
  for (usize k = 0; k < tables.size(); ++k) {
    const u64 table = tables[k];
    Constants c = base;
    c.t = static_cast<f32>(k + 1) / static_cast<f32>(count + 1);
    if (!show_b) {
      dispatch(kClear, table, c, f.render);
      dispatch(kKeys, table, c, f.render);
      dispatch(kScatter, table, c, f.render);
      for (usize l = 0; l < kLevels; ++l) {
        c.level = static_cast<u32>(l);
        dispatch(kDown, table, c, self.level_size[l + 1]);
      }
      for (usize l = kLevels; l-- > 0;) {
        c.level = static_cast<u32>(l);
        dispatch(kUp, table, c, self.level_size[l]);
      }
      c.level = 0;
    }
    dispatch(kResolve, table, c, f.size);
  }
  // This frame becomes the frame before.
  const auto copy = [&](ID3D12Resource* from, ID3D12Resource* to) {
    const std::array<D3D12_RESOURCE_BARRIER, 2> in{
        transition(from, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE),
        transition(to, kHistoryRest, D3D12_RESOURCE_STATE_COPY_DEST)};
    barriers(list, in);
    if (calls().copy_resource) calls().copy_resource(list, to, from);
    const std::array<D3D12_RESOURCE_BARRIER, 2> out{
        transition(from, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
        transition(to, D3D12_RESOURCE_STATE_COPY_DEST, kHistoryRest)};
    barriers(list, out);
  };
  copy(f.picture, history.picture.as<ID3D12Resource>());
  copy(f.depth, depth_a);
  copy(f.vectors, vectors_a);
  history.render = f.render;
  history.vectors_scale = f.vectors_scale;
  history.valid = true;
  return {};
}

bool interface_ready() {
  ID3D12Device* const device = host_device();
  return device != nullptr && shared(device).has_value();
}

std::expected<void, std::string> interface_back(ID3D12GraphicsCommandList* list, ID3D12Resource* picture,
                                           ID3D12Resource* hudless, std::span<ID3D12Resource* const> outputs,
                                           std::array<u32, 2> size, i32 format) {
  ID3D12Device* const device = host_device();
  if (device == nullptr) return std::unexpected(std::string("no host device"));
  std::expected<Shared*, std::string> got = shared(device);
  if (!got) return std::unexpected(got.error());
  Shared& sh = **got;
  const D3D12_RESOURCE_DESC a = desc_of(picture);
  const D3D12_RESOURCE_DESC b = desc_of(hudless);
  if (a.Width != b.Width || a.Height != b.Height ||
      detail::read_format(static_cast<i32>(a.Format)) != detail::read_format(static_cast<i32>(b.Format))) {
    return std::unexpected(
        std::format("the picture ({}x{} format {}) and the one without the interface ({}x{} format {}) differ",
                    a.Width, a.Height, static_cast<i32>(a.Format), b.Width, b.Height, static_cast<i32>(b.Format)));
  }
  if (outputs.empty()) return {};
  u32 flags = 0;
  if (detail::read_format(format) == DXGI_FORMAT_R16G16B16A16_FLOAT) flags |= kHdr;
  Constants constants;
  constants.osz = size;
  constants.flags = flags;
  // One table a frame: t0 the picture, t1 the one without the interface, u9 the frame; the pass reads no other.
  const u32 first = sh.next.fetch_add(static_cast<u32>(outputs.size()), std::memory_order_relaxed);
  const D3D12_SHADER_RESOURCE_VIEW_DESC srv = srv_desc(format);
  const D3D12_UNORDERED_ACCESS_VIEW_DESC uav = uav_tex_desc(detail::write_format(format));
  std::vector<u64> tables;
  tables.reserve(outputs.size());
  for (usize k = 0; k < outputs.size(); ++k) {
    const u32 slot = (first + static_cast<u32>(k)) % kTables * kTable;
    const auto cpu = [&](u32 at) { return sh.cpu + static_cast<usize>((slot + at) * sh.step); };
    if (calls().create_srv) calls().create_srv(device, picture, &srv, cpu(0));
    if (calls().create_srv) calls().create_srv(device, hudless, &srv, cpu(1));
    if (calls().create_uav) calls().create_uav(device, outputs[k], nullptr, &uav, cpu(15));
    tables.push_back(sh.gpu + u64{slot * sh.step});
  }
  const D3D12_RESOURCE_BARRIER uav_all = all_uav();
  // (the generator's writes to the frames finished before they are read here)
  barriers(list, std::span(&uav_all, 1));
  ID3D12DescriptorHeap* const heaps[1] = {sh.views.as<ID3D12DescriptorHeap>()};
  if (calls().set_descriptor_heaps) calls().set_descriptor_heaps(list, 1, heaps);
  if (calls().set_compute_root_signature) calls().set_compute_root_signature(list, sh.root.as<ID3D12RootSignature>());
  if (calls().set_pipeline_state) calls().set_pipeline_state(list, sh.pipelines[kInterface].as<ID3D12PipelineState>());
  if (calls().set_compute_root_constants) calls().set_compute_root_constants(list, 0, kConstants, &constants, 0);
  for (const u64 table : tables) {
    if (calls().set_compute_root_table) calls().set_compute_root_table(list, 1, table);
    if (calls().dispatch) calls().dispatch(list, div_ceil(size[0], 8), div_ceil(size[1], 8), 1);
  }
  barriers(list, std::span(&uav_all, 1));
  return {};
}

}  // namespace larp::gpu::mvfg
