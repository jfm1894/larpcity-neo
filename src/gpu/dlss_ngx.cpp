// dlss.rs (rel-src 06c7b857), part 2: see gpu/dlss_ngx.h.
#include "larp/gpu/dlss_ngx.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <tuple>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/dlss.h"

namespace larp::gpu::dlss {

namespace {

using object::This;

constexpr std::string_view kModule = "larp_gpu::dlss";

constexpr u32 kFfxOk = 0;
constexpr u32 kFfxError = 1;
constexpr u32 kFfxUnknownDesctype = 2;
constexpr u32 kFfxParameter = 6;
constexpr u64 kCreateUpscale = 0x0001'0000;
constexpr u64 kDispatchUpscale = 0x0001'0001;
constexpr u64 kQueryPhaseCount = 0x0001'0004;
constexpr u64 kQueryJitterOffset = 0x0001'0005;
constexpr u64 kQueryGpuMemory = 0x0001'0008;
constexpr u32 kFfxHdr = 1u << 0;
constexpr u32 kFfxDisplayResolutionMv = 1u << 1;
constexpr u32 kFfxMvJittered = 1u << 2;
constexpr u32 kFfxDepthInverted = 1u << 3;
constexpr u32 kFfxAutoExposure = 1u << 5;
constexpr u32 kNgxVersionApi = 0x15;
constexpr i32 kNgxEngineCustom = 0;
constexpr i32 kNgxFeatureSuperSampling = 1;
constexpr i32 kDlssIsHdr = 1 << 0;
constexpr i32 kDlssMvLowRes = 1 << 1;
constexpr i32 kDlssMvJittered = 1 << 2;
constexpr i32 kDlssDepthInverted = 1 << 3;
constexpr i32 kDlssAutoExposure = 1 << 6;

NgxCalls g_calls;
std::atomic<const Ngx*> g_ngx{nullptr};
std::mutex g_lock;

std::atomic<u64> g_created{0};
std::atomic<u64> g_released{0};
std::atomic<u64> g_evaluated{0};
std::atomic<u64> g_failed{0};
std::atomic<u64> g_resets{0};
std::atomic<u64> g_skipped{0};
std::atomic<u64> g_no_exposure{0};
std::array<std::atomic<u64>, 4> g_queries{};
// The last dispatch's render and output size; the jitter passed, x and y, least and most.
std::array<std::atomic<u32>, 4> g_sizes{};
std::mutex g_jitter_lock;
std::optional<std::array<f32, 4>> g_jitter;

void add(std::atomic<u64>& counter, u64 n = 1) noexcept { counter.fetch_add(n, std::memory_order_relaxed); }
bool once(std::atomic<bool>& said) noexcept { return !said.exchange(true, std::memory_order_relaxed); }

void say(int level, const std::string& text) {
  if (dlss_calls().log) {
    dlss_calls().log(level, text);
    return;
  }
  const Level l = level >= 3 ? Level::Error : level == 2 ? Level::Warn : level == 1 ? Level::Info : Level::Debug;
  log_text(l, kModule, text);
}

std::optional<std::string> env(const char* name) {
  if (dlss_calls().env) return dlss_calls().env(name);
  const char* v = std::getenv(name);  // NOLINT(concurrency-mt-unsafe): read at NGX's start
  if (!v) return std::nullopt;
  return std::string(v);
}

std::string yes(bool v) { return v ? "true" : "false"; }
std::string hex(u64 v) { return std::format("{:#x}", v); }
std::string size_text(u32 w, u32 h) { return std::format("{}x{}", w, h); }

// Rust's Display of an f32: the shortest digits that read back, never an exponent; NaN, inf, -inf.
std::string f32_text(f32 v) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
  std::array<char, 64> buf{};
  const auto r = std::to_chars(buf.data(), buf.data() + buf.size(), v, std::chars_format::scientific);
  const std::string_view sci(buf.data(), static_cast<usize>(r.ptr - buf.data()));
  const usize e_at = sci.find('e');
  std::string_view mant = sci.substr(0, e_at);
  int exp = 0;
  (void)std::from_chars(sci.data() + e_at + 1 + (sci[e_at + 1] == '+' ? 1 : 0), sci.data() + sci.size(), exp);
  std::string out;
  if (!mant.empty() && mant.front() == '-') {
    out += '-';
    mant.remove_prefix(1);
  }
  std::string digits;
  for (const char c : mant)
    if (c != '.') digits += c;
  const int point = 1 + exp;
  if (point <= 0) {
    out += "0.";
    out.append(static_cast<usize>(-point), '0');
    out += digits;
  } else if (static_cast<usize>(point) >= digits.size()) {
    out += digits;
    out.append(static_cast<usize>(point) - digits.size(), '0');
  } else {
    out += digits.substr(0, static_cast<usize>(point));
    out += '.';
    out += digits.substr(static_cast<usize>(point));
  }
  return out;
}

// Rust's `{:?}` of an Option<i32>.
std::string option_text(std::optional<i32> v) { return v ? std::format("Some({})", *v) : std::string("None"); }

// Rust's `as i32` of an f32: saturating, NaN 0.
i32 to_i32(f32 v) noexcept {
  if (std::isnan(v)) return 0;
  if (v >= 2147483648.0f) return std::numeric_limits<i32>::max();
  if (v <= -2147483648.0f) return std::numeric_limits<i32>::min();
  return static_cast<i32>(v);
}

// String::from_utf8_lossy: each maximal prefix of a sequence that cannot complete is one U+FFFD.
std::string utf8_lossy(std::string_view s) {
  std::string out;
  usize i = 0;
  const auto byte = [&](usize k) { return static_cast<u8>(s[k]); };
  while (i < s.size()) {
    const u8 b = byte(i);
    if (b < 0x80) {
      out += static_cast<char>(b);
      ++i;
      continue;
    }
    usize need = 0;
    u8 lo = 0x80, hi = 0xBF;
    if (b >= 0xC2 && b <= 0xDF) {
      need = 1;
    } else if (b >= 0xE0 && b <= 0xEF) {
      need = 2;
      if (b == 0xE0) lo = 0xA0;
      if (b == 0xED) hi = 0x9F;
    } else if (b >= 0xF0 && b <= 0xF4) {
      need = 3;
      if (b == 0xF0) lo = 0x90;
      if (b == 0xF4) hi = 0x8F;
    }
    usize k = i + 1;
    usize got = 0;
    while (got < need && k < s.size()) {
      const u8 c = byte(k);
      const u8 l = got == 0 ? lo : u8{0x80};
      const u8 h = got == 0 ? hi : u8{0xBF};
      if (c < l || c > h) break;
      ++k;
      ++got;
    }
    if (need != 0 && got == need) {
      out.append(s.substr(i, k - i));
    } else {
      out += "\xEF\xBF\xBD";
    }
    i = (need == 0) ? i + 1 : k;
  }
  return out;
}

bool white_space(u32 c) noexcept {
  return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

// str::trim_end on valid UTF-8: Unicode White_Space.
std::string trim_end(std::string s) {
  while (!s.empty()) {
    usize at = s.size() - 1;
    while (at > 0 && (static_cast<u8>(s[at]) & 0xC0) == 0x80) --at;
    const auto* p = reinterpret_cast<const u8*>(s.data() + at);
    const usize n = s.size() - at;
    u32 c = p[0];
    if (n == 2) c = ((p[0] & 0x1Fu) << 6) | (p[1] & 0x3Fu);
    if (n == 3) c = ((p[0] & 0x0Fu) << 12) | ((p[1] & 0x3Fu) << 6) | (p[2] & 0x3Fu);
    if (n == 4) c = ((p[0] & 0x07u) << 18) | ((p[1] & 0x3Fu) << 12) | ((p[2] & 0x3Fu) << 6) | (p[3] & 0x3Fu);
    if (!white_space(c)) break;
    s.resize(at);
  }
  return s;
}

// A UTF-16 string, terminated.
std::u16string wide(std::string_view s) {
  std::u16string out;
  usize i = 0;
  while (i < s.size()) {
    const auto b = static_cast<u8>(s[i]);
    u32 c = b;
    usize n = 1;
    if (b >= 0xF0) {
      n = 4;
      c = b & 0x07u;
    } else if (b >= 0xE0) {
      n = 3;
      c = b & 0x0Fu;
    } else if (b >= 0xC0) {
      n = 2;
      c = b & 0x1Fu;
    }
    for (usize k = 1; k < n && i + k < s.size(); ++k) c = (c << 6) | (static_cast<u8>(s[i + k]) & 0x3Fu);
    i += n;
    if (c >= 0x10000) {
      c -= 0x10000;
      out += static_cast<char16_t>(0xD800 + (c >> 10));
      out += static_cast<char16_t>(0xDC00 + (c & 0x3FF));
    } else {
      out += static_cast<char16_t>(c);
    }
  }
  return out;
}

template <class T>
T read(const u8* desc, usize offset) noexcept {
  T v;
  std::memcpy(&v, desc + offset, sizeof(T));
  return v;
}
u64 header_type(const u8* desc) noexcept { return read<u64>(desc, 0); }

// The folders the registry names for NGX's core, in the order NVIDIA's own loader reads them.
std::vector<std::string> core_folders() {
  static constexpr std::array<std::pair<const char*, const char*>, 3> kKeys{{
      {R"(SYSTEM\CurrentControlSet\Services\nvlddmkm\Parameters\NGXCore)", "NGXPath"},
      {R"(SYSTEM\CurrentControlSet\Services\nvlddmkm\NGXCore)", "NGXPath"},
      {R"(SOFTWARE\NVIDIA Corporation\Global\NGXCore)", "FullPath"},
  }};
  std::vector<std::string> out;
  for (const auto& [key, value] : kKeys) {
    if (!g_calls.registry_text) continue;
    if (std::optional<std::string> t = g_calls.registry_text(key, value)) out.push_back(std::move(*t));
  }
  return out;
}

// Loads NGX's core: from the registry's folders, else by name.
std::expected<std::pair<usize, std::string>, std::string> load_core() {
  std::vector<std::string> paths;
  for (std::string folder : core_folders()) {
    while (!folder.empty() && folder.back() == '\\') folder.pop_back();
    paths.push_back(folder + "\\_nvngx.dll");
  }
  paths.emplace_back("_nvngx.dll");
  paths.emplace_back("nvngx.dll");
  std::string tried;
  for (const std::string& path : paths) {
    const usize module = g_calls.load_library ? g_calls.load_library(path) : 0;
    if (module != 0) return std::pair{module, path};
    if (!tried.empty()) tried += ", ";
    tried += path;
  }
  return std::unexpected(std::format("no NGX core ({})", tried));
}

std::expected<usize, std::string> export_of(usize module, const char* name) {
  const usize f = g_calls.get_proc ? g_calls.get_proc(module, name) : 0;
  if (f == 0) return std::unexpected(std::format("the NGX core has no {}", name));
  return f;
}

template <class F>
F fn(usize address) noexcept {
  return std::bit_cast<F>(address);
}

void own(const list::HostList* list, const char* name) {
  if (g_calls.cardzones_own) g_calls.cardzones_own(list, name);
}

// A DLSS feature and the parameter map it is evaluated with, released when the last share goes: the context's, and
// each host list's that evaluated it.
struct Feature {
  usize handle = 0;
  usize params = 0;
  History history;
  std::array<u32, 2> render{};
  std::array<u32, 2> output{};
  bool auto_exposure = false;
  Feature() = default;
  Feature(const Feature&) = delete;
  Feature& operator=(const Feature&) = delete;
  ~Feature() {
    const Ngx* n = ngx();
    if (!n) return;
    const std::unique_lock<std::mutex> held = lock();
    const u32 result = n->release(reinterpret_cast<void*>(handle));
    if (!succeeded(result)) say(2, "DLSS: a feature could not be released result=" + result_text(result));
    (void)n->destroy(reinterpret_cast<Params*>(params));
    add(g_released);
  }
};

using Asked = std::tuple<std::array<u32, 2>, std::array<u32, 2>, bool>;

// A context the title made.
struct Context {
  u32 flags = 0;
  std::array<u32, 2> max_render{};
  std::array<u32, 2> max_upscale{};
  std::mutex feature_lock;
  std::shared_ptr<Feature> feature;
  std::atomic<u64> dispatches{0};
  std::mutex refused_lock;
  std::optional<Asked> refused;
  // Made for FSR: the runtime's side; none, for DLSS.
  std::optional<fsr::Context> fsr;
};

void once_unknown(const char* call, u64 kind) {
  static std::atomic<bool> said{false};
  if (once(said))
    say(2, std::format("DLSS: a FidelityFX description of a kind not answered (said once) call={} kind={}", call,
                       hex(kind)));
}

void once_failed(const char* what, u32 result) {
  add(g_failed);
  static std::atomic<bool> said{false};
  if (once(said))
    say(3, std::format("DLSS: a call failed; the title's upscaled picture is not written (said once; counted) what={} "
                       "result={}",
                       what, result_text(result)));
}

std::pair<fsr::Context, u32> fsr_create(ffx::Library library, const u8* desc) {
  return g_calls.fsr_create ? g_calls.fsr_create(library, desc) : fsr::create(library, desc);
}
std::optional<u32> fsr_query(const fsr::Context& ctx, u8* desc) {
  return g_calls.fsr_query ? g_calls.fsr_query(ctx, desc) : fsr::query(ctx, desc);
}
u32 fsr_dispatch(const fsr::Context& ctx, u32 flags, const u8* desc, This title_list) {
  return g_calls.fsr_dispatch ? g_calls.fsr_dispatch(ctx, flags, desc, title_list)
                              : fsr::dispatch(ctx, flags, desc, title_list);
}

// Makes a feature on `list` for a render size up to `render` and an output of `output`.
std::shared_ptr<Feature> make_feature(const Ngx& n, const Context& ctx, void* list, std::array<u32, 2> render,
                                      std::array<u32, 2> output, bool auto_exposure) {
  Params* params = nullptr;
  const u32 allocated = n.allocate(&params);
  if (!succeeded(allocated) || params == nullptr) {
    once_failed("allocating a parameter map", allocated);
    return nullptr;
  }
  const Map map{params, n.layout};
  const i32 quality = perf_quality(static_cast<f32>(render[0]) / static_cast<f32>(std::max(output[0], 1u)));
  i32 flags = 0;
  if ((ctx.flags & kFfxHdr) != 0) flags |= kDlssIsHdr;
  if ((ctx.flags & kFfxDisplayResolutionMv) == 0) flags |= kDlssMvLowRes;
  if ((ctx.flags & kFfxMvJittered) != 0) flags |= kDlssMvJittered;
  if ((ctx.flags & kFfxDepthInverted) != 0) flags |= kDlssDepthInverted;
  if (auto_exposure) flags |= kDlssAutoExposure;
  map.set_u32("CreationNodeMask", 1);
  map.set_u32("VisibilityNodeMask", 1);
  map.set_u32("Width", render[0]);
  map.set_u32("Height", render[1]);
  map.set_u32("OutWidth", output[0]);
  map.set_u32("OutHeight", output[1]);
  map.set_i32("PerfQualityValue", quality);
  map.set_i32("DLSS.Feature.Create.Flags", flags);
  map.set_i32("DLSS.Enable.Output.Subrects", 0);
  map.set_i32("FreeMemOnReleaseFeature", 1);
  for (const char* hint : {"DLSS.Hint.Render.Preset.DLAA", "DLSS.Hint.Render.Preset.Quality",
                           "DLSS.Hint.Render.Preset.Balanced", "DLSS.Hint.Render.Preset.Performance",
                           "DLSS.Hint.Render.Preset.UltraPerformance", "DLSS.Hint.Render.Preset.UltraQuality"})
    map.set_u32(hint, n.preset);
  void* handle = nullptr;
  if (g_calls.log_video_memory) g_calls.log_video_memory("right before the DLSS feature is made");
  const u32 result = n.create(list, kNgxFeatureSuperSampling, params, &handle);
  if (g_calls.log_video_memory) g_calls.log_video_memory("right after the DLSS feature is made");
  if (!succeeded(result) || handle == nullptr) {
    (void)n.destroy(params);
    once_failed("creating the feature", result);
    return nullptr;
  }
  add(g_created);
  say(1, std::format("DLSS: feature made render={} output={} perf_quality={} preset={} flags={}",
                     size_text(render[0], render[1]), size_text(output[0], output[1]), quality, preset_name(n.preset),
                     hex(static_cast<u32>(flags))));
  auto feature = std::make_shared<Feature>();
  feature->handle = reinterpret_cast<usize>(handle);
  feature->params = reinterpret_cast<usize>(params);
  feature->render = render;
  feature->output = output;
  feature->auto_exposure = auto_exposure;
  return feature;
}

}  // namespace

// --- Map ---

namespace {
usize slot(const Map& m, usize index) noexcept { return m.params->vtable[index]; }
}  // namespace

void Map::set_u32(const char* name, u32 value) const {
  fn<void (*)(Params*, const char*, u32)>(slot(*this, layout.set_u32))(params, name, value);
}
void Map::set_i32(const char* name, i32 value) const {
  fn<void (*)(Params*, const char*, i32)>(slot(*this, layout.set_i32))(params, name, value);
}
void Map::set_f32(const char* name, f32 value) const {
  fn<void (*)(Params*, const char*, f32)>(slot(*this, layout.set_f32))(params, name, value);
}
void Map::set_resource(const char* name, void* value) const {
  fn<void (*)(Params*, const char*, void*)>(slot(*this, layout.set_d3d12))(params, name, value);
}
void Map::set_pointer(const char* name, const void* value) const {
  fn<void (*)(Params*, const char*, const void*)>(slot(*this, layout.set_pointer))(params, name, value);
}
std::optional<u64> Map::get(usize index, const char* name) const {
  u64 out = 0;
  const u32 result = fn<u32 (*)(const Params*, const char*, u64*)>(slot(*this, index))(params, name, &out);
  if (!succeeded(result)) return std::nullopt;
  return out;
}
std::optional<i32> Map::get_i32(const char* name) const {
  const std::optional<u64> v = get(layout.get_i32, name);
  if (!v) return std::nullopt;
  return static_cast<i32>(static_cast<u32>(*v));
}
std::optional<u32> Map::get_u32(const char* name) const {
  const std::optional<u64> v = get(layout.get_u32, name);
  if (!v) return std::nullopt;
  return static_cast<u32>(*v);
}

const Ngx* ngx() noexcept { return g_ngx.load(std::memory_order_acquire); }
std::unique_lock<std::mutex> lock() { return std::unique_lock<std::mutex>(g_lock); }

const NgxCalls& ngx_calls() noexcept { return g_calls; }
void set_ngx_calls(const NgxCalls& calls) noexcept { g_calls = calls; }

std::optional<std::string> model_folder() {
  if (std::optional<std::string> f = folder_of(env("LARP_DLSS_PATH"))) return f;
  return g_calls.beside_exe ? g_calls.beside_exe() : std::nullopt;
}

std::optional<Layout> probe(GetParams allocate, DestroyParams destroy) {
  for (const Layout& layout : kLayouts) {
    Params* params = nullptr;
    if (!succeeded(allocate(&params)) || params == nullptr) return std::nullopt;
    const Map map{params, layout};
    map.set_u32("larp.probe.u32", 0x1234'5678u);
    map.set_f32("larp.probe.f32", 2.5f);
    bool whole = map.get_u32("larp.probe.u32") == std::optional<u32>(0x1234'5678u);
    if (whole) {
      const std::optional<u64> f = map.get(layout.get_f32, "larp.probe.f32");
      whole = f && static_cast<u32>(*f) == std::bit_cast<u32>(2.5f);
    }
    (void)destroy(params);
    if (whole) return layout;
  }
  return std::nullopt;
}

std::expected<std::string, std::string> prepare() {
  void* device = g_calls.host_device ? g_calls.host_device() : nullptr;
  if (device == nullptr) return std::unexpected(std::string("no host D3D12 device"));
  auto loaded = load_core();
  if (!loaded) return std::unexpected(loaded.error());
  const auto [module, core] = *loaded;
  std::array<usize, 7> f{};
  constexpr std::array<const char*, 7> kNames{
      "NVSDK_NGX_D3D12_Init_ProjectID",        "NVSDK_NGX_D3D12_GetCapabilityParameters",
      "NVSDK_NGX_D3D12_AllocateParameters",    "NVSDK_NGX_D3D12_DestroyParameters",
      "NVSDK_NGX_D3D12_CreateFeature",         "NVSDK_NGX_D3D12_EvaluateFeature",
      "NVSDK_NGX_D3D12_ReleaseFeature"};
  for (usize i = 0; i < f.size(); ++i) {
    auto e = export_of(module, kNames[i]);
    if (!e) return std::unexpected(e.error());
    f[i] = *e;
  }
  const auto init = fn<InitProjectId>(f[0]);
  const auto get_capability = fn<GetParams>(f[1]);
  const auto allocate = fn<GetParams>(f[2]);
  const auto destroy = fn<DestroyParams>(f[3]);
  const auto create = fn<CreateFeature>(f[4]);
  const auto evaluate = fn<EvaluateFeature>(f[5]);
  const auto release = fn<ReleaseFeature>(f[6]);
  const std::optional<std::string> model = model_folder();
  // Kept for the run: NGX may look in the folder after init returns.
  const char16_t* const* paths = nullptr;
  u32 path_count = 0;
  if (model) {
    auto* text = new std::u16string(wide(*model));  // NOLINT(cppcoreguidelines-owning-memory): kept for the run
    auto* list = new const char16_t*[1]{text->c_str()};  // NOLINT(cppcoreguidelines-owning-memory)
    paths = list;
    path_count = 1;
  }
  const std::optional<std::string> log_value = env("LARP_DLSS_LOG");
  const bool log = log_value && *log_value == "1";
  auto* info = new CommonInfo{paths, path_count, nullptr, log ? &detail::ngx_log : nullptr,  // NOLINT: kept
                              log ? 1u : 0u, false};
  // NGX writes its own files (logs) under this folder.
  const std::u16string data = wide(g_calls.temp_dir ? g_calls.temp_dir() : std::string());
  // A project identifier of ours (GUID form), engine "custom".
  const u32 initialised =
      init("6e0c1f52-5b0a-4c1e-9d63-2f1a7c9b4d10", kNgxEngineCustom, "1.0", data.c_str(), device, kNgxVersionApi, info);
  if (!succeeded(initialised))
    return std::unexpected(std::format("NGX init refused ({}; core {})", result_text(initialised), core));
  const std::optional<Layout> layout = probe(allocate, destroy);
  if (!layout) return std::unexpected(std::string("NGX's parameter maps have neither known layout"));
  Params* caps = nullptr;
  const u32 asked = get_capability(&caps);
  if (!succeeded(asked) || caps == nullptr)
    return std::unexpected(std::format("NGX gave no capability parameters ({})", result_text(asked)));
  const Map map{caps, *layout};
  const std::optional<i32> available = map.get_i32("SuperSampling.Available");
  const std::optional<i32> old_driver = map.get_i32("SuperSampling.NeedsUpdatedDriver");
  const std::optional<i32> init_result = map.get_i32("SuperSampling.FeatureInitResult");
  (void)destroy(caps);
  if (old_driver && *old_driver != 0) return std::unexpected(std::string("DLSS needs a newer driver"));
  if (available != std::optional<i32>(1))
    return std::unexpected(std::format(
        "DLSS is not available (SuperSampling.Available {}, FeatureInitResult {}; model folder {})",
        option_text(available), init_result_text(init_result), model ? *model : "none: LARP_DLSS_PATH unset"));
  const u32 asked_preset = preset();
  const std::optional<std::string> jitter = env("LARP_DLSS_JITTER");
  const bool negate_jitter = parse_negate_jitter(jitter ? std::optional<std::string_view>(*jitter) : std::nullopt);
  auto* made = new Ngx{get_capability, allocate, destroy, create, evaluate, release,  // NOLINT: kept for the run
                       *layout, asked_preset, negate_jitter};
  const Ngx* none = nullptr;
  if (!g_ngx.compare_exchange_strong(none, made, std::memory_order_acq_rel)) delete made;
  return std::format("NGX core {}, model folder {}, preset {}, parameter maps with {}{}", core,
                     model ? *model : "none (the program's own)", preset_name(asked_preset), layout->name,
                     negate_jitter ? ", jitter negated (LARP_DLSS_JITTER=negate)" : "");
}

u32 create_context(void** context, const u8* desc, const void* /*alloc*/) {
  if (context == nullptr || desc == nullptr) return kFfxParameter;
  if (header_type(desc) != kCreateUpscale) {
    once_unknown("create", header_type(desc));
    return kFfxUnknownDesctype;
  }
  u32 upscaler = detail::taken_upscaler();
  if (upscaler == kOwn) {
    upscaler = kDlss;
    for (const u32 u : {kDlss, kFsr, kDitto}) {
      if (detail::ready(u)) {
        upscaler = u;
        break;
      }
    }
  }
  auto* ctx = new Context;  // NOLINT(cppcoreguidelines-owning-memory): the title's until destroy_context
  u32 code = kFfxOk;
  if (upscaler == kFsr || upscaler == kDitto) {
    auto [made, c] = fsr_create(upscaler == kDitto ? ffx::Library::Ditto : ffx::Library::Amd, desc);
    ctx->fsr = std::move(made);
    code = c;
  }
  ctx->flags = read<u32>(desc, 0x10);
  ctx->max_render = {read<u32>(desc, 0x14), read<u32>(desc, 0x18)};
  ctx->max_upscale = {read<u32>(desc, 0x1C), read<u32>(desc, 0x20)};
  say(1, std::format("upscaler: the title made its FidelityFX context upscaler={} flags={} hdr={} depth_inverted={} "
                     "auto_exposure={} max_render={} max_upscale={}",
                     detail::name(upscaler), hex(ctx->flags), yes((ctx->flags & kFfxHdr) != 0),
                     yes((ctx->flags & kFfxDepthInverted) != 0), yes((ctx->flags & kFfxAutoExposure) != 0),
                     size_text(ctx->max_render[0], ctx->max_render[1]),
                     size_text(ctx->max_upscale[0], ctx->max_upscale[1])));
  *context = ctx;
  return code;
}

u32 destroy_context(void** context, const void* /*alloc*/) {
  if (context == nullptr) return kFfxParameter;
  void* ctx = *context;
  if (ctx == nullptr) return kFfxParameter;
  delete static_cast<Context*>(ctx);  // NOLINT(cppcoreguidelines-owning-memory)
  *context = nullptr;
  say(0, "upscaler: the title destroyed its FidelityFX context");
  return kFfxOk;
}

u32 query(void** context, u8* desc) {
  if (desc == nullptr) return kFfxParameter;
  void* raw = context == nullptr ? nullptr : *context;
  if (raw != nullptr) {
    const auto* ctx = static_cast<const Context*>(raw);
    if (ctx->fsr) {
      if (const std::optional<u32> code = fsr_query(*ctx->fsr, desc)) {
        const u64 kind = header_type(desc);
        const usize i = kind == kQueryPhaseCount ? 0 : kind == kQueryJitterOffset ? 1 : 2;
        add(g_queries[i]);
        return *code;
      }
    }
  }
  const u64 kind = header_type(desc);
  if (kind == kQueryPhaseCount) {
    add(g_queries[0]);
    const auto render = read<u32>(desc, 0x10);
    const auto display = read<u32>(desc, 0x14);
    auto* out = read<i32*>(desc, 0x18);
    if (render == 0 || out == nullptr) return kFfxParameter;
    // As FSR: 8 times the ratio of pixel areas.
    const f32 ratio = static_cast<f32>(display) / static_cast<f32>(render);
    const i32 count = to_i32(8.0f * std::pow(ratio, 2.0f));
    std::memcpy(out, &count, sizeof count);
    return kFfxOk;
  }
  if (kind == kQueryJitterOffset) {
    add(g_queries[1]);
    const auto index = read<i32>(desc, 0x10);
    const auto count = read<i32>(desc, 0x14);
    auto* x = read<f32*>(desc, 0x18);
    auto* y = read<f32*>(desc, 0x20);
    if (count <= 0 || x == nullptr || y == nullptr) return kFfxParameter;
    i32 rem = index % count;
    if (rem < 0) rem += count;
    const i32 i = rem + 1;
    const f32 jx = halton(i, 2) - 0.5f;
    const f32 jy = halton(i, 3) - 0.5f;
    std::memcpy(x, &jx, sizeof jx);
    std::memcpy(y, &jy, sizeof jy);
    return kFfxOk;
  }
  if (kind == kQueryGpuMemory) {
    add(g_queries[2]);
    auto* out = read<u8*>(desc, 0x10);
    if (out == nullptr) return kFfxParameter;
    const std::array<u64, 2> zero{};
    std::memcpy(out, zero.data(), sizeof zero);
    return kFfxOk;
  }
  add(g_queries[3]);
  once_unknown("query", kind);
  return kFfxUnknownDesctype;
}

ID3D12Resource* input_resource(const list::HostList* list, This resource) {
  constexpr u32 kNonPixelShaderResource = 0x40;
  if (resource == nullptr) return nullptr;
  const This source = g_calls.alias_of ? g_calls.alias_of(resource) : nullptr;
  if (source != nullptr && g_calls.texture_alias) (void)g_calls.texture_alias(list, resource, source);
  if (g_calls.list_uses) g_calls.list_uses(list, resource, kNonPixelShaderResource);
  return g_calls.host_resource ? g_calls.host_resource(resource) : nullptr;
}

ID3D12Resource* output_resource(const list::HostList* list, This resource) {
  constexpr u32 kUnorderedAccess = 0x8;
  if (resource == nullptr) return nullptr;
  if (g_calls.list_uses) g_calls.list_uses(list, resource, kUnorderedAccess);
  return g_calls.host_resource ? g_calls.host_resource(resource) : nullptr;
}

u32 dispatch(void** context, const u8* desc) {
  if (context == nullptr || desc == nullptr) return kFfxParameter;
  if (header_type(desc) != kDispatchUpscale) {
    once_unknown("dispatch", header_type(desc));
    return kFfxUnknownDesctype;
  }
  void* raw_ctx = *context;
  if (raw_ctx == nullptr) return kFfxParameter;
  auto& ctx = *static_cast<Context*>(raw_ctx);
  const auto title_list = reinterpret_cast<This>(read<usize>(desc, 0x10));
  // `FfxApiResource`: the resource first, 0x30 bytes each.
  const auto resource = [&](usize offset) { return reinterpret_cast<This>(read<usize>(desc, offset)); };
  const This color = resource(0x18);
  const This depth = resource(0x48);
  const This vectors = resource(0x78);
  const This exposure = resource(0xA8);
  const This out = resource(0x138);
  std::array<f32, 2> jitter{read<f32>(desc, 0x168), read<f32>(desc, 0x16C)};
  const Ngx* n = ngx();
  if (!ctx.fsr && n != nullptr && n->negate_jitter) jitter = {-jitter[0], -jitter[1]};
  const std::array<f32, 2> scale{read<f32>(desc, 0x170), read<f32>(desc, 0x174)};
  const std::array<u32, 2> render{read<u32>(desc, 0x178), read<u32>(desc, 0x17C)};
  const std::array<u32, 2> upscale{read<u32>(desc, 0x180), read<u32>(desc, 0x184)};
  const auto frame_ms = read<f32>(desc, 0x190);
  const auto pre_exposure = read<f32>(desc, 0x194);
  const bool reset = read<u8>(desc, 0x198) != 0;
  const auto dispatch_flags = read<u32>(desc, 0x1AC);
  if (dispatch_flags != 0 && !ctx.fsr) {
    static std::atomic<bool> said{false};
    if (once(said))
      say(2, "DLSS: a dispatch has FidelityFX flags DLSS has no input for (said once) flags=" + hex(dispatch_flags));
  }
  g_sizes[0].store(render[0], std::memory_order_relaxed);
  g_sizes[1].store(render[1], std::memory_order_relaxed);
  g_sizes[2].store(upscale[0], std::memory_order_relaxed);
  g_sizes[3].store(upscale[1], std::memory_order_relaxed);
  {
    const std::lock_guard<std::mutex> held(g_jitter_lock);
    if (!g_jitter)
      g_jitter = std::array<f32, 4>{std::numeric_limits<f32>::max(), std::numeric_limits<f32>::lowest(),
                                    std::numeric_limits<f32>::max(), std::numeric_limits<f32>::lowest()};
    auto& j = *g_jitter;
    j = {std::fmin(j[0], jitter[0]), std::fmax(j[1], jitter[0]), std::fmin(j[2], jitter[1]),
         std::fmax(j[3], jitter[1])};
  }
  {
    static std::atomic<bool> said{false};
    if (once(said))
      say(0, std::format("upscaler: the title's first upscaler dispatch render={} upscale={} jitter={} {} "
                         "motion_scale={} {} frame_ms={} pre_exposure={} reset={} exposure_given={} upscaler={}",
                         size_text(render[0], render[1]), size_text(upscale[0], upscale[1]), f32_text(jitter[0]),
                         f32_text(jitter[1]), f32_text(scale[0]), f32_text(scale[1]), f32_text(frame_ms),
                         f32_text(pre_exposure), yes(reset), yes(exposure != nullptr), ctx.fsr ? "FSR" : "DLSS"));
  }
  if (ctx.fsr) return fsr_dispatch(*ctx.fsr, ctx.flags, desc, title_list);
  if (n == nullptr) return kFfxError;
  const u64 dispatch_no = ctx.dispatches.fetch_add(1, std::memory_order_relaxed) + 1;
  u32 code = kFfxError;
  bool ran = false;
  const fsr::StateBody body = [&](const list::HostList* list, list::RecordState* state) {
    ran = true;
    ID3D12Resource* const in_color = input_resource(list, color);
    ID3D12Resource* const in_depth = input_resource(list, depth);
    ID3D12Resource* const in_vectors = input_resource(list, vectors);
    ID3D12Resource* const in_out = output_resource(list, out);
    if (!in_color || !in_depth || !in_vectors || !in_out) {
      add(g_skipped);
      static std::atomic<bool> said{false};
      if (once(said))
        say(2, std::format("DLSS: a dispatch recorded nothing; a resource the title named has no host copy (false), "
                           "and the output keeps what it had (said once; counted) colour={} depth={} "
                           "motion_vectors={} output={}",
                           yes(in_color != nullptr), yes(in_depth != nullptr), yes(in_vectors != nullptr),
                           yes(in_out != nullptr)));
      return;
    }
    ID3D12Resource* const in_exposure = input_resource(list, exposure);
    if (in_exposure == nullptr) add(g_no_exposure);
    void* const raw = g_calls.command_list ? g_calls.command_list(list) : nullptr;
    const std::array<u32, 2> wanted_render{std::max(ctx.max_render[0], render[0]),
                                           std::max(ctx.max_render[1], render[1])};
    // The feature for these sizes, made on this list if it is not yet. NGX's creation records into the list, failed
    // or not: the list's state is NGX's from then on.
    bool made_here = false;
    std::shared_ptr<Feature> feature;
    std::shared_ptr<Feature> old;
    {
      const std::lock_guard<std::mutex> slot_held(ctx.feature_lock);
      // With no exposure texture the feature finds the exposure.
      const bool auto_exposure = (ctx.flags & kFfxAutoExposure) != 0 || in_exposure == nullptr;
      const std::shared_ptr<Feature>& f = ctx.feature;
      const bool fits = f && f->output == upscale && render[0] <= f->render[0] && render[1] <= f->render[1] &&
                        (f->auto_exposure || !auto_exposure);
      const Asked asked{wanted_render, upscale, auto_exposure};
      const std::lock_guard<std::mutex> refused_held(ctx.refused_lock);
      if (fits) {
        feature = ctx.feature;
      } else if (ctx.refused == asked) {
        old = std::move(ctx.feature);
        ctx.feature = nullptr;
      } else {
        made_here = true;
        own(list, kCardUpscaling);
        std::shared_ptr<Feature> made;
        {
          const std::unique_lock<std::mutex> held = lock();
          made = make_feature(*n, ctx, raw, wanted_render, upscale, auto_exposure);
        }
        if (made)
          ctx.refused.reset();
        else
          ctx.refused = asked;
        feature = made;
        old = std::exchange(ctx.feature, std::move(made));
      }
    }
    // The context's share of a feature replaced goes outside the lock.
    old.reset();
    if (!feature) {
      if (made_here) {
        // A failed creation may have set heaps, a root signature or a pipeline of NGX's.
        if (g_calls.after_foreign) g_calls.after_foreign(state, list);
        own(list, cardzones::kAfterUpscaler);
      }
      return;
    }
    own(list, "layer: upscaler (DLSS)");
    const Map map{reinterpret_cast<Params*>(feature->params), n->layout};
    own(list, kCardUpscaling);
    u32 result = 0;
    bool reset_now = false;
    {
      const std::unique_lock<std::mutex> held = lock();
      if (feature->history.skipped(dispatch_no) && !reset) {
        static std::atomic<u64> said{0};
        if (said.fetch_add(1, std::memory_order_relaxed) < 3)
          say(1, std::format("DLSS: history restarted, the upscaler did not get the dispatch before this one (said 3 "
                             "times at most) dispatch={}",
                             dispatch_no));
      }
      reset_now = feature->history.needs_reset(dispatch_no, reset);
      map.set_resource("Color", in_color);
      map.set_resource("Output", in_out);
      map.set_resource("Depth", in_depth);
      map.set_resource("MotionVectors", in_vectors);
      map.set_resource("ExposureTexture", in_exposure);
      map.set_f32("Jitter.Offset.X", jitter[0]);
      map.set_f32("Jitter.Offset.Y", jitter[1]);
      map.set_f32("MV.Scale.X", scale[0] == 0.0f ? 1.0f : scale[0]);
      map.set_f32("MV.Scale.Y", scale[1] == 0.0f ? 1.0f : scale[1]);
      map.set_i32("Reset", reset_now ? 1 : 0);
      map.set_f32("Sharpness", 0.0f);
      map.set_u32("DLSS.Render.Subrect.Dimensions.Width", render[0]);
      map.set_u32("DLSS.Render.Subrect.Dimensions.Height", render[1]);
      map.set_f32("DLSS.Pre.Exposure", pre_exposure == 0.0f ? 1.0f : pre_exposure);
      map.set_f32("DLSS.Exposure.Scale", 1.0f);
      map.set_f32("FrameTimeDeltaInMsec", frame_ms);
      result = n->evaluate(raw, reinterpret_cast<const void*>(feature->handle), map.params, nullptr);
      feature->history.evaluated(dispatch_no, result);
    }
    // NGX left the list in a state of its own.
    if (g_calls.after_foreign) g_calls.after_foreign(state, list);
    // The list's run needs the feature: released only after it.
    if (g_calls.hold) g_calls.hold(list, std::shared_ptr<void>(feature));
    if (succeeded(result)) {
      add(g_evaluated);
      add(g_resets, reset_now ? 1 : 0);
      code = kFfxOk;
      if (g_calls.sharpen_record) g_calls.sharpen_record(list, state, in_out, (ctx.flags & kFfxHdr) != 0);
      // The frame's depth, motion vectors and camera, for the frame generated at its present.
      if (g_calls.dlssfg_dispatched) {
        fsr::Dispatched d;
        d.depth = depth;
        d.vectors = vectors;
        d.render[0] = render[0];
        d.render[1] = render[1];
        d.upscale[0] = upscale[0];
        d.upscale[1] = upscale[1];
        d.vectors_scale[0] = scale[0];
        d.vectors_scale[1] = scale[1];
        d.jitter[0] = jitter[0];
        d.jitter[1] = jitter[1];
        d.reset = reset_now;
        d.planes[0] = read<f32>(desc, 0x19C);
        d.planes[1] = read<f32>(desc, 0x1A0);
        d.fov = read<f32>(desc, 0x1A4);
        d.depth_inverted = (ctx.flags & kFfxDepthInverted) != 0;
        d.vectors_jittered = (ctx.flags & kFfxMvJittered) != 0;
        d.vectors_at_output = (ctx.flags & kFfxDisplayResolutionMv) != 0;
        g_calls.dlssfg_dispatched(list, title_list, d);
      }
    } else {
      once_failed("evaluating", result);
    }
    own(list, cardzones::kAfterUpscaler);
  };
  if (g_calls.with_state) g_calls.with_state(title_list, body);
  if (!ran) {
    add(g_skipped);
    static std::atomic<bool> said{false};
    if (once(said))
      say(2, std::format("DLSS: a dispatch recorded nothing; the list the title named has no host list, and the "
                         "output keeps what it had (said once; counted) list={}",
                         hex(reinterpret_cast<usize>(title_list))));
  }
  return code;
}

namespace detail {

void ngx_log(const char* message, u32 /*level*/, i32 /*feature*/) {
  if (message == nullptr) return;
  say(1, "NGX: the library says: " + trim_end(utf8_lossy(message)));
}

Counts counts() noexcept {
  const auto get = [](const std::atomic<u64>& c) { return c.load(std::memory_order_relaxed); };
  return Counts{get(g_created),     get(g_released), get(g_evaluated), get(g_failed),
                get(g_resets),      get(g_skipped),  get(g_no_exposure),
                {get(g_queries[0]), get(g_queries[1]), get(g_queries[2]), get(g_queries[3])}};
}

void forget_ngx_for_tests() noexcept { g_ngx.store(nullptr, std::memory_order_release); }

}  // namespace detail

}  // namespace larp::gpu::dlss
