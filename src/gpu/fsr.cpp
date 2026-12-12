// fsr.rs (rel-src 06c7b857): see gpu/fsr.h.
#include "larp/gpu/fsr.h"

#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <mutex>

#include "larp/core/log.h"
#include "larp/core/switch.h"

namespace larp::gpu::fsr {

namespace {

constexpr std::string_view kModule = "larp_gpu::fsr";
constexpr usize kOutput = 6;
// The inputs the dispatch cannot do without: colour, depth, motion vectors.
constexpr std::array<usize, 3> kRequired{0, 1, 2};

FsrCalls g_calls;

std::atomic<u64> g_created{0};
std::atomic<u64> g_destroyed{0};
std::atomic<u64> g_refused{0};
std::atomic<u64> g_evaluated{0};
std::atomic<u64> g_failed{0};
std::atomic<u64> g_skipped{0};

// The variables, read once; each runtime's answer at the first ask (prepare); the version the last context made runs.
std::mutex g_once_lock;
std::optional<bool> g_without_auto_exposure;
std::optional<std::optional<f32>> g_pre_exposure;
std::array<std::optional<std::expected<std::string, std::string>>, 2> g_prepared;
std::array<std::mutex, 2> g_running_lock;
std::array<std::optional<std::string>, 2> g_running;

usize index(ffx::Library library) noexcept { return static_cast<usize>(library); }

void say(int level, const std::string& text) {
  if (g_calls.log) {
    g_calls.log(level, text);
    return;
  }
  const Level l = level >= 3 ? Level::Error : level == 2 ? Level::Warn : level == 1 ? Level::Info : Level::Debug;
  log_text(l, kModule, text);
}

std::optional<std::string> env(const char* name) {
  if (g_calls.env) return g_calls.env(name);
  const char* v = std::getenv(name);  // NOLINT(concurrency-mt-unsafe): read once
  if (!v) return std::nullopt;
  return std::string(v);
}

const ffx::Api* api_of(ffx::Library library) { return g_calls.api ? g_calls.api(library) : ffx::api(library); }

void own(const list::HostList* list, const char* name) {
  if (g_calls.cardzones_own) g_calls.cardzones_own(list, name);
}

void transition(const list::HostList* list, object::This resource, u32 before, u32 after) {
  if (g_calls.title_transition)
    g_calls.title_transition(list, reinterpret_cast<usize>(resource), 0xFFFF'FFFFu, before, after);
}

// Rust's Display of an f32: the shortest digits that read back, never an exponent (zeros put in its place).
std::string f32_text(f32 v) {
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
  // digits d0 d1 ... with the point after d0, times 10^exp.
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

bool without_auto_exposure() {
  {
    std::lock_guard held(g_once_lock);
    if (g_without_auto_exposure) return *g_without_auto_exposure;
  }
  const std::optional<std::string> v = env("LARP_FSR_AUTO_EXPOSURE");
  const bool without = parse_without_auto_exposure(v ? std::optional<std::string_view>(*v) : std::nullopt);
  std::lock_guard held(g_once_lock);
  if (!g_without_auto_exposure) g_without_auto_exposure = without;
  return *g_without_auto_exposure;
}

std::optional<f32> pre_exposure_override() {
  {
    std::lock_guard held(g_once_lock);
    if (g_pre_exposure) return *g_pre_exposure;
  }
  const std::optional<std::string> v = env("LARP_FSR_PRE_EXPOSURE");
  const std::optional<f32> pre = parse_pre_exposure(v ? std::optional<std::string_view>(*v) : std::nullopt);
  std::lock_guard held(g_once_lock);
  if (!g_pre_exposure) g_pre_exposure = pre;
  return *g_pre_exposure;
}

void once_failed(std::string_view what, u32 result) {
  g_failed.fetch_add(1, std::memory_order_relaxed);
  static std::atomic<bool> said{false};
  if (!said.exchange(true, std::memory_order_relaxed)) {
    say(3, std::format("upscaler (FidelityFX): a call failed; the title's upscaled picture is not written (said once; "
                       "counted) what={} result={}",
                       what, result));
  }
}

bool white_space(char16_t c) noexcept {
  return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

// String::from_utf16_lossy.
std::string utf8_lossy(const char16_t* text, usize len) {
  std::string out;
  auto put = [&out](u32 cp) {
    if (cp < 0x80) {
      out += static_cast<char>(cp);
    } else if (cp < 0x800) {
      out += static_cast<char>(0xC0 | (cp >> 6));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
      out += static_cast<char>(0xE0 | (cp >> 12));
      out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (cp >> 18));
      out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    }
  };
  for (usize i = 0; i < len; ++i) {
    const u32 c = text[i];
    if (c >= 0xD800 && c < 0xDC00 && i + 1 < len && text[i + 1] >= 0xDC00 && text[i + 1] < 0xE000) {
      put(0x10000 + ((c - 0xD800) << 10) + (static_cast<u32>(text[i + 1]) - 0xDC00));
      ++i;
    } else if (c >= 0xD800 && c < 0xE000) {
      put(0xFFFD);
    } else {
      put(c);
    }
  }
  return out;
}

}  // namespace

const FsrCalls& fsr_calls() noexcept { return g_calls; }
void set_fsr_calls(const FsrCalls& calls) noexcept { g_calls = calls; }

bool parse_without_auto_exposure(std::optional<std::string_view> value) noexcept {
  if (!value) return false;
  std::string lower(switches::detail::trimmed(*value));
  for (char& c : lower)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  return lower == "0" || lower == "off" || lower == "false" || lower == "no";
}

std::optional<f32> parse_pre_exposure(std::optional<std::string_view> value) noexcept {
  if (!value) return std::nullopt;
  std::string_view s = switches::detail::trimmed(*value);
  // Rust's f32 parse: an optional sign, '+' as well; from_chars takes '-' only.
  if (!s.empty() && s.front() == '+') {
    s.remove_prefix(1);
    if (!s.empty() && (s.front() == '+' || s.front() == '-')) return std::nullopt;
  }
  if (s.empty()) return std::nullopt;
  f32 v = 0;
  const auto r = std::from_chars(s.data(), s.data() + s.size(), v, std::chars_format::general);
  // (Out of range: Rust reads infinity or zero, neither of which is kept.)
  if (r.ec != std::errc{} || r.ptr != s.data() + s.size()) return std::nullopt;
  if (!std::isfinite(v) || !(v > 0.0f)) return std::nullopt;
  return v;
}

std::expected<std::string, std::string> prepare(ffx::Library library) {
  const usize i = index(library);
  {
    std::lock_guard held(g_once_lock);
    if (g_prepared[i]) return *g_prepared[i];
  }
  std::expected<std::string, std::string> answer = [&]() -> std::expected<std::string, std::string> {
    std::expected<std::string, std::string> line = g_calls.prepare ? g_calls.prepare(library) : ffx::prepare(library);
    if (!line) return std::unexpected(line.error());
    const auto offered = g_calls.versions ? g_calls.versions(library, ffx::kCreateUpscale)
                                          : ffx::versions(library, ffx::kCreateUpscale);
    if (offered.empty())
      return std::unexpected(std::format("the FidelityFX runtime offers no upscaler on this device ({})", *line));
    return *line;
  }();
  std::lock_guard held(g_once_lock);
  if (!g_prepared[i]) g_prepared[i] = std::move(answer);
  return *g_prepared[i];
}

bool ready(ffx::Library library) {
  std::lock_guard held(g_once_lock);
  const auto& p = g_prepared[index(library)];
  return p && p->has_value();
}

std::optional<std::string> version(ffx::Library library) {
  std::optional<std::string> running;
  {
    std::lock_guard held(g_running_lock[index(library)]);
    running = g_running[index(library)];
  }
  if (running) return running;
  if (!ready(library)) return std::nullopt;
  const auto offered =
      g_calls.versions ? g_calls.versions(library, ffx::kCreateUpscale) : ffx::versions(library, ffx::kCreateUpscale);
  if (offered.empty()) return std::nullopt;
  return offered.front().second;
}

struct Runtime {
  Runtime(ffx::Library l, ffx::Context c) : library(l), context(c) {}
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;
  ~Runtime() {
    const ffx::Api* api = api_of(library);
    if (!api) return;
    const u32 result = api->destroy(&context, nullptr);
    if (result != ffx::kOk) {
      say(2, std::format("upscaler: a FidelityFX context could not be destroyed result={} upscaler={}", result,
                         ffx::name(library)));
    }
    g_destroyed.fetch_add(1, std::memory_order_relaxed);
  }
  // The runtime that made it.
  ffx::Library library;
  // One caller at a time.
  std::mutex lock;
  ffx::Context context;
};

std::pair<Context, u32> create(ffx::Library library, const u8* desc) {
  const std::string_view name = ffx::name(library);
  CreateUpscale title;
  std::memcpy(&title, desc, sizeof title);
  auto refused = [&](std::string_view why, u32 result) {
    g_refused.fetch_add(1, std::memory_order_relaxed);
    say(3, std::format("{}: the title's upscaler context was not made: {}; its dispatches record nothing and the "
                       "output keeps what it had result={}",
                       name, why, result));
    return std::pair<Context, u32>{Context{}, result == ffx::kOk ? ffx::kError : result};
  };
  const ffx::Api* api = api_of(library);
  if (!api) return refused("no FidelityFX runtime", ffx::kError);
  std::optional<ffx::BackendDx12> backend = g_calls.backend ? g_calls.backend() : ffx::backend();
  if (!backend) return refused("no host device", ffx::kError);
  const std::optional<u32> version = detail::title_version(desc);
  UpscaleVersion version_desc;
  version_desc.header.kind = ffx::kCreateUpscaleVersion;
  version_desc.version = version.value_or(0);
  if (version) backend->header.next = &version_desc.header;
  CreateUpscale made;
  made.header.kind = ffx::kCreateUpscale;
  made.header.next = &backend->header;
  made.flags = library == ffx::Library::Amd && without_auto_exposure() ? title.flags & ~kAutoExposure : title.flags;
  made.max_render[0] = title.max_render[0];
  made.max_render[1] = title.max_render[1];
  made.max_upscale[0] = title.max_upscale[0];
  made.max_upscale[1] = title.max_upscale[1];
  made.message = &detail::message;
  ffx::Context context = nullptr;
  // (What the context takes of the card is in no pool of the account: the system's figures around its making say it.)
  if (g_calls.log_video_memory) g_calls.log_video_memory("right before the upscaler's FidelityFX context is made");
  const u32 result = api->create(&context, &made.header, nullptr);
  if (g_calls.log_video_memory) g_calls.log_video_memory("right after the upscaler's FidelityFX context is made");
  if (result != ffx::kOk || context == nullptr) return refused("the runtime refused it", result);
  g_created.fetch_add(1, std::memory_order_relaxed);
  std::optional<std::string> running =
      g_calls.provider ? g_calls.provider(library, &context) : ffx::provider(library, &context);
  std::string text = std::format("{}: the title's upscaler context made flags={:#x} title_flags={:#x} auto_exposure={}",
                                 name, made.flags, title.flags, (made.flags & kAutoExposure) != 0);
  if (library == ffx::Library::Amd) {
    if (const std::optional<f32> pre = pre_exposure_override()) text += " pre_exposure=" + f32_text(*pre);
  }
  text += std::format(" max_render={}x{} max_upscale={}x{}", title.max_render[0], title.max_render[1],
                      title.max_upscale[0], title.max_upscale[1]);
  if (version) {
    text += std::format(" headers={}.{}.{}", *version >> 22, (*version >> 12) & 0x3FF, *version & 0xFFF);
  } else {
    text += " headers=none";
  }
  text += std::format(" runs={}", running ? std::string_view(*running) : std::string_view("?"));
  say(1, text);
  {
    std::lock_guard held(g_running_lock[index(library)]);
    g_running[index(library)] = std::move(running);
  }
  return {Context{std::make_shared<Runtime>(library, context)}, ffx::kOk};
}

std::optional<u32> query(const Context& ctx, u8* desc) {
  Runtime* runtime = ctx.runtime.get();
  if (!runtime) return std::nullopt;
  const ffx::Api* api = api_of(runtime->library);
  if (!api) return std::nullopt;
  u64 kind = 0;
  std::memcpy(&kind, desc, sizeof kind);
  usize size = 0;
  switch (kind) {
    case ffx::kQueryUpscaleJitterPhaseCount: size = 0x20; break;
    case ffx::kQueryUpscaleJitterOffset: size = 0x28; break;
    case ffx::kQueryUpscaleGpuMemory: size = 0x18; break;
    default: return std::nullopt;
  }
  std::array<u64, 5> copy{};
  std::memcpy(copy.data(), desc, size);
  copy[1] = 0;
  std::lock_guard held(runtime->lock);
  return api->query(&runtime->context, reinterpret_cast<ffx::Header*>(copy.data()));
}

const char* card_name(ffx::Library library) noexcept {
  return library == ffx::Library::Amd ? "layer: FSR upscaling" : "layer: DittoSR upscaling";
}

u32 dispatch(const Context& ctx, u32 ctx_flags, const u8* desc, object::This title_list) {
  DispatchUpscale title;
  std::memcpy(&title, desc, sizeof title);
  const std::shared_ptr<Runtime> runtime = ctx.runtime;
  if (!runtime) {
    g_skipped.fetch_add(1, std::memory_order_relaxed);
    return ffx::kError;
  }
  const ffx::Api* api = api_of(runtime->library);
  if (!api) return ffx::kError;
  u32 code = ffx::kError;
  bool ran = false;
  const StateBody body = [&](const list::HostList* list, list::RecordState* state) {
    ran = true;
    // Time the dispatch as its own zone in the LARP_CARD_TIMES sums.
    own(list, "layer: upscaler (FSR)");
    std::array<object::This, 7> named{};
    for (usize i = 0; i < 7; ++i) named[i] = static_cast<object::This>(title.resources[i].resource);
    // Each resource stated as the title states it, where that holds the runtime's use; else moved for the dispatch.
    auto needs = [](usize i) { return i == kOutput ? ffx::kStateUnorderedAccess : ffx::kStateComputeRead; };
    struct Moved {
      usize i;
      u32 from, to;
    };
    std::vector<Moved> moved;
    for (usize i = 0; i < 7; ++i) {
      if (named[i] == nullptr) continue;
      if (!(g_calls.host_side && g_calls.host_side(named[i]))) continue;
      if ((title.resources[i].state & needs(i)) != 0) continue;
      moved.push_back({i, detail::legacy_state(title.resources[i].state), detail::legacy_state(needs(i))});
    }
    for (const Moved& m : moved) transition(list, named[m.i], m.from, m.to);
    std::array<ID3D12Resource*, 7> host{};
    for (usize i = 0; i < 7; ++i) {
      if (i == kOutput) {
        host[i] = g_calls.output_resource ? g_calls.output_resource(list, named[i]) : nullptr;
      } else {
        host[i] = g_calls.input_resource ? g_calls.input_resource(list, named[i]) : nullptr;
      }
    }
    std::vector<usize> missing;
    for (const usize i : kRequired)
      if (host[i] == nullptr) missing.push_back(i);
    if (host[kOutput] == nullptr) missing.push_back(kOutput);
    std::optional<u32> result;
    if (missing.empty()) {
      DispatchUpscale d = title;
      d.header.next = nullptr;
      d.command_list = g_calls.command_list ? g_calls.command_list(list) : nullptr;
      for (usize i = 0; i < 7; ++i) {
        bool was_moved = false;
        for (const Moved& m : moved) was_moved = was_moved || m.i == i;
        const u32 stated = was_moved ? needs(i) : title.resources[i].state;
        if (host[i] != nullptr) {
          d.resources[i] = g_calls.resource ? g_calls.resource(host[i], stated) : ffx::resource(host[i], stated);
        } else {
          d.resources[i] = ffx::Resource{};
        }
      }
      own(list, card_name(runtime->library));
      const f32 sharpness = g_calls.sharpen_strength ? g_calls.sharpen_strength() : 0.0f;
      d.sharpen = sharpness > 0.0f ? 1 : 0;
      d.sharpness = sharpness;
      if (runtime->library == ffx::Library::Amd) {
        if (const std::optional<f32> pre = pre_exposure_override()) d.pre_exposure = *pre;
      }
      std::lock_guard held(runtime->lock);
      result = api->dispatch(&runtime->context, &d.header);
    } else {
      g_skipped.fetch_add(1, std::memory_order_relaxed);
      static std::atomic<bool> said{false};
      if (!said.exchange(true, std::memory_order_relaxed)) {
        std::string list_text = "[";
        for (usize k = 0; k < missing.size(); ++k) list_text += std::format("{}{}", k ? ", " : "", missing[k]);
        list_text += "]";
        say(2, std::format("upscaler (FidelityFX): a dispatch recorded nothing; a resource the title named (by its "
                           "place: colour 0, depth 1, motion vectors 2, output 6) has no host copy, and the output "
                           "keeps what it had (said once; counted) missing={}",
                           list_text));
      }
    }
    for (const Moved& m : moved) transition(list, named[m.i], m.to, m.from);
    if (!result) return;
    // The runtime left the list in a state of its own.
    if (g_calls.after_foreign) g_calls.after_foreign(state, list);
    // The list's run needs the context: destroyed only after it.
    if (g_calls.hold) g_calls.hold(list, std::shared_ptr<void>(runtime));
    if (*result != ffx::kOk) {
      once_failed("dispatching", *result);
      own(list, "the title's work behind its upscaler dispatch");
      return;
    }
    g_evaluated.fetch_add(1, std::memory_order_relaxed);
    code = ffx::kOk;
    // The frame's depth, motion vectors and camera, for the frame generated at its present.
    if (g_calls.dlssfg_dispatched) {
      Dispatched done;
      done.depth = named[1];
      done.vectors = named[2];
      done.render[0] = title.render[0];
      done.render[1] = title.render[1];
      done.upscale[0] = title.upscale[0];
      done.upscale[1] = title.upscale[1];
      done.vectors_scale[0] = title.vectors_scale[0];
      done.vectors_scale[1] = title.vectors_scale[1];
      done.jitter[0] = title.jitter[0];
      done.jitter[1] = title.jitter[1];
      done.reset = title.reset != 0;
      done.planes[0] = title.planes[0];
      done.planes[1] = title.planes[1];
      done.fov = title.fov;
      done.depth_inverted = (ctx_flags & kDepthInverted) != 0;
      done.vectors_jittered = (ctx_flags & kMvJittered) != 0;
      done.vectors_at_output = (ctx_flags & kDisplayResolutionMv) != 0;
      g_calls.dlssfg_dispatched(list, title_list, done);
    }
    own(list, "the title's work behind its upscaler dispatch");
  };
  if (g_calls.with_state) g_calls.with_state(title_list, body);
  if (!ran) g_skipped.fetch_add(1, std::memory_order_relaxed);
  return code;
}

namespace detail {

std::string f32_text(f32 v) { return fsr::f32_text(v); }

u32 legacy_state(u32 state) noexcept {
  constexpr std::array<std::pair<u32, u32>, 9> kMap{{
      {ffx::kStateUnorderedAccess, 0x8},
      {ffx::kStateComputeRead, 0x40},
      {1u << 3, 0x80},   // pixel read
      {1u << 4, 0x800},  // copy source
      {1u << 5, 0x400},  // copy destination
      {1u << 6, 0x200},  // indirect argument
      {1u << 8, 0x4},    // render target
      {1u << 9, 0x10},   // depth attachment
      {1u << 0, 0},      // common
  }};
  u32 s = 0;
  for (const auto& [bit, legacy] : kMap)
    if ((state & bit) != 0) s |= legacy;
  return s;
}

std::optional<u32> title_version(const u8* desc) noexcept {
  ffx::Header header;
  std::memcpy(&header, desc, sizeof header);
  const ffx::Header* next = header.next;
  // (The title chains two: its console backend's and the version.)
  for (int k = 0; k < 8; ++k) {
    if (next == nullptr) return std::nullopt;
    ffx::Header h;
    std::memcpy(&h, next, sizeof h);
    if (h.kind == ffx::kCreateUpscaleVersion) {
      UpscaleVersion v;
      std::memcpy(&v, next, sizeof v);
      return v.version;
    }
    next = h.next;
  }
  return std::nullopt;
}

void __cdecl message(u32 kind, const char16_t* text) {
  static std::atomic<u64> said{0};
  if (text == nullptr || said.fetch_add(1, std::memory_order_relaxed) >= 50) return;
  usize len = 0;
  while (text[len] != 0) ++len;
  while (len > 0 && white_space(text[len - 1])) --len;
  say(2, std::format("upscaler: the FidelityFX runtime says: {} kind={}", utf8_lossy(text, len),
                     kind == 0 ? "error" : "warning"));
}

Counts counts() noexcept {
  return {g_created.load(std::memory_order_relaxed),   g_destroyed.load(std::memory_order_relaxed),
          g_refused.load(std::memory_order_relaxed),   g_evaluated.load(std::memory_order_relaxed),
          g_failed.load(std::memory_order_relaxed),    g_skipped.load(std::memory_order_relaxed)};
}

void reset_for_tests() {
  {
    std::lock_guard held(g_once_lock);
    g_without_auto_exposure.reset();
    g_pre_exposure.reset();
    for (auto& p : g_prepared) p.reset();
  }
  for (usize i = 0; i < 2; ++i) {
    std::lock_guard held(g_running_lock[i]);
    g_running[i].reset();
  }
}

}  // namespace detail

}  // namespace larp::gpu::fsr
