// fsrfg.rs (rel-src 06c7b857), whole: see gpu/fsrfg.h. The runtime's calls go through ffx (or FsrfgCalls' entries).
#include "larp/gpu/fsrfg.h"

#include <format>
#include <mutex>

#include "larp/core/log.h"

namespace larp::gpu::fsrfg {

namespace {

constexpr std::string_view kModule = "larp_gpu::fsrfg";
// DXGI_FORMAT_R16G16B16A16_FLOAT.
constexpr i32 kHalfFloat = 10;

std::mutex g_calls_lock;
FsrfgCalls g_calls;

const FsrfgCalls& calls() { return g_calls; }

void say(int level, const std::string& text) {
  if (calls().log) {
    calls().log(level, text);
    return;
  }
  const Level l = level >= 3 ? Level::Error : level == 2 ? Level::Warn : level == 1 ? Level::Info : Level::Debug;
  log_text(l, kModule, text);
}

const ffx::Api* api_of(ffx::Library library) { return calls().api ? calls().api(library) : ffx::api(library); }

ffx::Resource resource_of(ID3D12Resource* texture, u32 state) {
  return calls().resource ? calls().resource(texture, state) : ffx::resource(texture, state);
}

// The swap chain's colour space is left at DXGI's default, which for a half-float picture is linear scRGB: the one
// picture format of ours that is high dynamic range.
bool hdr(i32 picture) noexcept { return picture == kHalfFloat; }

ffx::Header header(u64 kind) noexcept { return ffx::Header{kind, nullptr}; }

}  // namespace

const FsrfgCalls& fsrfg_calls() noexcept { return g_calls; }

void set_fsrfg_calls(const FsrfgCalls& c) noexcept {
  const std::lock_guard guard(g_calls_lock);
  g_calls = c;
}

u32 flags(bool depth_inverted, bool vectors_jittered, bool vectors_at_output, i32 picture) noexcept {
  u32 f = 0;
  const std::array<std::pair<bool, u32>, 4> each{{{depth_inverted, kDepthInverted},
                                                  {vectors_jittered, kMotionVectorsJittered},
                                                  {vectors_at_output, kMotionVectorsAtOutput},
                                                  {hdr(picture), kHighDynamicRange}}};
  for (const auto& [on, flag] : each) {
    if (on) f |= flag;
  }
  return f;
}

// The runtime's context: destroyed with the last copy of its Context.
struct Context::Handle {
  ffx::Library library = ffx::Library::Amd;
  ffx::Context handle = nullptr;
  std::atomic<u64> next{0};
  Handle(ffx::Library l, ffx::Context h) : library(l), handle(h) {}
  Handle(const Handle&) = delete;
  Handle& operator=(const Handle&) = delete;
  ~Handle() {
    const ffx::Api* const api = api_of(library);
    if (api == nullptr) return;
    // Every list of ours that named the context has run (as for NGX's feature, dlssfg). The SDK's shutdown
    // configures the context off first to flush its replacement swap chain's work, which there is none of here.
    const u32 result = api->destroy(&handle, nullptr);
    if (result != ffx::kOk) {
      say(2, std::format("frame generation: the context could not be destroyed result={} generator={}", result,
                         ffx::name(library)));
    }
  }
};

ffx::Library Context::library() const noexcept { return handle_->library; }

u64 Context::next_frame() const noexcept { return handle_->next.load(std::memory_order_relaxed); }

std::expected<Context, std::string> Context::make(ffx::Library library, std::array<u32, 2> size, i32 format,
                                                   std::array<u32, 2> render, u32 flags) {
  const ffx::Api* const api = api_of(library);
  if (api == nullptr) return std::unexpected(std::string("no FidelityFX runtime"));
  std::optional<ffx::BackendDx12> backend = calls().backend ? calls().backend() : ffx::backend();
  if (!backend) return std::unexpected(std::string("no host device"));
  detail::CreateVersion version;
  version.header = ffx::Header{ffx::kCreateFramegenerationVersion, &backend->header};
  version.version = kHeadersVersion;
  detail::CreateDesc desc;
  desc.header = ffx::Header{ffx::kCreateFramegeneration, &version.header};
  desc.flags = flags;
  desc.display = size;
  desc.max_render = render;
  desc.format = ffx::surface_format(static_cast<u32>(format));
  ffx::Context handle = nullptr;
  // A chain of descriptions that live until the call returns; no allocation callbacks.
  const u32 result = api->create(&handle, &desc.header, nullptr);
  if (result != ffx::kOk || handle == nullptr) {
    return std::unexpected(std::format("the context could not be made (FidelityFX {})", result));
  }
  // (DittoSR's own context answers no version query.)
  std::optional<std::string> named =
      calls().provider ? calls().provider(library, &handle) : ffx::provider(library, &handle);
  std::string provider = named ? std::move(*named) : std::string(library == ffx::Library::Amd ? "?" : "DittoSR");
  detail::MemoryUsage usage;
  detail::MemoryQuery query;
  query.header = header(ffx::kQueryFramegenerationGpuMemoryUsage);
  query.usage = &usage;
  // A context the runtime made; it writes the usage.
  const u64 memory = api->query(&handle, &query.header) == ffx::kOk ? usage.total : 0;
  Context made;
  made.handle_ = std::make_shared<Handle>(library, handle);
  made.provider = std::move(provider);
  made.memory = memory;
  return made;
}

std::expected<void, std::string> Context::generate(ID3D12GraphicsCommandList* list, const Frame& f) const {
  const ffx::Api* const api = api_of(handle_->library);
  if (api == nullptr) return std::unexpected(std::string("no FidelityFX runtime"));
  const u64 frame = handle_->next.fetch_add(1, std::memory_order_relaxed);
  const std::array<i32, 4> rect{0, 0, static_cast<i32>(f.size[0]), static_cast<i32>(f.size[1])};
  ffx::Context handle = handle_->handle;
  detail::Configure configure;
  configure.header = header(ffx::kConfigureFramegeneration);
  configure.swap_chain = f.swap_chain;
  configure.enabled = true;
  configure.allow_async = false;
  configure.hudless = f.hudless != nullptr ? resource_of(f.hudless, ffx::kStateComputeRead) : ffx::Resource{};
  configure.flags = kNoSwapChain;
  configure.only_generated = false;
  configure.rect = rect;
  configure.frame = frame;
  // A context the runtime made and a description that lives until the call returns.
  u32 result = api->configure(&handle, &configure.header);
  if (result != ffx::kOk) return std::unexpected(std::format("configuring returned FidelityFX {}", result));
  detail::Prepare prepare;
  // DittoSR: the first preparation's fields, the start of this one (gpu/fsrfg.h).
  prepare.header = header(handle_->library == ffx::Library::Amd ? ffx::kDispatchFramegenerationPrepareV2
                                                                 : ffx::kDispatchFramegenerationPrepare);
  prepare.frame = frame;
  prepare.flags = kNoSwapChain;
  prepare.list = list;
  prepare.render = f.render;
  prepare.jitter = f.jitter;
  for (usize i = 0; i < 2; ++i) prepare.vectors_scale[i] = f.vectors_scale[i] == 0.0f ? 1.0f : f.vectors_scale[i];
  prepare.frame_ms = f.frame_ms;
  prepare.reset = f.reset;
  prepare.near_plane = f.planes[0];
  prepare.far_plane = f.planes[1];
  prepare.fov = f.fov;
  // As AMD's sample: the runtime's own unit.
  prepare.meters = 0.0f;
  prepare.depth = resource_of(f.depth, ffx::kStateComputeRead);
  prepare.vectors = resource_of(f.vectors, ffx::kStateComputeRead);
  prepare.position = f.position;
  prepare.up = f.up;
  prepare.right = f.right;
  prepare.forward = f.forward;
  // As above; an open list of ours and live textures.
  result = api->dispatch(&handle, &prepare.header);
  if (result != ffx::kOk) return std::unexpected(std::format("the preparation returned FidelityFX {}", result));
  std::array<ffx::Resource, 4> outputs{};
  outputs[0] = resource_of(f.output, ffx::kStateUnorderedAccess);
  const bool high = hdr(f.format);
  detail::Generate generate;
  generate.header = header(ffx::kDispatchFramegeneration);
  generate.list = list;
  generate.picture = resource_of(f.picture, ffx::kStateComputeRead);
  generate.outputs = outputs;
  generate.count = 1;
  generate.reset = f.reset;
  // scRGB's 1.0 is 80 nits: a range of 0 to 80 leaves its values as they are in the runtime's linear colour.
  generate.transfer = high ? kTransferScrgb : kTransferSrgb;
  generate.luminance = high ? std::array<f32, 2>{0.0f, 80.0f} : std::array<f32, 2>{0.0f, 0.0f};
  generate.rect = rect;
  generate.frame = frame;
  result = api->dispatch(&handle, &generate.header);
  if (result != ffx::kOk) return std::unexpected(std::format("the generation returned FidelityFX {}", result));
  return {};
}

}  // namespace larp::gpu::fsrfg
