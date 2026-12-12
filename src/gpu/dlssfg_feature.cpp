// dlssfg.rs (larp-gpu 06c7b857), part 3b: the generators' features, their making and NGX's evaluation. See dlssfg.h.
#include <algorithm>
#include <array>
#include <atomic>
#include <format>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/dlss.h"
#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/dlssfg.h"

namespace larp::gpu::dlssfg {

namespace {

constexpr std::string_view kModule = "larp_gpu::dlssfg";
// DXGI_FORMAT_R16G16B16A16_FLOAT: pictures in it are HDR.
constexpr i32 kFormatHdr = 10;

const DlssfgCalls& calls() { return dlssfg_calls(); }

void say(int level, const std::string& text) {
  if (calls().log) {
    calls().log(level, text);
    return;
  }
  const Level l = level >= 3 ? Level::Error : level == 2 ? Level::Warn : level == 1 ? Level::Info : Level::Debug;
  log_text(l, kModule, text);
}

// Since the start; by generator (FEATURES).
std::array<std::atomic<u64>, 4> g_features{};

const dlss::Ngx* ngx() { return calls().ngx ? calls().ngx() : nullptr; }
void unlock_providers() {
  if (calls().unlock_loaded_providers) calls().unlock_loaded_providers();
}
void release(ID3D12Resource* r) {
  if (r != nullptr && calls().release) calls().release(r);
}
void release_object(void* o) {
  if (o != nullptr && calls().release_object) calls().release_object(o);
}
// What the feature takes of the card is in no pool of the account: the system's figures around its making say it.
void memory(const char* when) {
  if (calls().log_video_memory) calls().log_video_memory(when);
}

std::string picture_text(const PictureKey& p) { return std::format("{}x{} format {}", p.width, p.height, p.format); }
std::string render_text(const std::array<u32, 2>& r) { return std::format("{}x{}", r[0], r[1]); }

}  // namespace

// ---- OwnList, Pictures, NgxFeature: what each lets go, in the Rust's field order.

OwnList::OwnList(OwnList&& o) noexcept
    : allocator(std::exchange(o.allocator, nullptr)),
      list(std::exchange(o.list, nullptr)),
      sent(o.sent),
      zones(std::move(o.zones)) {}

OwnList& OwnList::operator=(OwnList&& o) noexcept {
  if (this != &o) {
    release_object(allocator);
    release_object(list);
    allocator = std::exchange(o.allocator, nullptr);
    list = std::exchange(o.list, nullptr);
    sent = o.sent;
    zones = std::move(o.zones);
  }
  return *this;
}

OwnList::~OwnList() {
  release_object(allocator);
  release_object(list);
}

Pictures::Pictures(Pictures&& o) noexcept
    : kept(std::exchange(o.kept, nullptr)),
      generated(std::move(o.generated)),
      over(std::move(o.over)),
      made_for(o.made_for),
      over_for(std::move(o.over_for)) {
  o.generated.clear();
  o.over.clear();
}

Pictures& Pictures::operator=(Pictures&& o) noexcept {
  if (this != &o) {
    let_go();
    kept = std::exchange(o.kept, nullptr);
    generated = std::move(o.generated);
    over = std::move(o.over);
    made_for = o.made_for;
    over_for = std::move(o.over_for);
    o.generated.clear();
    o.over.clear();
  }
  return *this;
}

Pictures::~Pictures() { let_go(); }

void Pictures::let_go() noexcept {
  release(std::exchange(kept, nullptr));
  for (ID3D12Resource* g : generated) release(g);
  generated.clear();
  for (const std::pair<ID3D12Resource*, i32>& o : over) release(o.first);
  over.clear();
}

NgxFeature::NgxFeature(usize handle_, usize params_) noexcept : handle(handle_), params(params_), owned_(true) {}

NgxFeature::NgxFeature(NgxFeature&& o) noexcept
    : handle(std::exchange(o.handle, 0)), params(std::exchange(o.params, 0)), owned_(std::exchange(o.owned_, false)) {}

NgxFeature& NgxFeature::operator=(NgxFeature&& o) noexcept {
  if (this != &o) {
    let_go();
    handle = std::exchange(o.handle, 0);
    params = std::exchange(o.params, 0);
    owned_ = std::exchange(o.owned_, false);
  }
  return *this;
}

NgxFeature::~NgxFeature() { let_go(); }

// The Rust's Drop: a handle and a map from the core; every list of ours that evaluated the feature has run.
void NgxFeature::let_go() noexcept {
  if (!std::exchange(owned_, false)) return;
  const dlss::Ngx* n = ngx();
  if (n == nullptr) return;
  const std::unique_lock<std::mutex> held = dlss::lock();
  const u32 result = n->release(reinterpret_cast<void*>(handle));
  if (!dlss::succeeded(result)) {
    say(2, std::format("DLSS frame generation: the feature could not be released result={}", dlss::result_text(result)));
  }
  (void)n->destroy(reinterpret_cast<dlss::Params*>(params));
}

// ---- make_feature, make_ngx (dlssfg.rs 1536-1655).

std::optional<Feature> make_feature(ID3D12GraphicsCommandList* list, const Made& made) {
  const PictureKey picture = made.picture;
  const std::array<u32, 2> render = made.render;
  memory("right before the frame generation feature is made");
  std::optional<Of> of;
  const Generator generator = made.generator;
  switch (generator) {
    case Generator::Dlss: {
      std::optional<NgxFeature> f = make_ngx(list, picture, render);
      if (f) of.emplace(std::in_place_index<0>, std::move(*f));
      break;
    }
    case Generator::Fsr:
    case Generator::Ditto: {
      const std::array<u32, 2> size{picture.width, picture.height};
      std::expected<fsrfg::Context, std::string> c =
          calls().fsrfg_make ? calls().fsrfg_make(library(generator), size, picture.format, render, made.flags)
                             : fsrfg::Context::make(library(generator), size, picture.format, render, made.flags);
      if (c) {
        of.emplace(std::in_place_index<1>, std::move(*c));
      } else {
        say(3, std::format("{} frame generation: {}; the title's frames are presented as they are picture={} render={} "
                           "flags={:#x}",
                           name(generator), c.error(), picture_text(picture), render_text(render), made.flags));
      }
      break;
    }
    case Generator::Mvfg: {
      const std::array<u32, 2> size{picture.width, picture.height};
      std::expected<mvfg::Context, std::string> c =
          calls().mvfg_make ? calls().mvfg_make(size, picture.format, render)
                            : mvfg::Context::make(size, picture.format, render);
      if (c) {
        of.emplace(std::in_place_index<2>, std::move(*c));
      } else {
        say(3, std::format("MVFG frame generation: {}; the title's frames are presented as they are picture={} render={}",
                           c.error(), picture_text(picture), render_text(render)));
      }
      break;
    }
  }
  memory("right after the frame generation feature is made");
  if (!of) return std::nullopt;
  g_features[index(generator)].fetch_add(1, std::memory_order_relaxed);
  if (of->index() == 0) {
    say(1, std::format("DLSS frame generation: feature made picture={} render={} generated_each={}", picture_text(picture),
                       render_text(render), generated_each()));
  } else if (of->index() == 1) {
    const fsrfg::Context& context = std::get<1>(*of);
    if (generator == Generator::Fsr) {
      detail::State& s = detail::state();
      const std::lock_guard<std::mutex> g(s.fsr_runs_lock);
      s.fsr_runs = context.provider;
    }
    say(1, std::format("{} frame generation: context made picture={} render={} flags={:#x} version={} card_memory_mb={}",
                       name(generator), picture_text(picture), render_text(render), made.flags, context.provider,
                       context.memory / (u64{1} << 20)));
  } else {
    const mvfg::Context& context = std::get<2>(*of);
    say(1, std::format("MVFG frame generation: context made picture={} render={} card_memory_mb={} generated_each={}",
                       picture_text(picture), render_text(render), context.memory / (u64{1} << 20), generated_each()));
  }
  return Feature{std::move(*of), made};
}

std::optional<NgxFeature> make_ngx(ID3D12GraphicsCommandList* list, PictureKey picture, std::array<u32, 2> render) {
  const dlss::Ngx* n = ngx();
  if (n == nullptr) return std::nullopt;
  const std::unique_lock<std::mutex> held = dlss::lock();
  dlss::Params* params = nullptr;
  u32 result = n->allocate(&params);
  if (!dlss::succeeded(result) || params == nullptr) {
    say(3, std::format("DLSS frame generation: no parameter map result={}", dlss::result_text(result)));
    return std::nullopt;
  }
  const dlss::Map map{params, n->layout};
  map.set_u32("CreationNodeMask", 1);
  map.set_u32("VisibilityNodeMask", 1);
  map.set_u32("Width", picture.width);
  map.set_u32("Height", picture.height);
  map.set_u32("DLSSG.BackbufferFormat", static_cast<u32>(picture.format));
  map.set_u32("DLSSG.InternalWidth", render[0]);
  map.set_u32("DLSSG.InternalHeight", render[1]);
  map.set_u32("DLSSG.DynamicResolution", 0);
  unlock_providers();
  void* handle = nullptr;
  result = n->create(list, kNgxFeatureFrameGeneration, params, &handle);
  unlock_providers();
  if (!dlss::succeeded(result) || handle == nullptr) {
    (void)n->destroy(params);
    say(3, std::format("DLSS frame generation: the feature could not be made; the title's frames are presented as they "
                       "are result={} picture={} render={}",
                       dlss::result_text(result), picture_text(picture), render_text(render)));
    return std::nullopt;
  }
  return NgxFeature(reinterpret_cast<usize>(handle), reinterpret_cast<usize>(params));
}

// ---- evaluate (dlssfg.rs 1671-1748).

u32 evaluate(ID3D12GraphicsCommandList* list, const Evaluation& e, u32 index) {
  const dlss::Ngx* n = ngx();
  if (n == nullptr) return 0xBAD0'0000u;
  const dlss::Map map{reinterpret_cast<dlss::Params*>(e.feature->params), n->layout};
  const Inputs& inputs = *e.inputs;
  const View& view = *e.view;
  const F4 to_clip = single(view.to_clip);
  const F4 from_clip = single(view.from_clip);
  const F4 identity = single(M4{{{1.0, 0.0, 0.0, 0.0}, {0.0, 1.0, 0.0, 0.0}, {0.0, 0.0, 1.0, 0.0}, {0.0, 0.0, 0.0, 1.0}}});
  const std::array<std::array<f32, 3>, 4> axes = view.axes();
  const std::array<f32, 3>& right = axes[0];
  const std::array<f32, 3>& up = axes[1];
  const std::array<f32, 3>& forward = axes[2];
  const std::array<f32, 3>& at = axes[3];
  const f32 width = static_cast<f32>(std::max(inputs.render[0], 1u));
  const f32 height = static_cast<f32>(std::max(inputs.render[1], 1u));
  const auto scale = [](f32 v) { return v == 0.0f ? 1.0f : v; };
  const std::unique_lock<std::mutex> held = dlss::lock();
  map.set_resource("DLSSG.Backbuffer", e.pictures->kept);
  map.set_resource("DLSSG.MVecs", inputs.copies->vectors);
  map.set_resource("DLSSG.Depth", inputs.copies->depth);
  map.set_resource("DLSSG.HUDLess", e.hudless);
  map.set_resource("DLSSG.UI", nullptr);
  map.set_resource("DLSSG.UIAlpha", nullptr);
  map.set_resource("DLSSG.BidirectionalDistortionField", nullptr);
  map.set_resource("DLSSG.OutputInterpolated", e.pictures->generated[index - 1]);
  map.set_resource("DLSSG.OutputReal", nullptr);
  map.set_resource("DLSSG.OutputDisableInterpolation", nullptr);
  map.set_u32("DLSSG.MultiFrameCount", e.count);
  map.set_u32("DLSSG.MultiFrameIndex", index);
  map.set_pointer("DLSSG.CameraViewToClip", to_clip.data());
  map.set_pointer("DLSSG.ClipToCameraView", from_clip.data());
  map.set_pointer("DLSSG.ClipToLensClip", identity.data());
  map.set_pointer("DLSSG.ClipToPrevClip", e.clip_to_earlier.data());
  map.set_pointer("DLSSG.PrevClipToClip", e.earlier_to_clip.data());
  // The upscaler's jitter is in render pixels; in clip space as the title gives it to its shaders: twice it, with y
  // down, over the size.
  map.set_f32("DLSSG.JitterOffsetX", 2.0f * inputs.jitter[0] / width);
  map.set_f32("DLSSG.JitterOffsetY", -2.0f * inputs.jitter[1] / height);
  map.set_f32("DLSSG.MvecScaleX", scale(inputs.vectors_scale[0]));
  map.set_f32("DLSSG.MvecScaleY", scale(inputs.vectors_scale[1]));
  map.set_f32("DLSSG.CameraPinholeOffsetX", 0.0f);
  map.set_f32("DLSSG.CameraPinholeOffsetY", 0.0f);
  const std::array<std::pair<std::array<const char*, 3>, const std::array<f32, 3>*>, 4> vectors{{
      {{"DLSSG.CameraPosX", "DLSSG.CameraPosY", "DLSSG.CameraPosZ"}, &at},
      {{"DLSSG.CameraUpX", "DLSSG.CameraUpY", "DLSSG.CameraUpZ"}, &up},
      {{"DLSSG.CameraRightX", "DLSSG.CameraRightY", "DLSSG.CameraRightZ"}, &right},
      {{"DLSSG.CameraFwdX", "DLSSG.CameraFwdY", "DLSSG.CameraFwdZ"}, &forward},
  }};
  for (const auto& [names, v] : vectors) {
    for (usize i = 0; i < 3; ++i) map.set_f32(names[i], (*v)[i]);
  }
  map.set_f32("DLSSG.CameraNear", view.near_plane);
  map.set_f32("DLSSG.CameraFar", view.far_plane);
  map.set_f32("DLSSG.CameraFOV", view.fov);
  map.set_f32("DLSSG.CameraAspectRatio", view.aspect);
  map.set_u32("DLSSG.ColorBuffersHDR", e.pictures->made_for.format == kFormatHdr ? 1u : 0u);
  map.set_u32("DLSSG.DepthInverted", inputs.depth_inverted ? 1u : 0u);
  map.set_u32("DLSSG.CameraMotionIncluded", 1);
  map.set_u32("DLSSG.Reset", e.reset && index == 1 ? 1u : 0u);
  map.set_u32("DLSSG.NotRenderingGameFrames", 0);
  map.set_u32("DLSSG.OrthoProjection", 0);
  map.set_u32("DLSSG.MvecDilated", 0);
  map.set_u32("DLSSG.MvecJittered", inputs.vectors_jittered ? 1u : 0u);
  map.set_u32("DLSSG.MenuDetectionEnabled", 0);
  // The title's textures may be larger than the part a frame uses.
  const std::array<std::pair<std::array<const char*, 4>, std::array<u32, 2>>, 2> subrects{{
      {{"DLSSG.MVecsSubrectBaseX", "DLSSG.MVecsSubrectBaseY", "DLSSG.MVecsSubrectWidth", "DLSSG.MVecsSubrectHeight"},
       inputs.vectors_size},
      {{"DLSSG.DepthSubrectBaseX", "DLSSG.DepthSubrectBaseY", "DLSSG.DepthSubrectWidth", "DLSSG.DepthSubrectHeight"},
       inputs.render},
  }};
  for (const auto& [names, used] : subrects) {
    map.set_u32(names[0], 0);
    map.set_u32(names[1], 0);
    map.set_u32(names[2], used[0]);
    map.set_u32(names[3], used[1]);
  }
  // An open list of ours, a live feature and its map; the matrices the map points to live until the call returns.
  return n->evaluate(list, reinterpret_cast<const void*>(e.feature->handle), map.params, nullptr);
}

u64 features_made(Generator g) noexcept { return g_features[index(g)].load(std::memory_order_relaxed); }

namespace detail {
void reset_features_for_tests() noexcept {
  for (std::atomic<u64>& f : g_features) f.store(0, std::memory_order_relaxed);
}
}  // namespace detail

}  // namespace larp::gpu::dlssfg
