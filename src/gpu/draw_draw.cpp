// draw.rs's State::draw and State::draw_indexed (gpu-draw-9a) with the
// layer's modules. See draw_draw.h.
#include "larp/gpu/draw_draw.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <type_traits>

#include "larp/core/log.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/dxgi.h"
#include "larp/gpu/hud_layout.h"
#include "larp/gpu/hudless.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/resource.h"

namespace larp::gpu::draw {

namespace {

constexpr const char* kModule = "larp_gpu::draw";

object::This as_this(usize p) noexcept { return reinterpret_cast<object::This>(p); }

// The asks of draw and draw_indexed: the layer's modules, and the hooks of
// the commands and of those not ported yet (host.rs's read_into, the
// expansion of rectangles until gpu-draw-9b).
struct DrawReal {
  const DrawHooks& h = draw_hooks();

  static const pipeline::HostPipeline* host_pipeline(usize p) { return pipeline::host_pipeline(as_this(p)); }
  static bool hudless_wanted() { return hudless::wanted(); }
  static void before_target_draw(const HostList* list, usize target, const pipeline::HostPipeline& p,
                                 bool triangle) {
    hudless::before_target_draw(list, as_this(target), p, triangle);
  }
  bool rectangles(const State& st, const HostList* list, u32 count, u32 first) const {
    return h.rectangles != nullptr && h.rectangles(st, list, count, first);
  }
  template <class F>
  void note_program(const HostList* list, F&& what) const {
    if (h.host_list_note_program == nullptr) return;
    using Fn = std::remove_reference_t<F>;
    h.host_list_note_program(list, [](const void* c) -> std::string { return (*static_cast<const Fn*>(c))(); },
                             &what);
  }
  static bool hud_layout_active() { return hud_layout::active(); }
  static std::shared_ptr<resource::HostTexture> host_copy_made(usize t) { return resource::host_copy_made(as_this(t)); }
  std::array<u64, 3> texture_desc(const resource::HostTexture& t) const {
    if (h.texture_desc == nullptr) return {};
    return h.texture_desc(t.texture);
  }
  static std::optional<descriptor::View> view(u64 handle) { return descriptor::view(handle); }
  bool read_into(u64 from, std::span<u8> into) const {
    return h.host_read_into != nullptr && h.host_read_into(from, into);
  }
  // hud_layout's Viewport and the list's are both D3D12_VIEWPORT.
  static std::optional<Viewport> hud_layout_viewport(const Viewport& v, bool minimap) {
    const hud_layout::Viewport in{v.x, v.y, v.width, v.height, v.min_depth, v.max_depth};
    const std::optional<hud_layout::Viewport> out = hud_layout::viewport(in, minimap);
    if (!out) return std::nullopt;
    return Viewport{out->top_left_x, out->top_left_y, out->width, out->height, out->min_depth, out->max_depth};
  }
  static std::optional<std::pair<u32, u32>> native_output() { return dxgi::native_output(); }
  static void once_frontend() {
    static std::once_flag flag;
    std::call_once(flag,
                   [] { log_text(Level::Info, kModule, "the frontend's legacy 4K projection drawn on the 1440p target"); });
  }
  static void once_indexed_rects() {
    static std::once_flag flag;
    std::call_once(flag, [] { log_text(Level::Warn, kModule, "rectangles: indexed ones not drawn"); });
  }
  static void viewports(const HostList* list, std::span<const Viewport> v) { draw::viewports(list, v); }
  static void scissors(const HostList* list, std::span<const Rect> r) { draw::scissors(list, r); }
  void draw_instanced(const HostList* list, u32 count, u32 instances, u32 from, u32 first_instance) const {
    if (h.draw_instanced != nullptr) h.draw_instanced(list, count, instances, from, first_instance);
  }
  void draw_indexed_instanced(const HostList* list, u32 count, u32 instances, u32 first, i32 base,
                              u32 first_instance) const {
    if (h.draw_indexed_instanced != nullptr) h.draw_indexed_instanced(list, count, instances, first, base, first_instance);
  }
  static void drawn() noexcept { counters::drawn.fetch_add(1, std::memory_order_relaxed); }
  static void dropped() noexcept { counters::dropped.fetch_add(1, std::memory_order_relaxed); }
  static void queried(const State& st, const HostList* list, bool ran) { draw::queried(st, list, ran); }
};

}  // namespace

void draw(State& state, const HostList* list, u32 vertices, u32 instances, u32 first, u32 first_instance) {
  DrawReal a;
  draw_by(a, state, list, vertices, instances, first, first_instance);
}

void draw_indexed(State& state, const HostList* list, u32 indices, u32 instances, u32 first, i32 base,
                  u32 first_instance) {
  DrawReal a;
  draw_indexed_by(a, state, list, indices, instances, first, base, first_instance);
}

}  // namespace larp::gpu::draw
