// draw.rs's State::rectangles (gpu-draw-9b) with the layer's modules. See
// draw_rects.h.
#include "larp/gpu/draw_rects.h"

#include <array>
#include <format>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

#include "larp/core/log.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/regions.h"

namespace larp::gpu::draw {

namespace {

constexpr const char* kModule = "larp_gpu::draw";

// watch::title_memory_reading's guard: held to the end of the read.
class Reading {
 public:
  Reading(const DrawHooks& h, usize at, usize len) noexcept : h_(h), at_(at), len_(len) {
    if (h_.title_memory_reading != nullptr) h_.title_memory_reading(at_, len_);
  }
  ~Reading() {
    if (h_.title_memory_read_done != nullptr) h_.title_memory_read_done(at_, len_);
  }
  Reading(const Reading&) = delete;
  Reading& operator=(const Reading&) = delete;

 private:
  const DrawHooks& h_;
  usize at_;
  usize len_;
};

// The asks of State::rectangles: the layer's modules, and the hooks of the
// command and of those not ported yet. Copied into the deferred read: it
// holds the hooks' table (the process's one), nothing of the caller's.
struct RectsReal {
  const DrawHooks* h = &draw_hooks();

  static const pipeline::HostPipeline* host_pipeline(usize p) {
    return pipeline::host_pipeline(reinterpret_cast<object::This>(p));
  }
  static void once_rects(RectsOnce k, u32 slot) {
    static std::array<std::once_flag, 4> flags;
    std::call_once(flags[static_cast<usize>(k)], [&] {
      log_text(Level::Warn, kModule, std::format("{} slot={}", rects_once_text(k), slot));
    });
  }
  bool shadow_find(u64 at, u64 len) const { return h->shadow_find != nullptr && h->shadow_find(at, len) != nullptr; }
  static bool touches_owned(usize at, usize len) { return regions::touches_owned(at, len); }
  static void refused_rects(usize at, usize len) { regions::refused(regions::Refused::Rects, at, len); }
  std::optional<std::pair<u64, u8*>> scratch(const HostList* list, u64 len) const {
    if (h->host_list_scratch == nullptr) return std::nullopt;
    return h->host_list_scratch(list, len);
  }
  u64 pieces_readable(u64 at, u64 len) const {
    return h->pieces_readable_rects != nullptr ? h->pieces_readable_rects(at, len) : at;
  }
  bool pieces_holds(u64 at, u64 len) const { return h->pieces_holds != nullptr && h->pieces_holds(at, len); }
  void defer_host_read(const HostList* list, const u8* src, usize len, std::move_only_function<void()> read) const {
    if (h->host_list_defer_host_read != nullptr) {
      h->host_list_defer_host_read(list, src, len, std::move(read));
      return;
    }
    read();
  }
  void vertex_buffer_at(const HostList* list, u32 slot, const VertexView& view) const {
    if (h->vertex_buffer_at != nullptr) h->vertex_buffer_at(list, slot, view);
  }
  Reading title_memory_reading(usize at, usize len) const { return Reading(*h, at, len); }
  bool copy_known(const u8* src, u8* dst, usize len) const {
    return h->safecopy_copy_known != nullptr && h->safecopy_copy_known(src, dst, len);
  }
  void rects_gone() const {
    if (h->pieces_rects_gone != nullptr) h->pieces_rects_gone();
  }
};

}  // namespace

bool rectangles(const State& state, const HostList* list, u32 count, u32 first) {
  const RectsReal a;
  return rectangles_by(a, state, list, count, first);
}

}  // namespace larp::gpu::draw
