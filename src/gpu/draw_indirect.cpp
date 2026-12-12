// draw.rs's State::execute_indirect (gpu-draw-9c) with the layer's modules.
// See draw_indirect.h.
#include "larp/gpu/draw_indirect.h"

#include <atomic>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "larp/core/log.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/draw_bind.h"
#include "larp/gpu/draw_roots.h"
#include "larp/gpu/pipeline.h"

namespace larp::gpu::draw {

namespace {

constexpr const char* kModule = "larp_gpu::draw";

// An Ask (askwhy.rs): zero-sized outside diagnostics builds.
constexpr u32 kAsk = 0;

object::This as_this(usize p) noexcept { return reinterpret_cast<object::This>(p); }
void* as_list(const HostList* list) noexcept { return const_cast<void*>(static_cast<const void*>(list)); }

// The asks of execute_indirect: the layer's modules, and the hooks of the
// command and of indirect.rs (not ported yet).
struct IndirectReal {
  const DrawHooks& h = draw_hooks();

  static bool is_skipped(usize p) { return pipeline::is_skipped(as_this(p)); }
  static bool is_builder(usize p) { return pipeline::is_builder(as_this(p)); }
  static const pipeline::HostPipeline* host_pipeline(usize p) { return pipeline::host_pipeline(as_this(p)); }
  static void dispatched() noexcept { counters::dispatched.fetch_add(1, std::memory_order_relaxed); }
  static void drawn() noexcept { counters::drawn.fetch_add(1, std::memory_order_relaxed); }
  static void once_made_rects() {
    static std::once_flag flag;
    std::call_once(flag, [] {
      log_text(Level::Warn, kModule, "rectangles: indirect ones without vertex inputs drawn as their first triangle");
    });
  }
  static std::optional<HostRef> host_signature(u32 kind, u32 stride) {
    HostRef s = draw::host_signature(kind, stride);
    if (!s) return std::nullopt;
    return s;
  }
  static std::optional<std::pair<u32, u32>> group_base(const pipeline::HostPipeline& p) {
    return draw::group_base(p);
  }
  bool bounded(std::string_view hash) const { return h.indirect_bounded != nullptr && h.indirect_bounded(hash); }
  static void refresh(const ShadowRef& copy, const HostList* list, u64 address, u64 len) {
    shadow::Shadow::refresh(copy, as_list(list), address, len, kAsk);
  }
  std::optional<std::pair<HostRef, u64>> bound_split(const HostList* list, const HostRef& buffer, u64 offset) const {
    if (h.indirect_bound_split == nullptr) return std::nullopt;
    return h.indirect_bound_split(list, buffer, offset);
  }
  static bool bind(State& st, const HostList* list, const pipeline::HostPipeline& p, bool compute) {
    return draw::bind(st, list, p, compute);
  }
  template <class F>
  void note_program(const HostList* list, F&& what) const {
    if (h.host_list_note_program == nullptr) return;
    using Fn = std::remove_reference_t<F>;
    h.host_list_note_program(list, [](const void* c) -> std::string { return (*static_cast<const Fn*>(c))(); },
                             &what);
  }
  void compute_root_constant(const HostList* list, u32 param, u32 value, u32 dword) const {
    if (h.compute_root_constant != nullptr) h.compute_root_constant(list, param, value, dword);
  }
  void execute_indirect(const HostList* list, const HostRef& signature, u32 max, const HostRef& buffer, u64 at,
                        const HostRef* count, u64 count_offset) const {
    if (h.execute_indirect != nullptr) h.execute_indirect(list, signature, max, buffer, at, count, count_offset);
  }
};

}  // namespace

bool execute_indirect(State& state, const HostList* list, u32 kind, u32 stride, u32 max, u64 arguments,
                      std::optional<u64> count) {
  IndirectReal a;
  return execute_indirect_by(a, state, list, kind, stride, max, arguments, count);
}

}  // namespace larp::gpu::draw
