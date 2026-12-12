// draw.rs's State::bind (gpu-draw-8b) with the layer's modules. See
// draw_bind.h.
#include "larp/gpu/draw_bind.h"

#include <format>
#include <mutex>
#include <span>
#include <string>
#include <string_view>

#include "larp/core/log.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/draw_heap.h"
#include "larp/gpu/draw_ready.h"
#include "larp/gpu/draw_roots.h"
#include "larp/gpu/draw_tables.h"
#include "larp/gpu/list.h"
#include "larp/gpu/pipeline.h"

namespace larp::gpu::draw {

namespace {

constexpr const char* kModule = "larp_gpu::draw";

// The Rust's `once!`: said the first time only, per call site.
void warn_once(std::once_flag& flag, const std::string& text) {
  std::call_once(flag, [&] { log_text(Level::Warn, kModule, text); });
}

// The asks of bind, of the layer's modules and the hooks of those not
// ported yet (host.rs's HostList, rt.rs, cardzones.rs).
struct BindReal {
  using Heap = ID3D12DescriptorHeap*;
  const DrawHooks& h = draw_hooks();

  static descriptor::host::MemoScope memo_scope(const HostList* list) {
    return descriptor::host::memo_scope(reinterpret_cast<usize>(list));
  }
  bool pass_state_left(const HostList* list) const {
    return h.host_list_pass_state_left != nullptr && h.host_list_pass_state_left(list);
  }
  bool draws_by_pipeline() const { return h.cardzones_draws_by_pipeline != nullptr && h.cardzones_draws_by_pipeline(); }
  template <class F>
  void mark(const HostList* list, u64 what, F&& name) const {
    if (h.cardzones_mark == nullptr) return;
    using Fn = std::remove_reference_t<F>;
    h.cardzones_mark(list, what, [](const void* c) -> std::string { return (*static_cast<const Fn*>(c))(); }, &name);
  }
  std::string pipeline_name(const pipeline::HostPipeline& p) const {
    return h.cardzones_pipeline != nullptr ? h.cardzones_pipeline(p) : p.name;
  }
  template <class T>
  static usize id(T* object) noexcept {
    return reinterpret_cast<usize>(object);
  }
  static void cast_use_clear() noexcept { cast_use().clear(); }
  static std::optional<Heap> heap_host(usize heap) {
    const descriptor::host::HostHeap* host = descriptor::host_heap(descriptor::heap_of(reinterpret_cast<object::This>(heap)));
    if (host == nullptr) return std::nullopt;
    return host->heap();
  }
  // HostList::keep holds any host object (the Rust's keep takes an
  // Interface and holds it as an IUnknown).
  template <class T>
  static void keep(const HostList* list, T* object) {
    if (const auto f = list::list_hooks().host_list_keep) f(list, reinterpret_cast<ID3D12Resource*>(object));
  }
  void descriptor_heaps(const HostList* list, std::span<const Heap> heaps) const {
    if (h.descriptor_heaps != nullptr) h.descriptor_heaps(list, heaps);
  }
  void root_signature(const HostList* list, bool compute, ID3D12RootSignature* root) const {
    if (h.root_signature != nullptr) h.root_signature(list, compute, root);
  }
  void pipeline_state(const HostList* list, ID3D12PipelineState* pso) const {
    if (h.pipeline_state != nullptr) h.pipeline_state(list, pso);
  }
  void used_pipeline(const HostList* list, const std::string& name) const {
    if (h.host_list_used_pipeline != nullptr) h.host_list_used_pipeline(list, name);
  }
  void walks_bound(const std::string& hash) const {
    if (h.rt_walks_bound != nullptr) h.rt_walks_bound(hash);
  }
  bool heap_structures(const HostList* list, const std::string& hash) const {
    return h.rt_heap_structures != nullptr && h.rt_heap_structures(list, hash);
  }
  void walks_unbuilt(const std::string& hash) const {
    if (h.rt_walks_unbuilt != nullptr) h.rt_walks_unbuilt(hash);
  }
  static void set_stores(bool value) noexcept { stores() = value; }
  static std::optional<u64> table_lists(State& st, const HostList* list, const pipeline::Translated& t,
                                        const pipeline::Plan& plan, bool compute,
                                        std::vector<std::pair<u8, u32>>& made) {
    return draw::table_lists(st, list, t, plan, compute, made);
  }
  static void sampler_tables(const State& st, const HostList* list, std::span<const shader::UsedResource> used,
                             bool compute) {
    draw::sampler_tables(st, list, used, compute);
  }
  static std::optional<TableRoot> table_root(State& st, const HostList* list, bool compute,
                                             const shader::resource::TableCbv& view,
                                             std::span<const std::pair<u8, u32>> made) {
    const auto& slots = st.table_slots[compute ? 1 : 0];
    if (view.slot < slots.size() && std::ranges::any_of(made, [&](auto m) { return m.first == view.slot; })) {
      const auto& d = slots[view.slot].described;
      const At at = d.kind == Described::Kind::Persistent ? At{true, static_cast<u32>(d.value)} : At{false, view.slot};
      const Built& b = built_ref(st, compute, at);
      const u32 k = view.dword / 8;
      if (const auto it = b.constants.find(k); it != b.constants.end() && k < b.words.size())
        return draw::root_view(list, b.words[k], it->second, view);
    }
    // Null view or an entry beyond the table.
    return draw::root_view(list, 0, TableConstants{}, view);
  }
  static u32 view_bias(State& st, bool compute, u8 slot) {
    return draw::view_bias(st.roots_ref(compute), st.upload_blocks, slot,
                           [&](u64 address) { return st.memo.find(address, 1, Asker::ViewBias); });
  }
  std::optional<std::pair<u64, u64>> rt_structure(const HostList* list, std::optional<u64> title,
                                                  const std::string& hash, u32 view) const {
    return h.rt_structure != nullptr ? h.rt_structure(list, title, hash, view) : std::nullopt;
  }
  static std::optional<u64> heap_buffers(State& st, const HostList* list) { return draw::heap_buffers(st, list); }
  static std::optional<u64> view_shifts(State& st, const HostList* list) { return draw::view_shifts(st, list); }
  static bool root_srv_at(State& st, const HostList* list, std::optional<u64> gpu, u32 param, bool compute) {
    return draw::root_srv_at(st.sent, list, gpu, param, compute);
  }
  static std::optional<u64> root_srv(State& st, const HostList* list, u64 address, u64 size, bool biased) {
    return draw::root_srv(st, list, address, size, biased);
  }
  static std::optional<u64> root_view(State& st, const HostList* list, u64 address, u64 size) {
    return draw::root_view(list, st.memo, address, size);
  }
  std::optional<u64> rt_pool() const { return h.rt_pool != nullptr ? h.rt_pool() : std::nullopt; }
  std::optional<u64> rt_counters() const { return h.rt_counters != nullptr ? h.rt_counters() : std::nullopt; }
  static bool root_uav(State& st, const HostList* list, std::optional<u64> address, u32 param, bool compute,
                       bool writes) {
    return draw::root_uav(st, list, address, param, compute, writes);
  }
  static void once_lists() {
    static std::once_flag flag;
    warn_once(flag,
              "draw: dropped, its tables' lists could not be made (a table nothing described, no scratch memory or "
              "no free slot)");
  }
  static void once_memory() {
    static std::once_flag flag;
    warn_once(flag, "draw: dropped, its shader reads title memory by address and no view heap holds its views");
  }
  static void once_strides() {
    static std::once_flag flag;
    warn_once(flag, "view heap: a shader picks buffers from one that is not set");
  }
  static void once_shifts() {
    static std::once_flag flag;
    warn_once(flag, "view heap: a shader reads buffers through one that is not set");
  }
  static void once_unset_read(u8 slot) {
    static std::once_flag flag;
    warn_once(flag, std::format("root view: a shader reads one the title did not set slot={}", slot));
  }
  static void once_positions(u8 slot) {
    static std::once_flag flag;
    warn_once(flag, std::format("dispatch: dropped, its shader reads positions the host side does not have (or its "
                                "structure view is not bound) slot={}",
                                slot));
  }
  static void once_unset_write(u8 slot) {
    static std::once_flag flag;
    warn_once(flag, std::format("root view: a shader writes through one the title did not set slot={}", slot));
  }
};

}  // namespace

bool bind(State& state, const HostList* list, const pipeline::HostPipeline& p, bool compute) {
  BindReal a;
  return bind_by(a, state, list, p, compute);
}

}  // namespace larp::gpu::draw
