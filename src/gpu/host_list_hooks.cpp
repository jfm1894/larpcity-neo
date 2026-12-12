// host.rs's HostList in the tables that ask it (gpu-host-8c): fill_list_hooks() sets list.rs's, barriers.rs's,
// hudless.rs's and draw.rs's HostList entries from host_list.h's HostList, each table read first and its other
// entries kept; gpu-host-9a adds the scratch and uploads. Entries of the parts not ported yet (the Deferred, card
// constants, queries,
// first_use, defer_host_read; the list's making and drop) stay as they are.
#include "larp/gpu/barriers.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/hudless.h"
#include "larp/gpu/list.h"
#include "larp/gpu/shadow_copy.h"

namespace larp::gpu::host {

void fill_list_hooks() noexcept {
  using list::HostList;

  list::ListHooks l = list::list_hooks();
  l.host_list_mark_title = [](HostList* h) { h->mark_title(); };
  l.host_list_commands = [](const HostList* h) { return h->list; };
  l.host_list_open = [](const HostList* h) { h->open(); };
  l.host_list_close = [](const HostList* h) { h->close(); };
  l.host_list_reset = [](const HostList* h) { h->reset(); };
  l.host_list_release = [](const HostList* h) { h->release(); };
  l.host_list_untouched = [](const HostList* h) { return h->untouched(); };
  l.host_list_noted_barrier = [](const HostList* h) { h->noted_barrier(); };
  l.host_list_pix_set_marker = [](const HostList* h, std::string_view name) { h->pix_set_marker(name); };
  l.host_list_pix_begin_event = [](const HostList* h, std::string_view name) { h->pix_begin_event(name); };
  l.host_list_pix_end_event = [](const HostList* h) { h->pix_end_event(); };
  l.host_list_mark = [](const HostList* h, list::Repeat repeat) { h->mark(repeat); };
  l.host_list_scratch_kept = [](const HostList* h) { return h->scratch_kept(); };
  l.host_list_upload = [](const HostList* h, u64 size, ID3D12Resource** buffer, u8** data) {
    const auto b = h->upload(size);
    if (!b) return false;
    *buffer = b->first;
    *data = b->second;
    return true;
  };
  l.host_list_uses = [](const HostList* h, object::This resource, const std::shared_ptr<resource::HostTexture>& copy,
                        u32 wanted) { return h->uses(resource, copy, wanted); };
  // gpu-host-9b1: the Deferred.
  l.host_list_end_at_write = [](const HostList* h) { h->end_at_write(); };
  l.host_list_ends_at_write = [](const HostList* h) { return h->ends_at_write(); };
  l.host_list_keep = [](const HostList* h, ID3D12Resource* object) { h->keep_resource(object); };
  l.host_list_defer_copy = [](const HostList* h, u8* dst, const u8* src, usize len, list::StepFrom from) {
    h->defer_copy(dst, src, len, from);
  };
  l.host_list_defer_read_back = [](const HostList* h, ID3D12Resource* buffer, u8* dst, std::array<usize, 3> rows) {
    h->defer_read_back(buffer, dst, rows);
  };
  l.host_list_defer_write = [](const HostList* h, u8* dst, queue::Written what, usize bytes) {
    h->defer_write(dst, what, bytes);
  };
  l.host_list_defer = [](const HostList* h, std::function<void()> work) { h->defer(std::move(work)); };
  list::set_list_hooks(l);

  barriers::BarriersHooks b = barriers::barriers_hooks();
  b.host_list7 = [](const HostList* h) { return h->list7; };
  b.host_list_noted_barrier = [](const HostList* h) { h->noted_barrier(); };
  b.host_list_stated = [](const HostList* h, const std::shared_ptr<resource::HostTexture>& copy,
                          const std::array<u32, 6>& sub, u32 layout, bool written) {
    h->stated(copy, sub, layout, written);
  };
  b.host_list_twin_out = [](const HostList* h, const std::shared_ptr<resource::HostTexture>& copy,
                            const std::shared_ptr<resource::Twin>& twin, const std::array<u32, 6>& sub) {
    h->twin_out(copy, twin, sub);
  };
  b.host_list_twin_in = [](const HostList* h, const std::shared_ptr<resource::HostTexture>& copy,
                           const std::shared_ptr<resource::Twin>& twin, const std::array<u32, 6>& sub) {
    h->twin_in(copy, twin, sub);
  };
  barriers::set_barriers_hooks(b);

  hudless::HudlessHooks u = hudless::hudless_hooks();
  u.host_list_hudless = [](const HostList* h) { return h->hudless(); };
  u.host_list_mark_hudless = [](const HostList* h, u64 id) { h->mark_hudless(id); };
  u.host_list_layout_now = [](const HostList* h, const resource::HostTexture& texture) { return h->layout_now(texture); };
  u.host_list_commands = [](const HostList* h) { return h->list; };
  u.host_list_keep = [](const HostList* h, ID3D12Resource* object) { h->keep_resource(object); };
  u.host_list_hold = [](const HostList* h, std::shared_ptr<void> object) { h->hold(std::move(object)); };
  hudless::set_hudless_hooks(u);

  draw::DrawHooks d = draw::draw_hooks();
  d.host_list_id = [](const HostList* h) { return h->id(); };
  d.host_list_refresh_key = [](const HostList* h) { return h->refresh_key(); };
  d.host_list_texture_writes = [](const HostList* h) { return h->texture_writes(); };
  d.host_list_uses_key = [](const HostList* h) { return h->uses_key(); };
  d.host_list_holds_twin = [](const HostList* h, const std::shared_ptr<resource::Twin>& twin) { h->holds_twin(twin); };
  d.host_list_pass_state_left = [](const HostList* h) { return h->pass_state_left(); };
  d.host_list_used_pipeline = [](const HostList* h, std::string_view name) { h->used_pipeline(name); };
  d.host_list_note_program = [](const HostList* h, std::string (*what)(const void* context), const void* context) {
    h->note_program(what, context);
  };
  d.host_list_scratch = [](const HostList* h, u64 len) { return h->scratch(len); };
  // The buffer lent as a HostRef that releases nothing: shared_ptr's aliasing constructor over an empty one
  // points at the buffer and owns nothing, with no control block to allocate (a no-op deleter made one per
  // call, on every draw that takes scratch memory).
  d.host_list_scratch_view = [](const HostList* h, u64 len) -> std::optional<draw::ScratchView> {
    const std::optional<list::ScratchPlace> p = h->scratch_view(len);
    if (!p) return std::nullopt;
    return draw::ScratchView{draw::HostRef(draw::HostRef{}, static_cast<void*>(p->buffer)), p->offset, p->gpu, p->data};
  };
  d.host_list_first_use = [](const HostList* h, usize key) { return h->first_use(key); };
  d.host_list_defer_host_read = [](const HostList* h, const u8* src, usize len,
                                   std::move_only_function<void()> read) { h->defer_host_read(src, len, std::move(read)); };
  draw::set_draw_hooks(d);

  // shadow.rs's copies: `list` is the host list the copy is used on.
  shadow::CopyHooks s = shadow::copy_hooks();
  s.hold_copy = [](void* list, const shadow::ShadowRef& copy) { return static_cast<const HostList*>(list)->hold_copy(copy); };
  s.note_open_use = [](void* list, const bufobj::ObjectRef& object) {
    return static_cast<const HostList*>(list)->note_open_use(object);
  };
  s.defer_refresh = [](void* list, const shadow::ShadowRef& copy, usize address, usize len, u32 ask) {
    static_cast<const HostList*>(list)->defer_refresh(copy, address, len, ask);
  };
  s.defer_exact = [](void* list, const shadow::ShadowRef& copy, usize address, usize len, u32 ask) {
    static_cast<const HostList*>(list)->defer_exact(copy, address, len, ask);
  };
  s.defer_gpu_write = [](void* list, const shadow::ShadowRef& copy, usize address, usize len) {
    static_cast<const HostList*>(list)->defer_gpu_write(copy, address, len);
  };
  shadow::set_copy_hooks(s);
}

}  // namespace larp::gpu::host
