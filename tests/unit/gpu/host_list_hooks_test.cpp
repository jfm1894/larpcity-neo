// host.rs's HostList in the tables that ask it (host_list_hooks.cpp, gpu-host-8c): fill_list_hooks() sets the
// HostList entries of list.rs's, barriers.rs's, hudless.rs's and draw.rs's tables and keeps their others; the
// entries reach the list. Wiring only (the methods are refdiffed as gpu-host-list and gpu-host-list2). Every table
// is put back.
#include "larp/gpu/host_list.h"

#include <string>

#include "check.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/hudless.h"
#include "larp/gpu/list.h"
#include "larp/gpu/shadow_copy.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace ls = larp::gpu::list;

#define CK(...) CHECK((__VA_ARGS__))

TEST(gpu_host_list_fill_list_hooks) {
  const ls::ListHooks list_saved = ls::list_hooks();
  const gpu::barriers::BarriersHooks barriers_saved = gpu::barriers::barriers_hooks();
  const gpu::hudless::HudlessHooks hudless_saved = gpu::hudless::hudless_hooks();
  const gpu::draw::DrawHooks draw_saved = gpu::draw::draw_hooks();
  // fill_list_hooks() sets shadow's CopyHooks' host-list entries too (gpu-host-9b1): its table is put back as well,
  // or later tests' own lists would reach HostList's.
  const gpu::shadow::CopyHooks copy_saved = gpu::shadow::copy_hooks();
  {
    ls::ListHooks l;
    l.host = [] { return true; };
    ls::set_list_hooks(l);
    gpu::barriers::BarriersHooks b;
    b.host_fail = [](std::string_view) {};
    gpu::barriers::set_barriers_hooks(b);
    gpu::hudless::HudlessHooks u;
    u.host_swap_format = [](u32 format) -> std::optional<u32> { return format; };
    gpu::hudless::set_hudless_hooks(u);
    gpu::draw::DrawHooks d;
    d.host_list_first_use = [](const ls::HostList*, usize) { return true; };
    gpu::draw::set_draw_hooks(d);
  }
  ho::fill_list_hooks();
  const ls::ListHooks l = ls::list_hooks();
  const gpu::barriers::BarriersHooks b = gpu::barriers::barriers_hooks();
  const gpu::hudless::HudlessHooks u = gpu::hudless::hudless_hooks();
  const gpu::draw::DrawHooks d = gpu::draw::draw_hooks();
  // Others' entries kept; the parts not ported left unset.
  CK(l.host != nullptr && b.host_fail != nullptr && u.host_swap_format != nullptr);
  CK(l.host_list_drop == nullptr && l.host_list_defer_fill == nullptr && d.host_list_card_constants == nullptr &&
     d.host_list_queries_open == nullptr);
  // gpu-host-9b1's.
  CK(l.host_list_end_at_write && l.host_list_ends_at_write && l.host_list_keep && l.host_list_defer_copy &&
     l.host_list_defer_read_back && l.host_list_defer_write && l.host_list_defer && u.host_list_keep &&
     u.host_list_hold && d.host_list_first_use && d.host_list_defer_host_read);
  {
    const gpu::shadow::CopyHooks& s = gpu::shadow::copy_hooks();
    CK(s.hold_copy && s.note_open_use && s.defer_refresh && s.defer_exact && s.defer_gpu_write &&
       s.note_readback == copy_saved.note_readback);
  }
  // gpu-host-9a's.
  CK(l.host_list_scratch_kept && l.host_list_upload && d.host_list_scratch && d.host_list_scratch_view);
  CK(l.host_list_mark_title && l.host_list_commands && l.host_list_open && l.host_list_close && l.host_list_reset &&
     l.host_list_release && l.host_list_untouched && l.host_list_noted_barrier && l.host_list_pix_set_marker &&
     l.host_list_pix_begin_event && l.host_list_pix_end_event && l.host_list_mark && l.host_list_uses);
  CK(b.host_list7 && b.host_list_noted_barrier && b.host_list_stated && b.host_list_twin_out && b.host_list_twin_in);
  CK(u.host_list_hudless && u.host_list_mark_hudless && u.host_list_layout_now && u.host_list_commands);
  CK(d.host_list_id && d.host_list_refresh_key && d.host_list_texture_writes && d.host_list_uses_key &&
     d.host_list_holds_twin && d.host_list_pass_state_left && d.host_list_used_pipeline && d.host_list_note_program);
  {
    ls::HostList list;
    list.list = reinterpret_cast<ID3D12GraphicsCommandList*>(usize{0x10});
    CK(l.host_list_commands(&list) == list.list && u.host_list_commands(&list) == list.list);
    CK(l.host_list_untouched(&list));
    b.host_list_noted_barrier(&list);
    CK(list.has_barrier.load());
    l.host_list_mark_title(&list);
    CK(list.is_title());
    u.host_list_mark_hudless(&list, 9);
    CK(u.host_list_hudless(&list) == 9);
    d.host_list_used_pipeline(&list, "p");
    d.host_list_used_pipeline(&list, "p");
    CK(list.pipelines.size() == 1);
    list.id_.store(5);
    CK(d.host_list_id(&list) == 5 && d.host_list_refresh_key(&list).first == 5);
    l.host_list_pix_end_event(&list);  // none open: nothing recorded
    CK(list.pix_depth() == 0);
  }
  ls::set_list_hooks(list_saved);
  gpu::barriers::set_barriers_hooks(barriers_saved);
  gpu::hudless::set_hudless_hooks(hudless_saved);
  gpu::draw::set_draw_hooks(draw_saved);
  gpu::shadow::set_copy_hooks(copy_saved);
}

// The scratch view's HostRef (gpu-mods-c-h30's form): shared_ptr's aliasing constructor over an empty one points
// at the buffer, tests true, compares and hashes by the buffer, and owns nothing, so none of it allocates.
TEST(gpu_host_list_scratch_view_ref_owns_nothing) {
  int buffer = 0;
  const gpu::draw::HostRef ref(gpu::draw::HostRef{}, static_cast<void*>(&buffer));
  CK(ref.get() == &buffer);
  CK(static_cast<bool>(ref));
  CK(ref.use_count() == 0);
  const gpu::draw::HostRef copy = ref;
  CK(copy == ref && copy.use_count() == 0);
  CK(std::hash<gpu::draw::HostRef>{}(copy) == std::hash<void*>{}(&buffer));
}
