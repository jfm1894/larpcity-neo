// pieces.rs's place in the tables of the modules that ask it (pieces-2): pieces::install fills PiecesCalls and the
// pieces entries of draw's, host_memory's, list's, resource's, shadow's, streamed's, pager's and descriptor::stage's
// tables and keeps every other entry. The tables are put back after.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "check.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/list.h"
#include "larp/gpu/pager.h"
#include "larp/gpu/pieces.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/streamed.h"

using namespace larp;
namespace lg = larp::gpu;

#define CK(...) CHECK((__VA_ARGS__))

TEST(pieces_install_fills_its_entries_alone) {
  const lg::pieces::PiecesCalls calls = lg::pieces::pieces_calls();
  const lg::draw::DrawHooks draws = lg::draw::draw_hooks();
  const lg::host::MemoryCalls memory = lg::host::memory_calls();
  const lg::list::ListHooks lists = lg::list::list_hooks();
  const lg::resource::ResourceHooks resources = lg::resource::resource_hooks();
  const lg::shadow::LookupHooks lookups = lg::shadow::lookup_hooks();
  const lg::shadow::CopyHooks copies = lg::shadow::copy_hooks();
  const lg::streamed::StreamedHooks streams = lg::streamed::streamed_hooks();
  const lg::pager::PagerHooks pagers = lg::pager::pager_hooks();
  const lg::descriptor::stage::StageHooks stages = lg::descriptor::stage::stage_hooks();
  lg::draw::DrawHooks d = draws;
  d.host_present = [] { return true; };
  lg::draw::set_draw_hooks(d);

  lg::pieces::install();
  const auto& c = lg::pieces::pieces_calls();
  CK(c.submissions && c.host_present && c.uav_buffer && c.upload_buffer && c.make_shadow && c.stage_changed &&
     c.stage_left && c.reap_now && c.in_arena && c.read_title && c.name && c.note_buffer);
  CK(c.sparse_new == nullptr && c.log == nullptr);
  const auto& dh = lg::draw::draw_hooks();
  CK(dh.pieces_readable_unwritten && dh.pieces_holds && dh.pieces_readable_rects && dh.pieces_rects_gone);
  CK(dh.host_present != nullptr && dh.host_present());  // others' entries kept
  CK(lg::host::memory_calls().pieces_holds && lg::host::memory_calls().pieces_refused_title_copy);
  CK(lg::list::list_hooks().pieces_holds && lg::list::list_hooks().pieces_refused_list_write);
  CK(lg::resource::resource_hooks().pieces_holds && lg::resource::resource_hooks().pieces_readable_map);
  CK(lg::shadow::lookup_hooks().pieces_holds && lg::shadow::lookup_hooks().pieces_answer);
  CK(lg::shadow::copy_hooks().pieces_gpu_written != nullptr);
  CK(lg::streamed::streamed_hooks().pieces_filled != nullptr);
  CK(lg::pager::pager_hooks().pieces_released != nullptr);
  CK(lg::descriptor::stage::stage_hooks().pieces_holds != nullptr);
  // With no range opened, nothing is a piece's address.
  CK(!dh.pieces_holds(0x40'0000'0000ull, 1) && dh.pieces_readable_rects(0x1234, 4) == 0x1234);

  lg::pieces::set_pieces_calls(calls);
  lg::draw::set_draw_hooks(draws);
  lg::host::set_memory_calls(memory);
  lg::list::set_list_hooks(lists);
  lg::resource::set_resource_hooks(resources);
  lg::shadow::set_lookup_hooks(lookups);
  lg::shadow::set_copy_hooks(copies);
  lg::streamed::set_streamed_hooks(streams);
  lg::pager::set_pager_hooks(pagers);
  lg::descriptor::stage::set_stage_hooks(stages);
}
