// host.rs's submission path in its callers' tables (gpu/host_wire.h): fill_submission_hooks sets every entry it names
// and keeps the others. Every table is put back.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_wire.h"

#include "check.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/host_execute.h"
#include "larp/gpu/host_relay.h"
#include "larp/gpu/host_relayland.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_sends.h"
#include "larp/gpu/host_settle.h"
#include "larp/gpu/host_show.h"
#include "larp/gpu/host_submit.h"
#include "larp/gpu/list.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/present_hooks.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/rt_ready.h"
#include "larp/gpu/sparse.h"

namespace gp = larp::gpu;
namespace ho = larp::gpu::host;

namespace {

struct Saved {
  ho::ExecuteCalls execute = ho::execute_calls();
  ho::SendCalls send = ho::send_calls();
  ho::RelayCalls relay = ho::relay_calls();
  ho::RelayLandCalls land = ho::relay_land_calls();
  ho::ShowCalls show = ho::show_calls();
  ho::SettleCalls settle = ho::settle_calls();
  ho::ReportHooks report = ho::report_hooks();
  gp::queue::QueueHooks queue = gp::queue::queue_hooks();
  gp::dlssfg::DlssfgCalls dlssfg = gp::dlssfg::dlssfg_calls();
  gp::sparse::SparseCalls sparse = gp::sparse::sparse_calls();
  gp::rt::ReadyCalls ready = gp::rt::ready_calls();
  gp::draw::DrawHooks draw = gp::draw::draw_hooks();
  gp::list::ListHooks list = gp::list::list_hooks();
  gp::pipeline::PipelineHooks pipeline = gp::pipeline::pipeline_hooks();
  gp::present::PresentHooks present = gp::present::present_hooks();
  ~Saved() {
    ho::set_execute_calls(execute);
    ho::set_send_calls(send);
    ho::set_relay_calls(relay);
    ho::set_relay_land_calls(land);
    ho::set_show_calls(show);
    ho::set_settle_calls(settle);
    ho::report_hooks() = report;
    gp::queue::set_queue_hooks(queue);
    gp::dlssfg::set_dlssfg_calls(dlssfg);
    gp::sparse::set_sparse_calls(sparse);
    gp::rt::set_ready_calls(ready);
    gp::draw::set_draw_hooks(draw);
    gp::list::set_list_hooks(list);
    gp::pipeline::set_pipeline_hooks(pipeline);
    gp::present::set_present_hooks(present);
  }
};

}  // namespace

TEST(gpu_host_wire_fill_submission_hooks) {
  const Saved saved;
  // Entries the fills must leave alone.
  gp::sparse::SparseCalls sp;
  sp.tiles = [](gp::hostmem::Pool, larp::u64) { return std::optional<gp::sparse::Piece>(); };
  gp::sparse::set_sparse_calls(sp);
  gp::rt::set_ready_calls({});
  gp::draw::DrawHooks dr;
  dr.host_present = [] { return true; };
  gp::draw::set_draw_hooks(dr);
  gp::queue::set_queue_hooks({});
  const auto sent = ho::relay_calls().card_sent;

  ho::fill_submission_hooks();

  CHECK(ho::execute_calls().submit == &ho::submit);
  const gp::queue::QueueHooks& q = gp::queue::queue_hooks();
  CHECK(q.host_execute != nullptr && q.host_execute_taken != nullptr && q.host_execute_late != nullptr);
  CHECK(q.host_queue_pix_set_marker != nullptr && q.host_queue_pix_begin_event != nullptr);
  CHECK(q.host_queue_pix_end_event != nullptr && q.host_queue_pix_drop_owner != nullptr);
  CHECK(ho::send_calls().graphics_send != saved.send.graphics_send);
  CHECK(ho::send_calls().copies_behind_tiles != saved.send.copies_behind_tiles);
  CHECK(ho::relay_calls().own_pair != nullptr && ho::relay_calls().order != nullptr);
  CHECK(ho::relay_calls().flights != nullptr && ho::relay_calls().card_sent == sent);
  CHECK(ho::relay_land_calls().signal != nullptr && ho::relay_land_calls().removal_data != nullptr);
  const gp::sparse::SparseCalls& s = gp::sparse::sparse_calls();
  CHECK(s.tiles_send != nullptr && s.geometry_tiles_sent != nullptr && s.tiles == sp.tiles);
  const gp::rt::ReadyCalls& r = gp::rt::ready_calls();
  CHECK(r.new_list != nullptr && r.list4 != nullptr && r.keep != nullptr && r.close != nullptr &&
        r.execute != nullptr);
  CHECK(r.build == nullptr);
  const gp::draw::DrawHooks& d = gp::draw::draw_hooks();
  CHECK(d.host_rtv != nullptr && d.host_dsv != nullptr && d.host_present == dr.host_present);
  CHECK(gp::list::list_hooks().host_rtv != nullptr && gp::present::present_hooks().host_rtv != nullptr);
  CHECK(gp::pipeline::pipeline_hooks().host_log_messages != nullptr);
}
