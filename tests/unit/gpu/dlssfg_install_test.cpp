// dlssfg's install(): every entry of the other modules that leads into frame generation is filled and answers as
// dlssfg does (hudless, present hooks, DLSS's and FSR's dispatch answer, the title's present and resize, Streamline's
// frames and count, the inputs' list/queue/hudless entries); slfg's frame borrows our copies and keeps them. Every
// table saved and restored.
#include <array>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "check.h"
#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/fsr.h"
#include "larp/gpu/host_show.h"
#include "larp/gpu/hudless.h"
#include "larp/gpu/list.h"
#include "larp/gpu/present_hooks.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/slfg.h"

using namespace larp;
namespace fg = larp::gpu::dlssfg;
namespace gp = larp::gpu;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Saved {
  fg::DlssfgCalls dlssfg = fg::dlssfg_calls();
  gp::hudless::HudlessHooks hudless = gp::hudless::hudless_hooks();
  gp::present::PresentHooks present = gp::present::present_hooks();
  gp::dlss::NgxCalls ngx = gp::dlss::ngx_calls();
  gp::fsr::FsrCalls fsr = gp::fsr::fsr_calls();
  gp::host::ShowCalls show = gp::host::show_calls();
  gp::slfg::SlfgCalls slfg = gp::slfg::slfg_calls();
  gp::list::ListHooks list = gp::list::list_hooks();
  gp::queue::QueueHooks queue = gp::queue::queue_hooks();
  Saved() {
    fg::DlssfgCalls c;
    c.release = [](ID3D12Resource*) {};
    fg::set_dlssfg_calls(c);
    fg::detail::reset_for_tests();
  }
  ~Saved() {
    fg::detail::reset_for_tests();
    gp::queue::set_queue_hooks(queue);
    gp::list::set_list_hooks(list);
    gp::slfg::set_slfg_calls(slfg);
    gp::host::set_show_calls(show);
    gp::fsr::set_fsr_calls(fsr);
    gp::dlss::set_ngx_calls(ngx);
    gp::present::set_present_hooks(present);
    gp::hudless::set_hudless_hooks(hudless);
    fg::set_dlssfg_calls(dlssfg);
  }
};

}  // namespace

TEST(dlssfg_install_fills_every_entry_into_frame_generation) {
  Saved saved;
  fg::install();
  const gp::hudless::HudlessHooks h = gp::hudless::hudless_hooks();
  CK(h.dlssfg_generated_each != nullptr && h.dlssfg_texture != nullptr);
  CK(h.dlssfg_generated_each() == fg::generated_each());
  const gp::present::PresentHooks p = gp::present::present_hooks();
  CK(p.dlssfg_running != nullptr && p.dlssfg_generated_each != nullptr && p.dlssfg_asked_count != nullptr);
  CK(!p.dlssfg_running());  // nothing runs
  CK(p.dlssfg_asked_count() == fg::asked_count());
  CK(gp::dlss::ngx_calls().dlssfg_dispatched != nullptr);
  CK(gp::fsr::fsr_calls().dlssfg_dispatched != nullptr);
  const gp::host::ShowCalls& s = gp::host::show_calls();
  CK(s.dlssfg_before_resize != nullptr && s.dlssfg_present != nullptr);
  const gp::slfg::SlfgCalls& sl = gp::slfg::slfg_calls();
  CK(sl.asked_count != nullptr && sl.for_streamline != nullptr);
  CK(gp::list::list_hooks().dlssfg_discard_recording != nullptr);
  CK(gp::queue::queue_hooks().dlssfg_submitted != nullptr);
  CK(!sl.for_streamline(true));  // nothing submitted
}

TEST(dlssfg_install_gives_streamline_our_frame_with_its_copies_kept) {
  Saved saved;
  fg::install();
  auto copies = std::make_shared<fg::InputCopies>();
  copies->depth = reinterpret_cast<ID3D12Resource*>(usize{21});
  copies->vectors = reinterpret_cast<ID3D12Resource*>(usize{22});
  copies->made_for = {fg::TextureKey{1280, 720, 41}, fg::TextureKey{1280, 720, 16}};
  {
    fg::Inputs in;
    in.copies = copies;
    in.render = {1280, 720};
    in.vectors_size = {640, 360};
    in.planes = {0.1f, 1000.0f};
    in.fov = 1.0f;
    fg::detail::InputState& st = fg::detail::inputs_state();
    std::lock_guard held(st.submitted_lock);
    st.submitted = std::move(in);
  }
  const std::optional<gp::slfg::Frame> f = gp::slfg::slfg_calls().for_streamline(true);
  REQUIRE(f.has_value());
  CK(f->depth == copies->depth && f->vectors == copies->vectors);
  CK(f->render == std::array<u32, 2>{1280, 720} && f->vectors_size == std::array<u32, 2>{640, 360});
  CK(!f->has_camera);
  CK(f->keep.get() == copies.get());
  REQUIRE(static_cast<bool>(f->constants));
  CK(f->constants(true).reset == 1);
  CK(f->constants(false).mvec_scale[0] == 1.0f / 640.0f);
}
