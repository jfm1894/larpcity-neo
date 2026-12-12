// dlssfg.rs (larp-gpu 06c7b857 with Neo patches 0007 and 0110): install(), the other modules' entries that lead into
// frame generation (the Rust's direct calls). Nothing calls install() until the switch-on (host-21). See dlssfg.h.
#include <memory>
#include <optional>
#include <span>
#include <utility>

#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/fsr.h"
#include "larp/gpu/host_show.h"
#include "larp/gpu/hudless.h"
#include "larp/gpu/present_hooks.h"
#include "larp/gpu/slfg.h"

namespace larp::gpu::dlssfg {

namespace {

namespace ph = larp::gpu::present;

// slfg's frame from ours: the copies borrowed (`keep` holds them), the constants of the frame kept with it.
std::optional<slfg::Frame> slfg_frame(bool enabled) {
  std::optional<ForStreamline> taken = for_streamline(enabled);
  if (!taken) return std::nullopt;
  auto f = std::make_shared<const ForStreamline>(std::move(*taken));
  slfg::Frame frame;
  frame.depth = f->depth;
  frame.vectors = f->vectors;
  frame.render = f->render;
  frame.vectors_size = f->vectors_size;
  frame.has_camera = f->has_camera();
  frame.keep = f->keep;
  frame.constants = [f](bool reset_history) { return f->constants(reset_history); };
  return frame;
}

}  // namespace

void install() {
  // ListHooks dlssfg_discard_recording, QueueHooks dlssfg_submitted, HudlessHooks dlssfg_texture.
  install_inputs();

  hudless::HudlessHooks h = hudless::hudless_hooks();
  h.dlssfg_generated_each = [] { return generated_each(); };
  hudless::set_hudless_hooks(h);

  ph::PresentHooks p = ph::present_hooks();
  p.dlssfg_running = []() -> std::optional<ph::PresentHooks::Generator> {
    const std::optional<Generator> g = running();
    if (!g) return std::nullopt;
    return ph::PresentHooks::Generator{name(*g), *g == Generator::Fsr || *g == Generator::Ditto};
  };
  p.dlssfg_generated_each = [] { return generated_each(); };
  p.dlssfg_asked_count = [] { return asked_count(); };
  ph::set_present_hooks(p);

  // The title's upscaler dispatch, answered by DLSS's or FSR's layer.
  dlss::NgxCalls n = dlss::ngx_calls();
  n.dlssfg_dispatched = [](const list::HostList* list, object::This title_list, const fsr::Dispatched& d) {
    dispatched(list, title_list, d);
  };
  dlss::set_ngx_calls(n);
  fsr::FsrCalls f = fsr::fsr_calls();
  f.dlssfg_dispatched = [](const list::HostList* list, object::This title_list, const fsr::Dispatched& d) {
    dispatched(list, title_list, d);
  };
  fsr::set_fsr_calls(f);

  // The title's present and the swap chain's resize.
  host::ShowCalls s = host::show_calls();
  s.dlssfg_before_resize = [] { before_resize(); };
  s.dlssfg_present = [](const host::Host&, void* swap_chain, const resource::HostTexture& shown,
                        std::span<const host::Laid> over, std::array<u32, 2> size, std::array<u32, 2> window,
                        i32 format, bool plain) { return present(swap_chain, shown, over, size, window, format, plain); };
  host::set_show_calls(s);

  // Streamline's frame generation takes its frames and count from here.
  slfg::SlfgCalls sl = slfg::slfg_calls();
  sl.asked_count = [] { return asked_count(); };
  sl.for_streamline = [](bool enabled) { return slfg_frame(enabled); };
  slfg::set_slfg_calls(sl);
}

}  // namespace larp::gpu::dlssfg
