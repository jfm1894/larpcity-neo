// host.rs's Host::present (host.rs 16951-17224): the logic, on ShowCalls and host_present.h.
#include "larp/gpu/host_show.h"

#include <algorithm>
#include <atomic>
#include <format>
#include <mutex>
#include <string>

#include "larp/gpu/host.h"
#include "larp/gpu/host_present.h"
#include "larp/gpu/host_pure.h"

namespace larp::gpu::host {

namespace {

ShowCalls& table() {
  static ShowCalls calls = detail::real_show_calls();
  return calls;
}

template <class F>
void keep(F& to, F from) {
  if (from) to = from;
}

const ShowCalls& calls() { return table(); }

void say(Level level, std::string_view text) {
  if (present_calls().log) present_calls().log(level, text);
}

// host.rs's WHY_SYNC (host_flights.h's): a settle before the swap chain's buffers are made again.
constexpr usize kWhySync = 2;

void settle_now() {
  if (calls().settle_now) calls().settle_now(kWhySync);
}
void before_resize() {
  if (calls().dlssfg_before_resize) calls().dlssfg_before_resize();
}
void resizing() {
  if (calls().slfg_resizing) calls().slfg_resizing();
}
bool slfg_live() { return calls().slfg_live && calls().slfg_live(); }
bool capture_wanted(u64 frame) { return calls().capture_wanted && calls().capture_wanted(frame); }
bool capture_listed(u64 frame) { return calls().capture_listed && calls().capture_listed(frame); }
std::optional<ReadBack> read_back(const Host& host, ID3D12GraphicsCommandList* list, ID3D12Resource* texture) {
  if (!calls().capture_read_back) return std::nullopt;
  return calls().capture_read_back(host, list, texture);
}

std::string size_text(std::pair<u32, u32> s) { return std::format("({}, {})", s.first, s.second); }

// A plane laid over the first: its host texture, the format it is read in, its size.
struct Plane {
  const resource::HostTexture* texture;
  i32 viewed;
  u32 width;
  u32 height;
};

}  // namespace

void set_show_calls(const ShowCalls& c) {
  ShowCalls& t = table();
  t = detail::real_show_calls();
  keep(t.desc, c.desc);
  keep(t.native_output, c.native_output);
  keep(t.print_line, c.print_line);
  keep(t.for_planes, c.for_planes);
  keep(t.exposure_active, c.exposure_active);
  keep(t.aspect_viewport, c.aspect_viewport);
  keep(t.settle_now, c.settle_now);
  keep(t.dlssfg_before_resize, c.dlssfg_before_resize);
  keep(t.dlssfg_present, c.dlssfg_present);
  keep(t.slfg_resizing, c.slfg_resizing);
  keep(t.slfg_live, c.slfg_live);
  keep(t.slfg_before_present, c.slfg_before_present);
  keep(t.slfg_after_present, c.slfg_after_present);
  keep(t.resize_buffers, c.resize_buffers);
  keep(t.back_index, c.back_index);
  keep(t.back_buffer, c.back_buffer);
  keep(t.present, c.present);
  keep(t.capture_wanted, c.capture_wanted);
  keep(t.capture_listed, c.capture_listed);
  keep(t.capture_read_back, c.capture_read_back);
  keep(t.capture_save_read_back, c.capture_save_read_back);
  keep(t.late, c.late);
  keep(t.finished, c.finished);
  keep(t.list_reset, c.list_reset);
  keep(t.command_list, c.command_list);
  keep(t.cardzones_layer, c.cardzones_layer);
  keep(t.cardzones_layer_close, c.cardzones_layer_close);
  keep(t.bracket, c.bracket);
  keep(t.record_textures, c.record_textures);
  keep(t.barrier, c.barrier);
  keep(t.copy_resource, c.copy_resource);
  keep(t.planes_record, c.planes_record);
  keep(t.overlay_shown, c.overlay_shown);
  keep(t.overlay_record, c.overlay_record);
  keep(t.retire, c.retire);
  keep(t.execute_own, c.execute_own);
  keep(t.execute, c.execute);
  keep(t.reflex_presenting, c.reflex_presenting);
  keep(t.now_ns, c.now_ns);
  keep(t.present_ahead, c.present_ahead);
  keep(t.meter_frame, c.meter_frame);
}
const ShowCalls& show_calls() { return table(); }

void drop_presenter(Host& host) {
  const std::lock_guard held(host.presenter.lock);
  delete static_cast<Presenter*>(std::exchange(host.presenter.value, nullptr));
}

std::optional<bool> present(Host& host, const resource::HostTexture& shown,
                            std::span<const std::shared_ptr<resource::HostTexture>> over_in, u64 frame) {
  const ShowCalls& c = calls();
  const PresentCalls& pc = present_calls();
  ID3D12Resource* const texture = shown.texture;
  const ShownDesc desc = c.desc(texture);
  const std::optional<i32> picked = swap_format(desc.format);
  if (!picked) {
    say(Level::Warn, std::format("present: a picture of this format cannot be presented format={}", desc.format));
    return std::nullopt;
  }
  const i32 format = *picked;
  // The planes laid over the first, each with the format it is read in: its own as the window has it.
  std::vector<Plane> over;
  for (const std::shared_ptr<resource::HostTexture>& plane : over_in) {
    const ShownDesc of = c.desc(plane->texture);
    const std::optional<i32> viewed = swap_format(of.format);
    if (!viewed) {
      static std::atomic<bool> once{false};
      if (!once.exchange(true, std::memory_order_relaxed)) {
        say(Level::Warn, std::format("present: a plane of this format is not shown (said once) format={}", of.format));
      }
      continue;
    }
    over.push_back(Plane{plane.get(), *viewed, static_cast<u32>(of.width), of.height});
  }
  const std::pair<u32, u32> own{static_cast<u32>(desc.width), desc.height};
  std::vector<std::pair<u32, u32>> sizes;
  for (const Plane& p : over) sizes.emplace_back(p.width, p.height);
  const auto [width, height] = c.for_planes(own, sizes);
  if (c.native_output && c.native_output() == own) {
    static std::once_flag first;
    std::call_once(first, [&] {
      if (c.print_line) {
        c.print_line(std::format("resolution     title presented a {}x{} primary plane", own.first, own.second));
      }
    });
  }
  // The first plane is copied where it has the picture's size and no exposure adjustment is active; otherwise it is
  // drawn through `planes`.
  const bool whole = own == std::pair{width, height} && !c.exposure_active() && !c.aspect_viewport({width, height});
  if (!over.empty()) {
    static std::atomic<bool> once{false};
    if (!once.exchange(true, std::memory_order_relaxed)) {
      std::string planes = "[";
      for (usize i = 0; i < over.size(); ++i) {
        if (i != 0) planes += ", ";
        planes += size_text({over[i].width, over[i].height});
      }
      planes += "]";
      say(Level::Debug, std::format("present: the title presents more than one plane; the later ones are blended over "
                                    "the first first={} over={} picture={} frame={}",
                                    size_text(own), planes, size_text({width, height}), frame));
    }
  }
  const std::lock_guard held(host.presenter.lock);
  void*& slot_of = host.presenter.value;
  // The window the swap chain was made for can be destroyed after it (#1325): make the swap chain again for the
  // title's current window.
  if (auto* p = static_cast<Presenter*>(slot_of); p != nullptr && !window_alive(p->hwnd)) {
    say(Level::Warn, std::format("swap chain: its window was destroyed; making it again for the title's current "
                                 "window hwnd={} frame={}",
                                 static_cast<const void*>(p->hwnd), frame));
    // As before a resize: nothing of ours still holds a back buffer.
    settle_now();
    before_resize();
    resizing();
    g_shown_in.store(0, std::memory_order_release);
    delete p;
    slot_of = nullptr;
  }
  if (slot_of == nullptr) {
    auto made = make_presenter(host, width, height, format);
    if (!made) {
      say(Level::Warn, std::format("swap chain: not made error={}", error_text(made.error())));
      return std::nullopt;
    }
    slot_of = made->release();
  }
  Presenter& p = *static_cast<Presenter*>(slot_of);
  if (p.width != width || p.height != height || p.format != format) {
    // Presents sent ahead hold back buffers until they have run.
    settle_now();
    before_resize();
    resizing();
    const u32 count = buffers();
    const u32 flags = swap_chain_flags();
    const std::expected<void, WinError> resized = c.resize_buffers(p.swap_chain, count, width, height, format, flags);
    if (resized) {
      p.width = width;
      p.height = height;
      p.format = format;
      g_output_size.store(u64{width} << 32 | height, std::memory_order_relaxed);
      pc.hdr_apply_swap_chain(p.swap_chain, format);
      say(Level::Info, std::format("swap chain: buffers made again for another size or format width={} height={} "
                                   "format={} frame={}",
                                   width, height, format, frame));
      pc.log_video_memory(host, "right after the swap chain's buffers were made again");
    } else {
      say(Level::Warn, std::format("swap chain: not resized error={} width={} height={}", error_text(resized.error()),
                                   width, height));
      return std::nullopt;
    }
  }
  // Frame generation shows the frame itself, behind the frames it generates before it, unless the frame is read
  // back at once.
  const bool read_now = capture_wanted(frame) || capture_listed(frame);
  std::vector<Laid> laid;
  for (const Plane& plane : over) laid.emplace_back(plane.texture, plane.viewed);
  // Streamline's frame generation: the swap chain is its own and generates at our present.
  const bool streamline = slfg_live();
  if (!streamline && c.dlssfg_present &&
      c.dlssfg_present(host, p.swap_chain, shown, laid, {own.first, own.second}, {width, height}, format, read_now)) {
    c.meter_frame(p.meter, p.hwnd);
    return false;
  }
  const u32 index = c.back_index(p.swap_chain);
  const std::expected<ID3D12Resource*, WinError> got = c.back_buffer(p.swap_chain, index);
  if (!got) return std::nullopt;
  ID3D12Resource* const back = *got;
  // Sent ahead unless the frame is to be read back at once: then a list of its own, one whose last flight has
  // finished or a new one.
  u64 air = 0;
  std::optional<usize> slot;
  if (c.late() && !read_now) {
    const u64 finished = c.finished();
    air = static_cast<u64>(std::ranges::count_if(p.ahead, [&](const auto& a) { return a.second > finished; }));
    const auto free = std::ranges::find_if(p.ahead, [&](const auto& a) { return a.second <= finished; });
    if (free != p.ahead.end()) {
      slot = static_cast<usize>(free - p.ahead.begin());
    } else if (pc.new_list) {
      if (auto list = pc.new_list(host)) {
        pc.list_close(*list);
        p.ahead.emplace_back(*list, 0);
        slot = p.ahead.size() - 1;
      }
    }
  }
  list::HostList* const copy = slot ? p.ahead[*slot].first : p.copy;
  c.list_reset(copy);
  ID3D12GraphicsCommandList* const list = c.command_list(copy);
  // Its card time under its own name; it goes with the submission made of it below.
  c.cardzones_layer(list, false, "layer: the present's copy");
  const u32 reads = whole ? kAccessCopySource : kAccessShaderResource;
  auto [read, unread] = c.bracket(shown, reads);
  for (const Plane& plane : over) {
    auto [there, from] = c.bracket(*plane.texture, kAccessShaderResource);
    read.insert(read.end(), there.begin(), there.end());
    unread.insert(unread.end(), from.begin(), from.end());
  }
  c.record_textures(list, read);
  // The picture: the first plane, then the others over it. With planes drawn, a saved frame is read from the
  // picture.
  const bool drawn = !whole || !over.empty();
  i32 state = kBackPresent;
  const auto to = [&](i32 next) {
    c.barrier(list, Transition{back, static_cast<u32>(state), static_cast<u32>(next)});
    state = next;
  };
  if (whole) {
    to(kBackCopyDest);
    c.copy_resource(list, back, texture);
  }
  if (drawn) {
    to(kBackRenderTarget);
    if (!whole) (void)c.planes_record(host, list, back, {width, height}, format, texture, format, false);
    for (const Plane& plane : over) {
      (void)c.planes_record(host, list, back, {width, height}, format, plane.texture->texture, plane.viewed, true);
    }
  }
  std::optional<ReadBack> capture;
  if (capture_wanted(frame)) {
    if (drawn) {
      to(kBackCopySource);
      capture = read_back(host, list, back);
    } else {
      capture = read_back(host, list, texture);
    }
  }
  const bool overlay_shown = c.overlay_shown();
  const auto [to_overlay, to_present] = present_back_end_transitions(state, overlay_shown);
  if (to_overlay) c.barrier(list, Transition{back, static_cast<u32>(to_overlay->first), static_cast<u32>(to_overlay->second)});
  // The layer's panel over the frame, if one shows.
  std::optional<std::vector<ID3D12Resource*>> overlay;
  if (overlay_shown) overlay = c.overlay_record(host, list, back, format, width, height);
  c.record_textures(list, unread);
  if (to_present) c.barrier(list, Transition{back, static_cast<u32>(to_present->first), static_cast<u32>(to_present->second)});
  c.cardzones_layer_close(list);
  pc.list_close(copy);
  u64 flown = 0;
  if (slot) {
    std::vector<usize> textures{reinterpret_cast<usize>(&shown)};
    for (const Plane& plane : over) textures.push_back(reinterpret_cast<usize>(plane.texture));
    flown = c.execute_own ? c.execute_own(host, copy, textures) : 0;
    p.ahead[*slot].second = flown;
  } else if (c.execute) {
    c.execute(host, copy);
  }
  // Until the list that copies from it has run.
  if (overlay && c.retire) c.retire(std::move(*overlay));
  if (capture && c.capture_save_read_back) c.capture_save_read_back(frame, *capture);
  {
    const i64 called = c.now_ns();
    if (streamline && c.slfg_before_present) c.slfg_before_present(c.reflex_presenting(), {width, height});
    presented(c.present(p.swap_chain, 0, present_flags()));
    if (streamline && c.slfg_after_present) c.slfg_after_present();
    if (flown != 0) c.present_ahead(flown, air, c.now_ns() - called);
  }
  if (pc.release) pc.release(back);
  c.meter_frame(p.meter, p.hwnd);
  return false;
}

}  // namespace larp::gpu::host
