// host.rs's Host::present (larp-gpu at 06c7b857, host.rs 16951-17224): a title texture's host copy shown as a frame
// with the planes laid over it, through the presenter (host_present.h): the swap chain made again for a window that
// went or for another size or format, frame generation's turn, the copy or draw into the back buffer on a list of its
// own (sent ahead where presents are), the capture, the overlay's panels, Present.
//
// Every call outside host_show.cpp but host_present.h's is a `ShowCalls` entry (host_show_win.cpp fills the real
// ones), so the refdiff and the unit tests run on stand-ins. Not ported: the diagnostics build's probe and the pass
// recorder's rows (passrec), the profiler's zones.
#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d12.h>

#include <array>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_meter.h"
#include "larp/gpu/resource.h"

namespace larp::gpu::host {

struct Host;

// What GetDesc tells of a presented texture.
struct ShownDesc {
  i32 format = 0;
  u64 width = 0;
  u32 height = 0;
};

// A frame read back for the capture: the buffer (a reference) and its footprint.
struct ReadBack {
  ID3D12Resource* buffer = nullptr;
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
};

// A plane laid over the picture: its host texture and the format it is read in.
using Laid = std::pair<const resource::HostTexture*, i32>;

// barriers::ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE (D3D12_BARRIER_ACCESS_*; host_show_win.cpp checks them).
inline constexpr u32 kAccessCopySource = 0x800;
inline constexpr u32 kAccessShaderResource = 0x80;

struct ShowCalls {
  ShownDesc (*desc)(ID3D12Resource* texture) = nullptr;  // GetDesc
  // larp_core::NATIVE_OUTPUT (unset: none).
  std::optional<std::pair<u32, u32>> (*native_output)() = nullptr;
  void (*print_line)(std::string_view text) = nullptr;  // println!
  // output_mode::for_planes, planes::exposure_active, planes::aspect_viewport(size).is_some().
  std::pair<u32, u32> (*for_planes)(std::pair<u32, u32> scene, std::span<const std::pair<u32, u32>> overlays) = nullptr;
  bool (*exposure_active)() = nullptr;
  bool (*aspect_viewport)(std::array<u32, 2> size) = nullptr;
  // host.rs's settle_now (host-17; unset: nothing).
  void (*settle_now)(usize why) = nullptr;
  // dlssfg.rs's before_resize and present (its part 3; unset: nothing, false), slfg.rs's resizing, live,
  // before_present and after_present (not ported; unset: nothing, false).
  void (*dlssfg_before_resize)() = nullptr;
  bool (*dlssfg_present)(const Host& host, void* swap_chain, const resource::HostTexture& shown,
                         std::span<const Laid> over, std::array<u32, 2> size, std::array<u32, 2> window, i32 format,
                         bool plain) = nullptr;
  void (*slfg_resizing)() = nullptr;
  bool (*slfg_live)() = nullptr;
  void (*slfg_before_present)(u64 frame, std::array<u32, 2> size) = nullptr;
  void (*slfg_after_present)() = nullptr;
  // IDXGISwapChain3's ResizeBuffers, GetCurrentBackBufferIndex, GetBuffer::<ID3D12Resource> (a reference), Present.
  std::expected<void, WinError> (*resize_buffers)(void* swap_chain, u32 count, u32 width, u32 height, i32 format,
                                                  u32 flags) = nullptr;
  u32 (*back_index)(void* swap_chain) = nullptr;
  std::expected<ID3D12Resource*, WinError> (*back_buffer)(void* swap_chain, u32 index) = nullptr;
  i32 (*present)(void* swap_chain, u32 interval, u32 flags) = nullptr;
  // capture.rs's wanted, listed, read_back, save_read_back (not ported; unset: false, false, none, nothing).
  bool (*capture_wanted)(u64 frame) = nullptr;
  bool (*capture_listed)(u64 frame) = nullptr;
  std::optional<ReadBack> (*capture_read_back)(const Host& host, ID3D12GraphicsCommandList* list,
                                               ID3D12Resource* texture) = nullptr;
  void (*capture_save_read_back)(u64 frame, const ReadBack& read) = nullptr;
  // host_flights.h's late, host_retire.h's finished.
  bool (*late)() = nullptr;
  u64 (*finished)() = nullptr;
  // HostList::reset and its command list.
  void (*list_reset)(list::HostList* list) = nullptr;
  ID3D12GraphicsCommandList* (*command_list)(list::HostList* list) = nullptr;
  // cardzones::layer and layer_close.
  void (*cardzones_layer)(ID3D12GraphicsCommandList* list, bool ahead, const char* name) = nullptr;
  void (*cardzones_layer_close)(ID3D12GraphicsCommandList* list) = nullptr;
  // barriers::bracket and record_textures.
  std::pair<std::vector<barriers::Texture>, std::vector<barriers::Texture>> (*bracket)(
      const resource::HostTexture& texture, u32 access) = nullptr;
  void (*record_textures)(ID3D12GraphicsCommandList* list, std::span<const barriers::Texture> textures) = nullptr;
  // ResourceBarrier of one transition(); CopyResource.
  void (*barrier)(ID3D12GraphicsCommandList* list, const Transition& transition) = nullptr;
  void (*copy_resource)(ID3D12GraphicsCommandList* list, ID3D12Resource* to, ID3D12Resource* from) = nullptr;
  // planes::record (on the host's device).
  bool (*planes_record)(const Host& host, ID3D12GraphicsCommandList* list, ID3D12Resource* back,
                        std::array<u32, 2> size, i32 format, ID3D12Resource* plane, i32 viewed, bool blend) = nullptr;
  // overlay::shown and record (the buffers copied from, references; none: nothing recorded).
  bool (*overlay_shown)() = nullptr;
  std::optional<std::vector<ID3D12Resource*>> (*overlay_record)(const Host& host, ID3D12GraphicsCommandList* list,
                                                               ID3D12Resource* back, i32 format, u32 width,
                                                               u32 height) = nullptr;
  // host::retire of the overlay's buffers (held until the list that copies from them has run).
  void (*retire)(std::vector<ID3D12Resource*> buffers) = nullptr;
  // Host::execute_own(list, textures) and Host::execute(&[list]) (host-17; unset: 0, nothing).
  u64 (*execute_own)(const Host& host, list::HostList* list, std::span<const usize> textures) = nullptr;
  void (*execute)(const Host& host, list::HostList* list) = nullptr;
  // reflex::presenting.
  u64 (*reflex_presenting)() = nullptr;
  // The clock Present is timed on (ns) and host.rs's present_ahead(flown, air, took).
  i64 (*now_ns)() = nullptr;
  void (*present_ahead)(u64 flown, u64 air, i64 took_ns) = nullptr;
  // Meter::frame.
  void (*meter_frame)(Meter& meter, void* hwnd) = nullptr;
};
// Unset entries of `calls` keep the real ones.
void set_show_calls(const ShowCalls& calls);
[[nodiscard]] const ShowCalls& show_calls();

// Host::present: shows `shown`, a title texture's host copy, as frame `frame`, with the planes `over` laid over it
// in their order, at the selected output size or, without one, the largest plane's. None if nothing was shown; else
// whether the frame was black (diagnostics builds only: false).
std::optional<bool> present(Host& host, const resource::HostTexture& shown,
                            std::span<const std::shared_ptr<resource::HostTexture>> over, u64 frame);

// The host's presenter (Host::presenter's Mutex<Option<Presenter>>): dropped (the swap chain and lists given back).
void drop_presenter(Host& host);

namespace detail {
// The real ShowCalls (host_show_win.cpp).
[[nodiscard]] ShowCalls real_show_calls();
}  // namespace detail

}  // namespace larp::gpu::host
