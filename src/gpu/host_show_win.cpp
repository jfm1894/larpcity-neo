// host.rs's Host::present: the real ShowCalls (D3D12/DXGI, output_mode, planes, barriers, cardzones, overlay,
// reflex, the host's flights and retirement, the meter). Entries of modules not ported (slfg, capture, dlssfg's
// presenting side, larp-core's NATIVE_OUTPUT) and of host steps still to come (settle_now, execute, execute_own:
// host-17) stay unset until host-21's install fills them.
// host_flights.h (through shadow_copy.h) first: rpcndr.h, which windows.h and d3d12.h bring, defines `small`.
#include "larp/gpu/host_flights.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d12.h>

#include <chrono>
#include <cstdio>

#include "larp/gpu/cardzones.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/host_show.h"
#include "larp/gpu/output_mode.h"
#include "larp/gpu/overlay.h"
#include "larp/gpu/planes.h"
#include "larp/gpu/reflex.h"
// After the layer's headers: rpcndr.h (through DXGI's) defines `small`.
#include <dxgi1_6.h>

namespace larp::gpu::host {

// The accesses the present brackets its textures with are D3D12's own: 0x8 (RENDER_TARGET) for SHADER_RESOURCE gave
// a plane a COPY_SOURCE layout with render-target access, which the driver crashed on drawing it.
static_assert(kAccessCopySource == static_cast<u32>(D3D12_BARRIER_ACCESS_COPY_SOURCE));
static_assert(kAccessShaderResource == static_cast<u32>(D3D12_BARRIER_ACCESS_SHADER_RESOURCE));

namespace {

ShownDesc real_desc(ID3D12Resource* texture) {
  const D3D12_RESOURCE_DESC d = texture->GetDesc();
  return ShownDesc{static_cast<i32>(d.Format), d.Width, d.Height};
}

void real_print_line(std::string_view text) {
  std::fwrite(text.data(), 1, text.size(), stdout);
  std::fputc('\n', stdout);
  std::fflush(stdout);
}

std::pair<u32, u32> real_for_planes(std::pair<u32, u32> scene, std::span<const std::pair<u32, u32>> overlays) {
  return output_mode::for_planes(scene, overlays);
}

bool real_exposure_active() { return planes::exposure_active(); }

bool real_aspect_viewport(std::array<u32, 2> size) { return planes::aspect_viewport(size).has_value(); }

std::expected<void, WinError> real_resize_buffers(void* swap_chain, u32 count, u32 width, u32 height, i32 format,
                                                  u32 flags) {
  const HRESULT hr = static_cast<IDXGISwapChain3*>(swap_chain)->ResizeBuffers(count, width, height,
                                                                              static_cast<DXGI_FORMAT>(format), flags);
  if (FAILED(hr)) return std::unexpected(error_from_thread(hr));
  return {};
}

u32 real_back_index(void* swap_chain) { return static_cast<IDXGISwapChain3*>(swap_chain)->GetCurrentBackBufferIndex(); }

std::expected<ID3D12Resource*, WinError> real_back_buffer(void* swap_chain, u32 index) {
  ID3D12Resource* back = nullptr;
  const HRESULT hr = static_cast<IDXGISwapChain3*>(swap_chain)->GetBuffer(index, __uuidof(ID3D12Resource),
                                                                          reinterpret_cast<void**>(&back));
  if (FAILED(hr)) return std::unexpected(error_from_thread(hr));
  return back;
}

i32 real_present(void* swap_chain, u32 interval, u32 flags) {
  graphics_present(true);
  const HRESULT result = static_cast<IDXGISwapChain3*>(swap_chain)->Present(interval, flags);
  graphics_present(false);
  return result;
}

bool real_late() { return late(); }

u64 real_finished() { return finished(); }

void real_list_reset(list::HostList* list) { list->reset(); }

ID3D12GraphicsCommandList* real_command_list(list::HostList* list) { return list->list; }

void real_cardzones_layer(ID3D12GraphicsCommandList* list, bool ahead, const char* name) {
  cardzones::layer(list, ahead, name);
}

void real_cardzones_layer_close(ID3D12GraphicsCommandList* list) { cardzones::layer_close(list); }

std::pair<std::vector<barriers::Texture>, std::vector<barriers::Texture>> real_bracket(
    const resource::HostTexture& texture, u32 access) {
  return barriers::bracket(texture, access);
}

void real_record_textures(ID3D12GraphicsCommandList* list, std::span<const barriers::Texture> textures) {
  barriers::record_textures(list, textures);
}

void real_barrier(ID3D12GraphicsCommandList* list, const Transition& t) {
  const D3D12_RESOURCE_BARRIER b = transition(t);
  list->ResourceBarrier(1, &b);
}

void real_copy_resource(ID3D12GraphicsCommandList* list, ID3D12Resource* to, ID3D12Resource* from) {
  list->CopyResource(to, from);
}

bool real_planes_record(const Host& host, ID3D12GraphicsCommandList* list, ID3D12Resource* back,
                        std::array<u32, 2> size, i32 format, ID3D12Resource* plane, i32 viewed, bool blend) {
  return planes::record(host.device, list, back, size, static_cast<u32>(format), plane, static_cast<u32>(viewed),
                        blend);
}

bool real_overlay_shown() { return overlay::shown(); }

std::optional<std::vector<ID3D12Resource*>> real_overlay_record(const Host& host, ID3D12GraphicsCommandList* list,
                                                               ID3D12Resource* back, i32 format, u32 width,
                                                               u32 height) {
  std::vector<ID3D12Resource*> buffers =
      overlay::record(host.device, list, back, static_cast<u32>(format), width, height);
  if (buffers.empty()) return std::nullopt;
  return buffers;
}

// The overlay's buffers, held by the retirement until the list that copies from them has run.
struct Held {
  std::vector<ID3D12Resource*> buffers;
  explicit Held(std::vector<ID3D12Resource*> b) : buffers(std::move(b)) {}
  Held(Held&& o) noexcept : buffers(std::exchange(o.buffers, {})) {}
  Held(const Held&) = delete;
  Held& operator=(const Held&) = delete;
  Held& operator=(Held&&) = delete;
  ~Held() {
    for (ID3D12Resource* b : buffers) b->Release();
  }
};

void real_retire(std::vector<ID3D12Resource*> buffers) { retire(Held(std::move(buffers))); }

u64 real_reflex_presenting() { return reflex::presenting(); }

i64 real_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void real_present_ahead(u64 flown, u64 air, i64 took_ns) {
  present_ahead_at(flown, air, static_cast<u64>(took_ns < 0 ? 0 : took_ns) / 1000, now_us());
}

void real_meter_frame(Meter& meter, void* hwnd) {
  graphics_frame();
  meter.frame(hwnd);
}

}  // namespace

ShowCalls detail::real_show_calls() {
  ShowCalls c;
  c.desc = &real_desc;
  c.print_line = &real_print_line;
  c.for_planes = &real_for_planes;
  c.exposure_active = &real_exposure_active;
  c.aspect_viewport = &real_aspect_viewport;
  c.resize_buffers = &real_resize_buffers;
  c.back_index = &real_back_index;
  c.back_buffer = &real_back_buffer;
  c.present = &real_present;
  c.late = &real_late;
  c.finished = &real_finished;
  c.list_reset = &real_list_reset;
  c.command_list = &real_command_list;
  c.cardzones_layer = &real_cardzones_layer;
  c.cardzones_layer_close = &real_cardzones_layer_close;
  c.bracket = &real_bracket;
  c.record_textures = &real_record_textures;
  c.barrier = &real_barrier;
  c.copy_resource = &real_copy_resource;
  c.planes_record = &real_planes_record;
  c.overlay_shown = &real_overlay_shown;
  c.overlay_record = &real_overlay_record;
  c.retire = &real_retire;
  c.reflex_presenting = &real_reflex_presenting;
  c.now_ns = &real_now_ns;
  c.present_ahead = &real_present_ahead;
  c.meter_frame = &real_meter_frame;
  return c;
}

}  // namespace larp::gpu::host
