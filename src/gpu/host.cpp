// host.rs's Host: struct Host (68-131), HOST/host()/host_if_initialized/host_cell (2516-2548) and create()
// (3085-3241). The calls outside are `CreateCalls` (host_win.cpp), D3D12's objects released through DeviceCalls.
#include "larp/gpu/host.h"

#include <format>
#include <string>
#include <utility>

#include "larp/gpu/host_adapter.h"

namespace larp::gpu::host {

namespace {

std::atomic<const CreateCalls*> g_calls{nullptr};

void say(Level level, std::string_view text) {
  if (auto log = device_calls().log) {
    log(level, text);
  } else {
    log_text(level, "larp_gpu::host", text);
  }
}

void release(void* object) {
  if (object != nullptr && device_calls().release != nullptr) device_calls().release(object);
}

// One reference, let go at the end of its scope as the Rust drops a local (locals in reverse order of making).
struct Ref {
  void* p = nullptr;
  Ref() = default;
  explicit Ref(void* object) : p(object) {}
  Ref(const Ref&) = delete;
  Ref& operator=(const Ref&) = delete;
  ~Ref() { release(p); }
  void* take() noexcept { return std::exchange(p, nullptr); }
};

// A failed call the Rust turns into an Error it drops: the thread's error info is taken all the same.
void dropped(i32 hr) {
  if (hr < 0) (void)error_from_thread(hr);
}

// A &str as Debug writes it (tracing's field of a str).
std::string debug_str(std::string_view s) {
  std::string out = "\"";
  for (const char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\0': out += "\\0"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20 || c == 0x7f) {
          out += std::format("\\u{{{:x}}}", static_cast<unsigned>(static_cast<unsigned char>(c)));
        } else {
          out += c;
        }
    }
  }
  return out + "\"";
}

}  // namespace

const CreateCalls& create_calls() noexcept {
  const CreateCalls* calls = g_calls.load(std::memory_order_acquire);
  if (calls == nullptr) {
    static const CreateCalls* const real = new CreateCalls(real_create_calls());
    return *real;
  }
  return *calls;
}

void set_create_calls(const CreateCalls& calls) noexcept {
  CreateCalls m = real_create_calls();
  auto take = [](auto& into, auto from) {
    if (from != nullptr) into = from;
  };
  take(m.prepare_host, calls.prepare_host);
  take(m.pix_load, calls.pix_load);
  take(m.pix_capturing, calls.pix_capturing);
  take(m.pix_mark_attached, calls.pix_mark_attached);
  take(m.debug_on, calls.debug_on);
  take(m.gbv_on, calls.gbv_on);
  take(m.dred_on, calls.dred_on);
  take(m.debug_interface, calls.debug_interface);
  take(m.enable_debug_layer, calls.enable_debug_layer);
  take(m.debug_cast, calls.debug_cast);
  take(m.set_gbv, calls.set_gbv);
  take(m.set_gbv_flags, calls.set_gbv_flags);
  take(m.dred_breadcrumbs, calls.dred_breadcrumbs);
  take(m.dred_page_faults, calls.dred_page_faults);
  take(m.streamline, calls.streamline);
  take(m.slfg_init, calls.slfg_init);
  take(m.slfg_device_made, calls.slfg_device_made);
  take(m.build_name, calls.build_name);
  take(m.on_wine, calls.on_wine);
  take(m.module_loaded, calls.module_loaded);
  take(m.host_device, calls.host_device);
  take(m.samplers_prime, calls.samplers_prime);
  take(m.tdr_log, calls.tdr_log);
  take(m.set_host_max_wave, calls.set_host_max_wave);
  take(m.info_queue, calls.info_queue);
  take(m.create_queue, calls.create_queue);
  take(m.create_fence, calls.create_fence);
  take(m.create_event, calls.create_event);
  take(m.rtv_size, calls.rtv_size);
  take(m.factory4, calls.factory4);
  take(m.adapter_by_luid, calls.adapter_by_luid);
  take(m.adapter_found, calls.adapter_found);
  take(m.pipeline_identity, calls.pipeline_identity);
  take(m.set_windows_identity, calls.set_windows_identity);
  take(m.require_shader_caps, calls.require_shader_caps);
  take(m.require_ray_queries, calls.require_ray_queries);
  g_calls.store(new CreateCalls(m), std::memory_order_release);
}

Host::~Host() {
  // The Rust's field order.
  release(device);
  release(queues[0]);
  release(queues[1]);
  release(fences[0]);
  release(fences[1]);
  release(copy_queue);
  release(copy_fence);
  release(tiles_fence);
  release(messages);
  release(adapter);
  // The answers' references (the Rust's statics, never dropped) last.
  release(answers.casting.device);
  release(answers.device10);
}

std::expected<std::unique_ptr<Host>, WinError> create() {
  const CreateCalls& c = create_calls();
  // Before the device: vkd3d-proton reads its options when it is made; PIX's capture libraries hook its making.
  // (NVIDIA's Aftermath is the Rust's feature "aftermath", off in every build.)
  c.prepare_host();
  c.pix_load();
  // The debug layer under its switch, in every build.
  const bool debug = c.debug_on();
  if (debug) {
    Ref layer;
    const i32 hr = c.debug_interface(DebugInterface::Debug, &layer.p);
    if (hr >= 0) {
      if (layer.p != nullptr) {
        c.enable_debug_layer(layer.p);
        say(Level::Info, "D3D12 debug layer: on (LARP_D3D12_DEBUG)");
      } else {
        say(Level::Warn, "D3D12 debug layer: not available, no interface (LARP_D3D12_DEBUG)");
      }
    } else {
      const WinError e = error_from_thread(hr);
      say(Level::Warn, std::format("D3D12 debug layer: not available (LARP_D3D12_DEBUG) error={}", error_text(e)));
    }
    // GPU-based validation (LARP_D3D12_GBV), without state tracking.
    if (c.gbv_on() && layer.p != nullptr) {
      {
        Ref d1;
        const i32 h1 = c.debug_cast(layer.p, 1, &d1.p);
        if (h1 >= 0 && d1.p != nullptr) {
          c.set_gbv(d1.p, true);
          say(Level::Info, "D3D12 debug layer: GPU-based validation on (LARP_D3D12_GBV)");
        } else {
          dropped(h1);
          say(Level::Warn, "D3D12 debug layer: GPU-based validation not available (LARP_D3D12_GBV)");
        }
      }
      Ref d2;
      const i32 h2 = c.debug_cast(layer.p, 2, &d2.p);
      if (h2 >= 0 && d2.p != nullptr) {
        c.set_gbv_flags(d2.p, kGbvDisableStateTracking);
      } else {
        dropped(h2);
      }
    }
  }
  // Device-removed data, read when the device is removed.
  if (c.dred_on()) {
    Ref dred;
    const i32 hr = c.debug_interface(DebugInterface::Dred, &dred.p);
    if (hr >= 0 && dred.p != nullptr) {
      c.dred_breadcrumbs(dred.p, kDredForcedOn);
      c.dred_page_faults(dred.p, kDredForcedOn);
      say(Level::Info, "device-removed data on (LARP_D3D12_DRED): breadcrumbs and page faults");
    } else {
      dropped(hr);
      say(Level::Warn, "device-removed data asked (LARP_D3D12_DRED) but this D3D12 gave no settings for it");
    }
  }
  // Streamline, only on explicit opt-in, loaded before the device.
  if (c.streamline()) c.slfg_init();
  const std::string_view build = c.build_name();
  say(Level::Info, std::format("LarpCity (github.com/larpcity/larp): larp build {} build={}", build, debug_str(build)));
  const bool native = !c.on_wine();
  // PIX can also launch this process with the GPU capturer already loaded.
  const bool pix = native && (c.pix_capturing() || c.module_loaded(L"WinPixGpuCapturer.dll"));
  if (pix || (native && c.module_loaded(L"WinPixTimingCapturer.dll"))) c.pix_mark_attached();
  auto made = c.host_device();
  if (!made) return std::unexpected(std::move(made.error()));
  Ref device(*made);
  auto* const dev = static_cast<ID3D12Device*>(device.p);
  // Before anything else has a static sampler.
  c.samplers_prime(dev);
  c.tdr_log();
  // The widest wave the GPU runs.
  Features o1;
  if (const i32 hr = device_calls().check_feature(dev, Feature::Options1, &o1); hr >= 0) {
    say(Level::Info, std::format("host device: wave lanes min={} max={}", o1.wave_min, o1.wave_max));
    c.set_host_max_wave(o1.wave_max);
  } else {
    dropped(hr);
  }
  Ref messages;
  if (debug) {
    if (const i32 hr = c.info_queue(dev, &messages.p); hr < 0) {
      dropped(hr);
      messages.p = nullptr;
    }
  }
  // With Streamline's frame generation the direct queue is made through its device proxy.
  Ref queue(c.slfg_device_made(dev));
  if (queue.p == nullptr) {
    if (const i32 hr = c.create_queue(dev, kListDirect, &queue.p); hr < 0) return std::unexpected(error_from_thread(hr));
  }
  Ref compute;
  if (const i32 hr = c.create_queue(dev, kComputeType, &compute.p); hr < 0) return std::unexpected(error_from_thread(hr));
  Ref fence;
  if (const i32 hr = c.create_fence(dev, 0, &fence.p); hr < 0) return std::unexpected(error_from_thread(hr));
  Ref compute_fence;
  if (const i32 hr = c.create_fence(dev, 0, &compute_fence.p); hr < 0) return std::unexpected(error_from_thread(hr));
  Ref copy_queue;
  if (const i32 hr = c.create_queue(dev, kListCopy, &copy_queue.p); hr < 0) return std::unexpected(error_from_thread(hr));
  Ref copy_fence;
  if (const i32 hr = c.create_fence(dev, 0, &copy_fence.p); hr < 0) return std::unexpected(error_from_thread(hr));
  Ref tiles_fence;
  if (const i32 hr = c.create_fence(dev, 0, &tiles_fence.p); hr < 0) return std::unexpected(error_from_thread(hr));
  void* event = nullptr;
  if (const i32 hr = c.create_event(&event); hr < 0) return std::unexpected(error_from_thread(hr));
  const u32 rtv_size = c.rtv_size(dev);
  Ref adapter;
  {
    Ref factory;
    if (const i32 hf = c.factory4(&factory.p); hf >= 0) {
      const Luid luid = device_calls().adapter_luid(dev);
      if (const i32 ha = c.adapter_by_luid(factory.p, luid, &adapter.p); ha < 0) {
        dropped(ha);
        adapter.p = nullptr;
      }
    } else {
      dropped(hf);
      factory.p = nullptr;
    }
  }  // The factory goes here, as the Rust's closure drops it.
  if (c.adapter_found != nullptr) c.adapter_found(adapter.p);
  if (native) c.set_windows_identity(adapter.p == nullptr ? nullptr : c.pipeline_identity(adapter.p, pix));
  say(Level::Info, "host device: D3D12 device made");
  auto host = std::make_unique<Host>();
  host->device = static_cast<ID3D12Device*>(device.take());
  host->queues = {queue.take(), compute.take()};
  host->fences = {fence.take(), compute_fence.take()};
  host->copy_queue = copy_queue.take();
  host->copy_fence = copy_fence.take();
  host->tiles_fence = tiles_fence.take();
  host->event = event;
  host->rtv_size = rtv_size;
  host->messages = messages.take();
  host->adapter = adapter.take();
  return host;
}

// ---- the process's Host ----

HostCell& host_cell() noexcept {
  static HostCell* const cell = new HostCell();  // never freed, as the Rust's static
  return *cell;
}

Host* initialized(HostCell& cell) noexcept {
  return cell.done.load(std::memory_order_acquire) ? cell.host.get() : nullptr;
}

Host* host_if_initialized() noexcept { return initialized(host_cell()); }

Host* host() {
  HostCell& cell = host_cell();
  if (cell.done.load(std::memory_order_acquire)) return cell.host.get();
  const std::lock_guard<std::mutex> hold(cell.lock);
  if (!cell.done.load(std::memory_order_relaxed)) {
    auto made = create();
    if (made) {
      const CreateCalls& c = create_calls();
      c.require_shader_caps((*made)->device);
      c.require_ray_queries((*made)->device);
      cell.host = std::move(*made);
    } else {
      say(Level::Error, std::format("host device: no D3D12 device; command lists will not run error={}",
                                    error_text(made.error())));
    }
    cell.done.store(true, std::memory_order_release);
  }
  return cell.host.get();
}

namespace detail {
std::unique_ptr<Host> reset_host_cell() noexcept {
  HostCell& cell = host_cell();
  const std::lock_guard<std::mutex> hold(cell.lock);
  cell.done.store(false, std::memory_order_release);
  return std::move(cell.host);
}
}  // namespace detail

}  // namespace larp::gpu::host
