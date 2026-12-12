// host.rs's Host: the host GPU's device, queues and fences (struct Host), its making (create) and the process's one
// Host (host(), host_if_initialized, host_cell). Every call create() makes outside this file goes through
// `CreateCalls` (host_win.cpp fills the real ones; D3D12 objects through 5a's DeviceCalls), so that create() runs on
// stand-ins in tests and the refdiff. Objects are opaque pointers holding one reference each (released through
// DeviceCalls::release). Lines go through DeviceCalls::log.
#pragma once

#include <array>
#include <atomic>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <source_location>
#include <string_view>

#include "larp/core/base.h"
#include "larp/gpu/host_device.h"

struct ID3D12Device;
struct ID3D12Resource;
struct ID3D12Heap;

namespace larp::gpu::hostmem {
enum class Pool : usize;
}  // namespace larp::gpu::hostmem

namespace larp::gpu::host {

// pipeline::blobs' WindowsIdentity (opaque; set_windows_identity takes it).
struct WindowsIdentity;

// D3D12 values create() passes.
inline constexpr i32 kListDirect = 0;
inline constexpr i32 kListCopy = 3;
// queues::COMPUTE_TYPE: the compute queue is a direct one.
inline constexpr i32 kComputeType = kListDirect;
inline constexpr u32 kGbvDisableStateTracking = 1;
inline constexpr i32 kDredForcedOn = 2;

// D3D12GetDebugInterface's interfaces create() asks for.
enum class DebugInterface : u8 { Debug, Dred };

// HRESULTs are i32 (< 0: failed; the windows crate's Error then takes the thread's error info).
struct CreateCalls {
  // crate::pipeline::prepare_host (unset: pipeline::prepare_host).
  void (*prepare_host)() = nullptr;
  // crate::pix::load, pix::capturing, pix::mark_attached (unset: pix_module.h's).
  void (*pix_load)() = nullptr;
  bool (*pix_capturing)() = nullptr;
  void (*pix_mark_attached)() = nullptr;
  // host.rs's d3d12_debug_on, d3d12_gbv_on (with the debug layer only), dred_on: switches read once per run.
  bool (*debug_on)() = nullptr;
  bool (*gbv_on)() = nullptr;
  bool (*dred_on)() = nullptr;
  // D3D12GetDebugInterface: its HRESULT; `*out` the interface, if given.
  i32 (*debug_interface)(DebugInterface which, void** out) = nullptr;
  // ID3D12Debug::EnableDebugLayer; its cast to ID3D12Debug1 (1) or ID3D12Debug2 (2).
  void (*enable_debug_layer)(void* layer) = nullptr;
  i32 (*debug_cast)(void* layer, u32 which, void** out) = nullptr;
  // ID3D12Debug1::SetEnableGPUBasedValidation, ID3D12Debug2::SetGPUBasedValidationFlags.
  void (*set_gbv)(void* debug1, bool on) = nullptr;
  void (*set_gbv_flags)(void* debug2, u32 flags) = nullptr;
  // The DRED settings' SetAutoBreadcrumbsEnablement, SetPageFaultEnablement.
  void (*dred_breadcrumbs)(void* settings, i32 enablement) = nullptr;
  void (*dred_page_faults)(void* settings, i32 enablement) = nullptr;
  // crate::slfg::backend_streamline, init, device_made (the queue made through Streamline's proxy, or null).
  bool (*streamline)() = nullptr;
  void (*slfg_init)() = nullptr;
  void* (*slfg_device_made)(ID3D12Device* device) = nullptr;
  // host.rs's build_name (unset: LARP_BUILD as compiled, trimmed, else "dev").
  std::string_view (*build_name)() = nullptr;
  // host.rs's on_wine (unset: ntdll exports wine_get_version).
  bool (*on_wine)() = nullptr;
  // GetModuleHandleW(name).is_ok().
  bool (*module_loaded)(const wchar_t* name) = nullptr;
  // create_host_device (unset: host_device.h's).
  std::expected<ID3D12Device*, WinError> (*host_device)() = nullptr;
  // crate::pipeline::samplers::prime, crate::tdr::log, larp_shader::emit::set_host_max_wave.
  void (*samplers_prime)(ID3D12Device* device) = nullptr;
  void (*tdr_log)() = nullptr;
  void (*set_host_max_wave)(u32 lanes) = nullptr;
  // device.cast::<ID3D12InfoQueue>.
  i32 (*info_queue)(ID3D12Device* device, void** out) = nullptr;
  // CreateCommandQueue(type), CreateFence(0, NONE), CreateEventW(None, false, false, None).
  i32 (*create_queue)(ID3D12Device* device, i32 type, void** out) = nullptr;
  i32 (*create_fence)(ID3D12Device* device, u64 value, void** out) = nullptr;
  i32 (*create_event)(void** out) = nullptr;
  // GetDescriptorHandleIncrementSize(RTV).
  u32 (*rtv_size)(ID3D12Device* device) = nullptr;
  // CreateDXGIFactory2::<IDXGIFactory4>(0); its EnumAdapterByLuid::<IDXGIAdapter3>.
  i32 (*factory4)(void** out) = nullptr;
  i32 (*adapter_by_luid)(void* factory, Luid luid, void** out) = nullptr;
  // Told the host's adapter once it is found (an IDXGIAdapter3; null: none), before the identity: emit's
  // set_host_nvidia. Unset: nothing.
  void (*adapter_found)(void* adapter) = nullptr;
  // host.rs's windows_pipeline_identity (null: none) and pipeline::blobs' set_windows_identity (null: None); unset:
  // none and nothing (switch_create_hooks_win.cpp fills them).
  WindowsIdentity* (*pipeline_identity)(void* adapter, bool pix) = nullptr;
  void (*set_windows_identity)(WindowsIdentity* identity) = nullptr;
  // What host() runs on a device made: require_shader_caps(device, on_wine()) and require_ray_queries(device,
  // on_wine(), LARP_ALLOW_NO_RT) unset (host_adapter.h's).
  void (*require_shader_caps)(ID3D12Device* device) = nullptr;
  void (*require_ray_queries)(ID3D12Device* device) = nullptr;
};
// The calls in use (unset entries: the real ones).
[[nodiscard]] const CreateCalls& create_calls() noexcept;
// Sets the calls (tests, refdiff); set entries replace the real ones.
void set_create_calls(const CreateCalls& calls) noexcept;
// The real calls (host_win.cpp).
[[nodiscard]] CreateCalls real_create_calls() noexcept;

// A value behind its own lock (the Rust's Mutex<T>).
template <class T>
struct Locked {
  std::mutex lock;
  T value{};
};

// A buffer in the upload heap and its mapping (Host::upload_buffer).
struct UploadBuffer {
  ID3D12Resource* buffer = nullptr;
  u8* data = nullptr;
};
// A buffer and its mapping (Host::shared_scratch, shared_buffer, card_mapped_buffer(_as)).
using MappedBuffer = UploadBuffer;
// A buffer over a heap of its own and the heap (Host::uav_buffer_in_heap; the caller's references).
struct HeapBuffer {
  ID3D12Resource* buffer = nullptr;
  ID3D12Heap* heap = nullptr;
};

// The host GPU (host.rs's struct Host). Made by create(); its destructor releases its objects in the Rust's field
// order (the event handle is not closed: the Rust's HANDLE is not dropped either).
struct Host {
  ID3D12Device* device = nullptr;
  // The host queues, by queues::GRAPHICS and COMPUTE, and each one's fence.
  std::array<void*, 2> queues{};
  std::array<void*, 2> fences{};
  // The last value signalled on each queue's fence, behind the submission lock.
  Locked<std::array<u64, 2>> submitted;
  // The same values once their signals are on the queues.
  std::array<std::atomic<u64>, 2> signalled{};
  // Per queue, the value of the other queue's fence it was told to wait for last.
  Locked<std::array<u64, 2>> waited;
  // Per host queue, the other queue's fence value the title's waits put its work behind.
  std::array<std::atomic<u64>, 2> ordered{};
  std::atomic<bool> sends_made{false};
  std::atomic<u64> sends_at{0};
  // The copy queue and its fence; the last value signalled; per host queue the value it waited for last.
  void* copy_queue = nullptr;
  void* copy_fence = nullptr;
  std::atomic<u64> copy_sent{0};
  Locked<std::array<u64, 2>> copy_waited;
  // Signalled on the graphics queue behind each send that maps chunks of the pieces' buffers.
  void* tiles_fence = nullptr;
  std::atomic<u64> tiles_sent{0};
  std::atomic<u64> tiles_waited{0};
  // Waited on under the submission lock, for fences[GRAPHICS].
  void* event = nullptr;
  // The size of a render target descriptor.
  u32 rtv_size = 0;
  // With LARP_D3D12_DEBUG on: the debug layer's ID3D12InfoQueue.
  void* messages = nullptr;
  // The presenter (host-20b): its lock and, until then, none.
  Locked<void*> presenter;
  // Per host queue, the lock of its stack of open PIX BeginEvent scopes (the stack: host-17).
  std::array<std::mutex, 2> pix_queue_events;
  // The adapter the device is on (IDXGIAdapter3; null: the system does not name it).
  void* adapter = nullptr;

  // Host's answers, each asked once (host_answers.cpp; the Rust's OnceLock statics, one Host per process) and
  // held to the Host's end. mesh_shaders and depth_bounds say their answer as it is asked.
  [[nodiscard]] bool mesh_shaders();
  // The device as ID3D12Device10 where it reports relaxed format casting (the Host's reference; null: it does
  // not), whether it does, and whether the device has that interface.
  [[nodiscard]] Casting format_casting();
  // The device as ID3D12Device10 (the Host's reference; null: none).
  [[nodiscard]] ID3D12Device10* device10();
  [[nodiscard]] bool depth_bounds();
  // A native Windows NVIDIA Blackwell card; its driver's version (on_wine as CreateCalls::on_wine answers).
  [[nodiscard]] bool is_nvidia_blackwell();
  [[nodiscard]] std::optional<u32> nvidia_driver_version();
  struct Answers {
    std::once_flag mesh_asked, casting_asked, device10_asked, bounds_asked, blackwell_asked, version_asked;
    bool mesh = false;
    Casting casting;
    ID3D12Device10* device10 = nullptr;
    bool bounds = false;
    bool blackwell = false;
    std::optional<u32> version;
  };
  Answers answers;

  // Host buffers (host_buffers.cpp; the caller's references). A buffer of `size` bytes the card writes and we
  // read, in the state copies into it need (COPY_DEST), counted in `pool`: a piece of a heap of ours, else a
  // committed one (null: none; said).
  [[nodiscard]] ID3D12Resource* read_back_buffer(
      hostmem::Pool pool, u64 size, const std::source_location& caller = std::source_location::current());
  // A buffer in the upload heap, mapped for writing, counted in `pool` (nullopt: none; said).
  [[nodiscard]] std::optional<UploadBuffer> upload_buffer(
      hostmem::Pool pool, u64 size, const std::source_location& caller = std::source_location::current());
  // (host_shared.cpp.) A buffer in system memory the CPU maps (write-back) and shaders read and write, in the
  // common state, counted in `pool`, for a taker that writes every byte it later reads: a piece of a heap of
  // ours, not zeroed, else shared_buffer's (nullopt: none).
  [[nodiscard]] std::optional<MappedBuffer> shared_scratch(
      hostmem::Pool pool, u64 size, const std::source_location& caller = std::source_location::current());
  // A committed (so zeroed) buffer in system memory the CPU maps and shaders read and write (nullopt: none;
  // said).
  [[nodiscard]] std::optional<MappedBuffer> shared_buffer(
      hostmem::Pool pool, u64 size, const std::source_location& caller = std::source_location::current());
  // A buffer in the card's memory the CPU maps (write-combined: write it, do not read it) and shaders read, in
  // the common state, counted in `pool`: D3D12's GPU_UPLOAD heaps where the device has them, else NVAPI
  // CPU-visible video memory where asked for and over 256 MiB (the way asked once; nullopt: neither, or none
  // made, said). _as with `uav`: shaders may also write it.
  [[nodiscard]] std::optional<MappedBuffer> card_mapped_buffer(hostmem::Pool pool, u64 size);
  [[nodiscard]] std::optional<MappedBuffer> card_mapped_buffer_as(hostmem::Pool pool, u64 size, bool uav);
  // (host_card.cpp; the caller's references.) A buffer in the card's memory shaders may write (unordered
  // access) and indirect execution may read, committed in the common state, counted in `pool` (null: none;
  // said where D3D12 failed).
  [[nodiscard]] ID3D12Resource* uav_buffer(
      hostmem::Pool pool, u64 size, const std::source_location& caller = std::source_location::current());
  // Title memory synchronized with enhanced barriers, made through ID3D12Device10 in the undefined layout:
  // placed at `offset` of `heap`, or (heap null) committed and counted in the copies' pool (null: none, also
  // where the device is no ID3D12Device10).
  [[nodiscard]] ID3D12Resource* owned_title_buffer(u64 size, ID3D12Heap* heap, u64 offset);
  // A buffer as uav_buffer's of `size` bytes placed at byte `lead` of a heap of its own in the card's memory,
  // `lead + size` bytes (saturating), with the heap, counted in `pool`; zeroed, as the heap is new.
  [[nodiscard]] std::optional<HeapBuffer> uav_buffer_in_heap(
      hostmem::Pool pool, u64 size, u64 lead,
      const std::source_location& caller = std::source_location::current());
  // A buffer as uav_buffer's of `size` bytes placed at byte `from` of `heap` (uav_buffer_in_heap's): it shows
  // the heap's bytes from `from` on (null: none; said).
  [[nodiscard]] ID3D12Resource* uav_buffer_from(ID3D12Heap* heap, u64 from, u64 size);

  Host() = default;
  Host(const Host&) = delete;
  Host& operator=(const Host&) = delete;
  ~Host();
};

// Makes the host device and its queues (host.rs's create).
[[nodiscard]] std::expected<std::unique_ptr<Host>, WinError> create();

// The process's one Host, made on first use (OnceLock<Option<Host>>).
struct HostCell {
  std::mutex lock;
  std::atomic<bool> done{false};
  std::unique_ptr<Host> host;
};
[[nodiscard]] HostCell& host_cell() noexcept;
// The cell's host if it was made (host.rs's `initialized`).
[[nodiscard]] Host* initialized(HostCell& cell) noexcept;
// The host, if another caller has already made it.
[[nodiscard]] Host* host_if_initialized() noexcept;
// The host, made on the first call (null: no D3D12 device; said once).
[[nodiscard]] Host* host();

// Fills what of the hook tables host() and Host answer (host_answers.cpp): host_report's host_present,
// removed_reason, has_messages; hostmem's host_device, host_video_memory_groups; cardmem's host_initialized,
// host_video_memory; texheap's host_device; draw's host_present, host_depth_bounds. Every other entry of those
// tables is kept. Nothing of the running program calls it yet (host-21's install will).
void fill_host_hooks();

// Fills shadow's LookupHooks shared_buffer, uav_buffer, uav_buffer_in_heap, owned_title_buffer, card_mapped_buffer,
// name, gpu_address, host_present and CopyHooks shape, buffer_from from the Host (host_hooks.cpp; shadow.rs's calls into host.rs:
// the copies' pool, the fed heap's for a heap of its own, card-mapped buffers shaders may write). Every other entry
// of those tables is kept. Nothing of the running program calls it yet (host-21's install will).
void fill_buffer_hooks();

namespace detail {
// Empties the cell, giving back its host (tests and the refdiff; the Rust's OnceLock is never emptied).
[[nodiscard]] std::unique_ptr<Host> reset_host_cell() noexcept;
}  // namespace detail

}  // namespace larp::gpu::host
