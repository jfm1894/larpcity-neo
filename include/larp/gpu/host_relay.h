// host.rs's card work before and after a submission (larp-gpu at 06c7b857, gpu-host-16a; host.rs 8942-9463):
// Host::make_card_work (the compare's shader compiled, its results buffer, root signature, pipeline and lists, and with
// inflight_fetch the fetch inside flights through make_card_inflight), card_before (what changed on the CPU's side of
// copies in the card's memory sent up and hashed again, the copies between host copies, the compare of the declared
// ranges with the fetch inside the flight, recorded in lists of the layer's own), card_results_low and card_done.
//
// Differences from the Rust: these are free functions taking the Host (host.h stays as it is); card_before's `_runs`
// (unused in the Rust) is left out. Every call outside this file goes through `RelayCalls`: D3DCompile, the D3D12 calls
// (CreateComputePipelineState, the allocators' and lists' commands, the queue's ExecuteCommandLists,
// GetGPUVirtualAddress), host_cardwork.h's root signatures, Host::shared_buffer/uav_buffer, host::name, shadow's
// card_dirty, cardzones' layer/layer_close, host::fail and the log; and the Host methods of other steps: own_pair
// (gpu-host-15a), card_sent and behind_copies (15b), flights and order (17). Those five are unset until host-21 (or
// their steps) point them at the Host's: own_pair answers none (a failed make), card_sent and behind_copies do
// nothing, flights none, order false. A fail entry that returns (tests) makes the function return at once (none).
// The copies' card sides are the Shadow's own (card_sides, card_make_before, card_span, card_run).
//
// Include it after shadow_copy.h and shadow_lookup.h: the <windows.h> it brings defines `small`.
#pragma once

#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_cardwork.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_planes.h"
#include "larp/gpu/host_plan.h"
#include "larp/gpu/host_touch.h"
#include "larp/gpu/shadow_copy.h"

namespace larp::gpu::host {

// What the card work calls outside host_relay.cpp. Unset: the real ones (host_relay_win.cpp), or for the Host methods
// of other steps the defaults above.
struct RelayCalls {
  // ---- Host methods of other steps (host-21 points them at the Host's) ----
  // Host::own_pair (15a): an allocator and a closed list of their own (none: could not be made).
  std::optional<Prelude> (*own_pair)(Host& host) = nullptr;
  // Host::card_sent (15b): lists of ours just went to host queue `queue`.
  void (*card_sent)(Host& host, usize queue) = nullptr;
  // Host::behind_copies (15b): host queue `queue` goes behind the copy queue's sends.
  void (*behind_copies)(Host& host, usize queue) = nullptr;
  // Host::flights (17): the flights of host queue `of` above `floor` (oldest first; a touch null: not known) given to
  // `f` with the value of `of`'s fence the other queue was told to wait for. False (and `f` not called): none.
  bool (*flights)(Host& host, usize of, u64 floor, const std::function<void(std::span<const FlightAt>, u64)>& f) =
      nullptr;
  // Host::order (17): host queue `queue` goes behind the other's fence at `value`, counted for `why`; whether a wait
  // was put on the queue.
  bool (*order)(Host& host, usize queue, u64 value, usize why) = nullptr;

  // ---- the host's ----
  // Host::shared_buffer(pool, size) (the caller's reference; none: none) and Host::uav_buffer (null: none).
  std::optional<MappedBuffer> (*shared_buffer)(Host& host, hostmem::Pool pool, u64 size) = nullptr;
  ID3D12Resource* (*uav_buffer)(Host& host, hostmem::Pool pool, u64 size) = nullptr;
  // host::name.
  void (*name)(ID3D12Resource* object, std::string_view text) = nullptr;
  // card_compare_root_signature / card_fetch_root_signature (host_cardwork.h's; the caller's reference).
  std::expected<ID3D12RootSignature*, WinError> (*compare_root)(ID3D12Device* device) = nullptr;
  std::expected<ID3D12RootSignature*, WinError> (*fetch_root)(ID3D12Device* device) = nullptr;
  // shadow::card_dirty.
  std::vector<std::pair<shadow::ShadowRef, std::vector<shadow::Range>>> (*card_dirty)(u64 sent_as) = nullptr;
  // cardzones::layer and layer_close.
  void (*layer)(ID3D12GraphicsCommandList* list, bool ahead, const char* name) = nullptr;
  void (*layer_close)(ID3D12GraphicsCommandList* list) = nullptr;
  // host::fail (host_report's). Where a stand-in returns, the function returns at once.
  void (*fail)(std::string what) = nullptr;
  // tracing::warn! and debug!, module larp_gpu::host.
  void (*warn)(std::string_view text) = nullptr;
  void (*debug)(std::string_view text) = nullptr;

  // ---- D3DCompile and D3D12 ----
  // D3DCompile(source, name, no defines or includes, entry, target, 0, 0, code, errors if `errors`).
  Compiled (*compile)(std::string_view source, const char* name, const char* entry, const char* target,
                      bool errors) = nullptr;
  // device.CreateComputePipelineState({root, code}) (the caller's reference).
  std::expected<ID3D12PipelineState*, WinError> (*create_compute_pso)(ID3D12Device* device, ID3D12RootSignature* root,
                                                                     std::span<const u8> code) = nullptr;
  // The allocator's Reset; the list's Reset(allocator, no state), Close, cast to ID3D12CommandList (a reference of its
  // own).
  std::expected<void, WinError> (*allocator_reset)(ID3D12CommandAllocator* allocator) = nullptr;
  std::expected<void, WinError> (*list_reset)(ID3D12GraphicsCommandList* list, ID3D12CommandAllocator* allocator) =
      nullptr;
  std::expected<void, WinError> (*close)(ID3D12GraphicsCommandList* list) = nullptr;
  std::expected<ID3D12CommandList*, WinError> (*cast_list)(ID3D12GraphicsCommandList* list) = nullptr;
  // The list's commands: CopyBufferRegion, ResourceBarrier of transition()s, ResourceBarrier of one UAV barrier on
  // every resource, SetComputeRootSignature, SetPipelineState, SetComputeRootShaderResourceView,
  // SetComputeRootUnorderedAccessView, SetComputeRoot32BitConstants, Dispatch.
  void (*copy_buffer_region)(ID3D12GraphicsCommandList* list, ID3D12Resource* to, u64 to_at, ID3D12Resource* from,
                             u64 from_at, u64 bytes) = nullptr;
  void (*transitions)(ID3D12GraphicsCommandList* list, std::span<const Transition> barriers) = nullptr;
  void (*uav_barrier)(ID3D12GraphicsCommandList* list) = nullptr;
  void (*set_root_signature)(ID3D12GraphicsCommandList* list, ID3D12RootSignature* root) = nullptr;
  void (*set_pipeline_state)(ID3D12GraphicsCommandList* list, ID3D12PipelineState* pso) = nullptr;
  void (*set_srv)(ID3D12GraphicsCommandList* list, u32 index, u64 address) = nullptr;
  void (*set_uav)(ID3D12GraphicsCommandList* list, u32 index, u64 address) = nullptr;
  void (*set_constants)(ID3D12GraphicsCommandList* list, u32 index, u32 count, const u32* data, u32 offset) = nullptr;
  void (*dispatch)(ID3D12GraphicsCommandList* list, u32 x, u32 y, u32 z) = nullptr;
  // The queue's (Host::queues') ExecuteCommandLists of one list.
  void (*execute)(void* queue, ID3D12CommandList* list) = nullptr;
  // The resource's GetGPUVirtualAddress.
  u64 (*gpu_address)(ID3D12Resource* resource) = nullptr;
};
[[nodiscard]] const RelayCalls& relay_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one or the default).
void set_relay_calls(const RelayCalls& calls) noexcept;
// The real entries (host_relay_win.cpp); the five Host entries unset.
[[nodiscard]] RelayCalls real_relay_calls() noexcept;

// Host::make_card_work: the compare's shader, its results (a megabyte of PC memory, mapped), root signature and
// pipeline, a sync, a check and a fetch list of its own, and with inflight_fetch the fetch inside flights.
[[nodiscard]] std::expected<CardWork, WinError> make_card_work(Host& host);
// Host::make_card_inflight: CardInflight for `results` bytes of the compare's results; none (said) if the shader or
// the memory cannot be had.
[[nodiscard]] std::optional<CardInflight> make_card_inflight(Host& host, u64 results);
// Host::card_before: before a submission's lists run, for copies in the card's memory: their CPU side's changes sent
// up (and hashed again), the copies between host copies, and the compare of the ranges `back` declares (behind the
// lists; with `flown`, storing its hashes and fetching the flagged pieces inside the flight). None: nothing to do (or
// no CARD_WORK).
[[nodiscard]] std::optional<CardPlan> card_before(Host& host, std::span<const Declared> back, bool flown);
// Host::card_results_low: with late, whether the compare's result area is half taken by plans in the air.
[[nodiscard]] bool card_results_low();
// Host::card_done: the plan's submission ran and its results were read: its lists go back; the result area starts
// again when no plan is out (or without late).
void card_done(CardPlan plan);

}  // namespace larp::gpu::host
