// host.rs's own work on copies in the card's memory (larp-gpu at 06c7b857, gpu-host-13; host.rs 4315-4459,
// 4491-4551, 4646-4706, 5137-5162, 5164-5238): CardWork and CardInflight, the objects the compare and the fetch
// inside flights run on (CARD_WORK, made by Host::make_card_work in gpu-host-16a); root_param_constants,
// root_param_descriptor, root_signature_from_params, card_compare_root_signature and card_fetch_root_signature; the
// two compute shaders' HLSL, CARD_COMPARE_WIDE and CARD_FETCH, verbatim; CARD_PASSES; and of the relay (with late):
// QUEUE_ORDER, FetchMark and RELAY_FETCH, RELAY_STATS, INFLIGHT_STATS, fallback_fetched_mark, inflight_raise and
// inflight_tickets_landed.
//
// Already elsewhere: the inflight slots' constants and arithmetic (host_pure.h), CardRange and CardPlan (host_plan.h),
// StepFrom and Step (list.h, host_defer.h), late (host_flights.h).
//
// Differences from the Rust: D3D12SerializeRootSignature and CreateRootSignature are `CardCalls` entries
// (host_cardwork_win.cpp fills the real ones: the host's serializer, root.h's root::serialize); a mapped buffer's
// (buffer, mapping, bytes) is `Mapped`; the D3D12 objects CardWork holds are `Held` (host_plan.h), let go with it;
// CardInflight::brought's tuples are `Brought`; the statics are `card_counters()` and the mutexes' values
// `card_work()`, `queue_order()`, `relay_fetch()`.
//
// Include it after shadow_copy.h and shadow_lookup.h: the <windows.h> it brings defines `small`.
#pragma once

#include <array>
#include <atomic>
#include <expected>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_plan.h"
#include "larp/gpu/host_pure.h"
#include "larp/gpu/shadow.h"

#include <windows.h>
#include <d3d12.h>

namespace larp::gpu::host {

// A buffer in the PC's memory, mapped for good: the buffer, the mapping's address, its size (bytes, or for
// CardInflight::fetched the slots).
template <class N>
struct MappedAs {
  Held<ID3D12Resource> buffer;
  usize mapping = 0;
  N size = 0;
};
using Mapped = MappedAs<u64>;

// What fetches the old way brought (CardInflight::brought): the copy, offset, length and the highest send whose
// lists were surely on the queue ahead of the fetch.
struct Brought {
  std::shared_ptr<shadow::Shadow> copy;
  usize offset = 0;
  usize len = 0;
  u64 sent = 0;
};

// What the fetch inside flights needs (inflight_fetch, CARD_FETCH).
struct CardInflight {
  Held<ID3D12RootSignature> root;
  Held<ID3D12PipelineState> pso;
  // PC memory, mapped (buffer, mapping, bytes): dword 0 the counter of tickets, then one dword per dword of
  // CardWork::differs, the entry of that piece.
  Mapped table;
  // PC memory, mapped (buffer, mapping, slots of INFLIGHT_SLOT bytes): where the pieces come down.
  MappedAs<u32> fetched;
  // Every ticket below it belongs to a landed flight: its slot may be written over. Raised by the thread that lands
  // flights; read when a compare's list is recorded (an older value only gives fewer slots).
  u32 landed = 0;
  // What fetches the old way brought (copy, offsets, and the highest send whose lists were surely on the queue ahead
  // of the fetch: its order of the queue less one). Dropped once every flight sent up to it has landed.
  std::vector<Brought> brought;
};

// The card's own work on copies in its memory.
struct CardWork {
  // Before a submission's lists: what changed on the copies' CPU side goes to their card side. Those not in use: a
  // plan takes one and gives it back when its submission has run (Host::card_done).
  std::vector<Prelude> sync;
  // After them, in the same submission: the compare of the declared ranges with their bytes from before. As sync.
  std::vector<Prelude> check;
  // After it ran: the pieces that differ come down.
  Prelude fetch;
  Held<ID3D12RootSignature> root;
  Held<ID3D12PipelineState> pso;
  // One dword per piece compared, set where the piece differs: PC memory, mapped (buffer, mapping, bytes).
  Mapped differs;
  // Where the pieces that differ are fetched to: PC memory, mapped.
  std::optional<Mapped> fetched;
  // The dwords of differs taken by plans whose results were not read yet.
  u32 taken = 0;
  // Plans made and not done with (Host::card_done).
  u32 out = 0;
  // The fetch inside flights (inflight_fetch), if it is on and was made.
  std::optional<CardInflight> inflight;
};

// CARD_WORK: Mutex<Option<CardWork>>, used under the submission lock.
struct CardWorkSlot {
  std::mutex mu;
  std::optional<CardWork> work;
};
[[nodiscard]] CardWorkSlot& card_work() noexcept;
// CARD_WORK.lock().is_some() (PlanCalls::card_work's real one).
[[nodiscard]] bool card_work_there();

// The relay's last fetch of card copies' pieces on the graphics queue (Host::relay_card_back): its fence, the value
// signalled behind it, and the value the compute queue was last told to wait for (Host::behind_fetch). Set and read
// with QUEUE_ORDER held.
struct FetchMark {
  Held<ID3D12Fence> fence;
  u64 value = 0;
  u64 told = 0;
};
// RELAY_FETCH: Mutex<Option<FetchMark>>.
struct RelayFetch {
  std::mutex mu;
  std::optional<FetchMark> mark;
};
[[nodiscard]] RelayFetch& relay_fetch() noexcept;

// QUEUE_ORDER: with late, the number of sends of changed ranges to copies in the card's memory so far
// (Host::card_before). Held from the taking of the ranges until their list is on the queue, and while a fetch of
// pieces goes to the queue: a fetch sent with the count at N ran behind sends 1..N and ahead of every later one.
struct QueueOrder {
  std::mutex mu;
  u64 count = 0;
};
[[nodiscard]] QueueOrder& queue_order() noexcept;

// The statics since the last frame-rate line.
struct CardCounters {
  // CARD_PASSES: of our own passes over copies in the card's memory: hash passes after ranges were sent up, the
  // pieces they hashed, and compare passes after the lists.
  std::array<std::atomic<u64>, 3> card_passes{};
  // RELAY_STATS: of the thread that lands flights: landings, flights landed, microseconds it waited for the card with
  // nothing to land, microseconds it waited for fetches of card copies' pieces, microseconds of landing in all.
  std::array<std::atomic<u64>, 5> relay_stats{};
  // INFLIGHT_STATS: with inflight_fetch: pieces merged from the slots their flights fetched them to, their bytes,
  // landings that went the old way because a plan's pieces overflowed the slots, and landings that fetched the old
  // way (for any reason, overflow too).
  std::array<std::atomic<u64>, 4> inflight_stats{};
};
[[nodiscard]] CardCounters& card_counters() noexcept;

// Whether the pieces a flight's compare flags come down to the PC inside the flight itself: late().
[[nodiscard]] bool inflight_fetch();

// The compare of a declared range of a copy in the card's memory with its bytes from before (host.rs's
// CARD_COMPARE_WIDE, verbatim) and the fetch inside a flight (CARD_FETCH, verbatim).
extern const std::string_view kCardCompareWide;
extern const std::string_view kCardFetch;

// What root_signature_from_params calls outside this file. Unset: the real ones.
struct CardCalls {
  // D3D12SerializeRootSignature(desc, version, no error blob): the blob's bytes (no blob: Error::empty).
  std::expected<std::vector<u8>, WinError> (*serialize)(const D3D12_ROOT_SIGNATURE_DESC& desc,
                                                        D3D_ROOT_SIGNATURE_VERSION version) = nullptr;
  // device.CreateRootSignature(0, bytes).
  std::expected<ID3D12RootSignature*, WinError> (*create_root_signature)(ID3D12Device* device,
                                                                         std::span<const u8> bytes) = nullptr;
};
[[nodiscard]] const CardCalls& card_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_card_calls(const CardCalls& calls) noexcept;
[[nodiscard]] CardCalls real_card_calls() noexcept;

// 32-bit constants at b<shader_register>, space 0, visible to all.
[[nodiscard]] D3D12_ROOT_PARAMETER root_param_constants(u32 shader_register, u32 num_32bit_values) noexcept;
// A root descriptor (CBV/SRV/UAV) at register `shader_register`, space 0, visible to all.
[[nodiscard]] D3D12_ROOT_PARAMETER root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE parameter_type,
                                                         u32 shader_register) noexcept;
// Serializes and creates a root signature from `params` (version 1, no static samplers, no flags) without relying
// on HLSL [RootSignature(...)], which Wine's vkd3d-shader drops. The caller owns the object made.
[[nodiscard]] std::expected<ID3D12RootSignature*, WinError> root_signature_from_params(
    ID3D12Device* device, std::span<const D3D12_ROOT_PARAMETER> params);
// CARD_COMPARE_WIDE's: 6 constants, the copy (t0), the hashes (u0), the results (u1).
[[nodiscard]] std::expected<ID3D12RootSignature*, WinError> card_compare_root_signature(ID3D12Device* device);
// CARD_FETCH's: 8 constants, the copy, the tickets' table, the slots and the compare's results.
[[nodiscard]] std::expected<ID3D12RootSignature*, WinError> card_fetch_root_signature(ID3D12Device* device);

// After a fetch the old way taken with the queue's count at `after`, for plans whose highest send is `landed`: up to
// which send the notes of sends to card copies may go (shadow::relay_fetched).
[[nodiscard]] constexpr u64 fallback_fetched_mark(bool inflight, u64 after, std::optional<u64> landed) noexcept {
  if (!inflight) return after;
  if (landed.has_value()) return *landed < after ? *landed : after;
  return 0;
}

// The landed mark of CARD_FETCH's tickets after ticket `k` landed: one past `k` if that is ahead of `landed`, in
// wrapping order, else `landed`.
[[nodiscard]] constexpr u32 inflight_raise(u32 landed, u32 k) noexcept {
  const u32 next = k + 1;
  return static_cast<i32>(next - landed) > 0 ? next : landed;
}

// With inflight_fetch, after a landing merged (either way): the tickets these plans' fetches took are landed (the
// mark raised over each compared piece's table entry), and what fetches the old way brought up to the plans' highest
// send is dropped. CARD_WORK is taken; nothing without it or its CardInflight.
void inflight_tickets_landed(std::span<const CardPlan* const> plans);

}  // namespace larp::gpu::host
