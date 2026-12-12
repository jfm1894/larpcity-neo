// LarpCity Neo: the card's memory held under the budget the system gives
// (port of larp-gpu neo/card.rs of the patched release, common/0002; Neo's
// performance roadmap, item 2, the part that changes no picture).
//
// LARP_NEO_CARD_RESERVE (off by default): the layer tells the system what of
// the card's memory it needs to run (IDXGIAdapter3::
// SetVideoMemoryReservation), which the release never does ("the layer
// reserves none"). The system counts a reservation when it shares the card
// out among programs, so the budget falls less far while another program
// takes memory. `1`: the layer's own target, as far as the system lets a
// program reserve; a number: that many MB. Set again when the budget moved by
// 256 MB or more. It asks for nothing the layer would not use and changes no
// decision of the layer's: the figures it goes by are the system's as before.
// cardmem's look calls looked().
//
// LARP_NEO_CARD_TRIM (off by default): while the use is over the target, no
// streamed texture is kept for a later use (gpu/mips' Store::trim keeps up to
// a twenty-fourth of the target otherwise, and drops only as many as make
// room for the next frames). A kept texture is a cache of what the title's
// own memory still holds, read again when it is next asked for, so the
// picture is the same; what is given up is the work of reading it again. An
// explicit LARP_KEPT_MIPS_MB stays as it is. Store::trim calls kept_limit().
//
// The adapter goes through CardCalls; install() fills them with the real
// ones (neo_card_win.cpp), which need the host's adapter LUID
// (CardCalls::host_adapter_luid, the host's to fill).
#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "larp/core/base.h"

namespace larp::gpu::neo::card {

// What LARP_NEO_CARD_RESERVE asks for.
enum class ReserveKind : u8 { Off, Target, Bytes };
struct Reserve {
  ReserveKind kind = ReserveKind::Off;
  u64 bytes = 0;  // ReserveKind::Bytes's
  friend bool operator==(const Reserve&, const Reserve&) = default;
};

[[nodiscard]] Reserve parse_reserve(std::optional<std::string_view> value) noexcept;
// The bytes to reserve: what is asked, no more than the system lets this
// program reserve (`available`, which counts what it reserved already).
[[nodiscard]] u64 reserve_bytes(Reserve asked, u64 target, u64 available) noexcept;
// Whether the reservation is set again: never set yet, or the budget moved by
// 256 MB or more since it was.
[[nodiscard]] bool sets_again(u64 budget_at_last, u64 budget) noexcept;

// DXGI_QUERY_VIDEO_MEMORY_INFO.
struct VideoMemoryInfo {
  u64 budget = 0;
  u64 current_usage = 0;
  u64 available_for_reservation = 0;
  u64 current_reservation = 0;
};

struct CardCalls {
  // The host's adapter's QueryVideoMemoryInfo(0, LOCAL): false where there is
  // no adapter or the query failed (`out` then untouched).
  bool (*query)(VideoMemoryInfo* out) = nullptr;
  // The adapter's SetVideoMemoryReservation(0, LOCAL, bytes): whether it
  // succeeded (null: it did not).
  bool (*set_reservation)(u64 bytes) = nullptr;
  // The host device's GetAdapterLuid, as LUID's 64 bits (LowPart low), for
  // the real query's adapter (null or false: no adapter). The host's to fill.
  bool (*host_adapter_luid)(u64* out) = nullptr;
};
void set_card_calls(const CardCalls& calls) noexcept;
[[nodiscard]] const CardCalls& card_calls() noexcept;

// The frame's look at the card's memory (cardmem's look): the system's
// budget and the layer's target, in bytes.
void looked(u64 system_budget, u64 target);

// The most bytes of streamed textures kept for a later use (mips' Store::
// trim): `limit` as the release has it, or none while the use is over the
// target and the switch is on. `explicit_limit`: the launch named the limit
// (LARP_KEPT_MIPS_MB), which then stands.
[[nodiscard]] u64 kept_limit(u64 limit, bool explicit_limit, u64 used, u64 target);

// Fills CardCalls' query and set_reservation with the real ones (the
// adapter found once by host_adapter_luid), keeping host_adapter_luid.
void install();

namespace detail {
// kept_limit with the switch on and no explicit limit.
[[nodiscard]] constexpr u64 kept_limit_over(u64 limit, u64 used, u64 target) noexcept {
  return used > target ? 0 : limit;
}
// Reserve as the Rust's Debug says it: Off, Target, Bytes(<n>).
[[nodiscard]] std::string reserve_name(Reserve r);
// Forgets the switches read, the budget of the last reservation and the trim
// count (tests, refdiff).
void reset() noexcept;
}  // namespace detail

}  // namespace larp::gpu::neo::card
