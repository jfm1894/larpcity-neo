// larp-gpu's pix module (pix/mod.rs, pix/wire.rs, pix/format.rs at 06c7b857; gpu-mods-b-sw2d): the title's PIX
// markers decoded from the PIX3 wire format, the LARP_PIX and LARP_PIX_MARKERS switches, and the host's PIX capture
// libraries. pix.h has the types, and the functions by the hooks install() sets; pix/events.rs is pix_events.h
// (gpu-host-17c). Everything is off unless a capture is attached or LARP_PIX / LARP_PIX_MARKERS is set.
//
// Left out: the `diagnostics` feature's trace lines (a release build has none of them).
#pragma once

#include <optional>
#include <span>
#include <string_view>

#include "larp/core/base.h"
#include "larp/gpu/pix.h"

namespace larp::gpu::pix::own {

// Metadata versions and PIXEventType opcodes (pix/wire.rs).
inline constexpr u32 kMetadataUnicode = 0;
inline constexpr u32 kMetadataAnsi = 1;
inline constexpr u32 kMetadataPix3Blob = 2;
inline constexpr u32 kMetadataPix3BlobV2 = 6'345'127;
inline constexpr u8 kEventEnd = 0, kEventBegin = 1, kEventMarker = 2;

// The most bytes of a payload that are read, and characters of a name that are kept.
inline constexpr usize kMaxWireBytes = 16 * 1024;
inline constexpr usize kMaxOutputChars = 1024;

// A (pData, Size) payload, at most kMaxWireBytes of it (which must be readable); empty when null.
[[nodiscard]] std::span<const u8> wire_bytes(const void* data, u32 size) noexcept;
// A SetMarker or BeginEvent payload: the call decides the kind, whatever the blob's own type says.
[[nodiscard]] std::optional<DecodedMarker> decode_marker(EventKind default_kind, u32 metadata,
                                                         std::span<const u8> data);
// The console's InsertGpuMarker(opcode, data): the opcode decides the kind; an unknown one is none.
[[nodiscard]] std::optional<DecodedMarker> decode_gpu_marker(u8 opcode, std::span<const u8> data);

// LARP_PIX_MARKERS: 0/off/false/no, 1/on/true/yes, log, all (switches::word_in); anything else is Default.
enum class EnvMode : u8 { Default, Disabled, Forward, LogOnly, ForwardAndLog };
[[nodiscard]] EnvMode parse_env(std::optional<std::string_view> value);
// What is on, of a mode and of whether a capture library is attached.
inline constexpr u8 kFlagForward = 1 << 0, kFlagLog = 1 << 1, kFlagDisabled = 1 << 2;
[[nodiscard]] u8 compute_flags(EnvMode mode, bool attached) noexcept;

// The module's functions (pix.h says what each is).
[[nodiscard]] bool capturing() noexcept;
[[nodiscard]] bool enabled();
[[nodiscard]] bool forward_enabled();
[[nodiscard]] std::optional<DecodedMarker> decode_marker_ptr(EventKind default_kind, u32 metadata, const void* data,
                                                             u32 size);
[[nodiscard]] std::optional<DecodedMarker> decode_gpu_marker_ptr(u8 opcode, const void* data, u32 size);
void log_marker(std::string_view source, const DecodedMarker& marker);
void log_timing_marker(std::string_view source, u8 opcode);

// A PIX capture library is attached to this process (it was launched under PIX).
void mark_attached();
// Loads PIX's capture libraries (the newest installed) when LARP_PIX is on; says which, or why not.
void load();

// Sets every entry of PixHooks, and PipelineHooks::pix_capturing, to the functions above.
void install();

namespace detail {
// Tests: LARP_PIX_MARKERS taken as read as `mode`, no library attached or loaded.
void reset_for_tests(EnvMode mode) noexcept;
// load()'s own: the GPU capture library was loaded.
void set_capturing() noexcept;
}  // namespace detail

}  // namespace larp::gpu::pix::own
