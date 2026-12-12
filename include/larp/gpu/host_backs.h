// host.rs's HostList: the rest of its deferral (gpu-host-9b2; host.rs 12635-12697 card_constants(_at), 12747-12761
// defer_fill, 12868-12903 defer_texture_backs/note_readback/readback_writes/defer_readback_backs, 12033-12037 the
// card constants' part of the clear). The methods are declared in host_list.h and defined in host_backs.cpp; the
// Deferred's fields they fill (texture_backs, readbacks, readback_backs) are in host_defer.h.
//
// card_constants_at copies bytes of a host copy, on the card where the list stands, into a device-local buffer of
// the list's (1 MiB, made at the first ask, reused after each reset) that constant buffer views read: behind the
// flights the list's copies on the card wait for, those bytes are what shaders wrote, without the submission's wait.
// defer_fill holds a fill of a table's constant view for the list's close where fillclose takes it
// (at_close.hold), else pushes a Fill step. The copyback entries are what copyback's ReadbacksCalls readback_writes/
// defer_backs and CopiesCalls::defer_texture_backs ask; fill_backs_hooks() sets them and draw's, list's and shadow's
// entries for the methods here.
//
// Differences from the Rust: every call outside the file (host(), Host::uav_buffer + name, pieces::readable, the host
// copy's offset_in/left/buffer, GetGPUVirtualAddress) is a `BacksCalls` entry, the list's commands HostListCalls'
// resource_barrier/uav_barrier/copy_buffer_region; card_constants_at gives the buffer as a reference the caller takes
// (the Rust's clone); the card constants' buffer is released after the Deferred's contents when the list goes, as the
// Rust drops its fields.
#pragma once

#include <optional>

#include "larp/core/base.h"

struct ID3D12Resource;

namespace larp::gpu::shadow {
struct Shadow;
}  // namespace larp::gpu::shadow

namespace larp::gpu::host {

struct Host;

// What host_backs.cpp calls outside itself. Unset: the real ones (host_backs_win.cpp).
struct BacksCalls {
  // pieces::readable(at, len, Reader::Fill): the system copy's address of a piece's bytes, else `at`.
  u64 (*pieces_readable)(u64 at, u64 len) = nullptr;
  // host(): null where there is none.
  Host* (*host)() = nullptr;
  // host.uav_buffer(Pool::Bind, size), named "list constants on the card": the caller's reference; null: none.
  ID3D12Resource* (*constants_buffer)(Host* host, u64 size) = nullptr;
  // The host copy's offset_in(address), left(address) and its buffer (borrowed).
  std::optional<u64> (*offset_in)(const shadow::Shadow& copy, u64 address) = nullptr;
  u64 (*left)(const shadow::Shadow& copy, u64 address) = nullptr;
  ID3D12Resource* (*shadow_buffer)(const shadow::Shadow& copy) = nullptr;
  // ID3D12Resource::GetGPUVirtualAddress.
  u64 (*gpu_address)(ID3D12Resource* buffer) = nullptr;
};
[[nodiscard]] const BacksCalls& backs_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_backs_calls(const BacksCalls& calls) noexcept;
[[nodiscard]] BacksCalls real_backs_calls() noexcept;

// The bytes of a list's card constants buffer (card_constants_at's SIZE).
inline constexpr u64 kCardConstantsSize = u64{1} << 20;
// D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | NON_PIXEL_SHADER_RESOURCE | PIXEL_SHADER_RESOURCE, and COPY_DEST.
inline constexpr u32 kConstantsState = 0x1 | 0x40 | 0x80;
inline constexpr u32 kCopyDestState = 0x400;

// Sets draw's host_list_defer_fill/card_constants/card_constants_at, list's host_list_defer_fill, shadow's
// CopyHooks::note_readback, copyback's ReadbacksCalls readback_writes/defer_backs and CopiesCalls::
// defer_texture_backs from host_backs.cpp's HostList methods; every other entry of those tables is kept (each read,
// set, put back).
void fill_backs_hooks() noexcept;

}  // namespace larp::gpu::host
