// Buffer shader resource views by byte offset (port of larp-gpu byteviews.rs at 06c7b857; the release patches leave
// the file as it was).
//
// ID3D12Device::CreateShaderResourceView places a buffer view by element and, on Microsoft's runtime, takes none
// that ends past the buffer's first 4 GiB: it removes the device (DXGI_ERROR_INVALID_CALL), with or without the
// debug layer, for raw, typed and structured views alike (unordered access views are not held to it; vkd3d-proton
// takes any). A view inside a host copy longer than 4 GiB needs a byte offset.
//
// ID3D12Device15::TryCreateShaderResourceView with D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET places the view by a 64-bit
// byte offset and size, is taken anywhere in the buffer, and answers a view it refuses with an error in place of the
// removal. It needs the Agility SDK's runtime and a driver that reports D3D12_OPTIONS22.CreateByteOffsetViewsSupported.
// Where the device has it every buffer view is made that way; where it has not (vkd3d-proton), by element as before.
// LARP_BYTE_VIEWS=0 (or off) makes every buffer view by element, as on a device without them.
//
// The SDK's d3d12.h has no ID3D12Device15: its method is taken from the table as the Rust takes it (ID3D12Device14's
// 83 methods, then RegisterTrimNotificationCallback, UnregisterTrimNotificationCallback, TryCreateShaderResourceView).
// shows::wrote, which the Rust calls after a view is made, is the diagnostics build's (G8).
//
// fill_byteviews_hooks() sets descriptor::host::HostHooks::byteviews_srv (the table read first, its other entries
// kept). Nothing calls it until host-21's install.
#pragma once

#include <optional>
#include <string_view>

#include "larp/core/base.h"

struct ID3D12Device;
struct ID3D12Resource;
struct D3D12_SHADER_RESOURCE_VIEW_DESC;

namespace larp::gpu::byteviews {

// D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET.
inline constexpr u32 kByteOffset = 12;
// ID3D12Device15::TryCreateShaderResourceView's place in the table of methods.
inline constexpr usize kTryCreateIndex = 83 + 2;

// D3D12_SHADER_RESOURCE_VIEW_DESC with its D3D12_BUFFER_SRV_BYTE_OFFSET.
struct ByteDesc {
  u32 format = 0;
  u32 dimension = 0;
  u32 mapping = 0;
  u64 offset = 0;
  u64 size = 0;
  u32 stride = 0;
  u32 flags = 0;
};
static_assert(sizeof(ByteDesc) == 40);

// The words of a buffer view's description the byte-offset one is made from.
struct BufferView {
  u32 format = 0;
  u32 mapping = 0;
  u64 first_element = 0;
  u32 num_elements = 0;
  u32 stride = 0;
  u32 flags = 0;
};

// The view by bytes: `element` is the bytes of one element (4 for a raw view, the stride of a structured one, the
// format's size of a typed one).
[[nodiscard]] ByteDesc by_bytes(const BufferView& view, u64 element) noexcept;

// Whether LARP_BYTE_VIEWS's value (none: not set, or not Unicode) turns the views by byte offset off: "0" or "off"
// once trimmed of white space as Rust's str::trim trims it.
[[nodiscard]] bool off_by(std::optional<std::string_view> value) noexcept;

// The buffer view `desc` (dimension BUFFER) of `buffer` into the slot `at` (a CPU descriptor handle): by byte offset
// where the device has it, else by element. A view the runtime refuses by byte offset leaves the slot as it was, said
// once. The device is asked once (the first device it is given), and said.
void srv(ID3D12Device* device, ID3D12Resource* buffer, const D3D12_SHADER_RESOURCE_VIEW_DESC* desc, u64 element,
         usize at);

void fill_byteviews_hooks() noexcept;

namespace detail {
// Rust's str::trim: leading and trailing characters of Unicode's White_Space taken off (valid UTF-8 assumed).
[[nodiscard]] std::string_view trim(std::string_view s) noexcept;
}  // namespace detail

}  // namespace larp::gpu::byteviews
