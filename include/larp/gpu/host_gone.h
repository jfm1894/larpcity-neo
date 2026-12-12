// host.rs's notes of a host object's end (port of larp-gpu host.rs at 06c7b857, lines 1360-1576): `Gone`, a minimal
// COM object kept as the object's private data, which the host releases when it destroys the object (after it gave
// back the object's memory) and which then says what the object was; and the diagnostics on it: `watch_shown`
// (crate::shows learns an object's end), LET_GO with `let_go_at_null` (a held slot's null lets go of a host
// texture) and `shown_after_let_go`.
//
// The Rust's watch_shown, LET_GO, let_go_at_null, shown_after_let_go and Gone's `object` field are
// `#[cfg(feature = "diagnostics")]`, and so are their callers (descriptor::host, descriptor::stage, shows.rs): here
// they are compiled always (as the diagnostics build has them) and a build without diagnostics simply never calls
// them. Gone's methods are this file's; every call outside it (SetPrivateDataInterface, host::references, GetDesc,
// host::name, frame::current, shows::gone, the log) is a `GoneCalls` entry, so the refdiff and the unit tests run on
// stand-ins. fill_gone_hooks() puts attach/watch_shown/let_go_at_null/shown_after_let_go in host_retire.h's
// GoneHooks; nothing calls it until host-21's install.
#pragma once

#include <array>
#include <atomic>
#include <expected>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/log.h"
#include "larp/gpu/host_device.h"

struct ID3D12Resource;

namespace larp::gpu::host {

// windows::core::GUID (the layout of a Win32 GUID).
struct Guid {
  u32 data1 = 0;
  u16 data2 = 0;
  u16 data3 = 0;
  std::array<u8, 8> data4{};
  friend constexpr bool operator==(const Guid&, const Guid&) = default;
};
// GUID::from_u128.
[[nodiscard]] constexpr Guid guid_from_u128(u64 high, u64 low) noexcept {
  Guid g;
  g.data1 = static_cast<u32>(high >> 32);
  g.data2 = static_cast<u16>(high >> 16);
  g.data3 = static_cast<u16>(high);
  for (usize i = 0; i < 8; ++i) g.data4[i] = static_cast<u8>(low >> (56 - 8 * i));
  return g;
}
// IUnknown's interface id.
inline constexpr Guid kIidUnknown = guid_from_u128(0x0000'0000'0000'0000ull, 0xc000'0000'0000'0046ull);
// The keys of Gone in an object's private data: host.rs's GONE_KEY, LET_GO_KEY, SHOWN_KEY.
inline constexpr Guid kGoneKey = guid_from_u128(0x5d1c'7a3e'9b42'4f0eull, 0x8c61'2a7d'e3b9'0f14ull);
inline constexpr Guid kLetGoKey = guid_from_u128(0x5d1c'7a3e'9b42'4f0eull, 0x8c61'2a7d'e3b9'0f15ull);
inline constexpr Guid kShownKey = guid_from_u128(0x5d1c'7a3e'9b42'4f0eull, 0x8c61'2a7d'e3b9'0f16ull);
// crate::shows::WHAT and host.rs's LET_GO_WHAT.
inline constexpr std::string_view kShowsWhat = "an object a descriptor showed";
inline constexpr std::string_view kLetGoWhat = "a texture let go at a held slot's null";

inline constexpr i32 kSOk = 0;
inline constexpr i32 kEPointer = static_cast<i32>(0x8000'4003u);
inline constexpr i32 kENoInterface = static_cast<i32>(0x8000'4002u);

// The fields of a texture's D3D12_RESOURCE_DESC let_go_at_null says.
struct GoneShape {
  u64 width = 0;
  u32 height = 0;
  u16 depth_or_array_size = 0;
  u16 mip_levels = 0;
  i32 format = 0;
  i32 flags = 0;
};

struct GoneCalls {
  // object->SetPrivateDataInterface(key, unknown) (the host takes a reference of its own); the error as
  // From<HRESULT> makes it.
  std::expected<void, WinError> (*set_private_data_interface)(ID3D12Resource* object, const Guid& key,
                                                              void* unknown) = nullptr;
  // host.rs's references: the object's COM count (an AddRef and a Release).
  u32 (*references)(ID3D12Resource* object) = nullptr;
  // object->GetDesc()'s fields.
  GoneShape (*desc)(ID3D12Resource* object) = nullptr;
  // host::name (host_buffers.h): `text` asked only where names are on.
  void (*name)(ID3D12Resource* object, const std::function<std::string()>& text) = nullptr;
  // crate::frame::current.
  u64 (*frame)() = nullptr;
  // crate::shows::gone(object, shape) (diagnostics; shows.rs not ported: nothing in the real table).
  void (*shows_gone)(usize object, std::string_view shape) = nullptr;
  // tracing, the text with its fields after it.
  void (*log)(Level level, std::string_view text) = nullptr;
};
// The table in use (real_gone_calls() until set; a null entry does nothing and answers zero/none).
[[nodiscard]] const GoneCalls& gone_calls() noexcept;
void set_gone_calls(const GoneCalls& calls);
namespace detail {
// SetPrivateDataInterface, references (the object's IUnknown methods), GetDesc, host::name, frame::current, the log.
[[nodiscard]] GoneCalls real_gone_calls();
// LET_GO, LET_GO_N, let_go_at_null's LOOKS and both SAID counters as at the start (tests).
void gone_reset_for_tests();
}  // namespace detail

// Gone's methods, as IUnknown's: (this, iid, out), (this), (this). A Gone is given to the host as an IUnknown*.
using GoneQuery = i32 (*)(void* self, const Guid* iid, void** out);
using GoneRefs = u32 (*)(void* self);
struct GoneMethods {
  GoneQuery query;
  GoneRefs add_ref;
  GoneRefs release;
};

// Gone::attach: `object` says `what` and `shape` when the host destroys it.
void gone_attach(ID3D12Resource* object, const char* what, std::string shape);
// Gone::attach_as: under `key` (an object has one Gone for each key).
void gone_attach_as(ID3D12Resource* object, const Guid& key, const char* what, std::string shape);
// LET_GO_N: the textures LET_GO holds now.
[[nodiscard]] usize let_go_count() noexcept;

// Diagnostics (crate::shows): `object`, written into a descriptor for the first time, tells that record its end.
void watch_shown(ID3D12Resource* object, std::string shape);
// Diagnostics (LET_GO): the host slot `slot` of the title slot at `handle` is made null while the title's pool has
// not the slot back, and lets go of `texture`, which it showed. `others`: the other slots of the heap that keep it
// (how many, the first of them), asked only when something beside the slot holds it, at most 8 times a frame.
void let_go_at_null(ID3D12Resource* texture, u32 slot, u64 handle, std::string_view showed,
                    std::function<std::pair<usize, std::vector<u32>>()> others);
// Diagnostics (LET_GO): host slot `slot` is made of `texture`; said if a held slot's null let go of it and the host
// has not destroyed it since.
void shown_after_let_go(ID3D12Resource* texture, u32 slot, std::string_view by);

// host_retire.h's GoneHooks: attach, watch_shown, let_go_at_null and shown_after_let_go set to these (the rest of
// the table kept). Nothing calls it until host-21's install.
void fill_gone_hooks();

}  // namespace larp::gpu::host
