// host.rs's texture sends ahead of a submission (gpu-host-15b2; host.rs 8530-8900, 8925-8940): what the texture
// events queued (Host::texture_send, texture_drain), the mip handles' copies (mips_send), the uploads into texture
// objects' host copies (object_send), each one list on the graphics queue; and whether the copies in the card's
// memory may be made (card_ready, over gpu-host-16a's make_card_work).
//
// The Rust's `Host::` methods are free functions here taking the Host, named as the Rust's. Every call outside this
// file, host_lists' and host_sends' goes through `TexSendCalls` (host_texsends_win.cpp fills the real ones), so the
// sends run on stand-ins in tests and the refdiff. A texture's Hosted (texevents.h) and a texture object's host copy
// (resource::HostTexture) are only reached through the entries, never read here. graphics_send, the queue's
// ExecuteCommandLists, the clock and fail are host_sends.h's SendCalls'; the lists' close, casts, layer, release and
// log are host_lists.h's ListsCalls'.
//
// Differences from the Rust, all deliberate:
// - What is let go goes through typed retire entries (retire_buffer, retire_host).
// - The Rust's transition() barriers go to one entry (transitions) as host_list.h's Transition, the texture copies to
//   copy_from_buffer and copy_texture.
// - A fail entry that returns (tests) makes the send return at once.
#pragma once

#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/base.h"
// host_sends.h (shadow_copy.h, whose `small` rpcndr.h would take) ahead of host_cardwork.h (windows.h).
#include "larp/gpu/host_sends.h"
#include "larp/gpu/shadow_lookup.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_cardwork.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/mips.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/texevents.h"

struct ID3D12GraphicsCommandList;
struct ID3D12Resource;

namespace larp::gpu::host {

using HostedRef = std::shared_ptr<texevents::Hosted>;
using Footprint = texevents::PlacedFootprint;

// What the texture sends reach outside this file, host_lists' and host_sends'. Unset entries: the real ones
// (host_texsends_win.cpp).
struct TexSendCalls {
  // ---- texevents ----
  // texevents::take, due, tried, flips_took, lingered, linger, nulled, shader_read, take_objects, handle_sent,
  // slots_showing.
  std::optional<texevents::Drained> (*tex_take)() = nullptr;
  std::vector<u64> (*tex_due)() = nullptr;
  void (*tex_tried)(u64 handle) = nullptr;
  void (*flips_took)(u64 us) = nullptr;
  std::vector<std::pair<u64, HostedRef>> (*lingered)(u64 finished) = nullptr;
  void (*linger)(u64 handle, HostedRef hosted, u64 number) = nullptr;
  void (*tex_nulled)() = nullptr;
  u32 (*shader_read)() = nullptr;
  std::vector<texevents::ObjectUpload> (*take_objects)() = nullptr;
  void (*handle_sent)(u64 handle, const HostedRef& hosted) = nullptr;
  std::vector<u64> (*slots_showing)(u64 handle) = nullptr;
  // ---- a registry texture (texevents::Hosted) and an upload of a drain ----
  // Hosted::texture(Maker::Drain) (null: none), made, ready, rest, drained, set_sent.
  ID3D12Resource* (*hosted_texture)(const HostedRef& hosted) = nullptr;
  ID3D12Resource* (*hosted_made)(const HostedRef& hosted) = nullptr;
  bool (*hosted_ready)(const HostedRef& hosted) = nullptr;
  u32 (*hosted_rest)(const HostedRef& hosted) = nullptr;
  void (*hosted_drained)(const HostedRef& hosted) = nullptr;
  void (*hosted_set_sent)(const HostedRef& hosted, u64 number) = nullptr;
  // Upload::copies (the buffer is the upload's buffer()).
  std::optional<std::vector<std::pair<u32, Footprint>>> (*upload_copies)(const texevents::Upload& upload) = nullptr;
  // ---- mips ----
  // mips::submission, take, sent, remade.
  void (*mips_submission)() = nullptr;
  std::vector<mips::Op> (*mips_take)() = nullptr;
  void (*mips_sent)(u64 handle) = nullptr;
  void (*mips_remade)(u64 n) = nullptr;
  // ---- descriptor, slotfree ----
  // descriptor::mirror_now, unmake_shown, remake(slot, By::Drain); slotfree::nulled.
  void (*mirror_now)(u64 handle) = nullptr;
  bool (*unmake_shown)(u64 handle, ID3D12Resource* texture) = nullptr;
  void (*remake)(u64 slot) = nullptr;
  void (*slot_nulled)(u64 handle) = nullptr;
  // ---- a texture object's host copy ----
  // The host texture (borrowed); barriers::bracket(host, ACCESS_COPY_DEST); barriers::record_textures.
  ID3D12Resource* (*host_texture)(const resource::HostTexture& host) = nullptr;
  std::pair<std::vector<barriers::Texture>, std::vector<barriers::Texture>> (*bracket)(
      const resource::HostTexture& host) = nullptr;
  void (*record_textures)(ID3D12GraphicsCommandList* list, std::span<const barriers::Texture> barriers) = nullptr;
  // ---- the list's commands ----
  // ResourceBarrier of a transition() each; CopyTextureRegion into subresource `sub` of `texture` from `footprint`
  // of `buffer`, and from subresource `from_sub` of `from`.
  void (*transitions)(ID3D12GraphicsCommandList* list, std::span<const Transition> barriers) = nullptr;
  void (*copy_from_buffer)(ID3D12GraphicsCommandList* list, ID3D12Resource* texture, u32 sub, ID3D12Resource* buffer,
                           const Footprint& footprint) = nullptr;
  void (*copy_texture)(ID3D12GraphicsCommandList* list, ID3D12Resource* to, u32 to_sub, ID3D12Resource* from,
                       u32 from_sub) = nullptr;
  // ---- held until the submission finished: host::retire ----
  void (*retire_buffer)(texevents::ResourceRef buffer) = nullptr;
  void (*retire_host)(std::shared_ptr<resource::HostTexture> host) = nullptr;
  // ---- card_ready ----
  // Host::make_card_work (gpu-host-16a's host_relay.h).
  std::expected<CardWork, WinError> (*make_card_work)(Host& host) = nullptr;
};
[[nodiscard]] const TexSendCalls& texsend_calls() noexcept;
// Sets the table: set entries replace the real ones.
void set_texsend_calls(const TexSendCalls& calls) noexcept;
[[nodiscard]] TexSendCalls real_texsend_calls() noexcept;

// Host::texture_send: ahead of submission `number`'s lists, the mip handles' copies (mips_send), the drain of what the
// texture events queued (texture_drain), the held slots now due made, and last the slots whose released texture no
// list reads any more made null.
void texture_send(Host& host, u64 number);
// Host::texture_drain: the slots of released textures lingered, one list copying the drain's uploads (each texture
// to the copy state once and to the shader-read state once), the upload buffers held until `number` has finished,
// the title slots made.
void texture_drain(Host& host, u64 number, texevents::Drained drained);
// Host::mips_send: the mip handles' uploads and card copies in one list, in the order queued, every texture left in
// its resting state; the handles' slots made again behind them.
void mips_send(Host& host, u64 number);
// Host::object_send: the uploads into texture objects' host copies in one list, each texture bracketed to the copy
// layout once.
void object_send(Host& host, u64 number);
// Host::card_ready: whether the host has what copies in the card's memory need, made at the first ask (CARD_WORK).
[[nodiscard]] bool card_ready(Host& host);

// Sets shadow's LookupHooks::card_ready to the Host's (host()); every other entry kept. Nothing of the running
// program calls it yet (host-21's install will).
void fill_texsends_hooks();

namespace detail {
// card_ready's answer forgotten (tests, the refdiff's cases).
void reset_card_ready() noexcept;
}  // namespace detail

}  // namespace larp::gpu::host
