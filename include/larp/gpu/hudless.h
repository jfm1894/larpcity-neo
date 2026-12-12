// The colour of a presented frame without the title's interface, for frame
// generation's UI exclusion (port of larp-gpu hudless.rs): where the
// interface is drawn into the texture the title presents by one triangle of
// the interface composite, the texture as it is before that draw is copied
// into one of our textures in front of it, and the present after the list's
// submission tags the frame with the copy.
//
// A copy is recorded by before_target_draw, called from draw before a draw
// into a single colour target with no depth, while frame generation is on
// (wanted): the target is one the title presents and the draw is the title's
// interface composite (kInterfaceComposite; `triangle`: one triangle, one
// instance). One copy a list (HostList::hudless); a list that recorded one
// has it taken at its submission (submitted, from host), and the present of
// its target (presented, from dlssfg) takes the first copy submitted for it
// since the target's last present.
//
// The host list, the frame generators, the card's zones and the swap chain's
// formats go through HudlessHooks until host.rs and dlssfg.rs are ported.
#pragma once

#include <array>
#include <memory>
#include <optional>
#include <string_view>

#include "larp/core/base.h"
#include "larp/gpu/list.h"
#include "larp/gpu/object.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/resource.h"

struct ID3D12GraphicsCommandList;
struct ID3D12Resource;
struct D3D12_RESOURCE_DESC;

namespace larp::gpu::hudless {

// The title's interface composite where the interface is no plane of the
// present: one triangle that blends the interface target over the frame's
// colour, the frame's last draw into the texture it presents. The hashes are
// the shaders' content hashes (Shader::hash, BLAKE3's first 16 hex digits).
inline constexpr std::array<std::string_view, 2> kInterfaceComposite = {"0602c2384acbb3b2", "a78d088fa55aa495"};

// What the card's time in the copy before_target_draw records goes under
// (cardzones): the draw behind it takes a mark of its own.
inline constexpr const char* kCardCopy = "layer: frame generation's copy of the colour without the interface";

// Whether draws are looked at for the colour without the interface: frame
// generation is on, and the capture has not been switched off with
// LARP_FG_HUDLESS=0 (the escape hatch if the composite detection ever
// misbehaves on a machine: frame generation then works exactly as it did
// before this capture existed).
[[nodiscard]] bool wanted();

// Before a draw of `pipeline` into `target` alone (no depth), with frame
// generation: if `target` is a texture the title presents and the draw is
// the title's interface composite, the target as it is now, the frame
// without the interface, is copied into a texture of ours, recorded into
// `host_list` in front of the draw; the present after the list's submission
// takes it as the colour without the interface. One copy a list. Other
// pipelines that draw into a presented texture are named in the log once
// each with their shader hashes.
void before_target_draw(const list::HostList* host_list, object::This target, const pipeline::HostPipeline& pipeline,
                        bool triangle);

// A host list that recorded copy `id` of the colour without the interface is
// submitted (in submission order, before the present that follows it).
void submitted(u64 id);

// At a present of host texture `shown`: it is one the title presents, and
// the first copy of it submitted since its last present, if any, is the
// frame's colour without the interface (a reference the caller owns; null:
// none). Called for every present, frame generation or not: a copy is never
// left for a later frame's present to take.
[[nodiscard]] ID3D12Resource* presented(ID3D12Resource* shown);

struct HudlessHooks {
  // dlssfg::generated_each: the frames generated for each of the title's.
  u32 (*dlssfg_generated_each)() = nullptr;
  // dlssfg::texture: a committed texture of the layer's in `state` (owned
  // by the caller; null: refused).
  ID3D12Resource* (*dlssfg_texture)(const D3D12_RESOURCE_DESC* desc, u32 state) = nullptr;
  // host::swap_format: the swap chain's format for a texture of `format`
  // (DXGI_FORMATs; none: a format that is not shown).
  std::optional<u32> (*host_swap_format)(u32 format) = nullptr;
  // cardzones::own(list, what).
  void (*cardzones_own)(const list::HostList* host_list, const char* what) = nullptr;
  // HostList::hudless: the copy the list recorded (0: none).
  u64 (*host_list_hudless)(const list::HostList* host_list) = nullptr;
  // HostList::mark_hudless.
  void (*host_list_mark_hudless)(const list::HostList* host_list, u64 id) = nullptr;
  // HostList::layout_now: the layout of the texture's one subresource at
  // this point of the list's recording (none: it has more than one).
  std::optional<u32> (*host_list_layout_now)(const list::HostList* host_list, const resource::HostTexture& texture) = nullptr;
  // HostList::list (borrowed).
  ID3D12GraphicsCommandList* (*host_list_commands)(const list::HostList* host_list) = nullptr;
  // HostList::keep: the list holds `object` until it has run.
  void (*host_list_keep)(const list::HostList* host_list, ID3D12Resource* object) = nullptr;
  // HostList::hold: the same of anything.
  void (*host_list_hold)(const list::HostList* host_list, std::shared_ptr<void> object) = nullptr;
};
void set_hudless_hooks(const HudlessHooks& hooks) noexcept;
[[nodiscard]] HudlessHooks hudless_hooks() noexcept;

namespace detail {
// Whether a LARP_FG_HUDLESS value switches the capture off.
[[nodiscard]] bool switched_off(std::optional<std::string_view> value) noexcept;
// Whether the stages' hashes are the interface composite's.
[[nodiscard]] bool is_composite(const pipeline::HostPipeline& pipeline) noexcept;
// For tests: everything the module keeps is let go and forgotten (the
// presented textures, the copies pending and submitted, the four textures,
// the counts, the switch as read).
void reset();
// The counts since the last line about them: copies recorded, presents
// tagged with one, presents with frame generation on that had none,
// composite draws, those after a copy in their list, draws of other
// pipelines into a presented texture, copies with no free texture.
[[nodiscard]] std::array<u64, 7> counts() noexcept;
}  // namespace detail

}  // namespace larp::gpu::hudless
