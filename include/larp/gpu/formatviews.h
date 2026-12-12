// formatviews.rs (gpu-mods-a-6): views of a texture in another format. The title packs light as R9G9B9E5 into
// R32_UINT textures with compute shaders and reads them through shader views it places at the textures' addresses in
// R9G9B9E5. Such a texture's host copy is made castable to the other format (resource.h's host texture), and the
// placed view is made a view of it (resource::cast_at, descriptor::host's placed texture): the view names the texture
// the shaders write, whose state the title's own barriers set. Without the host's answer the view has a texture of
// its own, copied into from the written one (texture::alias).
//
// install() fills ResourceHooks formatviews_pair/casts_for/casting/add/sub, descriptor::host's HostHooks::
// formatviews_add and texture's AliasCalls::formatviews_copies; every other entry of those tables is kept.
//
// Differences from the Rust: what casting() asks of the host (host()?.format_casting()) and its info line are
// `FormatviewsCalls` entries; the diagnostics (N::Both, N::SameFamilyOther, BOTH, SAME, both_ways, same_family,
// report) are not here. The counts keep the Rust's places in its array of 14 without diagnostics (Both and
// SameFamilyOther are not variants there).
#pragma once

#include <array>
#include <atomic>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "larp/core/base.h"

struct ID3D12Device10;

namespace larp::gpu::formatviews {

// The pairs (format written, format read through a placed view): the title states one (R32_UINT written, R9G9B9E5
// read). A pair is added only when a copy's first line ("read from that texture by a copy on the host") names it.
inline constexpr std::array<std::pair<u32, u32>, 1> kCasts{{{42, 67}}};

// What casting() asks: the host's answer (Host::format_casting: the device where it reports relaxed casting, whether
// it does, whether it has ID3D12Device10; nullopt: no host), and the info line said the first time there is one.
struct HostCasting {
  ID3D12Device10* device = nullptr;
  bool relaxed = false;
  bool device10 = false;
};
struct FormatviewsCalls {
  std::optional<HostCasting> (*host_casting)() = nullptr;
  void (*said)(bool relaxed, bool device10) = nullptr;
};
[[nodiscard]] const FormatviewsCalls& formatviews_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_formatviews_calls(const FormatviewsCalls& calls) noexcept;
[[nodiscard]] FormatviewsCalls real_formatviews_calls() noexcept;

// The host device to make castable textures with: if the host has ID3D12Device10 and reports relaxed format casting
// (null: not). Asked once by the host, and said the first time.
[[nodiscard]] ID3D12Device10* casting();
// Whether the pair table casts textures written as `written` to `read`.
[[nodiscard]] bool pair(u32 written, u32 read) noexcept;
// The formats outside its family a host texture of `format` (the host's), with resource `flags` and `samples`, is
// made castable to: those the pair table pairs with its format, for a texture shaders write (unordered access) that
// is no depth texture and has one sample; and the title's own castable list `title`, in the host's formats.
[[nodiscard]] std::vector<u32> casts_for(u32 format, u32 flags, u32 samples, std::span<const u32> title);

// Counts: since the start unless said (the Rust's N without diagnostics, its places in COUNT).
enum class N : u8 {
  Made,             // host textures made castable
  Alive,            // of them alive,
  AliveBytes,       // their bytes,
  AliveViewed,      // and those alive with a cast view made
  NoCap,            // castable ones made as before: the host has no answer;
  Failed,           // their creation failed
  Views,            // slots of cast views made
  LeftShape,        // slots of views of a pair left to the copy: shapes the rule does not take,
  LeftNotCastable,  // the texture's host copy not castable
  Copies,           // per frame: the copies texture::alias recorded
  OtherFamily,      // views refused as of another family
  TitleLists,       // the title's committed resources with a castable list
};
inline constexpr usize kCounts = 14;
void add(N n, u64 by) noexcept;
void sub(N n, u64 by) noexcept;
// A count now (tests, refdiff).
[[nodiscard]] u64 count(N n) noexcept;

void install() noexcept;

}  // namespace larp::gpu::formatviews
