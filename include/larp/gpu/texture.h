// texture.rs (gpu-mods-a-3, -4): what the host GPU writes into the host
// copies of the title's textures by a copy or resolve (host_written), where
// those textures lie in title memory (HOST_WRITTEN_AT, a debug line for a
// texture the title places in that memory: placed_in_host_written), whether
// title memory is there to be read (committed, readable), and the copy that
// brings a view the title placed in another format up to date with the
// texture the host writes in its memory (alias, through a buffer). detile_into
// and Part are texevents' (gpu/texevents.h).
//
// The decisions run as templates over what they ask (`A`), or (alias) over an
// AliasCalls table, on a `Held` of their own, so the refdiff runs the same
// code with stand-ins.
//
// Not ported: what only the Rust's `diagnostics` feature builds (UNFED, used,
// unfed_line, title_written, mapped_bytes).
#pragma once

#include <algorithm>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/object.h"
#include "larp/gpu/resource.h"

struct ID3D12Resource;

namespace larp::gpu::list {
struct HostList;
}

namespace larp::gpu::texture {

using object::This;
using resource::Words;

// Where a texture the host copied into lies in title memory: its bytes and
// description words 4, 6, 7 and 8 (width, height, layers and levels, format),
// and the texture (HOST_WRITTEN_AT's value).
struct WrittenAt {
  u64 bytes = 0;
  u32 width = 0, height = 0, layers_levels = 0, format = 0;
  usize resource = 0;
};

// Where a subresource lies in a buffer for a copy (the fields of
// D3D12_PLACED_SUBRESOURCE_FOOTPRINT).
struct Footprint {
  u64 offset = 0;
  u32 format = 0, width = 0, height = 0, depth = 0, row_pitch = 0;
};

// The most levels times layers alias copies (a cube of nine levels).
inline constexpr u32 kAliasParts = 54;

// The buffer a texture the host writes is copied through into the texture of a
// view the title placed in its memory in another format (alias): every level
// of every layer as each of the two formats lays it out for a copy (the same
// bytes: the texels are as wide), the written texture's layout first.
struct Through {
  ID3D12Resource* buffer = nullptr;  // a reference of its own, let go of with it
  std::vector<std::pair<Footprint, Footprint>> parts;
  void (*let_go)(ID3D12Resource* buffer) = nullptr;
  Through() = default;
  Through(const Through&) = delete;
  Through& operator=(const Through&) = delete;
  ~Through() {
    if (let_go != nullptr && buffer != nullptr) let_go(buffer);
  }
};

// The module's tables: HOST_WRITTEN_AT by address, THROUGH by the placed
// view's texture, and the count of placed_in_host_written's lines.
struct Held {
  std::mutex written_mu;
  std::map<u64, WrittenAt> written;
  std::mutex through_mu;
  std::unordered_map<usize, std::shared_ptr<Through>> through;
  std::atomic<u64> said{0};
};
// The process's (never freed: alias's buffers are not released at exit).
[[nodiscard]] Held& held() noexcept;

// host_written. `a`: note_host_written(resource) -> bool (new),
// texture_memory(resource) -> std::optional<std::pair<const u8*, Words>>,
// placed_bytes(words) -> std::optional<u64>.
template <class A>
void host_written_by(A& a, Held& h, This resource) {
  const bool fresh = a.note_host_written(resource);
  // Diagnostics: where its title memory is, for placed views the title reads
  // that memory through (placed_in_host_written).
  if (!fresh) return;
  const std::optional<std::pair<const u8*, Words>> memory = a.texture_memory(resource);
  if (!memory) return;
  const Words& words = memory->second;
  const u64 bytes = a.placed_bytes(words).value_or(0);
  if (memory->first != nullptr && bytes > 0) {
    std::lock_guard lock(h.written_mu);
    h.written.insert_or_assign(reinterpret_cast<u64>(memory->first),
                               WrittenAt{bytes, words[4], words[6], words[7], words[8], reinterpret_cast<usize>(resource)});
  }
}

// placed_in_host_written. `a`: say(address, desc, at, written), the debug
// line (the first 200 of the Held).
template <class A>
void placed_in_host_written_by(A& a, Held& h, u64 address, const Words& desc) {
  std::optional<std::pair<u64, WrittenAt>> hit;
  {
    std::lock_guard lock(h.written_mu);
    auto it = h.written.upper_bound(address);
    if (it != h.written.begin()) {
      --it;
      if (address < it->first + it->second.bytes) hit = *it;
    }
  }
  if (hit && h.said.fetch_add(1, std::memory_order_relaxed) < 200) a.say(address, desc, hit->first, hit->second);
}

// forget: the title released `resource`.
inline void forget_by(Held& h, usize resource) {
  // Its memory may be given to other textures now.
  {
    std::lock_guard lock(h.written_mu);
    std::erase_if(h.written, [&](const auto& e) { return e.second.resource == resource; });
  }
  std::lock_guard lock(h.through_mu);
  h.through.erase(resource);
}

// The size of a kernel page.
inline constexpr usize kKernelPage = 4096;
// The pages one question to the kernel asks about.
inline constexpr usize kReadableBatch = 256;

// readable: of the kernel's pages that hold [at, at + len) (len > 0), how
// many can be read, and how many there are; with `all`, it stops at the first
// that cannot. `a`: query(addresses, flags out, n) -> bool (the kernel
// answered; QueryWorkingSetEx: bit 0 of each page's flags, in the working
// set), read_byte(address) -> bool (a one-byte read through the kernel).
template <class A>
[[nodiscard]] std::pair<usize, usize> readable_by(A& a, usize at, usize len, bool all) {
  const usize end_byte = at > ~usize{0} - (len - 1) ? ~usize{0} : at + (len - 1);
  const usize first = at / kKernelPage;
  const usize last = end_byte / kKernelPage;
  const usize of = last - first + 1;
  usize there = 0;
  usize addresses[kReadableBatch] = {};
  u64 flags[kReadableBatch] = {};
  usize page = first;
  while (page <= last) {
    const usize n = std::min(last - page + 1, kReadableBatch);
    for (usize i = 0; i < n; ++i) addresses[i] = (page + i) * kKernelPage;
    const bool asked = a.query(addresses, flags, n);
    for (usize i = 0; i < n; ++i) {
      const bool valid = asked && (flags[i] & 1) != 0;
      if (valid || a.read_byte((page + i) * kKernelPage)) {
        ++there;
      } else if (all) {
        return {there, of};
      }
    }
    page += n;
  }
  return {there, of};
}

// committed. `a`: as readable_by's.
template <class A>
[[nodiscard]] bool committed_by(A& a, const u8* at, usize len) {
  if (len == 0) return true;
  const auto [there, of] = readable_by(a, reinterpret_cast<usize>(at), len, true);
  return there == of;
}

// A host copy or resolve writes `resource`: its contents are on the host, not
// in title memory, which stays as it was (resource::note_host_written).
void host_written(This resource);
// A texture the title placed at `address` (description words `desc`) was
// made: a debug line (the first 200) if it lies in the memory of a texture the
// host copied into.
void placed_in_host_written(u64 address, const Words& desc);
// Whether the host GPU wrote `resource` by a copy or resolve (a live
// resource).
[[nodiscard]] bool host_wrote(usize resource);
// The title released a resource.
void forget(usize resource);
// Whether [at, at + len) is committed memory that can be read (streamed
// textures may be unmapped until their pages arrive).
[[nodiscard]] bool committed(const u8* at, usize len);

// One side of a texture copy: subresource `index` of `resource`, or
// (`placed`) the footprint `at` in buffer `resource`.
struct CopyPlace {
  ID3D12Resource* resource = nullptr;
  bool placed = false;
  u32 index = 0;
  Footprint at{};
};

// Legacy states alias moves its buffer through and names its uses with.
inline constexpr u32 kStateCommon = 0;
inline constexpr u32 kStateCopyDest = 0x400;
inline constexpr u32 kStateCopySource = 0x800;

// What alias asks and records, outside this module.
struct AliasCalls {
  // resource::host_resource (borrowed; null: none).
  ID3D12Resource* (*host_resource)(usize resource) = nullptr;
  // Whether there is a host (host::host()).
  bool (*host_present)() = nullptr;
  // ID3D12Resource::GetDesc.
  resource::ResourceDesc (*desc)(ID3D12Resource* resource) = nullptr;
  // The host device's GetCopyableFootprints of `parts` subresources from the first, at offset 0: their layouts into
  // `rows` and the bytes they take into `bytes`.
  void (*footprints)(const resource::ResourceDesc& desc, u32 parts, Footprint* rows, u64* bytes) = nullptr;
  // Host::uav_buffer(Pool::Textures, bytes) (the caller's reference; null: none).
  ID3D12Resource* (*uav_buffer)(u64 bytes) = nullptr;
  // Lets go of a buffer uav_buffer gave (Release).
  void (*let_go)(ID3D12Resource* buffer) = nullptr;
  // host::name(buffer, text).
  void (*name)(ID3D12Resource* buffer, const std::string& text) = nullptr;
  // The debug line of a copy buffer made: the view, the texture written, the written texture's description, the
  // parts, the view's texture's description.
  void (*say)(usize placed, usize source, const resource::ResourceDesc& from, u32 parts,
              const resource::ResourceDesc& to) = nullptr;
  // HostList::first_use(key).
  bool (*first_use)(const list::HostList* list, usize key) = nullptr;
  // resource::host_side(source), and if there is one HostList::uses(source, its copy, wanted): whether the use is
  // another than the list's last of it.
  bool (*source_used)(const list::HostList* list, usize source, u32 wanted) = nullptr;
  // list::uses(list, resource, state).
  void (*list_uses)(const list::HostList* list, usize resource, u32 state) = nullptr;
  // formatviews::add(N::Copies, 1) (null: nothing; formatviews::install() fills it; only diagnostics read the
  // count).
  void (*formatviews_copies)() = nullptr;
  // ResourceBarrier on the list of host::transition(buffer, before, after).
  void (*barrier)(const list::HostList* list, ID3D12Resource* buffer, u32 before, u32 after) = nullptr;
  // CopyTextureRegion on the list, to `dst` at 0, 0, 0 from all of `src`.
  void (*copy)(const list::HostList* list, const CopyPlace& dst, const CopyPlace& src) = nullptr;
  // HostList::keep(buffer).
  void (*keep)(const list::HostList* list, ID3D12Resource* buffer) = nullptr;
};
[[nodiscard]] const AliasCalls& alias_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_alias_calls(const AliasCalls& calls) noexcept;
[[nodiscard]] AliasCalls real_alias_calls() noexcept;

// alias over `c` and `h`.
bool alias_with(const AliasCalls& c, Held& h, const list::HostList* list, usize placed, usize source);
// Brings `placed`, the texture of a view the title placed in the memory of
// `source` in another format (resource::alias_of), up to date with what the
// host wrote to `source`: the texels of every level and layer are copied as
// they are, through a buffer (the host copies between two formats of one
// texel width in no other way). Recorded the first time the list reads the
// view and again whenever the list used `source` in another way since (wrote
// it). False if the copy cannot be made: the view shows what `placed`'s own
// host copy holds. DrawHooks::texture_alias.
bool alias(const list::HostList* list, usize placed, usize source);

// texture.rs in the tables that ask it: ListHooks texture_host_written and
// texture_committed, MemoryCalls texture_committed, ResourceHooks
// texture_forget and texture_placed_in_host_written, DrawHooks::
// texture_alias. Each table read first, its other entries kept. The resource
// hooks are set before any resource is made.
void install() noexcept;

}  // namespace larp::gpu::texture
