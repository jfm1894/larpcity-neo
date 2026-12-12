// indirect.rs (gpu-mods-a-1): indirect execution's arguments bounded before
// the GPU reads them. Active records are copied and clamped on the GPU into a
// place of the list's scratch buffer (HostList::indirect_slot) by a compute
// shader of the layer's (kSource, HLSL compiled by the system's D3DCompile as
// cs_5_1, with a root signature of its own: constants b0 of six words, root
// SRVs t0 and t1, root UAVs u0 and u1), leaving the title's argument and count
// buffers untouched; one global barrier (barriers::wait, Wait::ClampAfter)
// orders the clamp's write before the fetch. Each list has a budget (its
// HostList::budget words) the clamp charges by atomics.
//
// What draw.rs asks of it: bound_split, one dispatch record of a program that
// takes its first group's number as a root constant clamped into kSplit
// records of kPart groups at most in x; and bounded, whether a program is
// exempt from that (all but those of the table OVER), and why (Bound).
// pipeline.rs asks own_pipeline, the clamp's pipeline.
//
// The recording runs as templates over what it asks (`A`: the GPU address of a
// buffer, the list's commands, the clamp, the list's budget and indirect slot,
// the barrier after), so the refdiff runs the same code with stand-ins;
// indirect_win.cpp instantiates them with D3D12 and the layer's modules.
//
// Not ported: what only the Rust's `diagnostics` feature builds (CHECK,
// record_check, EXEMPT_ASKED, the copystat count of record_passes).
#pragma once

#include <array>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

#include "larp/core/base.h"

struct ID3D12Resource;
struct ID3D12PipelineState;

namespace larp::gpu::list {
struct HostList;
}

namespace larp::gpu::indirect {

// The parts bound_split makes of a dispatch, the most groups of each, and the
// bytes between them (draw_dispatch.h's kSplit/kPart/kPartBytes are these).
// Four parts hold the final gather at every render size the layer gives: 8
// groups for each 16x16 tile are 153,920 at 2960x1664 and 259,200 at
// 3840x2160, and a record over what the parts hold runs its first 65,535
// groups alone (the clamp), so the tiles after them keep what they showed
// before (upstream larp #716).
inline constexpr u32 kSplit = 4;
inline constexpr u32 kPart = 65'535;
inline constexpr u64 kPartBytes = 12;
// Bits of the clamp's `has_count`: one dispatch in parts.
inline constexpr u32 kInParts = 4;

// Why an indirect dispatch of a program with a group base is executed as the
// title made it, not in parts (bounded).
enum class Bound : u8 {
  // The CPU writes the count and caps it.
  Cpu = 0,
  // The writer adds a fixed amount once per group of a dispatch of its own.
  Writer = 1,
  // The writer adds once per 16x16 tile of the screen.
  Screen = 2,
  // No bound is read for it, and nothing read says it can pass the limit.
  Unread = 3,
};

// Whether an indirect dispatch of program `hash` is executed as the title made
// it, and why: every program but those of OVER.
[[nodiscard]] std::optional<Bound> bounded(std::string_view hash) noexcept;

// The least record stride of an indirect argument kind (0 draw, 1 indexed, 2
// and 10 dispatches); none for another kind.
[[nodiscard]] std::optional<u32> min_stride(u32 kind) noexcept;

// The scratch bytes `stride * records` of a layout (kind, stride, records)
// the clamp takes: none where the stride is short or unaligned, an offset is
// unaligned, or the bytes pass u32.
[[nodiscard]] std::optional<u64> validate_layout(std::array<u32, 3> spec, u64 src_offset,
                                                 std::optional<u64> count_offset) noexcept;

// The clamp's HLSL (indirect.rs's SOURCE, verbatim).
extern const std::string_view kSource;

namespace detail {
// OVER and BOUNDED's hashes, in order (for the tests and the refdiff).
[[nodiscard]] std::span<const std::string_view> over() noexcept;
[[nodiscard]] std::span<const std::pair<std::string_view, Bound>> bounded_table() noexcept;
}  // namespace detail

using Constants = std::array<u32, 6>;

// One pass of the clamp: source, count (or table) and destination GPU
// addresses, its constants, and its records.
struct Pass {
  u64 src_gpu = 0;
  u64 count_gpu = 0;
  u64 dst_gpu = 0;
  Constants constants{};
  u32 records = 0;
};

// record_passes: records `passes` on `l`, the passes alone (the caller orders
// them). The clamp's root signature, pipeline and budget UAV are set before
// the first pass with records; a pass of none is skipped.
template <class A, class C, class L>
void record_passes_by(A& a, const C& c, L l, u64 budget, std::span<const Pass> passes) {
  bool bound = false;
  for (const Pass& p : passes) {
    if (p.records == 0) continue;
    if (!bound) {
      a.set_root_signature(l, c);
      a.set_pipeline(l, c);
      a.root_uav(l, 4, budget);
      bound = true;
    }
    a.root_constants(l, p.constants);
    a.root_srv(l, 1, p.src_gpu);
    a.root_srv(l, 2, p.count_gpu);
    a.root_uav(l, 3, p.dst_gpu);
    a.dispatch(l, p.records / 64 + (p.records % 64 != 0 ? 1u : 0u));
  }
}

// record_clamp_at: records the clamp, the records written from `dst_at` bytes
// into `dst`, with no barrier and no transition. `how`: kInParts, one
// dispatch in parts; 0, not. False, with nothing recorded, if the layout or
// the addresses do not fit the clamp. `count`: the count buffer and offset.
template <class A, class C, class L, class R>
[[nodiscard]] bool record_clamp_at_by(A& a, const C& c, L l, R dst, u64 dst_at, u64 budget, R src, u64 src_offset,
                                      std::optional<std::pair<R, u64>> count, std::array<u32, 3> spec, u32 how) {
  std::optional<u64> count_offset;
  if (count) count_offset = count->second;
  const auto bytes = validate_layout(spec, src_offset, count_offset);
  if (!bytes) return false;
  const u64 src_base = a.gpu(src);
  const u64 dst_gpu = a.gpu(dst) + dst_at;
  if (src_base % 4 != 0 || dst_gpu % 4 != 0 || budget % 4 != 0) return false;
  constexpr u64 kU32 = 0xFFFF'FFFFull;
  u64 src_gpu = 0;
  u32 args_offset = 0;
  if (src_offset <= ~u64{0} - *bytes && src_offset + *bytes <= kU32) {
    src_gpu = src_base;
    args_offset = static_cast<u32>(src_offset);
  } else {
    if (src_offset > ~u64{0} - src_base) return false;
    src_gpu = src_base + src_offset;
    args_offset = 0;
  }
  u64 count_gpu = src_gpu;
  u32 has_count = 0;
  u32 count_at = 0;
  if (count) {
    const u64 base = a.gpu(count->first);
    if (base % 4 != 0) return false;
    const u64 off = count->second;
    if (off <= ~u64{0} - 4 && off + 4 <= kU32) {
      count_gpu = base;
      has_count = 1;
      count_at = static_cast<u32>(off);
    } else {
      if (off > ~u64{0} - base) return false;
      count_gpu = base + off;
      has_count = 1;
      count_at = 0;
    }
  }
  const Pass pass{src_gpu, count_gpu, dst_gpu, Constants{spec[0], spec[1], spec[2], args_offset, has_count | how, count_at},
                  spec[2]};
  record_passes_by(a, c, l, budget, std::span<const Pass>(&pass, 1));
  return true;
}

// clamp_into_at: the clamp into the list's scratch `dst` from `at` bytes on,
// a place no earlier clamp of the recording wrote; one global barrier after it
// orders it before the fetch.
template <class A, class LI, class C, class R>
[[nodiscard]] bool clamp_into_at_by(A& a, LI list, const C& c, R dst, u64 at, u64 budget, R src, u64 src_offset,
                                    std::optional<std::pair<R, u64>> count, std::array<u32, 3> spec, u32 how) {
  const bool recorded = record_clamp_at_by(a, c, a.commands(list), dst, at, budget, src, src_offset, count, spec, how);
  if (recorded) a.wait_clamp_after(list);
  return recorded;
}

// bound_split: records, in `list`, the clamp of the record at (`src`,
// `src_offset`) of one dispatch into kSplit records in the list's scratch:
// the first with the first kPart groups in x, the next the ones after (empty
// if none). The scratch buffer and where in it the records are; none if the
// layout, the clamp, the budget or the slot is not there, or the clamp does
// not fit.
template <class A, class LI, class R>
[[nodiscard]] std::optional<std::pair<R, u64>> bound_split_by(A& a, LI list, R src, u64 src_offset) {
  constexpr std::array<u32, 3> spec{2, 12, 1};
  if (!validate_layout(spec, src_offset, std::nullopt)) return std::nullopt;
  const auto* c = a.clamp();
  if (c == nullptr) return std::nullopt;
  const std::optional<u64> budget = a.budget(list);
  if (!budget) return std::nullopt;
  const u64 bytes = u64{kSplit} * kPartBytes;
  const std::optional<std::pair<R, u64>> slot = a.indirect_slot(list, bytes);
  if (!slot) return std::nullopt;
  if (!clamp_into_at_by(a, list, *c, slot->first, slot->second, *budget, src, src_offset,
                        std::optional<std::pair<R, u64>>{}, spec, kInParts))
    return std::nullopt;
  return slot;
}

// ---- with D3D12 and the layer's modules (indirect_win.cpp) ----

// bound_split on a host list: the list's scratch buffer (borrowed: the list
// holds it) and the offset of the records.
[[nodiscard]] std::optional<std::pair<ID3D12Resource*, u64>> bound_split(const list::HostList* list,
                                                                         ID3D12Resource* src, u64 src_offset);
// The clamp's pipeline, made at the first ask (null: it could not be made,
// said once). Borrowed: the clamp lives for the process.
[[nodiscard]] ID3D12PipelineState* own_pipeline();
// indirect.rs in the tables that ask it: DrawHooks indirect_bounded and
// indirect_bound_split, PipelineHooks::indirect_own_pipeline. Each table read
// first, its other entries kept.
void install() noexcept;

}  // namespace larp::gpu::indirect
