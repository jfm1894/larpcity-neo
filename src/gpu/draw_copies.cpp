// See gpu/draw.h. Port of larp-gpu draw.rs at 06c7b857, gpu-draw-3: the host
// copies a list's draws find by address (`Memo`), what the list's tables hand
// back when its submission has run (`tables_done`), the list's upload blocks,
// and where a constant view or a root constant view reads its bytes
// (`table_constants`, `root_view`, `view_bias`, `refresh_root_srv`).
#include <algorithm>
#include <bit>
#include <format>
#include <mutex>
#include <string>

#include "larp/core/log.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/draw_bind.h"
#include "larp/gpu/host_list.h"
#include "larp/shader/emit/shader.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_table.h"

#include <d3d12.h>

namespace larp::gpu::draw {

namespace {

constexpr const char* kModule = "larp_gpu::draw";

void* as_list(const HostList* list) noexcept { return const_cast<void*>(static_cast<const void*>(list)); }

void card_constants(u32 index) {
  if (draw_hooks().host_card_constants != nullptr) draw_hooks().host_card_constants(index);
}

std::optional<ScratchView> scratch_view(const HostList* list, u64 len) {
  const auto& h = draw_hooks();
  return h.host_list_scratch_view != nullptr ? h.host_list_scratch_view(list, len) : std::nullopt;
}

void defer_fill(const HostList* list, u8* to, u64 from, usize len, StepFrom step) {
  if (draw_hooks().host_list_defer_fill != nullptr) draw_hooks().host_list_defer_fill(list, to, from, len, step);
}

u64 next_multiple_of_256(u64 n) noexcept { return (n + 255) / 256 * 256; }

// An Ask (askwhy.rs): zero-sized outside diagnostics builds.
constexpr u32 kAsk = 0;

}  // namespace

// ---- Memo ----

usize memo_slot(u64 address, u64 len) noexcept {
  const u64 h = (address ^ address >> 17 ^ std::rotl(len, 29)) * 0x9E37'79B9'7F4A'7C15ull;
  return static_cast<usize>(h >> 58) % kMemoSlots;
}

void Memo::clear() {
  if (filled > 0) {
    for (auto& s : slots) s.reset();
    filled = 0;
  }
}

ShadowRef Memo::find(u64 address, u64 len, Asker asker) {
  (void)asker;
  // Bytes of the fed heap: its one copy, which every title buffer in the
  // heap answers with and no change replaces: no lookup, nothing kept. (The
  // fed heap's copy is a shadow::Shadow, held there as descriptor::host's
  // opaque pointer.)
  if (const heapfeed::Shadow* fed = heapfeed::copy_holding(address, len); fed != nullptr && *fed) {
    return std::static_pointer_cast<shadow::Shadow>(std::const_pointer_cast<void>(*fed));
  }
  // Before the find: a change it does not see moves the count after.
  const u64 seq_now = descriptor::stage::seq();
  const u64 frame_now = frame::current();
  if (seq_now != seq || frame_now != frame) {
    clear();
    seq = seq_now;
    frame = frame_now;
  }
  if (slots.empty()) slots.resize(kMemoSlots);
  const usize i = memo_slot(address, len);
  if (slots[i] && slots[i]->address == address && slots[i]->len == len) {
    slots[i]->shadow->used_again();
    return slots[i]->shadow;
  }
  const auto find_hook = draw_hooks().shadow_find;
  ShadowRef found = find_hook != nullptr ? find_hook(address, len) : nullptr;
  if (found) {
    if (!slots[i]) ++filled;
    slots[i] = Slot{address, len, found};
  }
  return found;
}

// ---- Scratch, upload blocks, the tables done ----

void Scratch::clear() {
  reuse_vec(values);
  reuse_vec(made);
  reuse_vec(addresses);
  reuse_vec(constants);
  reuse_vec(rtvs);
  reuse_vec(words);
  reuse_vec(starts);
  reuse_vec(selected);
}

bool in_blocks(std::span<const UploadBlock> blocks, u64 address) noexcept {
  return std::ranges::any_of(blocks, [&](const UploadBlock& b) { return b.start <= address && address - b.start < b.len; });
}

State::~State() {
  for (const auto& [heap, first, n] : dynamic) descriptor::release_dynamic(heap, first, n);
}

void State::tables_done() {
  memo.clear();
  input_vertex.reset();
  input_index.reset();
  input_copies.clear();
  // The staged slots its lists named may be given back.
  live.end();
  if (tables_gone && dynamic.empty()) return;
  if (tables_gone) LARP_LOG_ONCE(Warn, kModule, "descriptor tables: a list ran again after they were given back");
  for (const auto& [heap, first, n] : dynamic) descriptor::release_dynamic(heap, first, n);
  dynamic.clear();
  held.clear();
  root_uav_slots.clear();
  // The lists name the slots given back: built again at their next bind
  // (the tables stay described).
  for (auto& slots : table_slots)
    for (SlotTable& s : slots) s.built->reuse();
  for (auto& [index_of, b] : persistent) {
    b->reuse();
    if (built_pool.size() < kBuiltPoolMost) built_pool.push_back(std::move(b));
  }
  persistent.clear();
  reuse_map(persistent);
  singles.second.clear();
  list_views.clear();
  tables_gone = true;
}

void State::upload_block(u64 at, u64 len) {
  if (len > 0) upload_blocks.push_back(UploadBlock{at, len, std::nullopt});
}

bool State::in_upload_block(u64 address) const noexcept { return in_blocks(upload_blocks, address); }

std::optional<std::tuple<HostRef, u64, u64, u64>> State::upload_view(const HostList* list, u64 address) {
  const auto block = std::ranges::find_if(
      upload_blocks, [&](const UploadBlock& b) { return b.start <= address && address - b.start < b.len; });
  if (block == upload_blocks.end()) return std::nullopt;
  if (!block->copy) {
    std::optional<ScratchView> v = scratch_view(list, block->len);
    if (!v) return std::nullopt;
    defer_fill(list, v->to, block->start, static_cast<usize>(block->len), StepFrom::FillUpload);
    block->copy = UploadBlock::Copy{std::move(v->buffer), v->offset, v->gpu};
  }
  const u64 into = address - block->start;
  return std::tuple<HostRef, u64, u64, u64>{block->copy->buffer, block->copy->offset + into, block->copy->gpu + into,
                                            block->len - into};
}

// ---- Constant views ----

std::optional<Constants> piece_constants(const HostList* list, u64 address, u32 size) {
  const auto& h = draw_hooks();
  const std::optional<u64> from = h.pieces_readable_unwritten != nullptr ? h.pieces_readable_unwritten(address, size)
                                                                         : std::nullopt;
  if (!from) {
    card_constants(10);
    return std::nullopt;
  }
  std::optional<ScratchView> v = scratch_view(list, size);
  if (!v) {
    card_constants(11);
    return std::nullopt;
  }
  // `size` bytes of the list's scratch memory, which it holds until its reset.
  if (h.host_read_title == nullptr || !h.host_read_title(*from, std::span<u8>(v->to, size))) return std::nullopt;
  return Constants{Constants::Kind::At, 0, std::move(v->buffer), v->offset};
}

namespace {

// Memory whose bytes are in a buffer on the card: read there, on 256 bytes
// with the view's room; else copied on the card into the list's constants
// buffer, or inside a piece no program writes, read on the CPU from its
// system copy (table_constants' `on_card`).
std::optional<Constants> on_card(const HostList* list, const ShadowRef& shadow, u64 address, u32 size, u32 which) {
  shadow::Shadow::refresh(shadow, as_list(list), address, size, kAsk);
  const u64 gpu = shadow->gpu(address);
  const char* reason = nullptr;
  if (gpu % 256 != 0) {
    if (address % 256 == 0) card_constants(7);
    // Inside a piece: its system copy's bytes, read on the CPU with no copy
    // on the card where no program writes the piece.
    if (shadow->pieces_buffer()) {
      card_constants(8);
      if (std::optional<Constants> at = piece_constants(list, address, size)) {
        card_constants(9);
        return at;
      }
    }
    card_constants(which + 1);
    reason = "not on 256 bytes of the host buffer";
  } else if (shadow->room(address) < next_multiple_of_256(size)) {
    card_constants(which + 2);
    reason = "no room for the view in the host buffer";
  } else if (const std::optional<u64> offset = shadow->offset_in(address); offset && *offset % 256 == 0) {
    card_constants(which);
    return Constants{Constants::Kind::At, 0, shadow->buffer, *offset};
  } else {
    reason = "not on 256 bytes of the host buffer's own bytes";
  }
  // The first copies in each 64 KiB of title memory, named: what the title
  // keeps there says what would let the view be bound.
  {
    static std::mutex named_mu;
    static std::vector<u64> named;
    const std::lock_guard lock(named_mu);
    if (named.size() < 32 && std::ranges::find(named, address >> 16) == named.end()) {
      named.push_back(address >> 16);
      const auto [start, len] = shadow->span();
      log_text(Level::Debug, kModule,
               std::format("constant view: copied on the card ({}): title {:#x}, {} bytes, {:#x} bytes into the "
                           "copy of {:#x}+{:#x}",
                           reason, address, size, address - start, start, len));
    }
  }
  const auto& h = draw_hooks();
  if (h.host_list_card_constants_at == nullptr) return std::nullopt;
  std::optional<std::pair<HostRef, u64>> at = h.host_list_card_constants_at(list, shadow, address, size);
  if (!at) return std::nullopt;
  return Constants{Constants::Kind::At, 0, std::move(at->first), at->second};
}

}  // namespace

std::optional<Constants> table_constants(const HostList* list, const descriptor::host::HostHeap* host, Memo& memo,
                                         u64 address, u32 size) {
  const auto& h = draw_hooks();
  // Fed in the card's memory: read where it is, at its offset in the heap view.
  if (heapfeed::holds(address, size)) {
    if (const ShadowRef shadow = memo.find(address, size, Asker::Constants); shadow && shadow->fed()) {
      if (const std::optional<u32> units = host != nullptr ? host->heap_view(address, size) : std::nullopt) {
        shadow::Shadow::refresh(shadow, as_list(list), address, size, kAsk);
        if (h.host_constants_in_place != nullptr) h.host_constants_in_place();
        return Constants{Constants::Kind::InHeap, *units, nullptr, 0};
      }
      // No heap view: on 256 bytes with the view's room, bound in the card
      // buffer where it is; else filled from title memory below.
      if (shadow->room(address) >= next_multiple_of_256(size)) {
        if (const std::optional<u64> offset = shadow->offset_in(address); offset && *offset % 256 == 0) {
          shadow::Shadow::refresh(shadow, as_list(list), address, size, kAsk);
          return Constants{Constants::Kind::At, 0, shadow->buffer, *offset};
        }
      }
    }
  }
  const usize a = static_cast<usize>(address);
  const usize end = a + size;
  if (h.host_late != nullptr && h.host_late() && h.host_flights_write != nullptr && h.host_flights_write(a, end)) {
    if (const ShadowRef shadow = memo.find(address, size, Asker::Constants);
        shadow && !shadow->writes_stay() && h.host_flights_write_only != nullptr &&
        h.host_flights_write_only(shadow, a, end)) {
      if (std::optional<Constants> at = on_card(list, shadow, address, size, 0)) return at;
    }
  }
  if (regions::owned(a, size) || (h.pieces_holds != nullptr && h.pieces_holds(address, size))) {
    if (const ShadowRef shadow = memo.find(address, size, Asker::Constants); shadow && shadow->owned()) {
      if (std::optional<Constants> at = on_card(list, shadow, address, size, 3)) return at;
    }
  }
  if (regions::touches_owned(a, size)) regions::refused(regions::Refused::Constants, a, size);
  std::optional<ScratchView> v = scratch_view(list, size);
  if (!v) return std::nullopt;
  defer_fill(list, v->to, address, size, StepFrom::FillTable);
  return Constants{Constants::Kind::At, 0, std::move(v->buffer), v->offset};
}

// ---- Root views ----

std::optional<u64> root_view(const HostList* list, Memo& memo, u64 address, u64 size) {
  const auto& h = draw_hooks();
  // (`size` says who asks, for diagnostics builds' Ask.)
  (void)size;
  // A root view at a null address: a buffer of zeros, what a null view
  // reads, and no copy of the memory from 0 on.
  if (shadow::in_null_page(address)) return h.shadow_zeros != nullptr ? h.shadow_zeros() : std::nullopt;
  const ShadowRef shadow = memo.find(address, 1, Asker::RootCbv);
  if (!shadow) return std::nullopt;
  const u64 len = std::min<u64>(shadow->left(address), u64{1} << 16);
  const u64 gpu = shadow->gpu(address);
  if (gpu % 256 == 0) {
    shadow::Shadow::refresh(shadow, as_list(list), address, len, kAsk);
    return gpu;
  }
  // Memory the GPU owns: from its host copy, on the card where the list stands.
  if (shadow->owned()) {
    shadow::Shadow::refresh(shadow, as_list(list), address, len, kAsk);
    if (h.host_list_card_constants != nullptr) {
      if (const std::optional<u64> on_card_gpu = h.host_list_card_constants(list, shadow, address, len)) {
        card_constants(6);
        return on_card_gpu;
      }
    }
    regions::refused(regions::Refused::Constants, static_cast<usize>(address), static_cast<usize>(len));
  }
  if (h.host_list_scratch == nullptr) return std::nullopt;
  const std::optional<std::pair<u64, u8*>> scratch = h.host_list_scratch(list, len);
  if (!scratch) return std::nullopt;
  defer_fill(list, scratch->second, address, static_cast<usize>(len), StepFrom::FillRoot);
  return scratch->first;
}

std::optional<TableRoot> root_view(const HostList* list, u32 word, const TableConstants& source,
                                   const shader::resource::TableCbv& view) {
  if (!source.size) {
    const auto zeros = draw_hooks().shadow_zeros ? draw_hooks().shadow_zeros() : std::nullopt;
    if (!zeros) return std::nullopt;
    return TableRoot{*zeros, 0};
  }
  ID3D12Resource* buffer = static_cast<ID3D12Resource*>(source.buffer.get());
  u64 offset = source.offset;
  std::optional<heapfeed::CardBuffer> card;
  if (word & shader::emit::shader::kConstantsInHeap) {
    card = heapfeed::card_buffer();
    if (!card) return std::nullopt;
    buffer = card->buffer.get();
    offset = u64{word & 0x0fff'ffffu} << 4;
  }
  if (!buffer) return std::nullopt;
  const u64 width = buffer->GetDesc().Width;
  const u64 end = card ? std::min(width, card->len) : width;
  if (offset >= end) return std::nullopt;
  const u64 room = end - offset;
  const u64 gpu = buffer->GetGPUVirtualAddress() + offset;
  if (const auto direct = direct_table_root(gpu, room, source.size, view)) return direct;

  // Copy complete fetched rows, padding everything after num_records.
  const u64 bytes = view.computed ? shader::resource::kTableCbvBytes : (view.end + 15u) & ~15u;
  const u64 valid = std::min({u64{source.size}, room, bytes});
  const auto copy = list->padded_constants(buffer, offset, valid, bytes);
  if (!copy) return std::nullopt;
  return TableRoot{*copy, 0};
}

u32 bias_in(const shadow::Shadow& copy, u64 address) {
  const u64 base = draw_hooks().buffer_gpu != nullptr ? draw_hooks().buffer_gpu(copy.buffer) : 0;
  return static_cast<u32>((copy.gpu(address) - base) & 15);
}

void refresh_root_srv(const HostList* list, const ShadowRef& copy, u64 address, u64 size, u64 len) {
  const u64 left = copy->left(address);
  if (size != 0) {
    shadow::Shadow::refresh_exact(copy, as_list(list), address, std::min(size, left), kAsk);
    return;
  }
  shadow::Shadow::refresh(copy, as_list(list), address, len, kAsk);
}

bool root_srv_at(Sent& sent, const HostList* list, std::optional<u64> gpu, u32 param, bool compute) {
  if (!gpu && draw_hooks().shadow_zeros != nullptr) gpu = draw_hooks().shadow_zeros();
  if (!gpu) return false;
  sent.set(list, compute, param, Arg::Srv, *gpu);
  return true;
}

}  // namespace larp::gpu::draw
