// bvh.rs's release code over BvhCalls. See gpu/bvh.h.
#include "larp/gpu/bvh.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <variant>
#include <vector>

namespace larp::gpu::bvh {

namespace {

BvhCalls g_calls;

// Set once the four are in place (hooked()).
std::atomic<bool> g_hooked{false};
// The DLL's prebuild, as the title's import was bound.
std::atomic<usize> g_console_prebuild{0};
// The title's g_mem_bvh_arena_q and g_mem_bvh_alloc_fail_count_q in the image (0: not known).
std::atomic<usize> g_arena{0};
std::atomic<usize> g_failures{0};

// A T of title memory at `at` (any title address); none if not readable.
template <class T>
std::optional<T> read(u64 at) {
  if (at == 0) return std::nullopt;
  T v{};
  if (g_calls.read_into == nullptr) return std::nullopt;
  if (!g_calls.read_into(at, std::span<u8>(reinterpret_cast<u8*>(&v), sizeof(T)))) return std::nullopt;
  return v;
}

// The title's arena object and its vtable entry at `slot`; none without one.
std::optional<std::pair<u64, u64>> arena_entry(u64 slot) {
  const u64 global = g_arena.load(std::memory_order_acquire);
  const std::optional<u64> arena = read<u64>(global);
  if (!arena || *arena == 0) return std::nullopt;
  const std::optional<u64> vtable = read<u64>(*arena);
  if (!vtable) return std::nullopt;
  const std::optional<u64> entry = read<u64>(*vtable + slot);
  if (!entry || *entry == 0) return std::nullopt;
  return std::pair<u64, u64>{*arena, *entry};
}

}  // namespace

const BvhCalls& bvh_calls() noexcept { return g_calls; }
void set_bvh_calls(const BvhCalls& calls) noexcept { g_calls = calls; }

bool hooked() noexcept { return g_hooked.load(std::memory_order_relaxed); }

u64 packed_indices(u64 ib) {
  // A piece's address is not memory: its system copy is read.
  if (g_calls.pieces_readable != nullptr) ib = g_calls.pieces_readable(ib, 12);
  // Both are read before either is looked at, as the Rust's tuple.
  const std::optional<u32> d0 = read<u32>(ib);
  const std::optional<u32> d1 = read<u32>(ib + 4);
  if (!d0 || !d1) return 0;
  const u64 blocks = u64{*d0 & 0x1FFFFu};
  std::vector<u8> records(static_cast<usize>(blocks * 16));
  if (records.empty() || (g_calls.read_into != nullptr && g_calls.read_into(ib + 12, records)))
    return packed_indices_len(*d0, *d1, records);
  // The records could not be read: the furthest placement falls back to the format's maximum.
  return packed_indices_len(*d0, *d1, {});
}

u64 packed_indices_len(u32 d0, u32 d1, std::span<const u8> records) noexcept {
  const u64 blocks = u64{d0 & 0x1FFFFu};
  const u64 triangles = 12 + 16 * blocks;
  const u64 indices = triangles + 4 * u64{d1};
  u64 furthest = 0;
  for (usize k = 0; k + 16 <= records.size(); k += 16) {
    u32 x = 0;
    u32 y = 0;
    std::memcpy(&x, records.data() + k, 4);
    std::memcpy(&y, records.data() + k + 4, 4);
    furthest = std::max(furthest, u64{((x << 2) & 0x1'0000u) | (y & 0xFFFFu)});
  }
  if (records.empty()) furthest = 0x1FFFF;
  return indices + 2 * furthest + 256 + 4;
}

std::optional<u64> structure_view(const descriptor::View& view) noexcept {
  if (!hooked()) return std::nullopt;
  const auto* const s = std::get_if<descriptor::Shader>(&view);
  if (s == nullptr || !s->desc) return std::nullopt;
  const std::array<u32, 10>& d = *s->desc;
  if (d[1] != 11) return std::nullopt;
  const u64 at = u64{d[4]} | u64{d[5]} << 32;
  if (at == 0) return std::nullopt;
  return at;
}

void prebuild(usize self, const u8* inputs, const u8* stream, u8* info) {
  const std::optional<std::array<u64, 3>> sizes =
      g_calls.rt_prebuild != nullptr
          ? g_calls.rt_prebuild(static_cast<u64>(reinterpret_cast<usize>(inputs)),
                                static_cast<u64>(reinterpret_cast<usize>(stream)))
          : std::nullopt;
  if (sizes) {
    if (info != nullptr) std::memcpy(info, sizes->data(), 24);
    return;
  }
  if (g_calls.console_prebuild != nullptr)
    g_calls.console_prebuild(g_console_prebuild.load(std::memory_order_acquire), self, inputs, stream, info);
}

void build(usize, usize list, u32 count, const u8* descs) {
  if (g_calls.rt_built != nullptr) g_calls.rt_built(list, count, descs);
}

i32 rehydrate(usize, usize list, u32 count, const u8* descs, const u64* cpu) {
  if (g_calls.rt_rehydrated != nullptr) g_calls.rt_rehydrated(list, count, descs, cpu);
  return 0;
}

void copy(usize, usize list, u64 dest, u64 source, u32 mode) {
  if (g_calls.rt_copied != nullptr) g_calls.rt_copied(list, dest, source, mode);
}

u64 structure_block(u64 size, void* ctx, u64 (*title)(void* ctx, u64 size)) {
  if (g_calls.rt_block != nullptr) return g_calls.rt_block(size, ctx, title);
  return title(ctx, size);
}

bool structure_freed(u64 at) { return g_calls.rt_freed != nullptr ? g_calls.rt_freed(at) : true; }

void now_hooked(usize console_prebuild) {
  g_console_prebuild.store(console_prebuild, std::memory_order_release);
  g_hooked.store(true, std::memory_order_release);
  if (g_calls.said_hooked != nullptr) g_calls.said_hooked();
}

void arena_at(usize global, std::optional<usize> failures) {
  g_arena.store(global, std::memory_order_release);
  g_failures.store(failures.value_or(0), std::memory_order_release);
}

u64 handed_out(u64 at) {
  const std::optional<std::pair<u64, u64>> e = arena_entry(0x48);
  if (!e || g_calls.arena_size == nullptr) return 0;
  return g_calls.arena_size(e->second, e->first, at);
}

bool in_arena(u64 at) {
  const std::optional<std::pair<u64, u64>> e = arena_entry(0xC0);
  if (!e || g_calls.arena_owns == nullptr) return false;
  return g_calls.arena_owns(e->second, e->first, at) != 0;
}

namespace detail {
void reset_for_tests() noexcept {
  g_hooked.store(false);
  g_console_prebuild.store(0);
  g_arena.store(0);
  g_failures.store(0);
}
}  // namespace detail

}  // namespace larp::gpu::bvh
