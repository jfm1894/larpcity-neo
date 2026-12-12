// rt.rs's release code, rt-2: the counters, Refusal, the description side and the prebuild. See gpu/rt.h.
#include "larp/gpu/rt.h"

#include <algorithm>
#include <vector>

#include "larp/gpu/bvh.h"
#include "larp/gpu/rt_jobs.h"
#include "larp/gpu/rt_record.h"
#include "larp/gpu/rt_map.h"
#include "larp/gpu/rt_memory.h"
#include "larp/gpu/rt_show.h"

namespace larp::gpu::rt {

namespace {

RtCalls g_calls;
std::array<std::atomic<u64>, kCCount> g_c{};
std::array<std::atomic<u64>, kPosCount> g_pos{};
std::atomic<u64> g_tier{0};

}  // namespace

const RtCalls& rt_calls() noexcept { return g_calls; }
void set_rt_calls(const RtCalls& calls) noexcept { g_calls = calls; }

std::atomic<u64>& c(usize i) noexcept { return g_c[i]; }
std::atomic<u64>& pos(usize i) noexcept { return g_pos[i]; }
std::atomic<u64>& tier() noexcept { return g_tier; }

usize index(Refusal r) noexcept {
  for (usize k = 0; k < kRefusals.size(); ++k) {
    if (kRefusals[k] == r) return k;
  }
  return 0;
}
void count(Refusal r) noexcept { g_c[kCRefused + index(r)].fetch_add(1, std::memory_order_relaxed); }
void zero(Refusal r) noexcept { g_c[kCPrebuildZero + index(r)].fetch_add(1, std::memory_order_relaxed); }

std::optional<u64> component(u32 format) noexcept {
  switch (format) {
    case 6: case 16: case 24: return 4;
    case 10: case 34: case 13: case 37: case 11: case 35: return 2;
    case 28: case 31: case 49: case 51: return 1;
    default: return std::nullopt;
  }
}

u64 vertex_bytes(u32 format) noexcept {
  switch (format) {
    case 6: return 12;
    case 16: case 10: case 13: case 11: return 8;
    case 34: case 37: case 35: case 24: case 28: case 31: return 4;
    default: return 2;
  }
}

std::expected<Header, Refusal> header(u64 at) {
  // All five are read, as the Rust's tuple of reads, before any is looked at.
  const auto kind = read<u32>(at);
  const auto flags = read<u32>(at + 4);
  const auto count = read<u32>(at + 8);
  const auto layout = read<u32>(at + 12);
  const auto descs = read<u64>(at + 16);
  if (!kind || !flags || !count || !layout || !descs) return std::unexpected(Refusal::Unreadable);
  if (*count > 0 && *layout != 0) return std::unexpected(Refusal::Layout);
  return Header{.top = *kind == 0, .flags = *flags & 0x3F, .count = *count, .descs = *descs};
}

std::expected<Described, Refusal> describe(u64 g, u64 stand_in) {
  constexpr auto unreadable = std::unexpected(Refusal::Unreadable);
  const auto kind = read<u32>(g);
  if (!kind) return unreadable;
  if (*kind != 0) return std::unexpected(Refusal::Procedural);
  const auto flags = read<u32>(g + 4);
  if (!flags) return unreadable;
  const auto transform = read<u64>(g + 8);
  if (!transform) return unreadable;
  const auto index_format = read<u32>(g + 16);
  if (!index_format) return unreadable;
  const auto vertex_format = read<u32>(g + 20);
  if (!vertex_format) return unreadable;
  const auto indices = read<u32>(g + 24);
  if (!indices) return unreadable;
  const auto vertices = read<u32>(g + 28);
  if (!vertices) return unreadable;
  const auto ib = read<u64>(g + 32);
  if (!ib) return unreadable;
  const auto vb = read<u64>(g + 40);
  if (!vb) return unreadable;
  const auto stride_word = read<u64>(g + 48);
  if (!stride_word) return unreadable;
  // The console's stride is the low 15 bits; bit 15 swaps corners 0 and 2 of a packed index buffer's triangles.
  const u64 stride = *stride_word & 0x7FFF;
  const bool swap = (*stride_word & 0x8000) != 0;
  const auto comp = component(*vertex_format);
  if (!comp) return std::unexpected(Refusal::VertexFormat);
  if (*vertices > 0 && stride % *comp != 0) return std::unexpected(Refusal::Alignment);
  // What the build reads: the decoded positions of format 16, else the title's vertices.
  const i32 vertex_host = *vertex_format == 16 ? 6 : static_cast<i32>(*vertex_format);
  const u64 stride_host = *vertex_format == 16 ? 12 : stride;
  i32 index_host = 0;
  u32 count_host = *indices;
  switch (*index_format) {
    case 0: break;
    case 57: case 42: index_host = static_cast<i32>(*index_format); break;
    case 53: index_host = 57; count_host = *indices / 3 * 3; break;
    default: return std::unexpected(Refusal::IndexFormat);
  }
  const auto present = [stand_in](bool yes) { return yes ? stand_in : u64{0}; };
  Described d;
  d.desc.type = 0;
  d.desc.flags = static_cast<i32>(*flags) & 3;
  d.desc.transform3x4 = present(*transform != 0);
  d.desc.index_format = index_host;
  d.desc.vertex_format = vertex_host;
  d.desc.index_count = count_host;
  d.desc.vertex_count = *vertices;
  d.desc.index_buffer = present(*index_format != 0);
  d.desc.vertex_start = present(*vertices > 0);
  d.desc.vertex_stride = stride_host;
  d.index_format = *index_format;
  d.vertex_format = *vertex_format;
  d.transform = *transform;
  d.indices = *indices;
  d.vertices = *vertices;
  d.ib = *ib;
  d.vb = *vb;
  d.stride = stride;
  d.swap = swap;
  return d;
}

Inputs host_inputs(bool top, u32 flags, u32 count, std::span<const GeometryDesc> geometries, u64 instances) noexcept {
  Inputs in;
  in.type = top ? 0 : 1;
  in.flags = static_cast<i32>(flags);
  in.num_descs = top ? count : static_cast<u32>(geometries.size());
  in.descs_layout = 0;
  if (top) {
    in.instance_descs = instances;
  } else {
    in.geometry_descs = geometries.data();
  }
  return in;
}

TopAsks& top_asks() noexcept {
  static TopAsks asks;
  return asks;
}

std::optional<std::array<u64, 3>> prebuild(u64 inputs, u64 stream) {
  const std::optional<u64> ready = g_calls.ready_empty_gpu != nullptr ? g_calls.ready_empty_gpu() : std::nullopt;
  if (!ready) {
    g_c[kCPrebuildConsole].fetch_add(1, std::memory_order_relaxed);
    return std::nullopt;
  }
  if (stream != 0) {
    g_c[kCPrebuildStream].fetch_add(1, std::memory_order_relaxed);
    static std::once_flag said;
    std::call_once(said, [stream] {
      if (g_calls.said_stream != nullptr) g_calls.said_stream(stream);
    });
  }
  const u64 stand_in = *ready;
  const auto h = header(inputs);
  std::optional<Refusal> refused;
  bool top = false;
  std::optional<u32> top_count;
  PrebuildInfo info;
  if (!h) {
    refused = h.error();
  } else {
    std::vector<GeometryDesc> geometries;
    if (!h->top) {
      const u64 n = std::min(h->count, kMostGeometries);
      for (u64 i = 0; i < n; ++i) {
        auto d = describe(h->descs + i * 56, stand_in);
        if (!d) {
          refused = d.error();
          break;
        }
        geometries.push_back(d->desc);
      }
    }
    if (!refused) {
      const u64 instances = h->top && h->count > 0 ? stand_in : 0;
      const Inputs in = host_inputs(h->top, h->flags, h->count, geometries, instances);
      if (g_calls.device_prebuild != nullptr) g_calls.device_prebuild(in, info);
      top = h->top;
      if (h->top) top_count = h->count;
    }
  }
  if (refused) {
    zero(*refused);
    return std::array<u64, 3>{0, 0, 0};
  }
  g_c[top ? kCPrebuildTop : kCPrebuildBottom].fetch_add(1, std::memory_order_relaxed);
  if (top_count && info.result > 0) {
    TopAsks& asks = top_asks();
    const std::scoped_lock held(asks.lock);
    u32& most = asks.by_size[info.result];
    most = std::max(most, *top_count);
  }
  // A scratch of 0 is the title's word for no structure as much as a result of 0; D3D12 may need none for a
  // structure it builds: the title is told 256 bytes (the scratch's alignment) for it.
  const u64 scratch = info.result > 0 ? std::max<u64>(info.scratch, 256) : info.scratch;
  return std::array<u64, 3>{info.result, scratch, info.update_scratch};
}

void install() noexcept {
  bvh::BvhCalls b = bvh::bvh_calls();
  b.rt_prebuild = [](u64 inputs, u64 stream) { return prebuild(inputs, stream); };
  bvh::set_bvh_calls(b);
  install_memory();
  install_map();
  install_show();
  install_jobs();
  install_record();
}

}  // namespace larp::gpu::rt
