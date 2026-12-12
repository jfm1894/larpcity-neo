// texture.rs's alias (gpu-mods-a-4) over an AliasCalls table: the decision and the order of the commands it records.
// The real calls are texture_alias_win.cpp's. See gpu/texture.h.
#include <atomic>
#include <format>
#include <memory>
#include <mutex>
#include <vector>

#include "larp/gpu/formats.h"
#include "larp/gpu/texture.h"

namespace larp::gpu::texture {

namespace {
std::atomic<const AliasCalls*> g_calls{nullptr};
}  // namespace

Held& held() noexcept {
  static Held* const h = new Held();
  return *h;
}

const AliasCalls& alias_calls() noexcept {
  const AliasCalls* c = g_calls.load(std::memory_order_acquire);
  if (c != nullptr) return *c;
  static const AliasCalls real = real_alias_calls();
  return real;
}

void set_alias_calls(const AliasCalls& c) noexcept {
  AliasCalls merged = real_alias_calls();
  const auto take = [](auto& into, auto from) {
    if (from != nullptr) into = from;
  };
  take(merged.host_resource, c.host_resource);
  take(merged.host_present, c.host_present);
  take(merged.desc, c.desc);
  take(merged.footprints, c.footprints);
  take(merged.uav_buffer, c.uav_buffer);
  take(merged.let_go, c.let_go);
  take(merged.name, c.name);
  take(merged.say, c.say);
  take(merged.first_use, c.first_use);
  take(merged.source_used, c.source_used);
  take(merged.list_uses, c.list_uses);
  take(merged.formatviews_copies, c.formatviews_copies);
  take(merged.barrier, c.barrier);
  take(merged.copy, c.copy);
  take(merged.keep, c.keep);
  // The tables set stay for the process (a few per test run).
  g_calls.store(new AliasCalls(merged), std::memory_order_release);
}

namespace {

// Levels times layers (a volume's slices are one part).
u32 count(const resource::ResourceDesc& d) {
  const u32 layers = d.dimension == formats::kTexture3d ? 1 : u32{d.depth_or_array_size};
  return u32{d.mip_levels} * layers;
}

// The copy buffer for `placed`: the one made before, else one made now; null where none can be.
std::shared_ptr<Through> through_for(const AliasCalls& c, Held& h, usize placed, usize source, ID3D12Resource* to,
                                     ID3D12Resource* from) {
  std::lock_guard lock(h.through_mu);
  if (const auto it = h.through.find(placed); it != h.through.end()) return it->second;
  const resource::ResourceDesc of_from = c.desc(from);
  const resource::ResourceDesc of_to = c.desc(to);
  const u32 parts = count(of_from);
  if (parts == 0 || parts > kAliasParts || parts != count(of_to)) return nullptr;
  std::vector<Footprint> rows[2] = {std::vector<Footprint>(parts), std::vector<Footprint>(parts)};
  u64 bytes[2] = {0, 0};
  c.footprints(of_from, parts, rows[0].data(), &bytes[0]);
  c.footprints(of_to, parts, rows[1].data(), &bytes[1]);
  bool alike = true;
  for (u32 i = 0; i < parts; ++i) {
    const Footprint& a = rows[0][i];
    const Footprint& b = rows[1][i];
    if (!(a.offset == b.offset && a.width == b.width && a.height == b.height && a.depth == b.depth &&
          a.row_pitch == b.row_pitch)) {
      alike = false;
      break;
    }
  }
  if (bytes[0] == 0 || bytes[0] != bytes[1] || !alike) return nullptr;
  ID3D12Resource* const buffer = c.uav_buffer(bytes[0]);
  if (buffer == nullptr) return nullptr;
  auto through = std::make_shared<Through>();
  through->buffer = buffer;
  through->let_go = c.let_go;
  c.name(buffer, std::format("alias copy {}x{} f{} to f{}", of_from.width, of_from.height,
                             static_cast<i32>(of_from.format), static_cast<i32>(of_to.format)));
  c.say(placed, source, of_from, parts, of_to);
  through->parts.reserve(parts);
  for (u32 i = 0; i < parts; ++i) through->parts.emplace_back(rows[0][i], rows[1][i]);
  h.through.emplace(placed, through);
  return through;
}

}  // namespace

bool alias_with(const AliasCalls& c, Held& h, const list::HostList* list, usize placed, usize source) {
  ID3D12Resource* const to = c.host_resource(placed);
  ID3D12Resource* const from = c.host_resource(source);
  if (to == nullptr || from == nullptr) return false;
  if (!c.host_present()) return false;
  const std::shared_ptr<Through> through = through_for(c, h, placed, source, to, from);
  if (!through) return false;
  const bool first = c.first_use(list, placed);
  // Copied at the list's first use of the view and again after a write of the source in the list (its last use is
  // then another than this read). The copy stands where the title reads the view: the source in a layout shaders
  // read it in, which holds a copy's read (barriers); the view's own texture is one the title does not track, in
  // the common layout, which holds the copy's write.
  const bool written = c.source_used(list, source, kStateCopySource);
  if (!first && !written) return true;
  c.list_uses(list, placed, kStateCopyDest);
  const auto part = [](ID3D12Resource* texture, usize index) {
    return CopyPlace{texture, false, static_cast<u32>(index), Footprint{}};
  };
  const auto rows = [&](const Footprint& row) { return CopyPlace{through->buffer, true, 0, row}; };
  if (c.formatviews_copies != nullptr) c.formatviews_copies();
  // The buffer is as big as the footprints and rests in the common state between copies.
  c.barrier(list, through->buffer, kStateCommon, kStateCopyDest);
  for (usize index = 0; index < through->parts.size(); ++index)
    c.copy(list, rows(through->parts[index].first), part(from, index));
  c.barrier(list, through->buffer, kStateCopyDest, kStateCopySource);
  for (usize index = 0; index < through->parts.size(); ++index)
    c.copy(list, part(to, index), rows(through->parts[index].second));
  c.barrier(list, through->buffer, kStateCopySource, kStateCommon);
  c.keep(list, through->buffer);
  return true;
}

bool alias(const list::HostList* list, usize placed, usize source) {
  return alias_with(alias_calls(), held(), list, placed, source);
}

}  // namespace larp::gpu::texture
