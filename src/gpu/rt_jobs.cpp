// rt.rs's calls (rt-6 of gpu-mods-a; larp-gpu rt.rs at 06c7b857). See gpu/rt_jobs.h.
#include "larp/gpu/rt_jobs.h"

#include <algorithm>
#include <cstring>
#include <mutex>

#include "larp/gpu/bvh.h"

namespace larp::gpu::rt {

namespace {

JobCalls g_calls;
// COPIES: the host copies the jobs being made read, with the title range.
thread_local std::vector<std::tuple<Copy, u64, u64>> t_copies;

void add(usize i, u64 n = 1) noexcept { c(i).fetch_add(n, std::memory_order_relaxed); }

const Ready* ready_now() { return g_calls.ready != nullptr ? g_calls.ready() : nullptr; }

std::optional<Copy> find(u64 at, u64 len) { return g_calls.find != nullptr ? g_calls.find(at, len) : std::nullopt; }

// map().as_mut().and_then(|m| gone(m, dest)): the record at `dest` goes (and drops under the map's lock).
void gone_dest(u64 dest) {
  with_map([dest](std::optional<Map>& m) {
    if (m) (void)gone(*m, dest);
  });
}

bool with_recording(usize list, const std::function<void(const list::HostList*, list::RecordState*)>& body) {
  return g_calls.with_recording != nullptr && g_calls.with_recording(list, body);
}

// The lines said once per kind (the Rust's SAID vectors).
bool first_said(std::mutex& lock, std::vector<u32>& said, u32 kind) {
  const std::scoped_lock held(lock);
  if (std::ranges::find(said, kind) != said.end()) return false;
  said.push_back(kind);
  return true;
}
std::mutex g_post_lock;
std::vector<u32> g_post_said;
std::mutex g_copy_lock;
std::vector<u32> g_copy_said;

}  // namespace

const JobCalls& job_calls() noexcept { return g_calls; }
void set_job_calls(const JobCalls& calls) noexcept { g_calls = calls; }

std::vector<std::tuple<Copy, u64, u64>>& copies_now() noexcept { return t_copies; }

void built(usize list, u32 count, const u8* descs) {
  const Ready* ready = ready_now();
  if (ready == nullptr) return;
  add(kCCallBuilds);
  const u64 n = std::min<u32>(count, 4096);
  const u64 base = reinterpret_cast<u64>(descs);
  // Every description's scratch address (+0x28): each build's range ends where the next of the call begins.
  std::vector<u64> scratches;
  scratches.reserve(n);
  for (u64 i = 0; i < n; ++i) scratches.push_back(read<u64>(base + i * 80 + 0x28).value_or(0));
  std::vector<Job> jobs;
  for (u64 i = 0; i < n; ++i) {
    const u64 d = base + i * 80;
    const std::optional<u64> dest = read<u64>(d);
    if (!dest || *dest == 0) continue;
    std::vector<u64> posts = post_asks(d);
    std::optional<Job> j = job(*dest, d + 8);
    if (!j) continue;
    j->posts = std::move(posts);
    size_job(*ready, *j);
    // An update writes where its source stands and needs the source's bytes, not a full build's; an update with no
    // structure to update is made a full build and needs a full build's.
    const bool update = (j->flags & 0x20) != 0;
    std::optional<u64> standing;
    if (update) {
      const bool top = j->top;
      standing = with_map_read([&](const std::optional<Map>& m) -> std::optional<u64> {
        if (!m) return std::nullopt;
        const auto it = m->find(*dest);
        if (it == m->end() || it->second.top != top || !it->second.updatable) return std::nullopt;
        return it->second.size;
      });
    }
    u64 need = j->info.result;
    const char* what = "a build";
    if (standing) {
      need = *standing;
      what = "an update";
    } else if (update) {
      what = "an update with no structure, a full build";
    }
    std::optional<std::pair<HostRef, Held>> placed_at =
        g_calls.placed != nullptr ? g_calls.placed(*dest, need, what) : std::nullopt;
    if (!placed_at) continue;
    const std::optional<std::pair<u64, u64>> scratch = title_scratch(*dest, scratches[i], scratches);
    if (!scratch) continue;
    j->block = std::move(placed_at->first);
    if (placed_at->second) j->span = std::pair<Held, u64>(std::move(placed_at->second), need);
    j->scratch = scratch;
    jobs.push_back(std::move(*j));
  }
  record(list, std::move(jobs), false);
}

std::optional<std::pair<u64, u64>> title_scratch(u64 dest, u64 at, std::span<const u64> all) {
  const auto refuse = [dest](usize why) -> std::optional<std::pair<u64, u64>> {
    add(why);
    gone_dest(dest);
    return std::nullopt;
  };
  if (at == 0) return refuse(kCScratchNone);
  std::optional<Copy> copy = find(at, 1);
  if (!copy || !copy->owned) {
    static std::once_flag said;
    std::call_once(said, [at] {
      if (g_calls.said_scratch_not_owned != nullptr) g_calls.said_scratch_not_owned(at);
    });
    return refuse(kCScratchNotOwned);
  }
  const u64 left = copy->left(at);
  std::optional<u64> next;
  for (const u64 s : all) {
    if (s > at && (!next || s < *next)) next = s;
  }
  const u64 range = next ? std::min(*next - at, left) : left;
  const u64 gpu = copy->gpu(at);
  // D3D12 wants a build's scratch on 256 bytes; the title's are, so the host's are when the copy begins where the
  // title's buffer does.
  if (gpu % 256 != 0) return refuse(kCScratchUnaligned);
  t_copies.emplace_back(std::move(*copy), at, range);
  return std::pair<u64, u64>(gpu, range);
}

std::vector<u64> post_asks(u64 d) {
  // Both read, as the Rust's tuple, before either is looked at.
  const std::optional<u32> n = read<u32>(d + 0x30);
  const std::optional<u64> at = read<u64>(d + 0x38);
  if (!n || !at) return {};
  std::vector<u64> asks;
  const u64 most = std::min<u32>(*n, 16);
  for (u64 p = 0; p < most; ++p) {
    const std::optional<u64> dest = read<u64>(*at + p * 16);
    const std::optional<u32> kind = read<u32>(*at + p * 16 + 8);
    if (!dest || !kind) continue;
    if (*dest == 0) continue;
    if (*kind == kPostCompactedSize) {
      add(kCPostAsked);
      asks.push_back(*dest);
      continue;
    }
    add(kCPostOtherType);
    if (first_said(g_post_lock, g_post_said, *kind) && g_calls.said_post_other != nullptr) {
      g_calls.said_post_other(*kind, *dest);
    }
  }
  return asks;
}

void rehydrated(usize list, u32 count, const u8* descs, const u64* cpu) {
  (void)cpu;  // the dehydrated leaves: read by diagnostics builds only
  const Ready* ready = ready_now();
  if (ready == nullptr) return;
  add(kCCallRehydrates);
  const u64 base = reinterpret_cast<u64>(descs);
  // (the description's address, its destination)
  std::vector<std::pair<u64, u64>> dests;
  const u64 n = std::min<u32>(count, 4096);
  for (u64 i = 0; i < n; ++i) {
    const u64 d = base + i * 48;
    const std::optional<u64> dest = read<u64>(d);
    if (dest && *dest != 0) dests.emplace_back(d, *dest);
  }
  // A rehydrate where a structure stands: the title rehydrates a blob again while its resource is loaded.
  const u64 over = with_map_read([&](const std::optional<Map>& m) -> u64 {
    if (!m) return 0;
    u64 k = 0;
    for (const auto& e : dests) k += m->contains(e.second) ? 1 : 0;
    return k;
  });
  add(kCRehydrateOver, over);
  std::vector<Job> jobs;
  for (const auto& [d, dest] : dests) {
    std::optional<Job> j = job(dest, d + 8);
    if (!j) continue;
    j->flags &= ~u32{0x20};
    size_job(*ready, *j);
    jobs.push_back(std::move(*j));
  }
  record(list, std::move(jobs), true);
}

void copied(usize list, u64 dest, u64 source, u32 mode) {
  const Ready* ready = ready_now();
  if (ready == nullptr) return;
  add(kCCallCopies);
  if (mode != kCopyCompact && mode != kCopyClone) {
    add(kCCopyOtherMode);
    if (first_said(g_copy_lock, g_copy_said, mode) && g_calls.said_copy_other != nullptr) g_calls.said_copy_other(mode);
  }
  // The compacted size when this copy compacts, read once, and the bytes the copy needs: the map is not held over
  // the title's arena entries (placed).
  using Sized = std::pair<std::optional<u64>, u64>;
  const std::optional<Sized> sized = with_map_read([&](const std::optional<Map>& m) -> std::optional<Sized> {
    if (!m) return std::nullopt;
    const auto it = m->find(source);
    if (it == m->end()) return std::nullopt;
    const Structure& from = it->second;
    std::optional<u64> compact;
    if (mode == kCopyCompact) {
      if (!from.compactable) {
        add(kCCompactUnflagged);
      } else {
        compact = from.compacted_size();
        if (!compact) add(kCCompactUnread);
      }
    }
    return Sized(compact, compact.value_or(from.size));
  });
  if (!sized) {
    add(kCCopyWithout);
    gone_dest(dest);
    return;
  }
  const std::optional<u64> compact = sized->first;
  const u64 size = sized->second;
  // At the destination, in its block, when it fits the range the title gave it.
  std::optional<std::pair<HostRef, Held>> placed_at =
      g_calls.placed != nullptr ? g_calls.placed(dest, size, compact ? "a compaction copy" : "a copy") : std::nullopt;
  if (!placed_at) return;
  const HostRef block = std::move(placed_at->first);
  const Held span = std::move(placed_at->second);
  const bool done = with_recording(list, [&](const list::HostList* l, list::RecordState* state) {
    with_map([&](std::optional<Map>& mo) {
      if (!mo) mo.emplace();
      Map& m = *mo;
      const auto it = m.find(source);
      if (it == m.end()) {
        add(kCCopyWithout);
        (void)gone(m, dest);
        return;
      }
      // All of the source taken now: the map changes below (and `dest` may be `source`).
      const Structure& from = it->second;
      const u64 from_gpu = from.gpu;
      const bool top = from.top;
      const std::shared_ptr<Holds> holds = from.holds;
      // A compacted structure takes updates as its source did and is not compacted again; a clone keeps the
      // source's flags and compacted size.
      const bool updatable = from.updatable;
      bool compactable = false;
      std::optional<PostSlot> compacted;
      std::optional<PostSlot> updated;
      if (!compact) {
        compactable = from.compactable;
        compacted = from.compacted;
        updated = from.updated;
      }
      if (compact) {
        add(kCCompacted);
        add(kCCompactedFrom, from.size);
        add(kCCompactedTo, *compact);
      }
      const HostRef from_resource = from.resource;
      const Held from_span = from.span;
      const std::shared_ptr<Range> from_range = from.range;
      const std::shared_ptr<std::vector<std::shared_ptr<Range>>> ranges = from.ranges;
      void* l4 = g_calls.list4 != nullptr ? g_calls.list4(l) : nullptr;
      if (l4 == nullptr) {
        (void)gone(m, dest);
        return;
      }
      const HostRef& resource = block;
      const u64 gpu = dest;
      // The copy's positions: the destination's own range again where it holds them, else a new one.
      std::shared_ptr<Range> range;
      if (from_range) {
        if (const auto own = m.find(dest); own != m.end() && own->second.top == top && own->second.range &&
                                           own->second.range->len() >= from_range->len()) {
          range = own->second.range;
        }
        if (!range && g_calls.allocate != nullptr) {
          range = g_calls.allocate(from_range->len(), from_range->triangles(), from_range->array());
        }
      }
      if (top && from_range && !range) {
        // No room for the instance array: no host structure.
        (void)gone(m, dest);
        return;
      }
      const u32 how = compact ? kCopyCompact : kCopyClone;
      if (g_calls.noted_barrier != nullptr) g_calls.noted_barrier(l);
      const std::array<Barrier, 1> before{uav_barrier_for(from_resource)};
      if (g_calls.barriers != nullptr) g_calls.barriers(l4, before);
      if (g_calls.copy_structure != nullptr) g_calls.copy_structure(l4, gpu, from_gpu, how);
      if (from_range && range) {
        if (g_calls.bind != nullptr) g_calls.bind(ready->copies.copy, l);
        const u32 quads = static_cast<u32>(from_range->len() / 16);
        const u32 groups = std::clamp<u32>(quads / 64 + (quads % 64 != 0 ? 1 : 0), 1, kMostPassGroups);
        const std::array<u32, 4> values{static_cast<u32>(from_range->at()), static_cast<u32>(range->at()), quads,
                                        groups * 64};
        if (g_calls.constants != nullptr) g_calls.constants(l, 0, values, 0);
        if (g_calls.root_uav != nullptr) g_calls.root_uav(l, 1, ready->copies.gpu);
        if (g_calls.dispatch != nullptr) g_calls.dispatch(l, groups, 1, 1);
        if (g_calls.hold_ranges != nullptr) g_calls.hold_ranges(l, {from_range, range});
        if (g_calls.host_compute_lost != nullptr) g_calls.host_compute_lost(state);
        pos(kXCopied).fetch_add(1, std::memory_order_relaxed);
      }
      // Targeted UAV barriers on the written structure (and the positions' pool if copied).
      if (g_calls.barriers != nullptr) {
        if (from_range && range) {
          const std::array<Barrier, 2> after{uav_barrier_for(resource), uav_barrier_for(ready->copies.pool)};
          g_calls.barriers(l4, after);
        } else {
          const std::array<Barrier, 1> after{uav_barrier_for(resource)};
          g_calls.barriers(l4, after);
        }
      }
      if (g_calls.keep != nullptr) {
        g_calls.keep(l, from_resource);
        g_calls.keep(l, resource);
      }
      keep_span(l, from_span);
      keep_span(l, span);
      Structure s;
      s.resource = resource;
      s.gpu = gpu;
      s.size = size;
      s.span = span;
      s.top = top;
      s.updatable = updatable;
      s.holds = holds;
      s.range = range;
      s.ranges = ranges;
      s.compactable = compactable;
      s.compacted = compacted;
      s.updated = updated;
      put(m, dest, std::move(s));
      add(kCCopies);
    });
  });
  if (!done) add(kCNoList);
}

std::optional<Job> job(u64 dest, u64 inputs) {
  const auto refuse = [dest](Refusal r) -> std::optional<Job> {
    count(r);
    gone_dest(dest);
    return std::nullopt;
  };
  const std::expected<Header, Refusal> h = header(inputs);
  if (!h) return refuse(h.error());
  Job j;
  j.dest = dest;
  j.top = h->top;
  j.flags = h->flags;
  j.count = h->count;
  const u64 at = h->descs;
  if (h->count == 0) return j;
  if (h->top) {
    // 64-byte instance descriptions in title memory.
    const u64 len = u64{h->count} * 64;
    std::optional<Copy> copy = find(at, len);
    if (!copy || copy->left(at) < len) return refuse(Refusal::NoCopy);
    const u64 gpu = copy->gpu(at);
    if (gpu % 4 != 0) return refuse(Refusal::Alignment);
    j.instances = std::pair<u64, u32>(gpu, static_cast<u32>(gpu & 15));
    t_copies.emplace_back(std::move(*copy), at, len);
    return j;
  }
  std::vector<std::tuple<Copy, u64, u64>> copies;
  const u64 n = std::min(h->count, kMostGeometries);
  for (u64 i = 0; i < n; ++i) {
    std::expected<Geometry, Refusal> g = geometry(at + i * 56, copies);
    if (!g) return refuse(g.error());
    const usize index = j.geometries.size();
    if (g->decode) {
      const auto& [source, triangles, swap] = *g->decode;
      j.decodes.push_back(Decode{index, source, triangles, swap});
    }
    if (g->positions) j.positions.push_back(Positions{index, g->positions->first, g->desc.vertex_count, g->positions->second});
    if (g->transform) j.transforms.push_back(Transform{index, g->transform->first, g->transform->second});
    j.geometries.push_back(g->desc);
  }
  for (auto& e : copies) t_copies.push_back(std::move(e));
  return j;
}

void size_job(const Ready& ready, Job& job) {
  const u64 stand_in = ready.empty_gpu;
  std::vector<GeometryDesc> geometries = job.geometries;
  for (const Transform& t : job.transforms) geometries[t.geometry].transform3x4 = stand_in;
  for (const Decode& d : job.decodes) geometries[d.geometry].index_buffer = stand_in;
  for (const Positions& p : job.positions) geometries[p.geometry].vertex_start = stand_in;
  const u64 instances = job.top && job.count > 0 ? stand_in : 0;
  const Inputs in = host_inputs(job.top, job.flags & ~u32{0x20}, job.count, geometries, instances);
  if (g_calls.prebuild != nullptr) g_calls.prebuild(ready, in, job.info);
}

std::expected<Geometry, Refusal> geometry(u64 g, std::vector<std::tuple<Copy, u64, u64>>& copies) {
  const std::expected<Described, Refusal> described = describe(g, 0);
  if (!described) return std::unexpected(described.error());
  const Described& d = *described;
  const std::optional<u64> comp = component(d.vertex_format);
  if (!comp) return std::unexpected(Refusal::VertexFormat);
  const auto copy_of = [&copies](u64 at, u64 len) -> std::expected<u64, Refusal> {
    std::optional<Copy> c = find(at, len);
    if (!c) return std::unexpected(Refusal::NoCopy);
    if (c->left(at) < len) return std::unexpected(Refusal::NoCopy);
    const u64 gpu = c->gpu(at);
    copies.emplace_back(std::move(*c), at, len);
    return gpu;
  };
  Geometry out;
  out.desc = d.desc;
  // The title's bytes now: it wrote them before the call and does not again while the record is in use.
  if (d.transform != 0) {
    const std::optional<std::array<u32, 12>> bytes = read<std::array<u32, 12>>(d.transform);
    if (!bytes) return std::unexpected(Refusal::Unreadable);
    out.transform = std::pair<u64, std::array<u32, 12>>(d.transform, *bytes);
  }
  // Vertex format 16, the console's quantised position: its header, before the vertex buffer, is read with the
  // vertices from the same host copy.
  const bool quantised = d.vertex_format == 16;
  u64 vertex_gpu = 0;
  if (d.vertices > 0) {
    const u64 len = u64{d.vertices - 1} * d.stride + vertex_bytes(d.vertex_format);
    u64 gpu = 0;
    if (quantised) {
      if (d.vb < kHeader) return std::unexpected(Refusal::Header);
      const u64 header_at = d.vb - kHeader;
      // (pieces::header counts for diagnostics builds: nothing here.) A piece's address is not memory: its system
      // copy is read.
      const u64 readable =
          g_calls.pieces_readable != nullptr ? g_calls.pieces_readable(header_at, kHeader) : header_at;
      if (!read<std::array<u32, 8>>(readable)) return std::unexpected(Refusal::Header);
      const std::expected<u64, Refusal> c = copy_of(header_at, kHeader + len);
      if (!c) return std::unexpected(c.error());
      gpu = *c + kHeader;
    } else {
      const std::expected<u64, Refusal> c = copy_of(d.vb, len);
      if (!c) return std::unexpected(c.error());
      gpu = *c;
    }
    if (gpu % *comp != 0) return std::unexpected(Refusal::Alignment);
    if (quantised) {
      const u64 h = gpu - kHeader;
      // (the decoded buffer's address is set when it is made)
      out.positions = std::pair<std::pair<u64, u64>, u32>({h & ~u64{15}, h & 15}, static_cast<u32>(d.stride));
    } else {
      vertex_gpu = gpu;
    }
  }
  u64 index_gpu = 0;
  switch (d.index_format) {
    case 0:
      break;
    case 57:
    case 42: {
      const u64 size = d.index_format == 57 ? 2 : 4;
      const std::expected<u64, Refusal> c = copy_of(d.ib, u64{d.indices} * size);
      if (!c) return std::unexpected(c.error());
      if (*c % size != 0) return std::unexpected(Refusal::Alignment);
      index_gpu = *c;
      break;
    }
    default: {
      // 53 (describe takes no other)
      const u64 len = g_calls.packed_indices != nullptr ? g_calls.packed_indices(d.ib) : 0;
      if (len == 0) return std::unexpected(Refusal::Unreadable);
      const std::expected<u64, Refusal> c = copy_of(d.ib, len);
      if (!c) return std::unexpected(c.error());
      if (*c % 4 != 0) return std::unexpected(Refusal::Alignment);
      // (the decoded buffer's address is set when it is made)
      out.decode = std::tuple<std::pair<u64, u64>, u32, bool>({*c & ~u64{15}, *c & 15}, d.indices / 3, d.swap);
      break;
    }
  }
  out.desc.transform3x4 = 0;
  out.desc.index_buffer = index_gpu;
  out.desc.vertex_start = vertex_gpu;
  return out;
}

void place_transforms(const list::HostList* l, std::vector<Job>& jobs) {
  usize n = 0;
  for (const Job& j : jobs) n += j.transforms.size();
  if (n == 0) return;
  const std::optional<std::pair<u64, u8*>> scratch =
      g_calls.scratch != nullptr ? g_calls.scratch(l, 48 * u64{n}) : std::nullopt;
  if (!scratch) {
    add(kCNoMemory);
    with_map([&](std::optional<Map>& m) {
      std::erase_if(jobs, [&m](const Job& j) {
        if (j.transforms.empty()) return false;
        if (m) (void)gone(*m, j.dest);
        return true;
      });
    });
    return;
  }
  const auto [gpu, data] = *scratch;
  u64 at = 0;
  for (Job& j : jobs) {
    for (const Transform& t : j.transforms) {
      std::memcpy(data + at, t.bytes.data(), 48);
      j.geometries[t.geometry].transform3x4 = gpu + at;
      at += 48;
    }
  }
  add(kCTransforms, n);
}

void record(usize list, std::vector<Job> jobs, bool rehydrate) {
  std::vector<std::tuple<Copy, u64, u64>> copies = std::exchange(t_copies, {});
  if (jobs.empty()) return;
  const Ready* ready = g_calls.made != nullptr ? g_calls.made() : nullptr;
  if (ready == nullptr) return;
  const bool done = with_recording(list, [&](const list::HostList* l, list::RecordState* state) {
    for (const auto& [copy, at, len] : copies) {
      if (g_calls.refresh != nullptr) g_calls.refresh(l, copy, at, len);
    }
    const bool passes = g_calls.record_jobs != nullptr && g_calls.record_jobs(*ready, l, std::move(jobs), rehydrate);
    // Our passes set the compute root signature and pipeline.
    if (passes && g_calls.host_compute_lost != nullptr) g_calls.host_compute_lost(state);
  });
  if (!done) add(kCNoList);
}

void install_jobs() noexcept {
  bvh::BvhCalls b = bvh::bvh_calls();
  b.rt_built = [](usize list, u32 count, const u8* descs) { built(list, count, descs); };
  b.rt_rehydrated = [](usize list, u32 count, const u8* descs, const u64* cpu) { rehydrated(list, count, descs, cpu); };
  b.rt_copied = [](usize list, u64 dest, u64 source, u32 mode) { copied(list, dest, source, mode); };
  bvh::set_bvh_calls(b);
}

}  // namespace larp::gpu::rt
