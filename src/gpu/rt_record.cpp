// rt.rs's recording of host structure builds (rt-7 of gpu-mods-a; larp-gpu rt.rs at 06c7b857). See gpu/rt_record.h.
#include "larp/gpu/rt_record.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <tuple>

#include "larp/shader/emit/sites.h"

namespace larp::gpu::rt {

namespace {

RecordCalls g_calls;
std::atomic<u64> g_scratch_most{0};
std::mutex g_arrays_lock;
std::map<u64, std::shared_ptr<Range>> g_arrays;

void add(usize i, u64 n = 1) noexcept { c(i).fetch_add(n, std::memory_order_relaxed); }
void add_pos(usize i, u64 n = 1) noexcept { pos(i).fetch_add(n, std::memory_order_relaxed); }

u64 next_multiple(u64 v, u64 m) noexcept { return (v + m - 1) / m * m; }
u32 div_ceil(u32 a, u32 b) noexcept { return a / b + (a % b != 0 ? 1 : 0); }

HostRef make_buffer(u64 size, u32 state, const char* what) {
  return g_calls.buffer != nullptr ? g_calls.buffer(size, state, what) : HostRef{};
}
u64 gpu_of(const HostRef& b) { return g_calls.gpu != nullptr ? g_calls.gpu(b) : 0; }

// rt-6's JobCalls: the list's commands.
void barriers4(void* l4, std::span<const Barrier> b) {
  if (job_calls().barriers != nullptr) job_calls().barriers(l4, b);
}
void list_barriers(const list::HostList* l, std::span<const Barrier> b) {
  if (g_calls.list_barriers != nullptr) g_calls.list_barriers(l, b);
}
void bind_pass(const Pass& p, const list::HostList* l) {
  if (job_calls().bind != nullptr) job_calls().bind(p, l);
}
void constants(const list::HostList* l, std::span<const u32> values) {
  if (job_calls().constants != nullptr) job_calls().constants(l, 0, values, 0);
}
void root_srv(const list::HostList* l, u32 index, u64 gpu) {
  if (g_calls.root_srv != nullptr) g_calls.root_srv(l, index, gpu);
}
void root_uav(const list::HostList* l, u32 index, u64 gpu) {
  if (job_calls().root_uav != nullptr) job_calls().root_uav(l, index, gpu);
}
void dispatch(const list::HostList* l, u32 x) {
  if (job_calls().dispatch != nullptr) job_calls().dispatch(l, x, 1, 1);
}
void keep(const list::HostList* l, const HostRef& r) {
  if (job_calls().keep != nullptr) job_calls().keep(l, r);
}
std::optional<std::pair<u64, u8*>> scratch(const list::HostList* l, u64 len) {
  return job_calls().scratch != nullptr ? job_calls().scratch(l, len) : std::nullopt;
}
std::shared_ptr<Range> allocate_range(u64 len, u64 triangles, bool array) {
  return job_calls().allocate != nullptr ? job_calls().allocate(len, triangles, array) : nullptr;
}
void used_pipeline(const list::HostList* l, const char* name) {
  if (g_calls.used_pipeline != nullptr) g_calls.used_pipeline(l, name);
}
void zone_own(const list::HostList* l, const char* name) {
  if (g_calls.zone_own != nullptr) g_calls.zone_own(l, name);
}
void hold_range(const list::HostList* l, const std::shared_ptr<Range>& r) {
  if (g_calls.hold_range != nullptr) g_calls.hold_range(l, r);
}

// map().as_mut().and_then(|m| gone(m, dest)): the record at `dest` goes (and drops under the map's lock).
void gone_dest(u64 dest) {
  with_map([dest](std::optional<Map>& m) {
    if (m) (void)gone(*m, dest);
  });
}

// A top level's instance pass's buffers: the instances written, what the top level holds, the copies.
struct InstanceTable {
  HostRef out;
  std::shared_ptr<Holds> holds;
  std::shared_ptr<std::vector<std::shared_ptr<Range>>> ranges;
};

// A top level built: the heap slots that show it (shown_built), once the builds are recorded.
struct Top {
  u64 dest = 0;
  HostRef resource;
  u64 gpu = 0;
  Held span;
  std::shared_ptr<Holds> holds;
};

// What the map has at a job's name now (its level, whether it takes updates, its size, buffer and address, its range
// of a slab): the map is not locked over the host's calls.
struct Mapped {
  bool top = false;
  bool updatable = false;
  u64 size = 0;
  HostRef resource;
  u64 gpu = 0;
  std::shared_ptr<Lease> lease;
};

// Where a build goes: (buffer, address, the structure's range of a slab).
struct Placed {
  HostRef resource;
  u64 gpu = 0;
  std::shared_ptr<Lease> lease;
};

}  // namespace

const RecordCalls& record_calls() noexcept { return g_calls; }
void set_record_calls(const RecordCalls& calls) noexcept { g_calls = calls; }

std::atomic<u64>& scratch_most() noexcept { return g_scratch_most; }
std::mutex& arrays_lock() noexcept { return g_arrays_lock; }
std::map<u64, std::shared_ptr<Range>>& arrays_now() noexcept { return g_arrays; }

Barrier transition_barrier(const HostRef& resource, u32 before, u32 after) noexcept {
  Barrier b;
  b.type = kBarrierTransition;
  b.resource = resource.get();
  // (D3D12_RESOURCE_TRANSITION_BARRIER after the pointer: Subresource, StateBefore; StateAfter)
  b.rest[0] = u64{kAllSubresources} | u64{before} << 32;
  b.rest[1] = after;
  return b;
}

std::pair<u32, u32> transition_states(const Barrier& b) noexcept {
  return {static_cast<u32>(b.rest[0] >> 32), static_cast<u32>(b.rest[1])};
}

bool record_jobs(const Ready& ready, const list::HostList* l, std::vector<Job> jobs, bool rehydrate) {
  void* l4 = job_calls().list4 != nullptr ? job_calls().list4(l) : nullptr;
  if (l4 == nullptr) return false;
  place_transforms(l, jobs);
  if (jobs.empty()) return false;
  // Decoded indices (decoded_indices) and positions (12 bytes a vertex): one buffer for the call.
  u64 decoded = 0;
  for (const Job& j : jobs) {
    for (const Decode& d : j.decodes) decoded += decoded_indices(d.triangles);
    for (const Positions& p : j.positions) decoded += next_multiple(u64{p.vertices} * 12, 256);
  }
  bool passes = false;
  std::vector<HostRef> written;
  const HostRef out = decoded > 0 ? make_buffer(decoded, kStateUnorderedAccess, "ray tracing decoded inputs") : HostRef{};
  if (decoded > 0 && out) {
    const u64 base = gpu_of(out);
    u64 at = 0;
    if (std::ranges::any_of(jobs, [](const Job& j) { return !j.decodes.empty(); })) bind_pass(ready.decode, l);
    for (Job& job : jobs) {
      for (const Decode& d : job.decodes) {
        const std::array<u32, 4> k{d.triangles, d.swap ? 1u : 0u, static_cast<u32>(d.source.second), 0};
        constants(l, k);
        root_srv(l, 1, d.source.first);
        root_uav(l, 2, base + at);
        dispatch(l, std::max(div_ceil(div_ceil(d.triangles, 2), 64), 1u));
        job.geometries[d.geometry].index_buffer = base + at;
        at += decoded_indices(d.triangles);
        add(kCDecoded);
      }
    }
    if (std::ranges::any_of(jobs, [](const Job& j) { return !j.positions.empty(); })) bind_pass(ready.positions, l);
    for (Job& job : jobs) {
      for (const Positions& p : job.positions) {
        const std::array<u32, 4> k{p.vertices, p.stride, static_cast<u32>(p.source.second), 0};
        constants(l, k);
        root_srv(l, 1, p.source.first);
        root_uav(l, 2, base + at);
        dispatch(l, std::max(div_ceil(p.vertices, 64), 1u));
        job.geometries[p.geometry].vertex_start = base + at;
        at += next_multiple(u64{p.vertices} * 12, 256);
        add(kCPositions);
        add(kCPositionVertices, p.vertices);
      }
    }
    passes = true;
    written.push_back(out);
  } else if (decoded > 0) {
    // No buffer: the structures with packed indices or quantised positions get none.
    std::vector<Job> kept;
    kept.reserve(jobs.size());
    for (Job& j : jobs) {
      if (j.decodes.empty() && j.positions.empty()) {
        kept.push_back(std::move(j));
      } else {
        gone_dest(j.dest);
      }
    }
    jobs = std::move(kept);
  }
  // Top levels: the instances with host addresses, and each instance's copy in the top level's instance array.
  // Entries stay in job-index order for the cursor below.
  std::vector<std::pair<usize, InstanceTable>> tables;
  for (usize k = 0; k < jobs.size(); ++k) {
    Job& job = jobs[k];
    // (an empty top level has its array too: a list recorded while it was empty binds it, and may run after a build
    // with instances)
    if (job.top) job.array = instance_array(job);
    if (!job.instances) continue;
    const auto [source, bias] = *job.instances;
    const std::shared_ptr<Range> array = job.array;
    // No room for its instance array: the top level gets no host structure.
    if (!array) continue;
    const HostRef inst = make_buffer(u64{job.count} * 64, kStateUnorderedAccess, "ray tracing instances");
    if (!inst) continue;
    const std::shared_ptr<Live> lv = live();
    const std::vector<u64>& table = lv->table;
    const std::vector<u32>& offsets = lv->offsets;
    const std::shared_ptr<Holds> holds = lv->holds;
    const std::shared_ptr<std::vector<std::shared_ptr<Range>>> ranges = lv->ranges;
    const std::optional<std::pair<u64, u8*>> table_at = scratch(l, std::max<u64>(table.size() * 8, 16));
    if (!table_at) continue;
    if (!table.empty()) std::memcpy(table_at->second, table.data(), table.size() * 8);
    const std::optional<std::pair<u64, u8*>> offsets_at = scratch(l, std::max<u64>(offsets.size() * 4, 16));
    if (!offsets_at) continue;
    if (!offsets.empty()) std::memcpy(offsets_at->second, offsets.data(), offsets.size() * 4);
    bind_pass(ready.copies.instances, l);
    hold_range(l, array);
    const u64 array_gpu = ready.copies.gpu + array->at();
    const std::array<u32, 4> consts{job.count, static_cast<u32>(table.size() / 2), bias, 0};
    constants(l, consts);
    root_srv(l, 1, source - u64{bias});
    root_srv(l, 2, table_at->first);
    root_srv(l, 3, offsets_at->first);
    root_uav(l, 4, gpu_of(inst));
    root_uav(l, 5, ready.counts_gpu + u64{shader::emit::sites::kRtCounts} * 4);
    root_uav(l, 6, array_gpu);
    // The array may be written again in place: after any dispatch on this list that read it.
    const std::array<Barrier, 1> pool_barrier{uav_barrier_for(ready.copies.pool)};
    list_barriers(l, pool_barrier);
    dispatch(l, div_ceil(job.count, 64));
    keep(l, ready.counts);
    add_pos(kXArrays);
    passes = true;
    tables.emplace_back(k, InstanceTable{inst, holds, ranges});
    written.push_back(inst);
  }
  if (!written.empty()) {
    std::vector<Barrier> b;
    b.reserve(written.size() + 2);
    b.push_back(uav_barrier_for(ready.counts));
    b.push_back(uav_barrier_for(ready.copies.pool));
    for (const HostRef& w : written) b.push_back(transition_barrier(w, kStateUnorderedAccess, kStateNonPixelShaderResource));
    list_barriers(l, b);
    for (const HostRef& w : written) keep(l, w);
  }
  // The builds.
  std::vector<BuildEntry> descs;
  // Each build's scratch: the title's (a host address: true) or a range of the layer's buffer (an offset in it, for a
  // rehydrate: false).
  std::vector<std::pair<bool, u64>> scratch_at;
  u64 scratch_len = 0;
  // The bottom levels' copies to write (job, range).
  std::vector<std::pair<usize, std::shared_ptr<Range>>> writes;
  // A qword of the call's post-build buffer for each structure built with ALLOW_COMPACTION (one taken by a structure
  // skipped below stays unused).
  std::shared_ptr<PostBuild> post;
  {
    const u64 compactable =
        static_cast<u64>(std::ranges::count_if(jobs, [](const Job& j) { return (j.flags & kAllowCompaction) != 0; }));
    if (compactable > 0) post = post_build(compactable);
  }
  u32 slots = 0;
  std::vector<Top> tops;
  usize table_cursor = 0;
  for (usize k = 0; k < jobs.size(); ++k) {
    Job& job = jobs[k];
    const InstanceTable* instances = next_indexed(tables, table_cursor, k);
    if (job.top && job.count > 0 && !job.array) {
      // No room for its instance array (counted).
      gone_dest(job.dest);
      continue;
    }
    if (job.top && job.count > 0 && instances == nullptr) {
      count(Refusal::NoCopy);
      gone_dest(job.dest);
      continue;
    }
    const std::optional<Mapped> mapped = with_map_read([&](const std::optional<Map>& m) -> std::optional<Mapped> {
      if (!m) return std::nullopt;
      const auto it = m->find(job.dest);
      if (it == m->end()) return std::nullopt;
      const Structure& s = it->second;
      return Mapped{s.top, s.updatable, s.size, s.resource, s.gpu, s.lease};
    });
    u32 flags = job.flags;
    const bool update = (flags & 0x20) != 0;
    if (update && !(mapped && mapped->top == job.top && mapped->updatable)) {
      add(kCUpdateWithout);
      flags &= ~u32{0x20};
    }
    const u64 instance_descs = instances != nullptr ? gpu_of(instances->out) : 0;
    const Inputs inputs = host_inputs(job.top, flags, job.count, job.geometries, instance_descs);
    const PrebuildInfo info = job.info;
    const bool updating = (flags & 0x20) != 0;
    const bool compactable = (flags & kAllowCompaction) != 0;
    // The buffer, address and range of a slab it is built into: one the title allocated at its destination, in its
    // block (an update is in place there); a rehydrate's into the mapped one's range where that is one and large
    // enough, else into a new range.
    std::optional<Placed> placed;
    if (job.block) {
      placed = Placed{*job.block, job.dest, nullptr};
    } else if (mapped && mapped->top == job.top && mapped->size >= info.result && mapped->lease) {
      add(kCInPlace);
      placed = Placed{mapped->resource, mapped->gpu, mapped->lease};
    } else if (g_calls.lease_take != nullptr) {
      std::shared_ptr<Lease> lease = g_calls.lease_take(info.result);
      if (lease) placed = Placed{lease->resource(), lease->gpu(), lease};
    }
    const bool skipped = with_map([&](std::optional<Map>& mo) -> bool {
      if (!mo) mo.emplace();
      Map& m = *mo;
      if (!placed) {
        (void)gone(m, job.dest);
        return true;
      }
      const auto found_it = m.find(job.dest);
      const Structure* found = found_it != m.end() ? &found_it->second : nullptr;
      const HostRef resource = placed->resource;
      const u64 gpu = placed->gpu;
      const std::shared_ptr<Lease> lease = placed->lease;
      // In a reserved block the build writes only bytes its span was taken for at the call (built): an update the
      // structure there no longer takes is a full build here, refused as a structure larger than its range.
      if (job.span) {
        const u64 full = info.result;
        const u64 writes_bytes = updating ? (found != nullptr ? found->size : full) : full;
        if (writes_bytes > job.span->second) {
          add(kCLarger);
          (void)gone(m, job.dest);
          return true;
        }
      }
      const u64 need = updating ? info.update_scratch : info.scratch;
      if (job.scratch) {
        // (an update the layer makes a full build needs the full build's scratch, more than the title gave it)
        if (need > job.scratch->second) {
          add(kCScratchShort);
          (void)gone(m, job.dest);
          return true;
        }
        scratch_at.emplace_back(true, job.scratch->first);
      } else {
        scratch_at.emplace_back(false, scratch_len);
        scratch_len += next_multiple(std::max<u64>(need, 1), 256);
      }
      // (a range of a slab keeps its size; an update keeps the structure's)
      const u64 size = lease ? lease->len() : updating ? (found != nullptr ? found->size : info.result) : info.result;
      keep(l, resource);
      const Held span = job.span ? job.span->first : Held{};
      keep_span(l, span);
      // (a prebuilt structure's range: not handed out again before this list has run)
      if (lease && g_calls.hold_lease != nullptr) g_calls.hold_lease(l, lease);
      const std::shared_ptr<Holds> holds = instances != nullptr ? instances->holds : nullptr;
      if (holds) keep_holds(l, holds);
      const std::shared_ptr<std::vector<std::shared_ptr<Range>>> ranges =
          instances != nullptr ? instances->ranges : nullptr;
      if (ranges && g_calls.hold_ranges != nullptr) g_calls.hold_ranges(l, ranges);
      // A bottom level's copy: in its own range again where its structure is built in place and the range is large
      // enough, else in a new one. A top level keeps the range it was built with.
      std::shared_ptr<Range> range;
      if (job.top) {
        range = job.array;
      } else {
        const auto [len, triangles] = copy_len(job.geometries);
        std::shared_ptr<Range> own;
        if (found != nullptr && found->gpu == gpu && found->range && found->range->len() >= len) own = found->range;
        if (triangles == 0) {
          range = nullptr;
        } else if (own) {
          add_pos(kXInPlace);
          range = own;
        } else {
          range = allocate_range(len, triangles, false);
        }
        if (range) writes.emplace_back(k, range);
      }
      // Its compacted size's qword.
      std::optional<PostSlot> slot;
      if (post && compactable) {
        slots += 1;
        slot = PostSlot{post, slots - 1};
      }
      const std::optional<u32> at = slot ? std::optional<u32>(slot->second) : std::nullopt;
      if (job.top) tops.push_back(Top{job.dest, resource, gpu, span, holds});
      // (an update keeps the full build's qword of the structure it updates, and its own is its newest update's)
      if (updating && found != nullptr && found->resized()) add(kCUpdateResized);
      std::optional<PostSlot> compacted;
      std::optional<PostSlot> updated;
      if (updating) {
        if (found != nullptr) compacted = found->compacted;
        updated = slot;
      } else {
        compacted = slot;
      }
      Structure s;
      s.resource = resource;
      s.gpu = gpu;
      s.size = size;
      s.lease = lease;
      s.span = span;
      s.top = job.top;
      s.updatable = (flags & 0x1) != 0;
      s.holds = holds;
      s.range = range;
      s.ranges = ranges;
      s.compactable = compactable;
      s.compacted = std::move(compacted);
      s.updated = std::move(updated);
      put(m, job.dest, std::move(s));
      BuildEntry e;
      e.desc.dest = gpu;
      e.desc.inputs = inputs;
      e.desc.source = updating ? gpu : 0;
      e.desc.scratch = 0;
      e.job = k;
      e.slot = at;
      descs.push_back(e);
      const usize counter = rehydrate ? kCRehydrates : job.top ? kCTops : updating ? kCUpdates : kCBuilds;
      add(counter);
      return false;
    });
    if (skipped) continue;
  }
  if (descs.empty()) return passes;
  // The layer's scratch, for a rehydrate call's builds.
  {
    u64 was = g_scratch_most.load(std::memory_order_relaxed);
    while (was < scratch_len && !g_scratch_most.compare_exchange_weak(was, scratch_len, std::memory_order_relaxed)) {
    }
  }
  HostRef scratch_buffer;
  if (scratch_len != 0) {
    scratch_buffer = make_buffer(scratch_len, kStateUnorderedAccess, "ray tracing scratch");
    if (!scratch_buffer) {
      // The structures stay mapped but unbuilt this time: they are taken out.
      with_map([&](std::optional<Map>& m) {
        for (const BuildEntry& e : descs) {
          if (m) (void)gone(*m, jobs[e.job].dest);
        }
      });
      return passes;
    }
  }
  const u64 base = scratch_buffer ? gpu_of(scratch_buffer) : 0;
  // One barrier for the builds and the copies of the positions: both read what shaders wrote earlier on this list,
  // and a copy written again in place may have been read by a dispatch before it.
  std::vector<Barrier> before{uav_barrier()};
  if (post) before.push_back(transition_barrier(post->resource, kStateCommon, kStateUnorderedAccess));
  barriers4(l4, before);
  used_pipeline(l, "[layer: host ray-tracing builds]");
  // The copies of the positions, from what the builds read.
  if (!writes.empty()) {
    write_copies(ready.copies, l, jobs, writes);
    passes = true;
  }
  zone_own(l, "layer: ray-tracing structure builds");
  const u64 post_gpu = post ? gpu_of(post->resource) : 0;
  for (usize i = 0; i < descs.size() && i < scratch_at.size(); ++i) {
    BuildEntry& e = descs[i];
    e.desc.scratch = scratch_at[i].first ? scratch_at[i].second : base + scratch_at[i].second;
    std::optional<PostbuildDesc> pinfo;
    if (e.slot) pinfo = PostbuildDesc{post_gpu + 8 * u64{*e.slot}, kPostCompactedSize};
    if (g_calls.build != nullptr) g_calls.build(l4, e.desc, pinfo ? &*pinfo : nullptr);
  }
  const std::array<Barrier, 1> after{uav_barrier()};
  barriers4(l4, after);
  for (const Top& t : tops) {
    if (g_calls.shown_built != nullptr) g_calls.shown_built(l, t.dest, t.resource, t.gpu, t.span, t.holds);
  }
  give_sizes(l, post, jobs, descs);
  if (scratch_buffer) keep(l, scratch_buffer);
  return passes;
}

std::shared_ptr<PostBuild> post_build(u64 qwords) {
  if (g_calls.has_host == nullptr || !g_calls.has_host()) return nullptr;
  const std::optional<std::pair<HostRef, u8*>> s =
      g_calls.shared_scratch != nullptr ? g_calls.shared_scratch(qwords * 8) : std::nullopt;
  if (!s) {
    add(kCNoMemory);
    return nullptr;
  }
  if (g_calls.name != nullptr) g_calls.name(s->first, "host ray tracing: compacted sizes");
  std::memset(s->second, 0, static_cast<usize>(qwords) * 8);
  return std::make_shared<PostBuild>(PostBuild{s->first, s->second});
}

void give_sizes(const list::HostList* l, const std::shared_ptr<PostBuild>& post, std::span<const Job> jobs,
                std::span<const BuildEntry> descs) {
  if (post) {
    const std::array<Barrier, 2> b{transition_barrier(post->resource, kStateUnorderedAccess, kStateCopySource),
                                   uav_barrier()};
    list_barriers(l, b);
    keep(l, post->resource);
  }
  for (const BuildEntry& e : descs) {
    const Job& job = jobs[e.job];
    if (job.posts.empty()) continue;
    if (!post || !e.slot) {
      // Built without ALLOW_COMPACTION, or the call's post-build buffer could not be made.
      const usize why = (job.flags & kAllowCompaction) == 0 ? kCPostUnflagged : kCPostNoBuffer;
      add(why, job.posts.size());
      continue;
    }
    const u32 slot = *e.slot;
    for (const u64 dest : job.posts) {
      // At a piece's address: not memory; refused.
      if (g_calls.pieces_holds != nullptr && g_calls.pieces_holds(dest, 8)) {
        if (g_calls.pieces_refused != nullptr) g_calls.pieces_refused(dest, 8);
        continue;
      }
      if (g_calls.bufobj_destination != nullptr) g_calls.bufobj_destination(static_cast<usize>(dest), 8);
      // A slot of the title's staging buffer, memory the GPU owns: the size is stored there when the list has run,
      // and the slot remembers its answer for the title's own copy of it (size_copied).
      if (g_calls.regions_owned != nullptr && g_calls.regions_owned(static_cast<usize>(dest), 8)) {
        const u8* from = post->data + 8 * usize{slot};
        if (g_calls.defer_write_mapped != nullptr) g_calls.defer_write_mapped(l, dest, from, 8);
        {
          const std::scoped_lock held(slots_lock());
          slots_now()[dest] = Slot{post, reinterpret_cast<usize>(from)};
        }
        continue;
      }
      std::optional<Copy> copy = job_calls().find != nullptr ? job_calls().find(dest, 8) : std::nullopt;
      if (copy && !(copy->left(dest) >= 8 && !copy->owned &&
                    !(g_calls.copy_uploaded != nullptr && g_calls.copy_uploaded(*copy)))) {
        copy.reset();
      }
      if (!copy) {
        add(kCPostNoCopy);
        continue;
      }
      if (job_calls().refresh != nullptr) job_calls().refresh(l, *copy, dest, 8);
      if (g_calls.gpu_writes != nullptr) g_calls.gpu_writes(l, *copy, dest, 8);
      if (g_calls.copy_region != nullptr) {
        const HostRef buffer = g_calls.copy_buffer != nullptr ? g_calls.copy_buffer(*copy) : HostRef{};
        g_calls.copy_region(l, buffer, dest - copy->start, post->resource, 8 * u64{slot}, 8);
      }
      add(kCPostGiven);
    }
  }
  const std::array<Barrier, 1> b{uav_barrier()};
  list_barriers(l, b);
}

void arrays_end(u64 at, u64 len) {
  std::vector<std::shared_ptr<Range>> ended;
  {
    const std::scoped_lock held(g_arrays_lock);
    const u64 end = at + std::max<u64>(len, 1);
    for (auto it = g_arrays.lower_bound(at); it != g_arrays.end() && it->first < end;) {
      ended.push_back(std::move(it->second));
      it = g_arrays.erase(it);
    }
  }
}

std::shared_ptr<Range> instance_array(const Job& job) {
  const u64 len = u64{job.count} * 4;
  {
    const std::scoped_lock held(g_arrays_lock);
    const auto it = g_arrays.find(job.dest);
    if (it != g_arrays.end() && it->second->len() >= len) return it->second;
  }
  // (the title's arena entries take a lock of their own: with none of ours held)
  const u64 given = g_calls.range_given != nullptr ? g_calls.range_given(job.dest).value_or(0) : 0;
  u32 most = 0;
  {
    TopAsks& asks = top_asks();
    const std::scoped_lock held(asks.lock);
    for (const auto& [size, count] : asks.by_size) {
      if (size > given) break;
      most = std::max(most, count);
    }
  }
  std::shared_ptr<Range> made = allocate_range(u64{std::max(most, job.count)} * 4, 0, true);
  if (made) {
    bool moved = false;
    {
      const std::scoped_lock held(g_arrays_lock);
      moved = !g_arrays.insert_or_assign(job.dest, made).second;
    }
    if (moved) add_pos(kXArraysMoved);
  } else {
    gone_dest(job.dest);
  }
  return made;
}

void write_copies(const Copies& copies, const list::HostList* l, std::span<const Job> jobs,
                  std::span<const std::pair<usize, std::shared_ptr<Range>>> writes) {
  used_pipeline(l, "[layer: position copies]");
  zone_own(l, "layer: position copies for the builds");
  bind_pass(copies.triangles, l);
  const auto align = [](u64 a) { return std::pair<u64, u32>(a & ~u64{15}, static_cast<u32>(a & 15)); };
  for (const auto& [k, range] : writes) {
    const Job& job = jobs[k];
    const u32 geometries = static_cast<u32>(job.geometries.size());
    u32 first = 0;
    for (usize g = 0; g < job.geometries.size(); ++g) {
      const GeometryDesc& d = job.geometries[g];
      const u32 triangles = triangles_of(d);
      const u32 index_size = d.index_format == 57 ? 2 : d.index_format == 42 ? 4 : 0;
      // (a view nothing reads, where a geometry has no such buffer: the vertices', or the pool's)
      const u64 any = d.vertex_start != 0 ? d.vertex_start : copies.gpu;
      const auto [vb, vbias] = align(any);
      const auto [ib, ibias] = align(index_size != 0 && d.index_buffer != 0 ? d.index_buffer : any);
      const auto [tf, tbias] = align(d.transform3x4 != 0 ? d.transform3x4 : any);
      const u32 groups = std::clamp(div_ceil(triangles, 64), 1u, kMostPassGroups);
      const std::array<u32, 16> k16{triangles,
                                    first,
                                    static_cast<u32>(g),
                                    geometries,
                                    static_cast<u32>(d.vertex_format),
                                    static_cast<u32>(d.vertex_stride),
                                    d.vertex_count,
                                    vbias,
                                    index_size,
                                    ibias,
                                    d.transform3x4 != 0 ? 1u : 0u,
                                    tbias,
                                    groups * 64,
                                    0,
                                    0,
                                    0};
      constants(l, k16);
      root_srv(l, 1, vb);
      root_srv(l, 2, ib);
      root_srv(l, 3, tf);
      root_uav(l, 4, copies.gpu + range->at());
      dispatch(l, groups);
      first += triangles;
    }
    hold_range(l, range);
    add_pos(kXWritten);
    add_pos(kXTriangles, first);
  }
}

void install_record() noexcept {
  JobCalls j = job_calls();
  j.record_jobs = [](const Ready& ready, const list::HostList* l, std::vector<Job> jobs, bool rehydrate) {
    return record_jobs(ready, l, std::move(jobs), rehydrate);
  };
  set_job_calls(j);
  PoolCalls p = pool_calls();
  p.arrays_end = [](u64 at, u64 len) { arrays_end(at, len); };
  set_pool_calls(p);
}

}  // namespace larp::gpu::rt
