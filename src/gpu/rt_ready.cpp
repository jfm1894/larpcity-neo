// rt.rs's Ready, the pool's passes, the empty top level, buffers, barriers and passes (gpu/rt_ready.h).
#include "larp/gpu/rt_ready.h"

#include <atomic>
#include <cstring>
#include <mutex>
#include <vector>

namespace larp::gpu::rt {

namespace {

ReadyCalls g_calls;

// D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE and _UNORDERED_ACCESS (rt_memory.h).
constexpr u32 kStructures = kStateStructures;
constexpr u32 kUnordered = kStateUnordered;

u64 gpu_of(const HostRef& b) { return pool_calls().gpu != nullptr ? pool_calls().gpu(b) : 0; }

void name(const HostRef& b, const char* text) {
  if (pool_calls().name != nullptr) pool_calls().name(b, text);
}

void note_buffer(const char* what, const HostRef& b, u64 size) {
  if (pool_calls().note_buffer != nullptr) pool_calls().note_buffer(what, b, size);
}

// READY: made once; `g_made` set once it holds its answer.
std::once_flag g_once;
std::optional<Ready> g_ready;
std::atomic<bool> g_made{false};

}  // namespace

const ReadyCalls& ready_calls() noexcept { return g_calls; }
void set_ready_calls(const ReadyCalls& calls) noexcept { g_calls = calls; }

u64 decoded_indices(u32 triangles) noexcept {
  const u64 bytes = u64{(triangles / 2) + (triangles % 2)} * 12;
  return (bytes + 255) / 256 * 256;
}

Barrier uav_barrier() noexcept {
  Barrier b;
  b.type = kBarrierUav;
  return b;
}

Barrier uav_barrier_for(const HostRef& resource) noexcept {
  Barrier b;
  b.type = kBarrierUav;
  b.resource = resource.get();
  return b;
}

const Ready* ready() {
  if (g_calls.hooked == nullptr || !g_calls.hooked()) return nullptr;
  std::call_once(g_once, [] {
    g_ready = make_ready();
    if (!g_ready && g_calls.said_off != nullptr) g_calls.said_off();
    g_made.store(true, std::memory_order_release);
  });
  return g_ready ? &*g_ready : nullptr;
}

const Ready* made() noexcept {
  if (!g_made.load(std::memory_order_acquire)) return nullptr;
  return g_ready ? &*g_ready : nullptr;
}

std::optional<Ready> make_ready() {
  const HostRef host = g_calls.host_device != nullptr ? g_calls.host_device() : nullptr;
  if (!host) return std::nullopt;
  std::optional<i32> asked;
  if (g_calls.raytracing_tier != nullptr) asked = g_calls.raytracing_tier(host);
  const i32 t = asked.value_or(0);
  tier().store(static_cast<u64>(static_cast<i64>(t)), std::memory_order_relaxed);
  if (g_calls.said_tier != nullptr) g_calls.said_tier(t);
  if (t < kTier11) {
    if (g_calls.said_tier_low != nullptr) g_calls.said_tier_low();
    return std::nullopt;
  }
  HostRef device = g_calls.device5 != nullptr ? g_calls.device5(host) : nullptr;
  if (!device) return std::nullopt;
  std::optional<Pass> decode = pass(host, "packed indices", kDecode, kDecodeRoot);
  if (!decode) return std::nullopt;
  std::optional<Pass> positions = pass(host, "quantised positions", kPositions, kDecodeRoot);
  if (!positions) return std::nullopt;
  const u64 size = pool_bytes();
  std::optional<Copies> copies = make_copies(host, size);
  if (!copies) {
    if (g_calls.said_no_pool != nullptr) g_calls.said_no_pool(size >> 20);
    return std::nullopt;
  }
  if (g_calls.said_on != nullptr) g_calls.said_on(size >> 20);
  const u32 dwords = kCountsDwords;
  if (g_calls.shared_buffer == nullptr) return std::nullopt;
  std::optional<std::pair<HostRef, u8*>> shared = g_calls.shared_buffer(u64{dwords} * 4);
  if (!shared) return std::nullopt;
  HostRef counts = std::move(shared->first);
  name(counts, "host ray tracing counts");
  std::memset(shared->second, 0, usize{dwords} * 4);
  HostRef empty = make_empty(device);
  if (!empty) return std::nullopt;
  const u64 empty_gpu = gpu_of(empty);
  const u64 counts_gpu = gpu_of(counts);
  Ready r;
  r.device = std::move(device);
  r.decode = std::move(*decode);
  r.positions = std::move(*positions);
  r.empty = std::move(empty);
  r.empty_gpu = empty_gpu;
  r.counts = std::move(counts);
  r.counts_gpu = counts_gpu;
  r.copies = std::move(*copies);
  return r;
}

std::optional<Copies> make_copies(const HostRef& device, u64 size) {
  std::optional<Pass> triangles = pass(device, "triangle positions", kTriangles, kTrianglesRoot);
  if (!triangles) return std::nullopt;
  std::optional<Pass> copy = pass(device, "copies of positions", kCopy, kCopyRoot);
  if (!copy) return std::nullopt;
  std::optional<Pass> instances = pass(device, "instances with their copies", kInstances, kInstancesRoot);
  if (!instances) return std::nullopt;
  static constexpr const char* kWhat = "ray tracing positions' pool";
  const PoolCalls& p = pool_calls();
  Reserved sparse = p.sparse_make != nullptr ? p.sparse_make(size, kPoolChunk, kUnordered, sparse::Class::Positions)
                                             : nullptr;
  HostRef pool;
  if (sparse) {
    HostRef resource = p.sparse_resource != nullptr ? p.sparse_resource(sparse) : nullptr;
    note_buffer(kWhat, resource, size);
    pool = std::move(resource);
  } else {
    if (p.sparse_whole != nullptr) p.sparse_whole(sparse::Class::Positions);
    pool = buffer(size, kUnordered, kWhat);
    if (!pool) return std::nullopt;
  }
  name(pool, "host ray tracing: the positions' pool");
  const u64 gpu = gpu_of(pool);
  set_pool(Pool(size, std::move(sparse)));
  Copies c;
  c.pool = std::move(pool);
  c.gpu = gpu;
  c.triangles = std::move(*triangles);
  c.copy = std::move(*copy);
  c.instances = std::move(*instances);
  return c;
}

HostRef make_empty(const HostRef& device) {
  Inputs inputs;
  inputs.type = 0;  // D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL
  inputs.descs_layout = 0;
  PrebuildInfo info;
  if (g_calls.prebuild != nullptr) g_calls.prebuild(device, inputs, info);
  HostRef structure = buffer(info.result, kStructures, "ray tracing structure");
  if (!structure) return nullptr;
  HostRef scratch = buffer(info.scratch > 256 ? info.scratch : 256, kUnordered, "ray tracing scratch");
  if (!scratch) return nullptr;
  name(structure, "host ray tracing: the empty top level");
  const HostRef list = g_calls.new_list != nullptr ? g_calls.new_list() : nullptr;
  if (!list) return nullptr;
  const HostRef l4 = g_calls.list4 != nullptr ? g_calls.list4(list) : nullptr;
  if (!l4) return nullptr;
  BuildDesc desc;
  desc.dest = gpu_of(structure);
  desc.inputs = inputs;
  desc.source = 0;
  desc.scratch = gpu_of(scratch);
  if (g_calls.build != nullptr) g_calls.build(l4, desc);
  if (g_calls.keep != nullptr) g_calls.keep(list, scratch);
  if (g_calls.close != nullptr) g_calls.close(list);
  if (g_calls.execute != nullptr) g_calls.execute(list);
  return structure;
}

HostRef buffer(u64 size, u32 state, const char* what) {
  const HostRef device = g_calls.host_device != nullptr ? g_calls.host_device() : nullptr;
  if (!device) return nullptr;
  const u64 width = ((size > 256 ? size : 256) + 255) & ~u64{255};
  if (g_calls.heaps_buffer != nullptr) {
    if (HostRef made = g_calls.heaps_buffer(device, width, state)) {
      note_buffer(what, made, size);
      return made;
    }
  }
  if (g_calls.made_at != nullptr) g_calls.made_at(what, size);
  std::expected<HostRef, std::string> r =
      g_calls.committed != nullptr ? g_calls.committed(device, width, state) : std::expected<HostRef, std::string>();
  if (r) {
    if (*r) {
      if (g_calls.hostmem_committed != nullptr) g_calls.hostmem_committed(*r);
      note_buffer(what, *r, size);
    }
    return std::move(*r);
  }
  c(kCNoMemory).fetch_add(1, std::memory_order_relaxed);
  if (g_calls.said_no_buffer != nullptr) g_calls.said_no_buffer(r.error(), size);
  return nullptr;
}

std::optional<Pass> pass(const HostRef& device, const char* what, std::string_view source, const RootShape& shape) {
  Compiled compiled;
  if (g_calls.compile != nullptr) compiled = g_calls.compile(source);
  else compiled.failed = true;
  if (compiled.failed) {
    if (g_calls.said_compile != nullptr) g_calls.said_compile(what, compiled.errors.value_or(std::string()));
    return std::nullopt;
  }
  if (!compiled.code) return std::nullopt;
  std::vector<RootParam> params;
  params.push_back(RootParam{RootParam::Kind::Constants, 0, shape.constants});
  for (u32 r = 0; r < shape.srvs; ++r) params.push_back(RootParam{RootParam::Kind::Srv, r, 0});
  for (u32 r = 0; r < shape.uavs; ++r) params.push_back(RootParam{RootParam::Kind::Uav, r, 0});
  HostRef root = g_calls.root_signature != nullptr ? g_calls.root_signature(device, params) : nullptr;
  if (!root) return std::nullopt;
  std::expected<HostRef, std::string> pso =
      g_calls.pipeline != nullptr ? g_calls.pipeline(device, root, compiled.code)
                                  : std::expected<HostRef, std::string>(std::unexpected(std::string()));
  if (!pso) {
    if (g_calls.said_no_pipeline != nullptr) g_calls.said_no_pipeline(what, pso.error());
    return std::nullopt;
  }
  return Pass{std::move(root), std::move(*pso)};
}

void bind(const Pass& p, void* list) {
  if (g_calls.set_root != nullptr) g_calls.set_root(list, p.root);
  if (g_calls.set_pipeline != nullptr) g_calls.set_pipeline(list, p.pso);
}

}  // namespace larp::gpu::rt
